//! What a DashScope refusal says, read into this crate's vocabulary.
//!
//! The envelope is this vendor's, not the transport's: `{ code, message, request_id }` at the top
//! level, rather than the `{ "error": { … } }` wrapper another host uses. The table therefore lives
//! here, beside the wire that spells it, and a second host keeps its own.
//!
//! An HTTP status is the fallback rather than the answer: a 400 that says
//! `InvalidParameter.UnsupportedParameter` is a malformed request, a 400 that says `Throttling` is a
//! spent budget, and a caller routes on the difference.

use serde::Deserialize;
use serde_json::Value;

use crate::error::{Error, ErrorKind};

/// The envelope every refusal arrives in.
#[derive(Debug, Deserialize)]
struct Envelope {
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    request_id: Option<String>,
}

/// One refusal, as an [`Error`].
pub(crate) fn status_error(status: u16, body: &str) -> Error {
    let envelope = serde_json::from_str::<Envelope>(body).ok();
    let code = envelope
        .as_ref()
        .and_then(|envelope| envelope.code.as_deref())
        .filter(|code| !code.is_empty());
    let message = envelope
        .as_ref()
        .and_then(|envelope| envelope.message.as_deref());
    let request_id = envelope
        .as_ref()
        .and_then(|envelope| envelope.request_id.as_deref());
    refused(
        code,
        message,
        request_id,
        &format!("the provider refused the request with HTTP {status}"),
        Some(status),
    )
}

/// An error body carried by a successful status, when it is one.
///
/// This host can answer `200` with a body whose `code` names a failure. Reading that body as an
/// answer would hand a caller an empty choice list as if the call had succeeded.
pub(crate) fn body_error(body: &Value) -> Option<Error> {
    let code = body["code"].as_str().filter(|code| !code.is_empty())?;
    Some(refused(
        Some(code),
        body["message"].as_str(),
        body["request_id"].as_str(),
        "the provider reported a failure",
        None,
    ))
}

/// One refusal, judged by the host's own code first and the status behind it second.
fn refused(
    code: Option<&str>,
    message: Option<&str>,
    request_id: Option<&str>,
    fallback: &str,
    status: Option<u16>,
) -> Error {
    // A blank message says nothing a caller can act on, so it falls back like an absent one rather
    // than swallowing the status or the generic sentence behind it.
    let message = message
        .map(str::trim)
        .filter(|message| !message.is_empty())
        .unwrap_or(fallback);
    let mut message = message.to_owned();
    // The host's own words are kept when the prose does not carry them: a caller matching on a
    // dashboard needs the code, and losing it turns every unknown refusal into one line of prose.
    if let Some(code) = code
        && !message.contains(code)
    {
        message.push_str(&format!(" ({code})"));
    }
    if let Some(request_id) = request_id
        && !message.contains(request_id)
    {
        message.push_str(&format!(" (request_id: {request_id})"));
    }
    let kind = code
        .and_then(kind_of_code)
        .or_else(|| status.map(kind_of_status))
        .unwrap_or(ErrorKind::Unavailable);
    Error::new(kind, message)
}

/// A host's own code, when this crate has something to say about it.
///
/// The prefixes are the vendor's own hierarchy: `InvalidParameter.UnsupportedParameter` is a
/// parameter failure and `Throttling.RateQuota` is a quota, so the first segment decides before the
/// full code is consulted. `None` hands the decision back to the status, which is the honest answer
/// for a code nobody catalogued.
fn kind_of_code(code: &str) -> Option<ErrorKind> {
    if code.starts_with("InvalidParameter")
        || code.starts_with("InvalidFile")
        || code.starts_with("BadRequest")
    {
        return Some(ErrorKind::Invalid);
    }
    if code.starts_with("InvalidApiKey")
        || code.starts_with("Unauthorized")
        || code.starts_with("Forbidden")
        || code.starts_with("AccessDenied")
        || code.contains("AccessDenied")
        || code.starts_with("DataInspection")
    {
        return Some(ErrorKind::Denied);
    }
    if code.starts_with("Model.NotFound")
        || code.starts_with("ModelNotFound")
        || code.starts_with("ModelNotExist")
        || code.starts_with("InvalidModel")
    {
        return Some(ErrorKind::UnknownModel);
    }
    if code.starts_with("Throttling")
        || code.starts_with("QuotaExceeded")
        || code.starts_with("QuotaExhausted")
        || code.starts_with("AllocationQuota")
        || code.starts_with("InsufficientQuota")
        || code.starts_with("Arrearage")
    {
        return Some(ErrorKind::Budget);
    }
    if code.starts_with("Timeout")
        || code.starts_with("RequestTimeout")
        || code.starts_with("RequestTimeOut")
    {
        return Some(ErrorKind::Timeout);
    }
    if code.starts_with("InternalError")
        || code.starts_with("ServiceUnavailable")
        || code.starts_with("SystemError")
    {
        return Some(ErrorKind::Unavailable);
    }
    if code.starts_with("NotFound") || code.starts_with("ResourceNotFound") {
        return Some(ErrorKind::NotFound);
    }
    if code.starts_with("UnsupportedOperation") {
        return Some(ErrorKind::Unsupported);
    }
    if code.starts_with("UnsupportedParameter") || code.starts_with("UnsupportedValue") {
        return Some(ErrorKind::Invalid);
    }
    None
}

/// A status, when the body said nothing usable.
fn kind_of_status(status: u16) -> ErrorKind {
    match status {
        400 | 413 | 415 | 422 => ErrorKind::Invalid,
        401 | 403 => ErrorKind::Denied,
        404 => ErrorKind::NotFound,
        408 => ErrorKind::Timeout,
        409 => ErrorKind::Conflict,
        402 | 429 => ErrorKind::Budget,
        500..=599 => ErrorKind::Unavailable,
        _ => ErrorKind::Unavailable,
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[test]
    fn a_parameter_failure_is_invalid_and_keeps_the_hosts_words() {
        let body = r#"{"code":"InvalidParameter.UnsupportedParameter","message":"temperature is not supported","request_id":"r1"}"#;
        let error = status_error(400, body);
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.message.contains("temperature"), "{error:?}");
        assert!(error.message.contains("InvalidParameter"), "{error:?}");
        assert!(error.message.contains("r1"), "{error:?}");
    }

    #[test]
    fn a_throttle_is_a_budget_even_when_the_status_is_not_429() {
        let body = r#"{"code":"Throttling.RateQuota","message":"slow down"}"#;
        assert_eq!(status_error(400, body).kind, ErrorKind::Budget);
    }

    #[test]
    fn an_absent_or_denied_model_has_its_own_kind() {
        for code in ["Model.NotFound", "ModelNotFound", "ModelNotExist"] {
            let body = format!(r#"{{"code":"{code}","message":"nope"}}"#);
            assert_eq!(
                status_error(404, &body).kind,
                ErrorKind::UnknownModel,
                "{code}"
            );
        }
        assert_eq!(
            status_error(
                403,
                r#"{"code":"AccessDenied.Unpurchased","message":"buy it"}"#
            )
            .kind,
            ErrorKind::Denied
        );
    }

    #[test]
    fn a_timeout_and_an_arrearage_are_not_read_as_a_server_fault() {
        let timeout = status_error(
            400,
            r#"{"code":"RequestTimeOut","message":"took too long"}"#,
        );
        assert_eq!(timeout.kind, ErrorKind::Timeout);

        let arrearage = status_error(
            403,
            r#"{"code":"Arrearage","message":"the account is in arrears"}"#,
        );
        assert_eq!(arrearage.kind, ErrorKind::Budget);
    }

    #[test]
    fn a_content_inspection_refusal_is_denied() {
        let body = r#"{"code":"DataInspectionFailed","message":"the input was refused"}"#;
        assert_eq!(status_error(400, body).kind, ErrorKind::Denied);
    }

    #[test]
    fn an_unknown_code_falls_back_to_the_status_without_inventing_a_kind() {
        let body = r#"{"code":"BrandNew.Code","message":"something"}"#;
        let error = status_error(503, body);
        assert_eq!(error.kind, ErrorKind::Unavailable);
        assert!(error.message.contains("BrandNew.Code"), "{error:?}");
    }

    #[test]
    fn a_body_that_is_not_an_envelope_is_still_the_status() {
        let error = status_error(502, "<html>bad gateway</html>");
        assert_eq!(error.kind, ErrorKind::Unavailable);
        assert!(error.message.contains("502"), "{error:?}");
        assert_eq!(error.field, None);
    }

    #[test]
    fn a_successful_status_carrying_a_code_is_an_error() {
        let body = serde_json::json!({
            "code": "DataInspectionFailed",
            "message": "refused",
            "request_id": "r2"
        });
        let error = body_error(&body).unwrap();
        assert_eq!(error.kind, ErrorKind::Denied);
        assert!(error.message.contains("r2"), "{error:?}");
    }

    #[test]
    fn a_success_body_with_no_code_is_not_an_error() {
        assert!(body_error(&serde_json::json!({"output": {"choices": []}})).is_none());
        assert!(body_error(&serde_json::json!({"code": ""})).is_none());
    }

    #[test]
    fn a_blank_message_falls_back_without_adding_spaces() {
        let body = r#"{"code":"Throttling.RateQuota","message":"   \t ","request_id":"r1"}"#;
        let error = status_error(429, body);
        assert_eq!(error.kind, ErrorKind::Budget);
        assert_eq!(
            error.message,
            "the provider refused the request with HTTP 429 (Throttling.RateQuota) (request_id: r1)"
        );

        let error = body_error(&serde_json::json!({
            "code": "DataInspectionFailed",
            "message": "",
            "request_id": "r2"
        }))
        .unwrap();
        assert_eq!(error.kind, ErrorKind::Denied);
        assert_eq!(
            error.message,
            "the provider reported a failure (DataInspectionFailed) (request_id: r2)"
        );
    }

    #[test]
    fn a_padded_message_is_trimmed_before_the_code_is_appended() {
        let body = r#"{"code":"InvalidParameter","message":"  bad parameter  "}"#;
        let error = status_error(400, body);
        assert_eq!(error.message, "bad parameter (InvalidParameter)");
    }
}
