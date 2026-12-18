//! What a MiniMax refusal says, read into this crate's vocabulary.
//!
//! Two envelopes live here because this vendor's media surface uses both: an OpenAI-shaped
//! `{ type, error: { type, message, http_code } }` on the image endpoints, and
//! `base_resp: { status_code, status_msg }` on speech, including on an HTTP `200`. A third case is a
//! plain status with no readable body, which is a gateway rather than the vendor.
//!
//! The vendor's own code is consulted before the status: `1027` is a content-safety refusal whether
//! it arrives as `422` or under a `partial_failed` event. The status is the fallback, so an
//! uncatalogued code keeps the host's status rather than inventing a kind.

use serde_json::Value;

use crate::error::{Error, ErrorKind, Result};

/// How much of a non-JSON error body is kept in an error message.
const BODY_LIMIT: usize = 512;

/// The suffix that marks a body shortened to [`BODY_LIMIT`].
const ELLIPSIS: &str = "...";

/// One refusal from a status and the body that came with it.
pub(crate) fn status_error(status: u16, body: &str) -> Error {
    let parsed = serde_json::from_str::<Value>(body).ok();
    if let Some(value) = &parsed {
        if let Some(code) = value["base_resp"]["status_code"].as_i64()
            && code != 0
        {
            return base_error(
                code,
                value["base_resp"]["status_msg"].as_str(),
                value["trace_id"].as_str(),
                "the provider reported a failure",
                Some(status),
            );
        }
        if let Some(detail) = value.get("error").filter(|detail| !detail.is_null()) {
            return detail_error(detail, value["request_id"].as_str(), Some(status));
        }
    }

    let message = if body.trim().is_empty() {
        format!("the provider refused the request with HTTP {status}")
    } else {
        format!(
            "the provider refused the request with HTTP {status}: {}",
            bounded_body(body)
        )
    };
    Error::new(kind_of_status(status), message)
}

/// A trimmed refusal body, bounded on a UTF-8 boundary with a marker when shortened.
fn bounded_body(body: &str) -> String {
    let body = body.trim();
    if body.len() <= BODY_LIMIT {
        return body.to_owned();
    }
    let mut end = BODY_LIMIT.saturating_sub(ELLIPSIS.len());
    while end > 0 && !body.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{ELLIPSIS}", &body[..end])
}

/// An error carried by a successful status, when it is one.
///
/// Speech reports `base_resp.status_code != 0` under HTTP `200`; an image stream reports a whole-call
/// failure as an `error` event in an otherwise successful response. Reading either as an answer would
/// hand a caller a result the provider already refused.
pub(crate) fn body_error(body: &Value) -> Option<Error> {
    if let Some(status) = body["base_resp"]["status_code"].as_i64()
        && status != 0
    {
        return Some(base_error(
            status,
            body["base_resp"]["status_msg"].as_str(),
            body["trace_id"].as_str(),
            "the provider reported a failure",
            None,
        ));
    }
    match body.get("error") {
        None | Some(Value::Null) => None,
        Some(detail) => Some(detail_error(
            detail,
            body["request_id"].as_str(),
            body["error"]["http_code"]
                .as_str()
                .and_then(|code| code.parse::<u16>().ok()),
        )),
    }
}

/// Validate the two envelope fields this vendor sometimes carries beside a successful answer.
///
/// H3 image documentation does not promise `base_resp` or `trace_id`, but the same vendor's other
/// media surface uses both, and a gateway in front of H3 may pass them through. They are tolerated
/// here rather than rejected as unknown: a zero `status_code` says nothing about the images, while a
/// status that is not an integer and a trace id that is not a string are malformed envelopes.
pub(crate) fn validate_envelope(value: &Value, at: &str) -> Result<()> {
    if let Some(base) = value.get("base_resp").filter(|value| !value.is_null()) {
        let base = base.as_object().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "the answer's base_resp is not an object",
            )
            .at(format!("{at}.base_resp"))
        })?;
        if base.get("status_code").and_then(Value::as_i64).is_none() {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the answer's base_resp carries no integer status_code",
            )
            .at(format!("{at}.base_resp.status_code")));
        }
    }
    if let Some(trace) = value.get("trace_id").filter(|value| !value.is_null())
        && trace.as_str().is_none()
    {
        return Err(
            Error::new(ErrorKind::Unusable, "the answer's trace_id is not a string")
                .at(format!("{at}.trace_id")),
        );
    }
    Ok(())
}

/// One image item's own failure, as an error for the all-failed case.
pub(crate) fn item_error(code: &str, message: &str) -> Error {
    refused(
        Some(code),
        Some(message),
        None,
        "the provider reported a failed image",
        None,
    )
}

/// One OpenAI-shaped detail object, as an error.
pub(crate) fn detail_error(detail: &Value, request_id: Option<&str>, status: Option<u16>) -> Error {
    let kind = detail["type"].as_str();
    let message = detail["message"].as_str();
    let http_status = detail["http_code"]
        .as_str()
        .and_then(|code| code.parse::<u16>().ok())
        .or(status);
    refused(
        kind,
        message,
        request_id,
        "the provider reported a failure",
        http_status,
    )
}

/// One refusal, judged by the vendor's own code first and the status behind it second.
fn refused(
    code: Option<&str>,
    message: Option<&str>,
    request_id: Option<&str>,
    fallback: &str,
    status: Option<u16>,
) -> Error {
    let message = message.unwrap_or(fallback);
    let embedded = embedded_code(message);
    let kind = code
        .and_then(kind_of_code)
        .or_else(|| embedded.and_then(kind_of_code))
        .or_else(|| code.and_then(kind_of_type))
        .or_else(|| status.map(kind_of_status))
        .unwrap_or(ErrorKind::Unavailable);

    let mut message = message.to_owned();
    // The host's own words are kept when the prose does not carry them: a caller matching on a
    // dashboard needs the code, and losing it turns every unknown refusal into one line of prose.
    for value in [code, embedded, request_id] {
        if let Some(value) = value
            && !value.is_empty()
            && !message.contains(value)
        {
            message.push_str(&format!(" ({value})"));
        }
    }
    Error::new(kind, message)
}

/// One `base_resp` failure.
///
/// The status is consulted after the vendor's own code, so an uncatalogued code keeps the HTTP
/// class the host answered with rather than collapsing to `Unavailable`.
fn base_error(
    status: i64,
    message: Option<&str>,
    trace_id: Option<&str>,
    fallback: &str,
    http_status: Option<u16>,
) -> Error {
    let code = status.to_string();
    let mut message = message.unwrap_or(fallback).to_owned();
    if !message.contains(&code) {
        message.push_str(&format!(" ({code})"));
    }
    if let Some(trace_id) = trace_id
        && !trace_id.is_empty()
        && !message.contains(trace_id)
    {
        message.push_str(&format!(" (trace_id: {trace_id})"));
    }
    let kind = kind_of_code(&code)
        .or_else(|| http_status.map(kind_of_status))
        .unwrap_or(ErrorKind::Unavailable);
    Error::new(kind, message)
}

/// A vendor code, when this crate has something to say about it.
///
/// The numbers are the vendor's own table. `None` hands the decision back to the status, which is the
/// honest answer for a code nobody catalogued.
fn kind_of_code(code: &str) -> Option<ErrorKind> {
    Some(match code {
        "1001" => ErrorKind::Timeout,
        "1002" | "1008" | "1039" => ErrorKind::Budget,
        "1004" => ErrorKind::Denied,
        // The content-safety refusals: the enhanced prompt and the generated image.
        "1026" | "1027" => ErrorKind::Denied,
        "1042" | "2013" => ErrorKind::Invalid,
        "1000" => ErrorKind::Unavailable,
        _ => return None,
    })
}

/// An OpenAI-shaped error type, when this crate has something to say about it.
fn kind_of_type(kind: &str) -> Option<ErrorKind> {
    Some(match kind {
        "bad_request_error" | "invalid_request_error" => ErrorKind::Invalid,
        "authorized_error" | "authentication_error" | "permission_error" => ErrorKind::Denied,
        "insufficient_balance_error" => ErrorKind::Budget,
        "rate_limit_error" => ErrorKind::Budget,
        "unprocessable_entity_error" => ErrorKind::Denied,
        "timeout_error" => ErrorKind::Timeout,
        "server_error" | "internal_error" | "service_unavailable_error" => ErrorKind::Unavailable,
        _ => return None,
    })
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

/// The internal code the vendor appends to a prose message as `(1027)`.
fn embedded_code(message: &str) -> Option<&str> {
    let (_, tail) = message.rsplit_once('(')?;
    let code = tail.strip_suffix(')')?;
    if !code.is_empty() && code.chars().all(|character| character.is_ascii_digit()) {
        Some(code)
    } else {
        None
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
    fn a_content_safety_code_is_a_denial_whatever_status_carried_it() {
        let body = r#"{"type":"error","error":{"type":"unprocessable_entity_error",
            "message":"output image failed content safety check (1027)","http_code":"422"},
            "request_id":"r1"}"#;
        let error = status_error(422, body);
        assert_eq!(error.kind, ErrorKind::Denied);
        assert!(error.message.contains("1027"), "{error:?}");
        assert!(error.message.contains("r1"), "{error:?}");
    }

    #[test]
    fn a_balance_failure_under_402_is_a_budget_even_when_the_body_is_empty() {
        assert_eq!(status_error(402, "").kind, ErrorKind::Budget);
    }

    #[test]
    fn a_success_status_with_a_nonzero_base_resp_is_an_error() {
        let body = serde_json::json!({
            "base_resp": {"status_code": 1002, "status_msg": "rate limit exceeded"},
            "trace_id": "t1"
        });
        let error = body_error(&body).unwrap();
        assert_eq!(error.kind, ErrorKind::Budget);
        assert!(error.message.contains("1002"), "{error:?}");
        assert!(error.message.contains("t1"), "{error:?}");
    }

    #[test]
    fn a_zero_base_resp_and_an_absent_error_are_not_failures() {
        assert!(
            body_error(&serde_json::json!({
                "base_resp": {"status_code": 0, "status_msg": "success"}
            }))
            .is_none()
        );
        assert!(body_error(&serde_json::json!({"data": {"status": 2}})).is_none());
        assert!(body_error(&serde_json::json!({"error": null})).is_none());
    }

    #[test]
    fn an_authentication_code_is_denied_and_a_timeout_is_named() {
        let denied = body_error(&serde_json::json!({
            "base_resp": {"status_code": 1004, "status_msg": "authentication failed"}
        }))
        .unwrap();
        assert_eq!(denied.kind, ErrorKind::Denied);

        let timeout = body_error(&serde_json::json!({
            "base_resp": {"status_code": 1001, "status_msg": "timeout"}
        }))
        .unwrap();
        assert_eq!(timeout.kind, ErrorKind::Timeout);
    }

    #[test]
    fn a_body_that_is_not_an_envelope_is_still_the_status() {
        let error = status_error(502, "<html>bad gateway</html>");
        assert_eq!(error.kind, ErrorKind::Unavailable);
        assert!(error.message.contains("502"), "{error:?}");
        assert_eq!(error.field, None);
    }

    #[test]
    fn a_large_non_json_body_is_truncated_on_a_character_boundary() {
        let ascii = "x".repeat(4_000);
        let error = status_error(502, &ascii);
        assert_eq!(error.kind, ErrorKind::Unavailable);
        assert!(error.message.ends_with("..."), "{error:?}");
        assert!(
            error.message.len() < 600,
            "the refusal body is bounded: {} bytes",
            error.message.len()
        );
        assert!(!error.message.contains(&ascii), "the whole body leaked");

        let multibyte = "\u{732b}".repeat(1_000);
        let error = status_error(502, &multibyte);
        assert_eq!(error.kind, ErrorKind::Unavailable);
        assert!(error.message.ends_with("..."), "{error:?}");
        assert!(error.message.is_char_boundary(error.message.len()));
        assert!(
            error.message.len() < 600,
            "the UTF-8 body is bounded: {} bytes",
            error.message.len()
        );
    }

    #[test]
    fn an_uncatalogued_error_type_keeps_the_http_status() {
        let body = r#"{"error":{"type":"brand_new_error","message":"something"}}"#;
        assert_eq!(status_error(404, body).kind, ErrorKind::NotFound);
        assert_eq!(status_error(400, body).kind, ErrorKind::Invalid);
        assert_eq!(status_error(503, body).kind, ErrorKind::Unavailable);
    }

    #[test]
    fn an_uncatalogued_code_falls_back_to_the_status_without_inventing_a_kind() {
        let body = serde_json::json!({
            "base_resp": {"status_code": 7777, "status_msg": "something new"},
            "trace_id": "t2"
        });
        let error = body_error(&body).unwrap();
        assert_eq!(error.kind, ErrorKind::Unavailable);
        assert!(error.message.contains("7777"), "{error:?}");
    }

    #[test]
    fn an_image_item_error_keeps_the_vendors_code_and_kind() {
        let error = item_error("1027", "withheld");
        assert_eq!(error.kind, ErrorKind::Denied);
        assert!(error.message.contains("1027"), "{error:?}");
    }

    #[test]
    fn a_successful_envelope_tolerates_a_zero_status_and_a_trace_id() {
        let body = serde_json::json!({
            "base_resp": {"status_code": 0, "status_msg": "success"},
            "trace_id": "t1"
        });
        validate_envelope(&body, "body").unwrap();
    }

    #[test]
    fn a_malformed_envelope_is_unusable() {
        for body in [
            serde_json::json!({"base_resp": {"status_msg": "success"}}),
            serde_json::json!({"base_resp": {"status_code": "0"}}),
            serde_json::json!({"base_resp": "success"}),
            serde_json::json!({"trace_id": 1}),
        ] {
            let error = validate_envelope(&body, "body").unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{body}");
        }
    }

    #[test]
    fn the_embedded_code_is_read_from_the_end_of_a_message_only() {
        assert_eq!(embedded_code("internal error (1000)"), Some("1000"));
        assert_eq!(embedded_code("1000"), None);
        assert_eq!(embedded_code("(abc)"), None);
        assert_eq!(embedded_code("()"), None);
        assert_eq!(embedded_code("(12) trailing"), None);
    }

    #[test]
    fn an_uncatalogued_base_resp_code_keeps_the_http_status() {
        let body = serde_json::json!({
            "base_resp": {"status_code": 7777, "status_msg": "something new"},
            "trace_id": "t2"
        });
        let error = status_error(429, &body.to_string());
        assert_eq!(error.kind, ErrorKind::Budget, "{error:?}");
        assert!(error.message.contains("7777"), "{error:?}");
    }
}
