//! What a protocol failure means in this crate's vocabulary.
//!
//! The SDK has three error types — one for a request, one for a handshake and one for the transport
//! under both — and this crate has one. The mapping is the interesting part and it is one file, so a
//! caller branching on [`ErrorKind`] reads the whole of it: a connection that went away is
//! `Unavailable`, a request the server refused is classified by the code it refused with, and an
//! answer this adapter cannot use is `Unusable`.
//!
//! Nothing here decides whether to retry. A kind that [`ErrorKind::is_retryable`] calls retryable is a
//! statement about the failure, not an instruction to the source: a listing retries by reconnecting on
//! its next call, and a tool call never retries at all.

use std::error::Error as StdError;
use std::time::Duration;

use rmcp::model::{ErrorCode, ErrorData};
use rmcp::service::{ClientInitializeError, ServiceError};

use crate::error::{Error, ErrorKind};

/// Every failure here is about the source, so every one carries this coordinate.
const AT: &str = "mcp";

/// The command could not be started, so there was never a wire.
pub(super) fn spawn(name: &str, error: &std::io::Error) -> Error {
    Error::new(
        ErrorKind::Unavailable,
        format!("{name} could not be started: {error}"),
    )
    .at(AT)
}

/// A connection could not be opened: the handshake, a stream that ended during it, an endpoint that
/// refused.
pub(super) fn connect(name: &str, error: &ClientInitializeError) -> Error {
    let kind = connect_kind(error);
    let detail = match error {
        // JSON-RPC prose is the server's answer, not a transport string that may carry the URL.
        ClientInitializeError::JsonRpcError(_) => error.to_string(),
        _ => redact_urls(&error.to_string()),
    };
    Error::new(kind, format!("{name} could not be reached: {detail}")).at(AT)
}

/// `tools/list` was asked and did not answer.
pub(super) fn listing(name: &str, error: &ServiceError) -> Error {
    let kind = request(error);
    let detail = match error {
        ServiceError::McpError(_) => error.to_string(),
        _ => redact_urls(&error.to_string()),
    };
    Error::new(kind, format!("{name} could not list its tools: {detail}")).at(AT)
}

/// One `tools/call` was asked and did not answer.
///
/// Never retried here: a tool may have run, and a source that repeated the request would be running it
/// twice on the caller's behalf.
pub(super) fn call(tool: &str, error: &ServiceError) -> Error {
    let kind = request(error);
    let detail = match error {
        ServiceError::McpError(_) => error.to_string(),
        _ => redact_urls(&error.to_string()),
    };
    Error::new(kind, format!("{tool} could not be run: {detail}")).at("tool")
}

/// A connection attempt did not finish within its bound.
pub(super) fn connect_timeout(name: &str, after: Duration) -> Error {
    Error::new(
        ErrorKind::Timeout,
        format!("{name} did not finish connecting within {after:?}"),
    )
    .at(AT)
}

/// A listing request did not answer within its bound.
pub(super) fn listing_timeout(name: &str, after: Duration) -> Error {
    Error::new(
        ErrorKind::Timeout,
        format!("{name} could not list its tools within {after:?}"),
    )
    .at(AT)
}

/// A tool call did not answer within its bound.
pub(super) fn call_timeout(tool: &str, after: Duration) -> Error {
    Error::new(
        ErrorKind::Timeout,
        format!("{tool} did not answer within {after:?}"),
    )
    .at("tool")
}

/// Whether a failed listing means the connection cannot be reused as it is.
pub(super) fn loses_connection(error: &ServiceError) -> bool {
    session_expired(error)
        || matches!(
            error,
            ServiceError::TransportClosed | ServiceError::TransportSend(_)
        )
}

/// Whether a request failure is a session-expired response from streamable HTTP.
///
/// The worker reports an expired POST directly as a transport error and reports a stream that
/// ended on HTTP 404 as an internal JSON-RPC error with the same text.
pub(super) fn session_expired(error: &ServiceError) -> bool {
    if let ServiceError::McpError(data) = error
        && data.message.contains("Session expired")
    {
        return true;
    }
    if let ServiceError::TransportSend(dynamic) = error {
        return chain_says(dynamic.error.as_ref(), |message| {
            message.contains("Session expired")
        });
    }
    false
}

/// What one request's failure means.
fn request(error: &ServiceError) -> ErrorKind {
    if request_denied(error) {
        return ErrorKind::Denied;
    }
    match error {
        ServiceError::McpError(data) => code(data),
        ServiceError::TransportClosed | ServiceError::TransportSend(_) => ErrorKind::Unavailable,
        ServiceError::Timeout { .. } => ErrorKind::Timeout,
        ServiceError::Cancelled { .. } => ErrorKind::Cancelled,
        // The server asked for input flows this source does not drive, which is a feature it does not
        // serve rather than a failure of the request.
        ServiceError::InputRequiredRoundsExceeded { .. } => ErrorKind::Unsupported,
        // An answer this adapter could not use: a different result than the one asked for, a list
        // that never ended, a subscription buffer nobody drained.
        _ => ErrorKind::Unusable,
    }
}

/// What a connect failure means.
fn connect_kind(error: &ClientInitializeError) -> ErrorKind {
    if connect_denied(error) {
        return ErrorKind::Denied;
    }
    match error {
        ClientInitializeError::JsonRpcError(data) => code(data),
        ClientInitializeError::NoCompatibleProtocolVersion { .. } => ErrorKind::Unsupported,
        ClientInitializeError::Cancelled => ErrorKind::Cancelled,
        ClientInitializeError::LegacyFallbackFailed { fallback, .. } => connect_kind(fallback),
        _ => ErrorKind::Unavailable,
    }
}

/// Whether an authorization challenge or an HTTP 401/403 caused a connect failure.
fn connect_denied(error: &ClientInitializeError) -> bool {
    if error.auth_challenge().is_some() || error.is_authorization_required() {
        return true;
    }
    match error {
        ClientInitializeError::TransportError { error, .. } => transport_denied(error),
        ClientInitializeError::LegacyFallbackFailed { discover, fallback } => {
            connect_denied(discover) || connect_denied(fallback)
        }
        _ => false,
    }
}

/// Whether an authorization challenge or an HTTP 401/403 caused a request failure.
fn request_denied(error: &ServiceError) -> bool {
    if error.auth_challenge().is_some() || error.is_authorization_required() {
        return true;
    }
    match error {
        ServiceError::TransportSend(error) => transport_denied(error),
        _ => false,
    }
}

/// Whether an underlying transport error chain carries an authorization failure.
fn transport_denied(error: &(dyn StdError + 'static)) -> bool {
    chain_says(error, says_auth_status)
}

/// Whether any display in an error's source chain satisfies `predicate`.
fn chain_says(error: &(dyn StdError + 'static), predicate: impl Fn(&str) -> bool) -> bool {
    let mut current: Option<&(dyn StdError + 'static)> = Some(error);
    while let Some(error) = current {
        if predicate(&error.to_string()) {
            return true;
        }
        current = error.source();
    }
    false
}

/// Whether a transport diagnostic names an HTTP 401/403 or authorization challenge.
fn says_auth_status(message: &str) -> bool {
    contains_status(message, "HTTP 401")
        || contains_status(message, "HTTP 403")
        || message.contains("401 Unauthorized")
        || message.contains("403 Forbidden")
        || message.contains("Auth required")
        || message.contains("Insufficient scope")
}

/// Whether `message` carries `status` without a trailing digit continuing the number.
fn contains_status(message: &str, status: &str) -> bool {
    let mut rest = message;
    while let Some(index) = rest.find(status) {
        let after = &rest[index + status.len()..];
        if after.is_empty() || !after.starts_with(|character: char| character.is_ascii_digit()) {
            return true;
        }
        rest = after;
    }
    false
}

/// Remove URL credentials and query values from a transport error's prose.
///
/// `reqwest` embeds the request URL in its display text, and a streamable HTTP endpoint may carry a
/// token in that URL. The JSON-RPC paths keep their own text; everything else goes through here.
fn redact_urls(message: &str) -> String {
    let mut output = String::with_capacity(message.len());
    let mut cursor = 0usize;
    let mut last = 0usize;
    while cursor < message.len() {
        if message[cursor..].starts_with("for url (") {
            output.push_str(&message[last..cursor]);
            output.push_str("for url (redacted)");
            cursor += "for url (".len();
            cursor = url_end(message, cursor);
            last = cursor;
            continue;
        }
        if let Some(scheme_len) = url_scheme_at(&message[cursor..]) {
            output.push_str(&message[last..cursor]);
            output.push_str("<url>");
            cursor = url_end(message, cursor + scheme_len);
            last = cursor;
            continue;
        }
        let Some(character) = message[cursor..].chars().next() else {
            break;
        };
        cursor += character.len_utf8();
    }
    output.push_str(&message[last..]);
    output
}

/// The length of an `http://` or `https://` prefix at the start of `rest`, when one is there.
fn url_scheme_at(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    if bytes.len() >= 8 && bytes[..8].eq_ignore_ascii_case(b"https://") {
        Some(8)
    } else if bytes.len() >= 7 && bytes[..7].eq_ignore_ascii_case(b"http://") {
        Some(7)
    } else {
        None
    }
}

/// The end of the URL token starting at `start`.
///
/// A URL may contain `)` in its query or userinfo, so `for url (…)` cannot end at the first `)`:
/// doing that would leave the rest of the token, including a query secret after the parenthesis, in
/// the message. Only whitespace, control characters and characters a URL never carries unescaped
/// end the token, which may over-redact a closing wrapper but cannot leak a suffix.
fn url_end(message: &str, start: usize) -> usize {
    let mut end = start;
    for character in message[start..].chars() {
        if character.is_control()
            || character.is_whitespace()
            || matches!(
                character,
                '"' | '\'' | '<' | '>' | '\\' | '`' | '{' | '}' | '|' | '^'
            )
        {
            break;
        }
        end += character.len_utf8();
    }
    end
}

/// What a JSON-RPC error code means.
///
/// The code is an open integer on this wire, so anything unrecognised is `Unavailable`: the server
/// answered, it failed, and the next attempt reads nothing into a code this crate has not been taught.
fn code(error: &ErrorData) -> ErrorKind {
    match error.code {
        ErrorCode::INVALID_REQUEST | ErrorCode::INVALID_PARAMS | ErrorCode::PARSE_ERROR => {
            ErrorKind::Invalid
        }
        ErrorCode::METHOD_NOT_FOUND | ErrorCode::RESOURCE_NOT_FOUND => ErrorKind::NotFound,
        ErrorCode::UNSUPPORTED_PROTOCOL_VERSION
        | ErrorCode::MISSING_REQUIRED_CLIENT_CAPABILITY
        | ErrorCode::HEADER_MISMATCH => ErrorKind::Unsupported,
        _ => ErrorKind::Unavailable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transport_url_is_redacted_without_touching_json_rpc_prose() {
        let message = redact_urls(
            "error sending request for url (http://user:secret@127.0.0.1:1/mcp?token=secret)",
        );
        assert!(!message.contains("secret"), "{message}");
        assert!(message.contains("redacted"), "{message}");

        let bare = redact_urls("failed https://host.invalid/mcp?token=secret now");
        assert!(!bare.contains("secret"), "{bare}");
        assert!(bare.contains("<url>"), "{bare}");
        assert!(bare.ends_with(" now"), "{bare}");
    }

    #[test]
    fn a_parenthesis_in_a_url_does_not_leak_the_tail_of_the_url() {
        const SECRET: &str = "abc)secret";
        let block = redact_urls(&format!(
            "Transport error: error sending request for url (http://user:pa)ss@127.0.0.1:1/mcp?token={SECRET}), when initialize"
        ));
        assert!(!block.contains("secret"), "{block}");
        assert!(!block.contains("pa)ss"), "{block}");
        assert!(block.contains("redacted"), "{block}");

        let bare = redact_urls(&format!(
            "failed https://host.invalid/mcp?token={SECRET} now"
        ));
        assert!(!bare.contains("secret"), "{bare}");
        assert!(!bare.contains("abc"), "{bare}");
        assert!(bare.contains("<url>"), "{bare}");
        assert!(bare.ends_with(" now"), "{bare}");
    }

    #[test]
    fn an_http_auth_status_is_recognized_without_a_challenge() {
        for message in [
            "unexpected server response: HTTP 401: no",
            "HTTP 403",
            "unexpected server response: HTTP 403: forbidden",
            "Client error: HTTP status client error (401 Unauthorized)",
        ] {
            assert!(says_auth_status(message), "{message}");
        }
        for message in ["HTTP 4010: no", "HTTP 500: nope", "401"] {
            assert!(!says_auth_status(message), "{message}");
        }
    }
}
