//! One failure shape, with a coordinate.
//!
//! [`Error::kind`] is what a program branches on, [`Error::field`] is which part of the request to
//! fix, [`Error::message`] is for a human, and [`Error::retry_after_millis`] is a delay a caller
//! should honour. Four parts, because a single string forces every caller to parse prose.

use serde::{Deserialize, Serialize};

/// The crate's result type.
pub type Result<T> = std::result::Result<T, Error>;

/// What kind of failure this is.
///
/// Closed on purpose: a caller matches on it, so adding a variant is a vocabulary change rather than
/// a free-form string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// The request's shape is wrong. Never retryable.
    Invalid,
    /// Something refused the action: a tool's own policy, or a caller that may not do this.
    Denied,
    /// The resource does not exist.
    NotFound,
    /// The state contradicts the request.
    Conflict,
    /// A quota is spent or a rate limit was hit, locally or by the provider.
    ///
    /// Retryability is not uniform: a spent quota is not retryable, while a rate limit names a
    /// delay. [`Error::is_retryable`] treats a `Budget` carrying [`Error::retry_after_millis`] as
    /// retryable for that reason.
    Budget,
    /// No model is registered under that name.
    UnknownModel,
    /// The provider is temporarily unavailable.
    Unavailable,
    /// The call exceeded its deadline.
    Timeout,
    /// A stream stopped before it finished. It may already have cost money.
    Truncated,
    /// The payload could not be decoded. Not retryable: a retry hands the same bytes to the same
    /// decoder.
    Unusable,
    /// The model or backend does not serve the requested output or feature.
    Unsupported,
    /// The caller cancelled.
    Cancelled,
    /// A bug in the caller or in `purr-kit`, or a driver that returned something it had no business
    /// returning. Not retryable: the same call produces the same fault.
    Internal,
}

impl ErrorKind {
    /// Whether resending the same request could succeed from the kind alone.
    ///
    /// Only the transient kinds qualify. `Conflict` and `Unusable` do not: a retry repeats the exact
    /// request that failed, so it fails the same way. `Budget` covers both a spent quota and a rate
    /// limit, so its answer needs the delay: see [`Error::is_retryable`].
    #[must_use]
    pub fn is_retryable(self) -> bool {
        matches!(self, Self::Unavailable | Self::Timeout | Self::Truncated)
    }
}

/// One failure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Error {
    /// What kind.
    pub kind: ErrorKind,
    /// Which part of the request to fix, when one is implicated.
    ///
    /// A **dotted path**, not a typed field: `"messages[3].content"`,
    /// `"extensions.openai/generation"`. A path is what a caller needs in order to find the spot, and
    /// typing it here would make the error module depend on every module that could be named.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    /// For a human.
    pub message: String,
    /// How long to wait before retrying, when the failure names a delay.
    ///
    /// The field exists so a caller does not have to read a number out of [`Error::message`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_millis: Option<u64>,
}

impl Error {
    /// Build one.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            field: None,
            message: message.into(),
            retry_after_millis: None,
        }
    }

    /// Point it at a part of the request.
    #[must_use]
    pub fn at(mut self, path: impl Into<String>) -> Self {
        self.field = Some(path.into());
        self
    }

    /// Say how long to wait before retrying.
    #[must_use]
    pub fn retry_after(mut self, millis: u64) -> Self {
        self.retry_after_millis = Some(millis);
        self
    }

    /// The request's shape is wrong.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Invalid, message)
    }

    /// Something refused the action.
    pub fn denied(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Denied, message)
    }

    /// The resource does not exist.
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::NotFound, message)
    }

    /// The model or backend does not serve this.
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Unsupported, message)
    }

    /// A bug.
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Internal, message)
    }

    /// Whether resending could succeed.
    ///
    /// A transient kind always qualifies. A [`ErrorKind::Budget`] qualifies only when the provider
    /// named a delay through [`Error::retry_after_millis`]: a rate limit that says when to retry is
    /// transient, while a spent quota without one is not.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        self.kind.is_retryable()
            || (self.kind == ErrorKind::Budget && self.retry_after_millis.is_some())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.field {
            Some(field) => write!(formatter, "{:?} at {field}: {}", self.kind, self.message),
            None => write!(formatter, "{:?}: {}", self.kind, self.message),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[test]
    fn only_the_transient_kinds_are_retryable() {
        for kind in [
            ErrorKind::Unavailable,
            ErrorKind::Timeout,
            ErrorKind::Truncated,
        ] {
            assert!(kind.is_retryable(), "{kind:?}");
        }
        for kind in [
            ErrorKind::Invalid,
            ErrorKind::Denied,
            ErrorKind::NotFound,
            ErrorKind::Conflict,
            ErrorKind::Budget,
            ErrorKind::UnknownModel,
            ErrorKind::Unusable,
            ErrorKind::Unsupported,
            ErrorKind::Cancelled,
            ErrorKind::Internal,
        ] {
            assert!(!kind.is_retryable(), "{kind:?}");
        }
    }

    #[test]
    fn a_conflict_is_not_retryable_because_the_same_request_fails_the_same_way() {
        assert!(!ErrorKind::Conflict.is_retryable());
        assert!(
            !Error::new(ErrorKind::Conflict, "already exists")
                .retry_after(1_000)
                .is_retryable(),
            "a delay does not turn a conflict into a transient failure"
        );
    }

    #[test]
    fn a_rate_limit_delay_makes_a_budget_failure_retryable() {
        assert!(!Error::new(ErrorKind::Budget, "quota spent").is_retryable());
        let limited = Error::new(ErrorKind::Budget, "slow down").retry_after(2_000);
        assert!(limited.is_retryable());
        assert_eq!(limited.retry_after_millis, Some(2_000));
    }

    #[test]
    fn every_kind_has_the_wire_name_it_is_known_by() {
        for (kind, name) in [
            (ErrorKind::Invalid, "invalid"),
            (ErrorKind::Denied, "denied"),
            (ErrorKind::NotFound, "not_found"),
            (ErrorKind::Conflict, "conflict"),
            (ErrorKind::Budget, "budget"),
            (ErrorKind::UnknownModel, "unknown_model"),
            (ErrorKind::Unavailable, "unavailable"),
            (ErrorKind::Timeout, "timeout"),
            (ErrorKind::Truncated, "truncated"),
            (ErrorKind::Unusable, "unusable"),
            (ErrorKind::Unsupported, "unsupported"),
            (ErrorKind::Cancelled, "cancelled"),
            (ErrorKind::Internal, "internal"),
        ] {
            let json = serde_json::to_string(&kind).unwrap();
            assert_eq!(json, format!("\"{name}\""), "{kind:?}");
            let back: ErrorKind = serde_json::from_str(&json).unwrap();
            assert_eq!(back, kind);
        }
        assert!(serde_json::from_str::<ErrorKind>("\"quantum\"").is_err());
    }

    #[test]
    fn a_field_names_the_spot_and_shows_in_the_display() {
        let error = Error::invalid("a message must carry content").at("messages[2].content");
        assert_eq!(error.field.as_deref(), Some("messages[2].content"));
        assert!(error.to_string().contains("messages[2].content"), "{error}");
    }

    #[test]
    fn an_error_without_a_field_does_not_invent_one() {
        let error = Error::internal("bug");
        assert!(error.field.is_none());
        assert_eq!(error.to_string(), "Internal: bug");
    }

    #[test]
    fn a_caller_reads_the_delay_instead_of_parsing_the_message() {
        let error = Error::new(ErrorKind::Unavailable, "slow down").retry_after(1_500);
        assert!(error.is_retryable());
        let json = serde_json::to_value(&error).unwrap();
        assert_eq!(json["retry_after_millis"], 1_500);
        assert_eq!(json["kind"], "unavailable");
        assert!(
            json.get("field").is_none(),
            "an absent field is not written"
        );
    }

    #[test]
    fn an_error_round_trips_as_data() {
        let error = Error::denied("not yours").at("tool").retry_after(10);
        let json = serde_json::to_string(&error).unwrap();
        let back: Error = serde_json::from_str(&json).unwrap();
        assert_eq!(back, error);
    }
}
