use serde::{Deserialize, Serialize};

use crate::error::{Error, ErrorKind};

/// A failure as it travels: [`Error`]'s four fields, with the kind as a stable string.
///
/// A string rather than the enum's serde spelling because this is the wire's vocabulary and not a
/// serialization detail: renaming a variant's `serde` form would rename a failure a client branches
/// on. [`Failure::kind_name`] is the closed list, and [`Failure::into_error`] refuses a kind that is
/// not on it instead of inventing one — `ErrorKind` has no `Other`, so mapping an unknown string to
/// `Internal` would make a retry decision from a fact the client does not have.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Failure {
    /// The kind, spelled as [`Failure::kind_name`] spells it.
    pub kind: String,
    /// Where in the request the problem is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    /// What a human should read.
    pub message: String,
    /// How long to wait before a retry, when the failure names a delay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_millis: Option<u64>,
}

impl Failure {
    /// The failure an error travels as.
    #[must_use]
    pub fn from_error(error: &Error) -> Self {
        Self {
            kind: Self::kind_name(error.kind).to_owned(),
            field: error.field.clone(),
            message: error.message.clone(),
            retry_after_millis: error.retry_after_millis,
        }
    }

    /// The kind's wire name, which is the closed list of names a peer may send.
    #[must_use]
    pub fn kind_name(kind: ErrorKind) -> &'static str {
        match kind {
            ErrorKind::Invalid => "invalid",
            ErrorKind::Denied => "denied",
            ErrorKind::NotFound => "not_found",
            ErrorKind::Conflict => "conflict",
            ErrorKind::Budget => "budget",
            ErrorKind::UnknownModel => "unknown_model",
            ErrorKind::Unavailable => "unavailable",
            ErrorKind::Timeout => "timeout",
            ErrorKind::Truncated => "truncated",
            ErrorKind::Unusable => "unusable",
            ErrorKind::Unsupported => "unsupported",
            ErrorKind::Cancelled => "cancelled",
            ErrorKind::Internal => "internal",
        }
    }

    /// The error this failure names.
    ///
    /// A kind this client does not know becomes [`ErrorKind::Unusable`] at `kind`: the message says
    /// which name arrived and what the server said, so the failure is refused loudly rather than
    /// mapped onto a kind the client would then act on.
    #[must_use]
    pub fn into_error(self) -> Error {
        let Some(kind) = Self::kind_from(&self.kind) else {
            return Error::new(
                ErrorKind::Unusable,
                format!(
                    "the remote sandbox reported the failure kind {:?}, which this client does not know: {}",
                    self.kind, self.message
                ),
            )
            .at("kind");
        };
        let mut error = Error::new(kind, self.message);
        error.field = self.field;
        error.retry_after_millis = self.retry_after_millis;
        error
    }

    fn kind_from(name: &str) -> Option<ErrorKind> {
        Some(match name {
            "invalid" => ErrorKind::Invalid,
            "denied" => ErrorKind::Denied,
            "not_found" => ErrorKind::NotFound,
            "conflict" => ErrorKind::Conflict,
            "budget" => ErrorKind::Budget,
            "unknown_model" => ErrorKind::UnknownModel,
            "unavailable" => ErrorKind::Unavailable,
            "timeout" => ErrorKind::Timeout,
            "truncated" => ErrorKind::Truncated,
            "unusable" => ErrorKind::Unusable,
            "unsupported" => ErrorKind::Unsupported,
            "cancelled" => ErrorKind::Cancelled,
            "internal" => ErrorKind::Internal,
            _ => return None,
        })
    }
}

/// The failure an error travels as, for a handler that has one to send.
impl From<&Error> for Failure {
    fn from(error: &Error) -> Self {
        Self::from_error(error)
    }
}
