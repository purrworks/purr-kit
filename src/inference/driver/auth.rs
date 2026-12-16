//! What a driver sends to be trusted.
//!
//! The shape sits here rather than in a vendor's directory because a header name belongs to the
//! credential and not to the host, so a second driver reuses this rather than copying it.

use crate::error::{Error, Result};

/// Whether a string is an HTTP header name (an RFC 7230 token).
///
/// Empty is not a name, and a colon, space or control character changes what the header means.
pub(crate) fn valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().all(|character| {
            character.is_ascii_alphanumeric()
                || matches!(
                    character,
                    '!' | '#'
                        | '$'
                        | '%'
                        | '&'
                        | '\''
                        | '*'
                        | '+'
                        | '-'
                        | '.'
                        | '^'
                        | '_'
                        | '`'
                        | '|'
                        | '~'
                )
        })
}

/// Whether a string carries a control character, which a header value cannot.
pub(crate) fn has_control(value: &str) -> bool {
    value.chars().any(char::is_control)
}

/// How a credential travels.
///
/// Two shapes because two hosts want different ones: a bearer token, and a named header. Azure's v1
/// surface accepts both — an `api-key` header, or `Authorization: Bearer` with an Entra ID token —
/// and so does a gateway. Which header is used is the credential's decision and not the host's: a
/// driver never overrides it, because a driver that guessed would send a token to nowhere.
#[derive(Clone, PartialEq, Eq)]
pub enum Auth {
    /// `Authorization: Bearer <value>`.
    Bearer(String),
    /// `{name}: {value}`, for a host that wants its own header.
    Header {
        /// The header name, without the colon.
        name: String,
        /// The value, sent verbatim.
        value: String,
    },
}

impl Auth {
    /// The header this credential travels in, and the value to put there.
    ///
    /// The name belongs to the credential rather than to the host: a bearer token is
    /// `Authorization: Bearer …` wherever it goes, including at Azure with an Entra ID token, and a
    /// host that wants its own header says so with [`Auth::Header`].
    ///
    /// Public for a caller that sends its own request, to a gateway this crate has no driver for.
    pub fn header(&self) -> (&str, String) {
        match self {
            Self::Bearer(value) => ("authorization", format!("Bearer {value}")),
            Self::Header { name, value } => (name.as_str(), value.clone()),
        }
    }

    /// The value to send, without the scheme.
    fn value(&self) -> &str {
        match self {
            Self::Bearer(value) | Self::Header { value, .. } => value,
        }
    }

    /// Refuse a credential that cannot be sent.
    ///
    /// Public so a configuration is refused before a driver is built, rather than at the first call
    /// that would carry it.
    pub fn validate(&self) -> Result<()> {
        if self.value().is_empty() {
            return Err(Error::invalid("a credential cannot be empty").at("auth"));
        }
        if let Self::Header { name, .. } = self {
            if name.is_empty() {
                return Err(Error::invalid("a credential header needs a name").at("auth.name"));
            }
            // A header name with a colon or a space does not reach the wire, and a value with a
            // newline splits the request in two — the one place an injected newline matters.
            if !valid_header_name(name) {
                return Err(
                    Error::invalid(format!("{name:?} is not a header name")).at("auth.name")
                );
            }
        }
        if has_control(self.value()) {
            return Err(Error::invalid("a credential cannot carry a control character").at("auth"));
        }
        Ok(())
    }
}

impl std::fmt::Debug for Auth {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The one thing this type must never do is print what it holds. Redaction lives here rather
        // than in `Config`'s `Debug` so that a credential cannot leak through a second path.
        match self {
            Self::Bearer(_) => formatter.debug_tuple("Bearer").field(&"***").finish(),
            Self::Header { name, .. } => formatter
                .debug_struct("Header")
                .field("name", name)
                .field("value", &"***")
                .finish(),
        }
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
    fn the_header_belongs_to_the_credential_rather_than_to_the_host() {
        // Azure's api-key and its Entra ID token are two different headers, so a host-derived default
        // would be wrong for one of them. The credential says which, and a bearer keeps its scheme.
        let bearer = Auth::Bearer("sk-1".to_owned());
        let (name, value) = bearer.header();
        assert_eq!(name, "authorization");
        assert_eq!(value, "Bearer sk-1");

        let key = Auth::Header {
            name: "api-key".to_owned(),
            value: "k".to_owned(),
        };
        let (name, value) = key.header();
        assert_eq!(name, "api-key");
        assert_eq!(value, "k");
    }

    #[test]
    fn a_debug_form_never_prints_the_credential() {
        let printed = format!("{:?}", Auth::Bearer("sk-live-do-not-print-me".to_owned()));
        assert!(!printed.contains("sk-live"), "{printed}");
        assert!(printed.contains("***"), "{printed}");

        let header = Auth::Header {
            name: "api-key".to_owned(),
            value: "still-a-secret".to_owned(),
        };
        let printed = format!("{header:?}");
        assert!(!printed.contains("still-a-secret"), "{printed}");
        assert!(printed.contains("api-key"), "{printed}");
    }

    #[test]
    fn an_empty_key_is_refused_by_field() {
        let error = Auth::Bearer(String::new()).validate().unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("auth"));

        let unnamed = Auth::Header {
            name: String::new(),
            value: "k".to_owned(),
        };
        let error = unnamed.validate().unwrap_err();
        assert_eq!(error.field.as_deref(), Some("auth.name"));
    }

    #[test]
    fn a_header_name_that_cannot_cross_the_wire_is_refused() {
        // A newline in a value splits the request in two; a colon in a name renames the header.
        for (name, value) in [
            ("x-key:", "k"),
            ("x key", "k"),
            ("x-key", "a\nb"),
            ("", "k"),
            ("x(key)", "k"),
            ("x-key", "a\tb"),
        ] {
            let credential = Auth::Header {
                name: name.to_owned(),
                value: value.to_owned(),
            };
            assert!(
                credential.validate().is_err(),
                "{name:?} / {value:?} passed"
            );
        }
    }
}
