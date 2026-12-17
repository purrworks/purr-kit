//! The configuration rules every vendor driver shares.
//!
//! A generic carries the common fields once while `extra` remains the vendor's own type. A union
//! would give every driver fields that mean nothing to its host, and a field a driver ignores is a
//! promise it does not keep.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::error::{Error, Result};
use crate::inference::driver::Auth;
use crate::inference::driver::auth::{has_control, valid_header_name};

/// The vendor-specific part of a [`Config`].
///
/// The endpoint stays associated with the vendor because its variants and default vendor label are
/// host facts. `base_url` returns only configurable bases: the vendor's public endpoint is already
/// known to be a URL and needs no string validation.
pub trait Vendor: Clone + std::fmt::Debug + Default + PartialEq + Eq {
    /// The vendor's endpoint type.
    type Endpoint: Clone + std::fmt::Debug + PartialEq + Eq;

    /// The endpoint used when a caller names none.
    fn default_endpoint() -> Self::Endpoint;

    /// The configurable base URL, or `None` for the vendor's public endpoint.
    fn base_url(endpoint: &Self::Endpoint) -> Option<&str>;

    /// The `ModelRef` vendor this endpoint answers to by default.
    fn default_vendor(endpoint: &Self::Endpoint) -> &'static str;

    /// Refuse the vendor's own invalid fields.
    fn validate(&self, endpoint: &Self::Endpoint) -> Result<()>;
}

/// Everything a vendor driver is built with, with its own fields in `extra`.
#[derive(Clone, PartialEq, Eq)]
pub struct Config<Vendor: self::Vendor> {
    /// Where requests go.
    pub endpoint: Vendor::Endpoint,
    /// What they carry.
    pub auth: Auth,
    /// The `ModelRef` vendor this driver answers to, or the endpoint's own label.
    pub vendor: Option<String>,
    /// One call's deadline, headers to last byte. Default two minutes.
    pub timeout: Duration,
    /// How long a stream may say nothing before it is a [`Timeout`](crate::ErrorKind::Timeout).
    pub stream_idle_timeout: Duration,
    /// Headers a gateway may need, sent on every request.
    pub headers: BTreeMap<String, String>,
    /// The fields only this vendor's wire carries.
    pub extra: Vendor,
}

impl<Vendor: self::Vendor> Config<Vendor> {
    /// A credential and the vendor's own fields, with the common fields at their defaults.
    #[must_use]
    pub fn new(auth: Auth, extra: Vendor) -> Self {
        Self {
            auth,
            extra,
            ..Self::default()
        }
    }

    /// The vendor label this configuration answers to.
    #[must_use]
    pub fn vendor(&self) -> &str {
        self.vendor
            .as_deref()
            .unwrap_or_else(|| Vendor::default_vendor(&self.endpoint))
    }

    /// Refuse a configuration no request could be built from.
    pub(crate) fn validate(&self) -> Result<()> {
        self.auth.validate()?;
        if let Some(base) = Vendor::base_url(&self.endpoint) {
            validate_base_url(base)?;
        }
        if let Some(vendor) = self.vendor.as_deref() {
            if vendor.is_empty() {
                return Err(Error::invalid("a vendor label cannot be empty").at("vendor"));
            }
            if vendor.contains('/') {
                return Err(Error::invalid(
                    "a vendor label cannot contain `/`, it is the first half of a `ModelRef`",
                )
                .at("vendor"));
            }
        }
        if self.timeout.is_zero() {
            return Err(Error::invalid("a timeout of zero refuses every call").at("timeout"));
        }
        if self.stream_idle_timeout.is_zero() {
            return Err(Error::invalid("an idle timeout of zero ends every stream")
                .at("stream_idle_timeout"));
        }
        for (name, value) in &self.headers {
            if !valid_header_name(name) {
                return Err(Error::invalid(format!("{name:?} is not a header name")).at("headers"));
            }
            if has_control(value) {
                return Err(Error::invalid(format!(
                    "the value for header {name:?} cannot carry a control character"
                ))
                .at("headers"));
            }
        }
        self.extra.validate(&self.endpoint)
    }
}

/// Check a configurable base URL: a scheme, one host, no whitespace, no query or fragment.
///
/// The base is a prefix a resource path is appended to, so a query or fragment in it would move
/// the appended path into the wrong place; a host is required because an empty authority names no
/// destination.
fn validate_base_url(base: &str) -> Result<()> {
    let rest = base
        .strip_prefix("https://")
        .or_else(|| base.strip_prefix("http://"))
        .ok_or_else(|| {
            Error::invalid(format!(
                "a base URL starts with http:// or https://, got {base:?}"
            ))
            .at("endpoint.base_url")
        })?;
    if base
        .chars()
        .any(|character| character.is_whitespace() || character.is_control())
    {
        return Err(
            Error::invalid("a base URL cannot carry whitespace or control characters")
                .at("endpoint.base_url"),
        );
    }
    if base.contains(['?', '#']) {
        return Err(Error::invalid(
            "a base URL is a prefix, not an address with a query or fragment",
        )
        .at("endpoint.base_url"));
    }
    let authority = rest.split('/').next().unwrap_or_default();
    if authority.is_empty() {
        return Err(Error::invalid("a base URL needs a host").at("endpoint.base_url"));
    }
    if authority.contains('@') {
        return Err(Error::invalid(
            "a base URL cannot carry credentials; the credential belongs in auth",
        )
        .at("endpoint.base_url"));
    }
    let host = if authority.starts_with('[') {
        authority
            .split_once(']')
            .map_or("", |(inside, _)| inside.trim_start_matches('['))
    } else {
        authority.split(':').next().unwrap_or_default()
    };
    if host.is_empty() {
        return Err(Error::invalid("a base URL needs a host").at("endpoint.base_url"));
    }
    Ok(())
}

impl<Vendor: self::Vendor> Default for Config<Vendor> {
    fn default() -> Self {
        Self {
            endpoint: Vendor::default_endpoint(),
            auth: Auth::Bearer(String::new()),
            vendor: None,
            timeout: Duration::from_secs(120),
            stream_idle_timeout: Duration::from_secs(120),
            headers: BTreeMap::new(),
            extra: Vendor::default(),
        }
    }
}

impl<Vendor: self::Vendor> std::fmt::Debug for Config<Vendor> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // `Auth`'s own `Debug` is redacted, so the credential is safe here; the header *names* are
        // printed, because a caller debugging a gateway needs to see which ones were set.
        formatter
            .debug_struct("Config")
            .field("endpoint", &self.endpoint)
            .field("auth", &self.auth)
            .field("vendor", &self.vendor)
            .field("timeout", &self.timeout)
            .field("stream_idle_timeout", &self.stream_idle_timeout)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("extra", &self.extra)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct TestVendor {
        invalid: bool,
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    enum TestEndpoint {
        #[default]
        Public,
        Compatible {
            base_url: String,
        },
    }

    impl Vendor for TestVendor {
        type Endpoint = TestEndpoint;

        fn default_endpoint() -> Self::Endpoint {
            TestEndpoint::Public
        }

        fn base_url(endpoint: &Self::Endpoint) -> Option<&str> {
            match endpoint {
                TestEndpoint::Public => None,
                TestEndpoint::Compatible { base_url } => Some(base_url),
            }
        }

        fn default_vendor(_endpoint: &Self::Endpoint) -> &'static str {
            "test"
        }

        fn validate(&self, _endpoint: &Self::Endpoint) -> Result<()> {
            if self.invalid {
                Err(Error::invalid("the vendor refused its fields").at("extra"))
            } else {
                Ok(())
            }
        }
    }

    fn config() -> Config<TestVendor> {
        Config::new(Auth::Bearer("k".to_owned()), TestVendor::default())
    }

    #[test]
    fn new_fills_the_common_defaults_and_keeps_the_vendor_fields() {
        let config = Config::new(Auth::Bearer("k".to_owned()), TestVendor { invalid: true });
        assert_eq!(config.endpoint, TestEndpoint::Public);
        assert_eq!(config.auth, Auth::Bearer("k".to_owned()));
        assert_eq!(config.vendor(), "test");
        assert_eq!(config.timeout, Duration::from_secs(120));
        assert_eq!(config.stream_idle_timeout, Duration::from_secs(120));
        assert!(config.headers.is_empty());
        assert!(config.extra.invalid);
    }

    #[test]
    fn an_empty_credential_is_refused_before_any_request_exists() {
        let config = Config::<TestVendor>::default();
        assert_eq!(
            config.validate().unwrap_err().field.as_deref(),
            Some("auth")
        );
    }

    #[test]
    fn a_vendor_label_that_breaks_a_model_reference_is_refused_cleanly() {
        let config = Config {
            vendor: Some("team/openai".to_owned()),
            ..config()
        };
        let error = config.validate().unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("vendor"));
        assert_eq!(
            error.message,
            "a vendor label cannot contain `/`, it is the first half of a `ModelRef`"
        );
    }

    #[test]
    fn a_base_url_that_is_not_one_is_refused_by_field() {
        let mut config = config();
        config.endpoint = TestEndpoint::Compatible {
            base_url: "gateway.internal".to_owned(),
        };
        assert_eq!(
            config.validate().unwrap_err().field.as_deref(),
            Some("endpoint.base_url")
        );
    }

    #[test]
    fn a_zero_deadline_is_refused_for_calls_and_streams() {
        let call = Config {
            timeout: Duration::ZERO,
            ..config()
        };
        assert_eq!(
            call.validate().unwrap_err().field.as_deref(),
            Some("timeout")
        );

        let stream = Config {
            stream_idle_timeout: Duration::ZERO,
            ..config()
        };
        assert_eq!(
            stream.validate().unwrap_err().field.as_deref(),
            Some("stream_idle_timeout")
        );
    }

    #[test]
    fn a_header_name_or_value_that_cannot_cross_the_wire_is_refused() {
        for name in ["", "x-key:", "x key", "x\tkey", "x\nkey", "x(key)"] {
            let mut config = config();
            config.headers.insert(name.to_owned(), "v".to_owned());
            assert_eq!(
                config.validate().unwrap_err().field.as_deref(),
                Some("headers"),
                "{name:?} passed"
            );
        }
        for value in ["a\nb", "a\rb", "a\u{7f}b"] {
            let mut config = config();
            config.headers.insert("x-key".to_owned(), value.to_owned());
            assert_eq!(
                config.validate().unwrap_err().field.as_deref(),
                Some("headers"),
                "{value:?} passed"
            );
        }
    }

    #[test]
    fn a_base_url_needs_a_host_and_cannot_carry_a_query_fragment_or_space() {
        for base in [
            "https://",
            "https:///path",
            "https://gateway internal/v1",
            "https://gateway.internal/v1?x=1",
            "https://gateway.internal/v1#frag",
            "https://user:pass@gateway.internal/v1",
            "https://:8080",
        ] {
            let mut config = config();
            config.endpoint = TestEndpoint::Compatible {
                base_url: base.to_owned(),
            };
            let error = config.validate().unwrap_err();
            assert_eq!(error.kind, crate::ErrorKind::Invalid, "{base:?}");
            assert_eq!(
                error.field.as_deref(),
                Some("endpoint.base_url"),
                "{base:?}"
            );
        }
        for base in [
            "https://gateway.internal",
            "http://127.0.0.1:8080/v1",
            "https://[::1]:8443/v1",
        ] {
            let mut config = config();
            config.endpoint = TestEndpoint::Compatible {
                base_url: base.to_owned(),
            };
            assert!(config.validate().is_ok(), "{base:?}");
        }
    }

    #[test]
    fn an_empty_vendor_label_is_refused_rather_than_read_as_the_default() {
        let config = Config {
            vendor: Some(String::new()),
            ..config()
        };
        assert_eq!(
            config.validate().unwrap_err().field.as_deref(),
            Some("vendor")
        );
    }

    #[test]
    fn a_vendor_label_with_a_slash_is_refused_because_it_cannot_match_a_model_ref() {
        let config = Config {
            vendor: Some("team/openai".to_owned()),
            ..config()
        };
        assert_eq!(
            config.validate().unwrap_err().field.as_deref(),
            Some("vendor")
        );
    }

    #[test]
    fn vendor_fields_are_validated_after_the_common_fields() {
        let common_error = Config {
            timeout: Duration::ZERO,
            extra: TestVendor { invalid: true },
            ..config()
        };
        assert_eq!(
            common_error.validate().unwrap_err().field.as_deref(),
            Some("timeout")
        );

        let vendor_error = Config {
            extra: TestVendor { invalid: true },
            ..config()
        };
        assert_eq!(
            vendor_error.validate().unwrap_err().field.as_deref(),
            Some("extra")
        );
    }
}
