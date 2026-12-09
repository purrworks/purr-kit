//! Where a MiniMax media call goes, and the one vendor field this driver has.
//!
//! The endpoint is the host and nothing more: the resources this driver serves all live under
//! `/v1/`, and a custom prefix is taken as the caller wrote it. The credential and the deadlines are
//! the shared shape; `Extra` is empty because every field this driver sends is either typed on the
//! options or owned by the request builder.

use crate::error::{Error, Result};
use crate::inference::driver::transport::endpoint_url;

/// Which MiniMax host a call goes to.
///
/// The vendor publishes two hosts, one per account region, and a complete prefix for everything else:
/// a gateway, the historical `api.minimaxi.com` host, or the `https://api-uw.minimax.io` TTS host.
/// The last one is not a global default: a caller that needs it says so, because the same host does
/// not serve the other resources.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Endpoint {
    /// `https://api.minimax.io`, the international host.
    #[default]
    International,
    /// `https://api.minimax.cn`, the mainland-China host.
    China,
    /// A complete base URL before the vendor's `/v1`, `https://…` or `http://…`.
    Custom {
        /// The prefix every `/v1/...` resource path hangs off.
        base_url: String,
    },
}

impl Endpoint {
    /// The base every resource path hangs off.
    ///
    /// A custom prefix is kept as the caller wrote it, minus a trailing slash: the caller supplied the
    /// prefix, so adding or removing `/v1` here would be a guess about what the gateway speaks.
    #[must_use]
    pub fn base_url(&self) -> &str {
        match self {
            Self::International => "https://api.minimax.io",
            Self::China => "https://api.minimax.cn",
            Self::Custom { base_url } => base_url.trim_end_matches('/'),
        }
    }

    /// The `ModelRef` vendor this endpoint answers to by default.
    #[must_use]
    pub fn default_vendor(&self) -> &'static str {
        "minimax"
    }

    /// The full URL of one resource.
    pub(crate) fn url(&self, resource: Resource) -> String {
        endpoint_url(self.base_url(), resource.path(), None)
    }
}

/// What this vendor's own configuration carries beyond the shared fields.
///
/// Empty on purpose. The endpoint already carries the only host-level choice this driver has, and a
/// field here would be one every caller pays for whether or not their deployment uses it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Extra {}

/// Everything a [`MiniMax`](super::MiniMax) is built with.
pub type Config = crate::inference::driver::config::Config<Extra>;

impl crate::inference::driver::config::Vendor for Extra {
    type Endpoint = Endpoint;

    fn default_endpoint() -> Self::Endpoint {
        Endpoint::default()
    }

    fn base_url(endpoint: &Self::Endpoint) -> Option<&str> {
        match endpoint {
            Endpoint::Custom { base_url } => Some(base_url),
            Endpoint::International | Endpoint::China => None,
        }
    }

    fn default_vendor(endpoint: &Self::Endpoint) -> &'static str {
        endpoint.default_vendor()
    }

    fn validate(&self, endpoint: &Self::Endpoint) -> Result<()> {
        if let Endpoint::Custom { base_url } = endpoint {
            if base_url.trim_end_matches('/').is_empty() {
                return Err(
                    Error::invalid("a custom base URL cannot be empty").at("endpoint.base_url")
                );
            }
            if base_url
                .chars()
                .any(|character| character.is_whitespace() || character.is_control())
            {
                return Err(Error::invalid(
                    "a custom base URL cannot carry whitespace or control characters",
                )
                .at("endpoint.base_url"));
            }
            if base_url.contains(['?', '#']) {
                return Err(Error::invalid(
                    "a custom base URL is a prefix, not an address with a query or fragment",
                )
                .at("endpoint.base_url"));
            }
            let host = base_url
                .strip_prefix("https://")
                .or_else(|| base_url.strip_prefix("http://"));
            if !host.is_some_and(|host| !host.is_empty() && !host.starts_with('/')) {
                return Err(
                    Error::invalid("a custom base URL needs a host").at("endpoint.base_url")
                );
            }
            if base_url.trim_end_matches('/').rsplit('/').next() == Some("v1") {
                return Err(Error::invalid(
                    "a custom base URL stops before /v1, because this driver appends /v1 to it",
                )
                .at("endpoint.base_url"));
            }
        }
        Ok(())
    }
}

/// One resource this driver serves.
///
/// Private on purpose: a caller never names a path, so a path this driver does not serve has no
/// spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Resource {
    /// `POST /v1/images/generations`
    ImagesGenerations,
    /// `POST /v1/images/edits`
    ImageEdits,
    /// `POST /v1/t2a_v2`
    Speech,
}

impl Resource {
    /// The path this resource lives at, relative to an endpoint's base URL.
    pub(crate) const fn path(self) -> &'static str {
        match self {
            Self::ImagesGenerations => "v1/images/generations",
            Self::ImageEdits => "v1/images/edits",
            Self::Speech => "v1/t2a_v2",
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
    use crate::ErrorKind;
    use crate::inference::driver::Auth;

    fn config(endpoint: Endpoint) -> Config {
        Config {
            endpoint,
            auth: Auth::Bearer("k".to_owned()),
            ..Config::default()
        }
    }

    #[test]
    fn the_two_published_hosts_have_one_slash_before_every_resource() {
        for (endpoint, base) in [
            (Endpoint::International, "https://api.minimax.io"),
            (Endpoint::China, "https://api.minimax.cn"),
        ] {
            assert_eq!(endpoint.base_url(), base);
            assert!(config(endpoint.clone()).validate().is_ok());
            assert_eq!(
                endpoint.url(Resource::ImagesGenerations),
                format!("{base}/v1/images/generations")
            );
            assert_eq!(
                endpoint.url(Resource::ImageEdits),
                format!("{base}/v1/images/edits")
            );
            assert_eq!(endpoint.url(Resource::Speech), format!("{base}/v1/t2a_v2"));
        }
    }

    #[test]
    fn a_custom_prefix_keeps_its_path_and_the_join_does_not_double_the_slash() {
        for base_url in [
            "https://api-uw.minimax.io",
            "https://api-uw.minimax.io/",
            "https://gateway.internal/minimax",
        ] {
            let endpoint = Endpoint::Custom {
                base_url: base_url.to_owned(),
            };
            assert_eq!(
                endpoint.url(Resource::Speech),
                format!("{}/v1/t2a_v2", base_url.trim_end_matches('/'))
            );
            assert!(config(endpoint).validate().is_ok());
        }
    }

    #[test]
    fn a_custom_prefix_that_already_ends_in_v1_is_refused_before_a_doubled_path() {
        for base_url in [
            "https://gateway.internal/v1",
            "https://gateway.internal/v1/",
            "https://gateway.internal/minimax/v1/",
        ] {
            let error = config(Endpoint::Custom {
                base_url: base_url.to_owned(),
            })
            .validate()
            .unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid, "{base_url:?}");
            assert_eq!(
                error.field.as_deref(),
                Some("endpoint.base_url"),
                "{base_url:?}"
            );
            assert!(error.message.contains("appends /v1"), "{error:?}");
        }
    }

    #[test]
    fn a_custom_prefix_that_is_not_one_is_refused_by_field() {
        for base_url in [
            "",
            "   ",
            "gateway.internal/v1",
            "https://",
            "https:///",
            "https://gateway.internal/v1?region=x",
            "https://gateway.internal/v1#fragment",
            "https://gateway internal/v1",
            "https://gateway.internal/v1",
            "https://gateway.internal/v1/",
            "https://api.minimax.io/v1",
        ] {
            let error = config(Endpoint::Custom {
                base_url: base_url.to_owned(),
            })
            .validate()
            .unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid, "{base_url:?}");
            assert_eq!(
                error.field.as_deref(),
                Some("endpoint.base_url"),
                "{base_url:?}"
            );
        }
    }

    #[test]
    fn the_default_is_the_international_host_and_the_vendor_is_minimax() {
        assert_eq!(Endpoint::default(), Endpoint::International);
        assert_eq!(Config::default().vendor(), "minimax");
        assert_eq!(Config::default().endpoint, Endpoint::International);
    }

    #[test]
    fn debug_names_the_endpoint_and_redacts_the_credential_and_header_values() {
        let config = Config {
            auth: Auth::Bearer("sk-live-do-not-print-me".to_owned()),
            headers: std::collections::BTreeMap::from([(
                "x-gateway-key".to_owned(),
                "secret-header-value".to_owned(),
            )]),
            ..config(Endpoint::China)
        };
        let printed = format!("{config:?}");
        assert!(!printed.contains("sk-live"), "{printed}");
        assert!(!printed.contains("secret-header-value"), "{printed}");
        assert!(printed.contains("***"), "{printed}");
        assert!(printed.contains("China"), "{printed}");
        assert!(printed.contains("x-gateway-key"), "{printed}");
    }
}
