//! Where the driver sends, what it sends with, and what it will not accept.
//!
//! Three things a caller decides once and a driver reads on every call: the endpoint, the credential,
//! and the deadlines. A configuration that cannot work is refused in [`Driver::new`](super::Driver)
//! rather than at the first call, because a wrong base URL and an empty key are the same class of
//! mistake — they are wrong before any request exists.

use crate::error::{Error, Result};
use crate::inference::driver::transport::endpoint_url;

/// The route inside an endpoint, one variant per operation the driver serves.
///
/// Private on purpose: a caller says what it wants with an option type (see
/// [`ResponsesOptions`](super::ResponsesOptions)), never with a path. One variant per endpoint is
/// what makes an unspellable path impossible rather than merely discouraged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Resource {
    /// `POST /responses`
    Responses,
    /// `POST /images/generations`
    Images,
    /// `POST /images/edits`
    ImageEdits,
    /// `POST /audio/speech`
    AudioSpeech,
    /// `POST /audio/transcriptions`
    AudioTranscriptions,
    /// `POST /embeddings`
    Embeddings,
    /// `POST /decisions`
    Decisions,
}

impl Resource {
    /// The path this resource lives at, relative to an endpoint's base URL.
    pub(crate) const fn path(self) -> &'static str {
        match self {
            Self::Responses => "responses",
            Self::Images => "images/generations",
            Self::ImageEdits => "images/edits",
            Self::AudioSpeech => "audio/speech",
            Self::AudioTranscriptions => "audio/transcriptions",
            Self::Embeddings => "embeddings",
            Self::Decisions => "decisions",
        }
    }
}

/// Azure OpenAI in Microsoft Foundry, on the v1 surface.
///
/// The v1 surface takes no `api-version`: the version is the path. That is why there is no field for
/// one here — a field a reader can fill in but that nothing sends is worse than no field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Azure {
    /// `https://{resource}.openai.azure.com` or `https://{resource}.services.ai.azure.com`.
    pub base_url: String,
    /// A Foundry project, when the resource is addressed through one.
    ///
    /// Given, the base becomes `{base}/api/projects/{project}/openai/v1`; omitted, it is
    /// `{base}/openai/v1`.
    pub project: Option<String>,
}

/// Where requests go.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Endpoint {
    /// `https://api.openai.com/v1`.
    OpenAi,
    /// Azure OpenAI, on the v1 surface.
    Azure(Azure),
    /// Anything else that speaks the same wire: a gateway, a proxy, a self-hosted server.
    Compatible {
        /// The base URL, `https://…`, without the resource path.
        base_url: String,
        /// Sent as `?api-version=` when set, for the gateways that still require it.
        api_version: Option<String>,
    },
}

impl Endpoint {
    /// The base every resource path hangs off.
    #[must_use]
    pub fn base_url(&self) -> String {
        let (prefix, base) = match self {
            Self::OpenAi => {
                return "https://api.openai.com/v1".to_owned();
            }
            Self::Azure(azure) => (
                match &azure.project {
                    Some(project) => format!("/api/projects/{project}"),
                    None => String::new(),
                },
                azure.base_url.as_str(),
            ),
            Self::Compatible { base_url, .. } => (String::new(), base_url.as_str()),
        };
        let base = base.trim_end_matches('/');
        match self {
            Self::Azure(_) => format!("{base}{prefix}/openai/v1"),
            Self::OpenAi | Self::Compatible { .. } => format!("{base}{prefix}"),
        }
    }

    /// The full URL of one resource, query string included when the endpoint needs one.
    #[must_use]
    pub(crate) fn url(&self, resource: Resource) -> String {
        let api_version = match self {
            Self::Compatible { api_version, .. } => api_version.as_deref(),
            Self::OpenAi | Self::Azure(_) => None,
        };
        endpoint_url(&self.base_url(), resource.path(), api_version)
    }

    /// The `ModelRef` vendor this endpoint answers to by default.
    #[must_use]
    pub fn default_vendor(&self) -> &'static str {
        match self {
            Self::OpenAi | Self::Compatible { .. } => "openai",
            Self::Azure(_) => "azure",
        }
    }
}

/// OpenAI's attribution headers, separate from the configuration every driver shares.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Extra {
    /// `OpenAI-Organization`, when the call should be attributed to one.
    pub organization: Option<String>,
    /// `OpenAI-Project`, when it should be attributed to a project. Azure's project is part of
    /// [`Endpoint::Azure`] instead — it is a path there, not a header.
    pub project: Option<String>,
}

/// Everything a [`Driver`](super::Driver) is built with.
pub type Config = crate::inference::driver::config::Config<Extra>;

impl crate::inference::driver::config::Vendor for Extra {
    type Endpoint = Endpoint;

    fn default_endpoint() -> Self::Endpoint {
        Endpoint::OpenAi
    }

    fn base_url(endpoint: &Self::Endpoint) -> Option<&str> {
        match endpoint {
            Endpoint::OpenAi => None,
            Endpoint::Azure(azure) => Some(&azure.base_url),
            Endpoint::Compatible { base_url, .. } => Some(base_url),
        }
    }

    fn default_vendor(endpoint: &Self::Endpoint) -> &'static str {
        endpoint.default_vendor()
    }

    fn validate(&self, endpoint: &Self::Endpoint) -> Result<()> {
        for (field, value) in [
            ("extra.organization", self.organization.as_deref()),
            ("extra.project", self.project.as_deref()),
        ] {
            if let Some(value) = value {
                if value.is_empty() {
                    return Err(Error::invalid(format!(
                        "an OpenAI attribution field ({field}) cannot be empty"
                    ))
                    .at(field));
                }
                if crate::inference::driver::auth::has_control(value) {
                    return Err(Error::invalid(format!(
                        "an OpenAI attribution field ({field}) cannot carry a control character"
                    ))
                    .at(field));
                }
            }
        }
        match endpoint {
            Endpoint::Azure(azure) => {
                if let Some(project) = &azure.project {
                    if project.is_empty() {
                        return Err(Error::invalid("an Azure project name cannot be empty")
                            .at("endpoint.project"));
                    }
                    let safe = project != "."
                        && project != ".."
                        && !project.chars().any(|character| {
                            character.is_whitespace()
                                || character.is_control()
                                || matches!(character, '/' | '\\' | '?' | '#' | '%')
                        });
                    if !safe {
                        return Err(Error::invalid(
                            "an Azure project name is one literal path segment, without escapes, slashes, whitespace or control characters",
                        )
                        .at("endpoint.project"));
                    }
                }
            }
            Endpoint::Compatible {
                api_version: Some(version),
                ..
            } => {
                if version.is_empty() {
                    return Err(
                        Error::invalid("an api-version cannot be empty").at("endpoint.api_version")
                    );
                }
                if version.chars().any(|character| {
                    character.is_whitespace()
                        || character.is_control()
                        || matches!(character, '&' | '#' | '?' | '=')
                }) {
                    return Err(Error::invalid(
                        "an api-version is one query value, without whitespace, control characters or query delimiters",
                    )
                    .at("endpoint.api_version"));
                }
            }
            Endpoint::OpenAi
            | Endpoint::Compatible {
                api_version: None, ..
            } => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;
    use crate::inference::driver::Auth;

    fn azure(base: &str, project: Option<&str>) -> Endpoint {
        Endpoint::Azure(Azure {
            base_url: base.to_owned(),
            project: project.map(str::to_owned),
        })
    }

    #[test]
    fn the_public_endpoint_puts_one_v1_before_the_resource() {
        assert_eq!(
            Endpoint::OpenAi.url(Resource::Responses),
            "https://api.openai.com/v1/responses"
        );
    }

    #[test]
    fn the_audio_routes_hang_off_the_same_prefix_as_every_other_one() {
        let endpoint = Endpoint::OpenAi;
        assert_eq!(
            endpoint.url(Resource::AudioSpeech),
            "https://api.openai.com/v1/audio/speech"
        );
        assert_eq!(
            endpoint.url(Resource::AudioTranscriptions),
            "https://api.openai.com/v1/audio/transcriptions"
        );
    }

    #[test]
    fn the_embedding_and_decision_routes_hang_off_the_same_prefix_as_every_other_one() {
        assert_eq!(
            Endpoint::OpenAi.url(Resource::Embeddings),
            "https://api.openai.com/v1/embeddings"
        );
        assert_eq!(
            Endpoint::OpenAi.url(Resource::Decisions),
            "https://api.openai.com/v1/decisions"
        );
    }

    #[test]
    fn an_azure_endpoint_sends_no_api_version_because_the_path_is_the_version() {
        let url = azure("https://mine.openai.azure.com", None).url(Resource::Responses);
        assert_eq!(url, "https://mine.openai.azure.com/openai/v1/responses");
        assert!(!url.contains("api-version"), "{url}");
    }

    #[test]
    fn an_azure_project_endpoint_keeps_its_project_prefix() {
        assert_eq!(
            azure("https://mine.services.ai.azure.com", Some("tidy")).url(Resource::Responses),
            "https://mine.services.ai.azure.com/api/projects/tidy/openai/v1/responses"
        );
    }

    #[test]
    fn a_trailing_slash_does_not_double_the_slash() {
        // Both spellings are what a caller copies out of a dashboard, so both have to work.
        assert_eq!(
            azure("https://mine.openai.azure.com/", None).url(Resource::Responses),
            "https://mine.openai.azure.com/openai/v1/responses"
        );
        let compatible = Endpoint::Compatible {
            base_url: "https://gateway.internal/v1/".to_owned(),
            api_version: None,
        };
        assert_eq!(
            compatible.url(Resource::Responses),
            "https://gateway.internal/v1/responses"
        );
    }

    #[test]
    fn an_api_version_is_a_query_parameter_only_when_one_was_named() {
        let with = Endpoint::Compatible {
            base_url: "https://gateway.internal".to_owned(),
            api_version: Some("2026-01-01".to_owned()),
        };
        assert_eq!(
            with.url(Resource::Responses),
            "https://gateway.internal/responses?api-version=2026-01-01"
        );
        let without = Endpoint::Compatible {
            base_url: "https://gateway.internal".to_owned(),
            api_version: None,
        };
        assert_eq!(
            without.url(Resource::Responses),
            "https://gateway.internal/responses"
        );
    }

    #[test]
    fn an_azure_endpoint_answers_to_its_own_vendor_by_default() {
        // A deployment that routes on the vendor half of a `ModelRef` can hold both at once.
        let config = Config {
            endpoint: azure("https://mine.openai.azure.com", None),
            auth: Auth::Header {
                name: "api-key".to_owned(),
                value: "k".to_owned(),
            },
            ..Config::default()
        };
        assert_eq!(config.vendor(), "azure");
        assert_eq!(Config::default().vendor(), "openai");

        let named = Config {
            vendor: Some("my-proxy".to_owned()),
            ..config
        };
        assert_eq!(named.vendor(), "my-proxy");
    }

    #[test]
    fn a_debug_form_never_prints_the_key() {
        let mut config = Config::new(
            Auth::Bearer("sk-live-do-not-print-me".to_owned()),
            Extra::default(),
        );
        config.headers.insert(
            "x-gateway-key".to_owned(),
            "another-secret-value".to_owned(),
        );
        let printed = format!("{config:?}");
        assert!(!printed.contains("sk-live"), "{printed}");
        assert!(!printed.contains("another-secret"), "{printed}");
        assert!(printed.contains("***"), "{printed}");
        // The name is safe and useful; only the value is not.
        assert!(printed.contains("x-gateway-key"), "{printed}");
    }

    #[test]
    fn an_empty_key_is_refused_before_any_request_exists() {
        let error = Config::default().validate().unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("auth"));
    }

    #[test]
    fn a_base_url_that_is_not_one_is_refused_by_field() {
        let config = Config {
            endpoint: azure("mine.openai.azure.com", None),
            auth: Auth::Bearer("k".to_owned()),
            ..Config::default()
        };
        let error = config.validate().unwrap_err();
        assert_eq!(error.field.as_deref(), Some("endpoint.base_url"));

        let config = Config {
            endpoint: Endpoint::Compatible {
                base_url: "https://gateway.internal".to_owned(),
                api_version: None,
            },
            auth: Auth::Bearer("k".to_owned()),
            ..Config::default()
        };
        assert!(config.validate().is_ok());
    }

    #[test]
    fn an_azure_project_and_api_version_are_validated_before_interpolation() {
        for project in [
            "",
            ".",
            "..",
            "%2e%2e",
            ".%2e",
            "%2e.",
            "team%2fone",
            "team/one",
            "team one",
            "team?one",
            "team#one",
        ] {
            let config = Config {
                endpoint: azure("https://mine.openai.azure.com", Some(project)),
                auth: Auth::Bearer("k".to_owned()),
                ..Config::default()
            };
            assert_eq!(
                config.validate().unwrap_err().field.as_deref(),
                Some("endpoint.project"),
                "{project:?}"
            );
        }
        for version in ["", "2026 01", "2026&x=1", "2026#x", "2026\n01"] {
            let config = Config {
                endpoint: Endpoint::Compatible {
                    base_url: "https://gateway.internal".to_owned(),
                    api_version: Some(version.to_owned()),
                },
                auth: Auth::Bearer("k".to_owned()),
                ..Config::default()
            };
            assert_eq!(
                config.validate().unwrap_err().field.as_deref(),
                Some("endpoint.api_version"),
                "version {version:?}"
            );
        }
        for project in ["project_1", "my-project.v1"] {
            let good = Config {
                endpoint: azure("https://mine.openai.azure.com", Some(project)),
                auth: Auth::Bearer("k".to_owned()),
                ..Config::default()
            };
            assert!(good.validate().is_ok(), "{project:?}");
        }
    }

    #[test]
    fn attribution_headers_are_validated_at_construction() {
        for (organization, project, field) in [
            (Some(String::new()), None, "extra.organization"),
            (Some("org".to_owned()), Some(String::new()), "extra.project"),
            (Some("org\nid".to_owned()), None, "extra.organization"),
            (None, Some("proj\tid".to_owned()), "extra.project"),
        ] {
            let config = Config {
                auth: Auth::Bearer("k".to_owned()),
                extra: Extra {
                    organization,
                    project,
                },
                ..Config::default()
            };
            let error = config.validate().unwrap_err();
            assert_eq!(error.kind, crate::ErrorKind::Invalid);
            assert_eq!(error.field.as_deref(), Some(field));
        }
    }

    #[test]
    fn a_header_name_that_cannot_cross_the_wire_is_refused() {
        // A newline in a value splits the request in two; a colon in a name renames the header.
        for (name, value) in [("x-key:", "k"), ("x key", "k"), ("x-key", "a\nb")] {
            let config = Config {
                auth: Auth::Header {
                    name: name.to_owned(),
                    value: value.to_owned(),
                },
                ..Config::default()
            };
            assert!(config.validate().is_err(), "{name:?} / {value:?} passed");
        }
    }
}
