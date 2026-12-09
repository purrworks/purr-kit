//! Where a DashScope call goes, what it carries, and which region it belongs to.
//!
//! Three things a caller decides once and a driver reads on every call: the endpoint, the credential,
//! and the deadlines. A configuration that cannot work is refused in [`DashScope::new`](super::DashScope)
//! rather than at the first call, because an endpoint for a region that has no such host, a workspace
//! id that cannot be a host label and an empty key are the same class of mistake: they are wrong
//! before any request exists.
//!
//! The endpoint is the native `/api/v1` prefix and nothing else. There is no compatibility variant,
//! because this driver speaks the vendor's own wire; a caller who wants an OpenAI or Anthropic shaped
//! endpoint enables those drivers instead.

use crate::error::{Error, Result};
use crate::inference::driver::transport::endpoint_url;

/// The region a DashScope host belongs to.
///
/// The list is the set this driver maps, not a claim about which models each region serves: a model
/// catalogue is the vendor's, and refusing a model by name here would be a table that goes stale
/// between releases. What the region decides is the host, and a region with no host for the chosen
/// access mode is refused when the configuration is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Region {
    /// `cn-beijing`, the shared `dashscope.aliyuncs.com` host.
    Beijing,
    /// `ap-southeast-1`, the shared `dashscope-intl.aliyuncs.com` host.
    Singapore,
    /// `us-east-1`, the shared `dashscope-us.aliyuncs.com` host.
    UsEast1,
    /// `cn-hongkong`, the shared `cn-hongkong.dashscope.aliyuncs.com` host.
    HongKong,
    /// `eu-central-1`, reachable only through a workspace host.
    Frankfurt,
    /// `ap-northeast-1`, reachable only through a workspace host.
    Tokyo,
}

impl Region {
    /// The shared host this region answers on, when it has one.
    ///
    /// Frankfurt and Tokyo have no shared DashScope host. A `Shared` endpoint naming either is
    /// refused at construction rather than sent to a hostname that does not resolve.
    #[must_use]
    pub const fn shared_host(self) -> Option<&'static str> {
        match self {
            Self::Beijing => Some("dashscope.aliyuncs.com"),
            Self::Singapore => Some("dashscope-intl.aliyuncs.com"),
            Self::UsEast1 => Some("dashscope-us.aliyuncs.com"),
            Self::HongKong => Some("cn-hongkong.dashscope.aliyuncs.com"),
            Self::Frankfurt | Self::Tokyo => None,
        }
    }

    /// The region label a workspace host puts before `maas.aliyuncs.com`.
    #[must_use]
    pub const fn workspace_slug(self) -> &'static str {
        match self {
            Self::Beijing => "cn-beijing",
            Self::Singapore => "ap-southeast-1",
            Self::UsEast1 => "us-east-1",
            Self::HongKong => "cn-hongkong",
            Self::Frankfurt => "eu-central-1",
            Self::Tokyo => "ap-northeast-1",
        }
    }

    /// The region label a trial host uses, when this region offers one.
    ///
    /// The trial surface is not published for every region, so the ones this driver knows are named
    /// here and the rest are refused at construction. `Custom` remains the escape hatch for a region
    /// that opens later, or for a gateway in front of one.
    #[must_use]
    pub const fn trial_slug(self) -> Option<&'static str> {
        match self {
            Self::Beijing => Some("cn-beijing"),
            Self::Singapore => Some("ap-southeast-1"),
            Self::HongKong => Some("cn-hongkong"),
            Self::UsEast1 | Self::Frankfurt | Self::Tokyo => None,
        }
    }
}

/// One workspace, as it may appear in a host label or a routing header.
///
/// A single path segment, so the characters that would change what the host or path means are
/// refused where the value is built rather than escaped later: an id with a `/`, a `.` or a newline
/// would be a different host, and a driver that pasted one into a URL would be one the caller did not
/// ask for.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkspaceId(String);

impl WorkspaceId {
    /// Wrap an id, refusing one that cannot be a host label.
    ///
    /// # Errors
    ///
    /// The id is empty, or carries a character outside `[A-Za-z0-9_-]`.
    pub fn new(value: impl Into<String>) -> Result<Self> {
        let value = value.into();
        if value.is_empty() {
            return Err(Error::invalid("a workspace id cannot be empty").at("endpoint.workspace"));
        }
        if !value.chars().all(|character| {
            character.is_ascii_alphanumeric() || character == '-' || character == '_'
        }) {
            return Err(Error::invalid(
                "a workspace id is one host label: ASCII letters, digits, `-` and `_`",
            )
            .at("endpoint.workspace"));
        }
        Ok(Self(value))
    }

    /// The id as it appears in a host or a header.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for WorkspaceId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// How a request reaches DashScope.
///
/// Four shapes because the vendor publishes four: a shared host, a host named after a workspace, a
/// trial host, and anything else a caller runs in front of one. A workspace id on [`Self::Shared`] or
/// [`Self::Trial`] travels as `X-DashScope-WorkSpace`; on [`Self::Workspace`] it is already the host,
/// so the same fact is not sent twice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Endpoint {
    /// The region's shared host.
    Shared {
        /// Which region.
        region: Region,
        /// A workspace to route to, when the credential may use more than one.
        workspace: Option<WorkspaceId>,
    },
    /// A host named after one workspace.
    Workspace {
        /// Which region.
        region: Region,
        /// The workspace whose host this is.
        workspace: WorkspaceId,
    },
    /// The regional trial host.
    Trial {
        /// Which region.
        region: Region,
        /// A workspace to route to, when one applies.
        workspace: Option<WorkspaceId>,
    },
    /// A complete native `/api/v1` prefix: a gateway, a proxy, or a region this enum does not name.
    Custom {
        /// The base URL, path included, `https://…` or `http://…`.
        base_url: String,
    },
}

impl Endpoint {
    /// The base every native resource path hangs off.
    ///
    /// For [`Self::Custom`] this is the configured string, unchanged apart from no trailing slash:
    /// the caller supplied the prefix, so adding or removing `/api/v1` here would be a guess about
    /// what the gateway speaks.
    #[must_use]
    pub fn base_url(&self) -> String {
        match self {
            Self::Shared { region, .. } => format!(
                "https://{}/api/v1",
                region.shared_host().unwrap_or_default()
            ),
            Self::Workspace { region, workspace } => format!(
                "https://{}.{}.maas.aliyuncs.com/api/v1",
                workspace.as_str(),
                region.workspace_slug()
            ),
            Self::Trial { region, .. } => format!(
                "https://trial.{}.maas.aliyuncs.com/api/v1",
                region.trial_slug().unwrap_or_default()
            ),
            Self::Custom { base_url } => base_url.trim_end_matches('/').to_owned(),
        }
    }

    /// The workspace that must travel as a header, if this endpoint does not already name it in the
    /// host.
    #[must_use]
    pub fn workspace_header(&self) -> Option<&WorkspaceId> {
        match self {
            Self::Shared { workspace, .. } | Self::Trial { workspace, .. } => workspace.as_ref(),
            Self::Workspace { .. } | Self::Custom { .. } => None,
        }
    }

    /// The full URL of one native resource.
    #[must_use]
    pub(crate) fn url(&self, resource: Resource) -> String {
        endpoint_url(&self.base_url(), resource.path(), None)
    }

    /// The `ModelRef` vendor this endpoint answers to by default.
    #[must_use]
    pub fn default_vendor(&self) -> &'static str {
        "dashscope"
    }
}

impl Default for Endpoint {
    fn default() -> Self {
        Self::Shared {
            region: Region::Beijing,
            workspace: None,
        }
    }
}

/// What this vendor's own configuration carries beyond the shared fields.
///
/// The workspace is part of [`Endpoint`], not a second copy here: one fact with two homes is one fact
/// that can disagree with itself.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Extra {
    /// The content inspection to ask for on every call.
    ///
    /// `None` sends no `X-DashScope-DataInspection` header. The native conversation route takes a JSON
    /// header naming the sides that are inspected; see [`DataInspection`].
    pub data_inspection: Option<DataInspection>,
}

/// Which sides of a call the content-inspection platform reads.
///
/// The header is a JSON object such as `{"input":"cip","output":"cip"}`, not a boolean flag: the
/// request input and the generated output are selected independently. Absence is
/// [`Extra::data_inspection`] being `None`, so there is no "disabled" wire value; a selection that
/// names neither side is refused rather than written as `{}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataInspection {
    /// Inspect the request input.
    pub input: bool,
    /// Inspect the generated output.
    pub output: bool,
}

impl DataInspection {
    /// Inspect the input and not the output.
    pub const INPUT: Self = Self {
        input: true,
        output: false,
    };

    /// Inspect the output and not the input.
    pub const OUTPUT: Self = Self {
        input: false,
        output: true,
    };

    /// Inspect both sides.
    pub const INPUT_AND_OUTPUT: Self = Self {
        input: true,
        output: true,
    };

    /// The exact JSON value `X-DashScope-DataInspection` carries.
    pub(crate) fn header_value(self) -> Result<&'static str> {
        match (self.input, self.output) {
            (true, true) => Ok(r#"{"input":"cip","output":"cip"}"#),
            (true, false) => Ok(r#"{"input":"cip"}"#),
            (false, true) => Ok(r#"{"output":"cip"}"#),
            (false, false) => Err(Error::invalid(
                "content inspection selects neither input nor output",
            )
            .at("extra.data_inspection")),
        }
    }
}

/// Everything a [`DashScope`](super::DashScope) is built with.
pub type Config = crate::inference::driver::config::Config<Extra>;

impl crate::inference::driver::config::Vendor for Extra {
    type Endpoint = Endpoint;

    fn default_endpoint() -> Self::Endpoint {
        Endpoint::default()
    }

    fn base_url(endpoint: &Self::Endpoint) -> Option<&str> {
        match endpoint {
            Endpoint::Custom { base_url } => Some(base_url),
            Endpoint::Shared { .. } | Endpoint::Workspace { .. } | Endpoint::Trial { .. } => None,
        }
    }

    fn default_vendor(endpoint: &Self::Endpoint) -> &'static str {
        endpoint.default_vendor()
    }

    fn validate(&self, endpoint: &Self::Endpoint) -> Result<()> {
        if let Some(inspection) = self.data_inspection {
            inspection.header_value()?;
        }
        match endpoint {
            Endpoint::Shared { region, .. } if region.shared_host().is_none() => {
                Err(Error::invalid(format!(
                    "{region:?} has no shared DashScope host; use Endpoint::Workspace or a Custom \
                     endpoint"
                ))
                .at("endpoint.region"))
            }
            Endpoint::Trial { region, .. } if region.trial_slug().is_none() => {
                Err(Error::invalid(format!(
                    "{region:?} has no trial DashScope host; use Endpoint::Shared or a Custom \
                     endpoint"
                ))
                .at("endpoint.region"))
            }
            Endpoint::Custom { base_url } => {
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
                Ok(())
            }
            Endpoint::Shared { .. } | Endpoint::Workspace { .. } | Endpoint::Trial { .. } => Ok(()),
        }
    }
}

/// One native resource, relative to `/api/v1`.
///
/// Private on purpose: a caller never names a path, so a path this driver does not serve has no
/// spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Resource {
    /// `POST /services/aigc/multimodal-generation/generation`
    Generation,
    /// `POST /services/embeddings/text-embedding/text-embedding`
    TextEmbedding,
    /// `POST /services/embeddings/multimodal-embedding/multimodal-embedding`
    MultiModalEmbedding,
    /// `POST /services/audio/tts/SpeechSynthesizer`
    SpeechSynthesizer,
}

impl Resource {
    /// The path this resource lives at, relative to an endpoint's base URL.
    pub(crate) const fn path(self) -> &'static str {
        match self {
            Self::Generation => "services/aigc/multimodal-generation/generation",
            Self::TextEmbedding => "services/embeddings/text-embedding/text-embedding",
            Self::MultiModalEmbedding => {
                "services/embeddings/multimodal-embedding/multimodal-embedding"
            }
            Self::SpeechSynthesizer => "services/audio/tts/SpeechSynthesizer",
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
    use crate::inference::driver::Auth;

    fn config(endpoint: Endpoint) -> Config {
        Config {
            endpoint,
            auth: Auth::Bearer("k".to_owned()),
            ..Config::default()
        }
    }

    fn workspace(value: &str) -> WorkspaceId {
        WorkspaceId::new(value).unwrap()
    }

    #[test]
    fn every_region_has_a_workspace_host_of_its_own() {
        for (region, slug) in [
            (Region::Beijing, "cn-beijing"),
            (Region::Singapore, "ap-southeast-1"),
            (Region::UsEast1, "us-east-1"),
            (Region::HongKong, "cn-hongkong"),
            (Region::Frankfurt, "eu-central-1"),
            (Region::Tokyo, "ap-northeast-1"),
        ] {
            let endpoint = Endpoint::Workspace {
                region,
                workspace: workspace("team-1"),
            };
            assert_eq!(
                endpoint.base_url(),
                format!("https://team-1.{slug}.maas.aliyuncs.com/api/v1"),
                "{region:?}"
            );
            assert!(config(endpoint).validate().is_ok(), "{region:?}");
        }
    }

    #[test]
    fn the_shared_hosts_are_the_four_the_vendor_publishes() {
        for (region, host) in [
            (Region::Beijing, "dashscope.aliyuncs.com"),
            (Region::Singapore, "dashscope-intl.aliyuncs.com"),
            (Region::UsEast1, "dashscope-us.aliyuncs.com"),
            (Region::HongKong, "cn-hongkong.dashscope.aliyuncs.com"),
        ] {
            let endpoint = Endpoint::Shared {
                region,
                workspace: None,
            };
            assert_eq!(endpoint.base_url(), format!("https://{host}/api/v1"));
            assert!(config(endpoint).validate().is_ok(), "{region:?}");
        }
    }

    #[test]
    fn a_region_without_a_shared_host_is_refused_when_the_configuration_is_built() {
        for region in [Region::Frankfurt, Region::Tokyo] {
            let error = config(Endpoint::Shared {
                region,
                workspace: None,
            })
            .validate()
            .unwrap_err();
            assert_eq!(error.kind, ErrorKindValue::Invalid, "{region:?}");
            assert_eq!(
                error.field.as_deref(),
                Some("endpoint.region"),
                "{region:?}"
            );
        }
    }

    #[test]
    fn the_trial_host_is_the_regions_that_publish_one_and_no_other() {
        for (region, slug) in [
            (Region::Beijing, "cn-beijing"),
            (Region::Singapore, "ap-southeast-1"),
            (Region::HongKong, "cn-hongkong"),
        ] {
            let endpoint = Endpoint::Trial {
                region,
                workspace: None,
            };
            assert_eq!(
                endpoint.base_url(),
                format!("https://trial.{slug}.maas.aliyuncs.com/api/v1")
            );
            assert!(config(endpoint).validate().is_ok(), "{region:?}");
        }
        for region in [Region::UsEast1, Region::Frankfurt, Region::Tokyo] {
            let error = config(Endpoint::Trial {
                region,
                workspace: None,
            })
            .validate()
            .unwrap_err();
            assert_eq!(
                error.field.as_deref(),
                Some("endpoint.region"),
                "{region:?}"
            );
        }
    }

    #[test]
    fn a_custom_prefix_keeps_its_path_and_the_join_does_not_double_the_slash() {
        for base_url in [
            "https://gateway.internal/dashscope/api/v1",
            "https://gateway.internal/dashscope/api/v1/",
        ] {
            let endpoint = Endpoint::Custom {
                base_url: base_url.to_owned(),
            };
            assert_eq!(
                endpoint.url(Resource::Generation),
                concat!(
                    "https://gateway.internal/dashscope/api/v1/services/aigc/",
                    "multimodal-generation/generation"
                )
            );
            assert!(config(endpoint).validate().is_ok());
        }
    }

    #[test]
    fn a_custom_prefix_that_is_not_a_prefix_is_refused_by_field() {
        for base_url in [
            "",
            "   ",
            "gateway.internal/api/v1",
            "https://",
            "https:///",
            "https://gateway.internal/api/v1?region=x",
            "https://gateway.internal/api/v1#fragment",
            "https://gateway internal/api/v1",
        ] {
            let error = config(Endpoint::Custom {
                base_url: base_url.to_owned(),
            })
            .validate()
            .unwrap_err();
            assert_eq!(
                error.field.as_deref(),
                Some("endpoint.base_url"),
                "{base_url:?}"
            );
        }
    }

    #[test]
    fn a_workspace_that_is_not_one_host_label_is_refused_where_it_is_built() {
        for value in ["", "team/one", "team.one", "team one", "team\none", "团队"] {
            let error = WorkspaceId::new(value).unwrap_err();
            assert_eq!(
                error.field.as_deref(),
                Some("endpoint.workspace"),
                "{value:?}"
            );
        }
        assert_eq!(workspace("team_1").as_str(), "team_1");
    }

    #[test]
    fn a_workspace_is_a_header_only_when_the_host_does_not_already_name_it() {
        let shared = Endpoint::Shared {
            region: Region::Beijing,
            workspace: Some(workspace("team-1")),
        };
        assert_eq!(
            shared.workspace_header().map(WorkspaceId::as_str),
            Some("team-1")
        );

        let named_host = Endpoint::Workspace {
            region: Region::Beijing,
            workspace: workspace("team-1"),
        };
        assert!(
            named_host.workspace_header().is_none(),
            "the same fact is not sent twice"
        );

        let trial = Endpoint::Trial {
            region: Region::Beijing,
            workspace: Some(workspace("team-2")),
        };
        assert_eq!(
            trial.workspace_header().map(WorkspaceId::as_str),
            Some("team-2")
        );

        let custom = Endpoint::Custom {
            base_url: "https://gateway.internal/api/v1".to_owned(),
        };
        assert!(custom.workspace_header().is_none());
    }

    #[test]
    fn the_default_endpoint_is_the_shared_beijing_host() {
        assert_eq!(Config::default().vendor(), "dashscope");
        assert_eq!(
            Config::default().endpoint,
            Endpoint::Shared {
                region: Region::Beijing,
                workspace: None,
            }
        );
    }

    #[test]
    fn content_inspection_spells_the_selected_cip_sides() {
        assert_eq!(
            DataInspection::INPUT.header_value().unwrap(),
            r#"{"input":"cip"}"#
        );
        assert_eq!(
            DataInspection::OUTPUT.header_value().unwrap(),
            r#"{"output":"cip"}"#
        );
        assert_eq!(
            DataInspection::INPUT_AND_OUTPUT.header_value().unwrap(),
            r#"{"input":"cip","output":"cip"}"#
        );
        let empty = DataInspection {
            input: false,
            output: false,
        };
        let error = empty.header_value().unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Invalid);
        assert_eq!(error.field.as_deref(), Some("extra.data_inspection"));
    }

    #[test]
    fn an_empty_content_inspection_selection_is_refused_by_the_configuration() {
        let config = Config {
            auth: Auth::Bearer("k".to_owned()),
            extra: Extra {
                data_inspection: Some(DataInspection {
                    input: false,
                    output: false,
                }),
            },
            ..Config::default()
        };
        let error = config.validate().unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Invalid);
        assert_eq!(error.field.as_deref(), Some("extra.data_inspection"));
    }

    #[test]
    fn the_debug_form_names_the_endpoint_but_never_the_credential() {
        let config = Config::new(
            Auth::Bearer("sk-live-do-not-print-me".to_owned()),
            Extra {
                data_inspection: Some(DataInspection::INPUT_AND_OUTPUT),
            },
        );
        let printed = format!("{config:?}");
        assert!(!printed.contains("sk-live"), "{printed}");
        assert!(printed.contains("***"), "{printed}");
        assert!(printed.contains("Beijing"), "{printed}");
        assert!(printed.contains("input: true"), "{printed}");
        assert!(printed.contains("output: true"), "{printed}");
    }

    /// The error kind this module compares against, imported here so the test names the vocabulary
    /// rather than an already imported re-export.
    use crate::ErrorKind as ErrorKindValue;
}
