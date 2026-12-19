//! Every knob `POST /responses` has, typed.
//!
//! One type per endpoint rather than one per vendor, because a knob's name belongs to the endpoint it
//! is sent to: `text.format` here is `response_format` on the chat completions surface, and a single
//! vendor-wide struct would have to be either the union of both or the intersection. See
//! `docs/plans/03-openai-dtos.md` §1 for the wire list this was transcribed from.
//!
//! Fields that a [`ModelRequest`](crate::inference::ModelRequest) already carries are not here:
//! `messages`, `instructions`, `tools` and `max_output_tokens` are the request's, and the model is
//! the call's first argument; repeating them would give one fact two homes. Everything below is a
//! knob the crate has no vocabulary for and therefore cannot own.

use std::collections::BTreeMap;

use crate::inference::ProviderOptions;
use crate::message::ToolName;

/// What to send with `POST /responses`.
///
/// `None` everywhere means "say nothing", which is what the wire reads as the provider's default. No
/// field has a value this crate invented, so an empty set and an absent set are the same request.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ResponsesOptions {
    /// Sampling temperature, `0..=2` on the wire.
    pub temperature: Option<f32>,
    /// Nucleus sampling.
    pub top_p: Option<f32>,
    /// How many of the most likely tokens to report per position, `0..=20`.
    ///
    /// Useful only with [`Include::MessageOutputTextLogprobs`]; the driver sends the `include` for a
    /// caller that sets this, because a logprob count nobody asked the server to keep is dropped.
    pub top_logprobs: Option<u32>,
    /// Which tool the model may call.
    pub tool_choice: Option<ToolChoice>,
    /// Whether the model may call several tools in one turn.
    pub parallel_tool_calls: Option<bool>,
    /// A ceiling on built-in tool calls, across all of them rather than per tool.
    pub max_tool_calls: Option<u32>,
    /// How hard a reasoning model should think.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// How much of its reasoning a reasoning model should summarise.
    pub reasoning_summary: Option<ReasoningSummary>,
    /// Which reasoning execution mode to ask for.
    pub reasoning_mode: Option<ReasoningMode>,
    /// What shape the answer takes.
    pub response_format: Option<ResponseFormat>,
    /// How much prose to produce.
    pub verbosity: Option<Verbosity>,
    /// What to do when the conversation does not fit.
    pub truncation: Option<Truncation>,
    /// Whether the provider keeps the response for later retrieval.
    ///
    /// `None` is the driver's default, which is `false`: this crate keeps nothing, and a stored
    /// response is the provider keeping something on the caller's behalf.
    pub store: Option<bool>,
    /// Extra data to return. [`Include::ReasoningEncryptedContent`] is added by the driver whenever
    /// `store` is false, because without it a reasoning part cannot be replayed.
    pub include: Vec<Include>,
    /// A key that partitions prompt-cache reuse.
    pub prompt_cache_key: Option<String>,
    /// The minimum lifetime of a cache entry this request writes.
    pub prompt_cache_ttl: Option<PromptCacheTtl>,
    /// Whether the provider adds an implicit cache breakpoint.
    pub prompt_cache_mode: Option<PromptCacheMode>,
    /// An opaque end-user identifier, scoped by the organisation.
    ///
    /// Stored by the provider for abuse detection; it is never an authenticated identity.
    pub safety_identifier: Option<String>,
    /// Which service tier to spend.
    pub service_tier: Option<ServiceTier>,
    /// Response-level metadata, one string per key.
    ///
    /// Not [`Message::metadata`](crate::message::Metadata): that travels with a message and this rides
    /// on the call.
    pub metadata: BTreeMap<String, String>,
    /// A server-side prompt template to render instead of `instructions`.
    pub prompt: Option<PromptTemplate>,
    /// Tools the provider runs itself.
    ///
    /// This driver's answer mapping does not read hosted-call items, so a non-empty list is refused
    /// while the request body is built, before any network call.
    pub hosted_tools: Vec<HostedTool>,
}

impl ProviderOptions for ResponsesOptions {
    const ID: &'static str = "openai/responses";

    fn requires_hosted_web_search(&self) -> bool {
        self.hosted_tools
            .iter()
            .any(|tool| matches!(tool, HostedTool::WebSearch { .. }))
    }
}

/// How the model selects a tool.
///
/// Four shapes, not eight: the wire also offers `{type:"allowed_tools"}`, `{type:"types"}` and the
/// `mcp` / `custom` / programmatic variants, and each names a tool vocabulary this crate does not
/// have — a list of hosted kinds, or a subset of `ModelRequest::tools` that would need an identity for
/// "the third tool in the request". `Invalid` beats a variant nobody can fill in correctly.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolChoice {
    /// The model decides whether to call one.
    Auto,
    /// It may not call a tool.
    None,
    /// It must call at least one.
    Required,
    /// One named function.
    Named(ToolName),
}

/// How hard a reasoning model thinks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// No reasoning tokens.
    None,
    /// The least a reasoning model offers.
    Minimal,
    /// Low.
    Low,
    /// The provider's usual default.
    Medium,
    /// High.
    High,
    /// Higher than high.
    Xhigh,
    /// The most a reasoning model offers.
    Max,
}

/// How much of the reasoning trace comes back as a summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningSummary {
    /// The provider decides how much to say.
    Auto,
    /// A short summary.
    Concise,
    /// A longer one.
    Detailed,
}

/// Which reasoning execution mode to ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningMode {
    /// The default execution mode.
    Standard,
    /// The mode that thinks longer.
    Pro,
}

/// What shape the answer takes.
#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    /// Plain text, which is also what saying nothing asks for.
    Text,
    /// Valid JSON that matches no schema. Deprecated by the vendor in favour of [`Self::JsonSchema`],
    /// and carried because a caller may be pinned to a model that only has this.
    JsonObject,
    /// Valid JSON matching a schema.
    JsonSchema {
        /// The name the model sees.
        name: String,
        /// What the schema is for, in one line.
        description: Option<String>,
        /// The schema itself, as a JSON object.
        schema: serde_json::Value,
        /// Whether the provider must enforce it rather than merely aim at it.
        strict: Option<bool>,
    },
}

/// How much prose to produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verbosity {
    /// Terser.
    Low,
    /// The provider's default.
    Medium,
    /// Longer.
    High,
}

/// What to do with input that exceeds the context window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Truncation {
    /// Drop from the beginning of the conversation to fit.
    Auto,
    /// Refuse instead. A caller opts in explicitly: omitting `truncation` leaves the provider's own
    /// default, while naming `Disabled` refuses an over-long prompt rather than silently dropping
    /// its prefix.
    Disabled,
}

/// Which service tier a call spends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServiceTier {
    /// The provider picks.
    Auto,
    /// The standard tier.
    Default,
    /// The cheaper, slower tier.
    Flex,
    /// The more expensive, faster tier.
    Priority,
}

/// How long a cache entry this request writes is kept for.
///
/// One variant, because the wire currently allows one value. Adding a second later is additive; a
/// value this crate invented today would be a request the provider refuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptCacheTtl {
    /// Thirty minutes.
    ThirtyMinutes,
}

/// Whether the provider may create a cache breakpoint the caller did not ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptCacheMode {
    /// One implicit breakpoint, plus up to three explicit ones.
    Implicit,
    /// Only the explicit breakpoints the caller wrote.
    Explicit,
}

/// Extra data to return with the answer.
///
/// The list is the wire's, all eight of them, even though four only mean something alongside a hosted
/// tool: a name that is accepted and silently dropped is worse than one that is documented as empty
/// for the tools this driver does not declare. The three hosted-call includes are refused while the
/// request body is built, because this driver does not read hosted-call items.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Include {
    /// The file-search tool's results.
    FileSearchCallResults,
    /// The web-search tool's results.
    WebSearchCallResults,
    /// The sources the web-search tool looked at.
    WebSearchCallActionSources,
    /// The URL of every image sent in.
    MessageInputImageImageUrl,
    /// The URL of every image a computer-use call produced.
    ComputerCallOutputImageUrl,
    /// Everything the code interpreter printed.
    CodeInterpreterCallOutputs,
    /// The reasoning trace, encrypted, so it can be replayed on a later call.
    ReasoningEncryptedContent,
    /// Log probabilities for the output text.
    MessageOutputTextLogprobs,
}

/// A tool the provider runs, rather than one this crate runs.
///
/// The responses driver cannot read the call items these tools produce, so requesting one is
/// refused before a request is sent rather than spending a call whose answer cannot be read.
#[derive(Debug, Clone, PartialEq)]
pub enum HostedTool {
    /// The provider's own web search.
    WebSearch {
        /// Restrict the search to these domains. Empty asks for no restriction.
        allowed_domains: Vec<String>,
        /// How much context the search may spend.
        context_size: Option<SearchContextSize>,
    },
    /// The provider's search over vector stores the caller already built.
    FileSearch {
        /// Which stores to search.
        vector_store_ids: Vec<String>,
        /// How many results to consider.
        max_num_results: Option<u32>,
    },
}

/// How much context a hosted web search may spend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchContextSize {
    /// Less.
    Low,
    /// The provider's default.
    Medium,
    /// More.
    High,
}

/// A server-side prompt template.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptTemplate {
    /// The template's identifier, as the provider published it.
    pub id: String,
    /// A pinned version, when the caller wants one.
    pub version: Option<String>,
    /// Values the template substitutes, one JSON value per name.
    ///
    /// `Value` rather than `String` because a template may substitute a number or an object, and a
    /// stringified number is a different value to every model that reads it.
    pub variables: BTreeMap<String, serde_json::Value>,
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;
    use crate::inference::{Options, ProviderOptions};

    #[test]
    fn the_id_names_the_endpoint_because_the_endpoint_owns_the_knobs() {
        // `text.format` here is `response_format` on another surface of the same vendor, so the name
        // a caller writes down has to identify the surface and not the vendor.
        assert_eq!(ResponsesOptions::ID, "openai/responses");
    }

    #[test]
    fn an_empty_set_and_an_absent_set_are_the_same_request() {
        // Nothing here has a default this crate invented: `None` means "say nothing", which the wire
        // reads as the provider's own default.
        let options = ResponsesOptions::default();
        assert_eq!(
            options,
            ResponsesOptions {
                ..Default::default()
            }
        );
        assert!(options.temperature.is_none());
        assert!(options.store.is_none());
        assert!(options.include.is_empty());
        assert!(options.metadata.is_empty());
    }

    #[test]
    fn the_set_finds_this_type_and_no_other() {
        let mut set = Options::new();
        set.insert(ResponsesOptions {
            temperature: Some(0.2),
            ..ResponsesOptions::default()
        });
        assert_eq!(
            set.get::<ResponsesOptions>().and_then(|o| o.temperature),
            Some(0.2)
        );
        assert_eq!(set.ids().collect::<Vec<_>>(), vec!["openai/responses"]);
    }

    #[test]
    fn a_named_tool_choice_carries_the_validated_name() {
        // The name is `ToolName` rather than a string so that a whitespace name is refused where it is
        // written, not where the provider reads it.
        let choice = ToolChoice::Named(ToolName::new("read_file").unwrap());
        assert_eq!(
            choice,
            ToolChoice::Named(ToolName::new("read_file").unwrap())
        );
        assert_eq!(ToolChoice::Auto, ToolChoice::Auto);
    }

    #[test]
    fn only_a_hosted_web_search_tool_requires_hosted_web_search() {
        assert!(!ResponsesOptions::default().requires_hosted_web_search());

        let file_search = ResponsesOptions {
            hosted_tools: vec![HostedTool::FileSearch {
                vector_store_ids: vec!["store-1".to_owned()],
                max_num_results: Some(3),
            }],
            ..ResponsesOptions::default()
        };
        assert!(!file_search.requires_hosted_web_search());

        let web_search = ResponsesOptions {
            hosted_tools: vec![HostedTool::WebSearch {
                allowed_domains: vec!["example.com".to_owned()],
                context_size: Some(SearchContextSize::Medium),
            }],
            ..ResponsesOptions::default()
        };
        assert!(web_search.requires_hosted_web_search());

        let mut options = Options::new();
        options.insert(web_search);
        assert!(options.requires_hosted_web_search());
    }

    #[test]
    fn a_json_schema_format_keeps_the_schema_as_a_value() {
        let schema = serde_json::json!({"type": "object", "properties": {}});
        let format = ResponseFormat::JsonSchema {
            name: "answer".to_owned(),
            description: None,
            schema: schema.clone(),
            strict: Some(true),
        };
        match &format {
            ResponseFormat::JsonSchema { schema: kept, .. } => assert_eq!(kept, &schema),
            other => panic!("{other:?}"),
        }
    }
}
