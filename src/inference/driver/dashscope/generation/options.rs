//! Every knob the native conversation route has, typed.
//!
//! One type for the one endpoint: every conversation — prose, a picture, an audio clip, a video or a
//! file — posts to the same native resource, so there is no route for an option to select. Fields a
//! [`ModelRequest`](crate::inference::ModelRequest) already carries — `messages`, `instructions`,
//! `tools` and `max_output_tokens` — are not repeated here, and the model is the call's first
//! argument: one fact with two homes is one fact that can disagree with itself.

use std::collections::BTreeMap;

use crate::inference::ProviderOptions;
use crate::message::ToolName;

/// What to send with the native conversation route.
///
/// `None` everywhere means "say nothing", which the host reads as its own default. No field has a
/// value this crate invented, so an empty set and an absent set are the same request. The content a
/// conversation carries does not select anything here: the endpoint is the same whether the messages
/// are prose or include media.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GenerationOptions {
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Nucleus sampling.
    pub top_p: Option<f32>,
    /// How many of the most likely tokens to consider per position.
    pub top_k: Option<u32>,
    /// Penalty for repeating a token.
    pub repetition_penalty: Option<f32>,
    /// Penalty for a token that has already appeared.
    pub presence_penalty: Option<f32>,
    /// Penalty proportional to a token's frequency so far.
    pub frequency_penalty: Option<f32>,
    /// A seed for reproducible sampling, where the model honours one.
    pub seed: Option<u64>,
    /// Text sequences that end the answer.
    pub stop: Vec<String>,
    /// How many answers to produce.
    ///
    /// `None` leaves the host's default, which is one. A generation call through
    /// [`Provider`](crate::inference::Provider) accepts only `None` or `1`; a caller that wants
    /// several choices asks [`DashScope::generate_native`](super::super::DashScope::generate_native).
    pub n: Option<u32>,
    /// Whether the model may reason before it answers.
    pub enable_thinking: Option<bool>,
    /// How many tokens the reasoning may spend.
    pub thinking_budget: Option<u32>,
    /// How much effort a reasoning model should spend.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Whether a returned reasoning trace is replayed on the next turn.
    pub preserve_thinking: Option<bool>,
    /// Which tool the model may call.
    pub tool_choice: Option<ToolChoice>,
    /// Whether the model may call several tools in one turn.
    pub parallel_tool_calls: Option<bool>,
    /// Whether tool-call arguments arrive as a stream.
    pub tool_stream: Option<bool>,
    /// Whether the model may search the web.
    pub enable_search: Option<bool>,
    /// How that search behaves, when it is enabled.
    pub search: Option<SearchOptions>,
    /// What shape the answer takes.
    pub response_format: Option<ResponseFormat>,
    /// Whether the last assistant message is a prefix the answer continues.
    pub partial: Option<bool>,
    /// Whether a picture is sent at a higher resolution than the model's default.
    ///
    /// The setting is visual: a request that carries no picture or video part is refused rather than
    /// sending a knob with nothing to apply it to.
    pub vl_high_resolution_images: Option<bool>,
    /// Settings for one content part, keyed by where that part sits.
    ///
    /// An address that names no part, or names a part whose kind cannot take the settings, is an
    /// error rather than a setting that quietly did nothing.
    pub content_options: BTreeMap<PartAddress, ContentOptions>,
    /// Parameters this driver has no typed field for, sent verbatim in `parameters`.
    ///
    /// A key a typed field already owns is refused rather than silently winning or losing; a key
    /// the protocol reserves for the driver is refused for the same reason.
    pub additional_parameters: BTreeMap<String, serde_json::Value>,
}

impl ProviderOptions for GenerationOptions {
    const ID: &'static str = "dashscope/generation";
}

/// Where one content part sits in the request the caller wrote.
///
/// The indexes are into [`ModelRequest::messages`](crate::inference::ModelRequest::messages): the
/// instructions are a field of the request, not a message, so they cannot be addressed here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PartAddress {
    /// Which message.
    pub message_index: usize,
    /// Which part within it.
    pub part_index: usize,
}

/// Settings for one content part.
///
/// The picture and video fields are not interchangeable: a picture cannot take a frame count, and a
/// video cannot take a pixel window. A field set on the wrong kind is refused where the address is
/// resolved.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ContentOptions {
    /// How much detail a picture is read at.
    pub detail: Option<ImageDetail>,
    /// The smallest number of pixels the host may scale a picture down to.
    pub min_pixels: Option<u32>,
    /// The largest number of pixels the host may use for a picture.
    pub max_pixels: Option<u32>,
    /// How many frames per second a video is sampled at.
    pub fps: Option<f32>,
    /// The most frames to sample from a video.
    pub max_frames: Option<u32>,
    /// The budget of pixels a video sample may spend.
    pub total_pixels: Option<u64>,
    /// Whether this part is a prompt-cache breakpoint.
    pub cache_control: bool,
    /// Fields this driver has no typed field for, merged into this part.
    ///
    /// A key the part's own shape owns is refused rather than overwriting it.
    pub additional_fields: BTreeMap<String, serde_json::Value>,
}

/// How much detail a picture is read at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageDetail {
    /// The cheaper, coarser reading.
    Low,
    /// The finer reading.
    High,
}

impl ImageDetail {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
        }
    }
}

/// How the model searches, when it searches.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SearchOptions {
    /// Whether a search happens even when the model would not have asked for one.
    pub forced_search: Option<bool>,
    /// Which search backend to use.
    pub search_strategy: Option<SearchStrategy>,
    /// Whether the answer reports the sources it used.
    ///
    /// The host returns them under `output.search_info.search_results`, and this driver maps them
    /// into `Part::Text.citations`. Setting `enable_citation` or `citation_format` is not required
    /// for the raw sources to be preserved.
    pub enable_source: Option<bool>,
    /// Whether the answer carries citation markers in its prose.
    ///
    /// The markers (`[1]` or `[ref_1]`) stay in `Part::Text.text` as the host wrote them; this
    /// setting and `citation_format` choose that spelling only and do not decide whether the raw
    /// sources from `enable_source` are kept.
    pub enable_citation: Option<bool>,
    /// Which citation marker spelling to use in the answer text.
    ///
    /// It selects `[1]` or `[ref_1]` in the prose; it does not affect whether raw search sources are
    /// preserved as citations.
    pub citation_format: Option<CitationFormat>,
    /// Parameters this driver has no typed field for.
    pub additional_parameters: BTreeMap<String, serde_json::Value>,
}

/// Which search backend the host uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchStrategy {
    /// The cheaper, faster backend.
    Turbo,
    /// The slower one with more reach.
    Max,
    /// The agentic one.
    Agent,
}

impl SearchStrategy {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Turbo => "turbo",
            Self::Max => "max",
            Self::Agent => "agent",
        }
    }
}

/// How a citation is spelled in the answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CitationFormat {
    /// `[<number>]`.
    Number,
    /// `[ref_<number>]`.
    RefNumber,
}

impl CitationFormat {
    /// The string the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Number => "[<number>]",
            Self::RefNumber => "[ref_<number>]",
        }
    }
}

/// Which tool the model may call.
///
/// Three shapes, and no `required`: the native wire does not promise that spelling, and a variant
/// that is accepted by one model and ignored by the next is worse than an absent one.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolChoice {
    /// The model decides whether to call one.
    Auto,
    /// It may not call a tool.
    None,
    /// It must call this one.
    Named(ToolName),
}

/// How much effort a reasoning model should spend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// The least.
    Low,
    /// The host's usual default.
    Medium,
    /// More.
    High,
}

impl ReasoningEffort {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// What shape the answer takes.
///
/// One variant per format the wire names. A free-form `type` string would let a misspelling reach a
/// paid call, and a variant the endpoint does not read would be a promise to the caller that nothing
/// keeps.
#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    /// Plain prose.
    Text,
    /// A JSON object, with no schema of the caller's.
    JsonObject,
    /// JSON that matches a schema.
    JsonSchema {
        /// The schema itself, as a JSON object.
        schema: serde_json::Value,
    },
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;
    use crate::inference::Options;

    #[test]
    fn one_conversation_route_has_one_option_id() {
        assert_eq!(GenerationOptions::ID, "dashscope/generation");

        let mut set = Options::new();
        set.insert(GenerationOptions::default());
        assert_eq!(set.ids().collect::<Vec<_>>(), vec!["dashscope/generation"]);
    }

    #[test]
    fn an_empty_set_says_nothing_and_is_the_same_request_as_an_absent_one() {
        let options = GenerationOptions::default();
        assert!(options.temperature.is_none());
        assert!(options.stop.is_empty());
        assert!(options.additional_parameters.is_empty());
        assert!(options.content_options.is_empty());
        assert!(options.vl_high_resolution_images.is_none());
    }

    #[test]
    fn a_named_tool_choice_can_only_hold_a_name_the_wire_takes() {
        for refused in ["", "read file", "read\tfile"] {
            assert!(ToolName::new(refused).is_err(), "{refused:?}");
        }
        let choice = ToolChoice::Named(ToolName::new("read_file").unwrap());
        assert!(matches!(&choice, ToolChoice::Named(name) if name.as_str() == "read_file"));
    }

    #[test]
    fn a_part_address_orders_by_message_and_then_by_part() {
        let mut addresses = vec![
            PartAddress {
                message_index: 1,
                part_index: 0,
            },
            PartAddress {
                message_index: 0,
                part_index: 2,
            },
            PartAddress {
                message_index: 0,
                part_index: 0,
            },
        ];
        addresses.sort();
        assert_eq!(
            addresses,
            vec![
                PartAddress {
                    message_index: 0,
                    part_index: 0,
                },
                PartAddress {
                    message_index: 0,
                    part_index: 2,
                },
                PartAddress {
                    message_index: 1,
                    part_index: 0,
                },
            ]
        );
    }
}
