//! Every knob `POST /v1/messages` has at the request level, typed.
//!
//! One type per endpoint rather than one per vendor, because a knob's name belongs to the endpoint it
//! is sent to. Fields a [`ModelRequest`](crate::inference::ModelRequest) already carries — `messages`,
//! `instructions`, `tools` and `max_output_tokens` — are not repeated here, and the model is the
//! call's first argument: one fact with two homes is one fact that can disagree with itself.
//!
//! Nothing here is per block. The wire lets a caller hang `cache_control` on a single content block,
//! and that is a knob on a part rather than on a call: [`Part`](crate::message::Part) has no field for
//! it, so this driver offers the request-level breakpoint and not the block-level one.

use crate::inference::{CacheTtl, ProviderOptions};
use crate::message::ToolName;

/// What to send with `POST /v1/messages`.
///
/// `None` everywhere means "say nothing", which the wire reads as the provider's default. No field has
/// a value this crate invented, so an empty set and an absent set are the same request.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MessagesOptions {
    /// Sampling temperature, `0..=1` on the wire.
    ///
    /// A thinking config accepts one value and nothing else, so a temperature beside
    /// [`Self::thinking`] is refused unless it is `1`.
    pub temperature: Option<f32>,
    /// Nucleus sampling.
    ///
    /// The wire accepts this beside a temperature, and what the model does with both is undefined; the
    /// driver sends both and says so with a warning rather than choosing one for the caller.
    pub top_p: Option<f32>,
    /// How many of the most likely tokens to consider per position.
    pub top_k: Option<u32>,
    /// Text sequences that end the answer, in the order they are tried.
    pub stop_sequences: Vec<String>,
    /// How much the model thinks before it answers.
    pub thinking: Option<Thinking>,
    /// Which tool the model may call.
    pub tool_choice: Option<ToolChoice>,
    /// A prompt-cache breakpoint at the last cacheable block of the request.
    pub cache_control: Option<CacheControl>,
    /// An opaque end-user identifier, scoped by the organisation.
    ///
    /// Stored by the provider for abuse detection; it is never an authenticated identity.
    pub metadata_user_id: Option<String>,
    /// Which capacity to spend.
    pub service_tier: Option<ServiceTier>,
    /// Which inference speed mode to ask for.
    pub speed: Option<Speed>,
    /// How much effort the answer deserves, from `output_config.effort`.
    ///
    /// A different question to [`Self::thinking`]: effort says how hard to try, a budget says how many
    /// tokens the trying may spend.
    pub effort: Option<Effort>,
    /// What shape the answer takes, from `output_config.format`.
    pub output_format: Option<OutputFormat>,
}

impl ProviderOptions for MessagesOptions {
    const ID: &'static str = "anthropic/messages";
}

/// How much the model thinks before it answers.
///
/// One variant per config the wire names, rather than a mode word plus a bag of optional fields, so a
/// budget on an adaptive config is not writable.
///
/// What is not carried: the wire's optional `display` on [`Self::Adaptive`]. With no budget the model
/// still decides how much it thinks, so a display preference there describes a block nobody fixed the
/// size of; a caller that wants to control what comes back names [`Self::Enabled`], where the budget
/// and the display describe the same block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Thinking {
    /// The model does not think.
    Disabled,
    /// The model decides when and how much to think.
    Adaptive,
    /// The caller sets the budget, which counts toward `max_tokens`.
    Enabled {
        /// How many tokens the model may spend thinking: at least 1024, and below `max_tokens`.
        budget_tokens: u32,
        /// How much of the trace comes back, or the model's own preference when absent.
        display: Option<ThinkingDisplay>,
    },
    /// The model may keep thinking between tool calls.
    BetweenTools,
}

impl Thinking {
    /// Whether this config can produce thinking at all.
    ///
    /// The wire's temperature rule applies to any config that can think, not only to the one with a
    /// budget: a model that decided to think mid-answer and a caller that asked for `0.2` are a
    /// contradiction the host refuses.
    pub(crate) const fn permits_thinking(self) -> bool {
        !matches!(self, Self::Disabled)
    }
}

/// How much of the thinking trace comes back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingDisplay {
    /// The trace is returned.
    Summarized,
    /// It is redacted, and a signature comes back instead.
    Omitted,
}

/// How the model selects a tool.
///
/// Four shapes, and the wire's own four. The `disable_parallel_tool_use` flag each of them can carry is
/// not modelled: it is a knob on *how* a choice is made rather than on which choice, and a variant
/// nobody can fill in correctly is worse than an absent one.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolChoice {
    /// The model decides whether to call one.
    Auto,
    /// It must call at least one.
    Any,
    /// One named tool.
    Tool(ToolName),
    /// It may not call a tool.
    None,
}

/// A prompt-cache breakpoint, which the host puts on the last cacheable block of the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheControl {
    /// How long the entry this request writes is kept for, or the host's default when absent.
    pub ttl: Option<CacheTtl>,
}

/// Which capacity a call spends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServiceTier {
    /// The host picks between its tiers.
    Auto,
    /// Standard capacity only, never priority.
    StandardOnly,
}

/// Which inference speed mode a call asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Speed {
    /// The ordinary rate.
    Standard,
    /// More output tokens per second, where the model offers it.
    Fast,
}

/// How much effort the answer deserves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    /// The least.
    Low,
    /// The host's usual default.
    Medium,
    /// More.
    High,
    /// More again.
    Xhigh,
    /// The most on offer.
    Max,
}

/// What shape the answer takes.
///
/// One variant, because the wire names one format. A second is additive; a free-form `type` string
/// would let a misspelling reach a paid call.
#[derive(Debug, Clone, PartialEq)]
pub enum OutputFormat {
    /// Valid JSON that matches a schema.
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
    fn the_id_names_the_endpoint_because_the_endpoint_owns_the_knobs() {
        assert_eq!(MessagesOptions::ID, "anthropic/messages");
    }

    #[test]
    fn an_empty_set_and_an_absent_set_are_the_same_request() {
        let options = MessagesOptions::default();
        assert!(options.temperature.is_none());
        assert!(options.thinking.is_none());
        assert!(options.stop_sequences.is_empty());
    }

    #[test]
    fn the_set_finds_this_type_and_no_other() {
        let mut set = Options::new();
        set.insert(MessagesOptions {
            top_k: Some(5),
            ..MessagesOptions::default()
        });
        assert_eq!(set.get::<MessagesOptions>().and_then(|o| o.top_k), Some(5));
        assert_eq!(set.ids().collect::<Vec<_>>(), vec!["anthropic/messages"]);
    }

    #[test]
    fn a_named_tool_choice_can_only_hold_a_name_the_wire_takes() {
        // `ToolChoice::Tool` holds a `ToolName` rather than a `String`, so the names the wire refuses
        // are the names this variant cannot be written with: that is what the type is here for.
        for refused in ["", "read file", "read\tfile"] {
            assert!(
                ToolName::new(refused).is_err(),
                "{refused:?} was carried into a tool choice"
            );
        }

        let choice = ToolChoice::Tool(ToolName::new("read_file").unwrap());
        assert!(
            matches!(&choice, ToolChoice::Tool(name) if name.as_str() == "read_file"),
            "{choice:?}"
        );
    }

    #[test]
    fn only_a_disabled_thinking_config_is_one_that_cannot_think() {
        // The temperature rule keys on this, so a config that can think must not read as inactive.
        assert!(!Thinking::Disabled.permits_thinking());
        assert!(Thinking::Adaptive.permits_thinking());
        assert!(Thinking::BetweenTools.permits_thinking());
        assert!(
            Thinking::Enabled {
                budget_tokens: 1024,
                display: None
            }
            .permits_thinking()
        );
    }
}
