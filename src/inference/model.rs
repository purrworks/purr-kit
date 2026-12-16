//! What a model declares about itself.
//!
//! Capability is **configuration, not a probe**: a deployment says what a model can do, and a driver
//! that discovers otherwise fails somewhere far less obvious than its own constructor.
//!
//! The facts are split three ways because they answer three different questions
//! and have three different lifetimes: what it can do (`Capabilities`), how much
//! it can take (`Limits`), and when it goes away (`Lifecycle`).

use serde::{Deserialize, Serialize};

use super::id::ModelId;
use crate::message::PartKind;

/// Why a generation stopped.
///
/// The canonical set: a driver maps its provider's vocabulary onto it, and reports an
/// unknown reason as an unusable response rather than inventing one — an invented
/// reason silently bypasses every branch that switches on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// The model completed its turn.
    #[default]
    Stop,
    /// It hit a length limit.
    Length,
    /// It stopped in order to call tools.
    ToolCalls,
    /// The provider withheld output.
    ContentFilter,
    /// It reported an in-band failure.
    Error,
}

/// One thing a model can be asked to do, and what a request asks it to produce.
///
/// One vocabulary rather than two: a capability declaration and a request both name an `Output`, so
/// there is no table translating one into the other and no way for the two to disagree.
///
/// Three of the seven are not *shapes* but **operations** — [`Output::ToolCall`] rides on a turn that
/// already produces something, and [`Output::Embed`] and [`Output::Decide`] have their own request
/// types. A generation call cannot ask for those three: [`Output::is_generation`] is what a dispatcher
/// checks, and it is checked in one place rather than assumed in several.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Output {
    /// The next assistant turn: text, tool calls, or both.
    #[default]
    Text,
    /// Generated images.
    Image,
    /// Synthesised speech.
    Audio,
    /// Generated video. Unary at the call even when the provider runs it as a long task.
    Video,
    /// Answers with tool calls.
    ///
    /// A **declaration only**: a model that can call tools lists this in [`Capabilities::outputs`].
    /// A request never names it, because a tool call rides on the shape that was asked for — offering
    /// tools is `ModelRequest::tools`, and what comes back is that shape plus zero or more
    /// [`crate::message::PartKind::ToolCall`] parts.
    ToolCall,
    /// Turns documents into vectors.
    Embed,
    /// Answers a batch of typed questions.
    Decide,
}

impl Output {
    /// Whether a generation call may ask for this.
    ///
    /// The four shapes are generation outputs; the three operations are not, and a generation request
    /// that names one has confused two calls. `Provider::generate` refuses them, so the confusion is
    /// an error where the request enters rather than a driver's guess.
    #[must_use]
    pub fn is_generation(self) -> bool {
        // A `match` rather than `matches!` so that a new variant cannot inherit "not a shape"
        // silently: adding one fails to compile here until someone classifies it.
        match self {
            Self::Text | Self::Image | Self::Audio | Self::Video => true,
            Self::ToolCall | Self::Embed | Self::Decide => false,
        }
    }

    /// Every output, in declaration order.
    ///
    /// Exists so a test can iterate the vocabulary instead of repeating it. A hand-written list in a
    /// test silently stops covering the variant someone adds next year; `every_output_is_classified`
    /// also asserts the length, so a forgotten entry fails rather than shrinking the loop.
    #[must_use]
    pub fn all() -> &'static [Self] {
        &[
            Self::Text,
            Self::Image,
            Self::Audio,
            Self::Video,
            Self::ToolCall,
            Self::Embed,
            Self::Decide,
        ]
    }

    /// The part kind this output produces, when it produces parts.
    ///
    /// `None` for the three operations, whose answers are vectors, verdicts, or the tool calls of a
    /// turn rather than a media part.
    #[must_use]
    pub fn part_kind(self) -> Option<PartKind> {
        match self {
            Self::Text => Some(PartKind::Text),
            Self::Image => Some(PartKind::Image),
            Self::Audio => Some(PartKind::Audio),
            Self::Video => Some(PartKind::Video),
            Self::ToolCall | Self::Embed | Self::Decide => None,
        }
    }
}

/// What a model accepts and emits.
///
/// Zero is the conservative declaration: a model that declares nothing is a text
/// generator that calls no tools.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Capabilities {
    /// The input part kinds it accepts.
    ///
    /// Empty means **unknown**, so nothing is filtered — not "accepts nothing".
    /// A declared list rejects an undeclared part before any provider I/O.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<PartKind>,
    /// What it can be asked to do. Empty means text only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<Output>,
    /// Default vector width. `Some(n)` for `n > 0` also implies [`Output::Embed`].
    ///
    /// `Some(0)` is not a width: it is ignored rather than implying a zero-length embedding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_dimensions: Option<u32>,
    /// Whether the provider offers its own web search.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hosted_web_search: bool,
}

impl Capabilities {
    /// Every output this model serves, after defaults.
    ///
    /// The declared list, plus `Embed` when a positive width is declared, plus `Text` when nothing at
    /// all was declared. This is the function every reader should use: the field alone under-reports.
    #[must_use]
    pub fn effective_outputs(&self) -> Vec<Output> {
        let mut out: Vec<Output> = Vec::with_capacity(self.outputs.len() + 2);
        for output in &self.outputs {
            if !out.contains(output) {
                out.push(*output);
            }
        }
        if self.embedding_dimensions.is_some_and(|width| width > 0) && !out.contains(&Output::Embed)
        {
            out.push(Output::Embed);
        }
        if out.is_empty() {
            out.push(Output::Text);
        }
        out
    }

    /// Whether it can do one thing.
    #[must_use]
    pub fn can(&self, output: Output) -> bool {
        self.effective_outputs().contains(&output)
    }

    /// Whether it accepts one input kind. An undeclared list filters nothing.
    #[must_use]
    pub fn accepts(&self, kind: PartKind) -> bool {
        self.inputs.is_empty() || self.inputs.contains(&kind)
    }
}

/// How much a model can take.
///
/// Every field is optional because `None` means **undeclared**, not zero: the
/// catalog did not claim a value, so a caller must not assume an upper bound.
/// Treating the two as one is how a budget silently stops being enforced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Limits {
    /// Cap on input tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_input_tokens: Option<u32>,
    /// Cap on output tokens in one response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Cap on a single binary input (an audio payload, say) in bytes. Token
    /// limits say nothing about a file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_input_bytes: Option<u64>,
}

impl Limits {
    /// Whether a prompt of `tokens` fits, or `None` when nothing was declared.
    #[must_use]
    pub fn fits(&self, tokens: u32) -> Option<bool> {
        self.max_input_tokens.map(|limit| tokens <= limit)
    }
}

/// When a model stops being callable.
///
/// Advertised rather than assumed: a retirement date is the one fact a caller
/// needs before it writes a route naming the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Lifecycle {
    /// Unix milliseconds after which new sessions must not select it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retires_at: Option<u64>,
}

/// Everything a deployment declares about one model.
///
/// There is no separate operation list: a model whose `inputs` include audio and whose `outputs` are
/// text *is* a transcription service, and no label says so twice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    /// The name within its vendor.
    pub id: ModelId,
    /// What a human reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// What it can do.
    #[serde(default)]
    pub capabilities: Capabilities,
    /// How much it can take.
    #[serde(default)]
    pub limits: Limits,
    /// When it goes away.
    #[serde(default)]
    pub lifecycle: Lifecycle,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_silent_declaration_is_a_text_generator() {
        let capabilities = Capabilities::default();
        assert_eq!(capabilities.effective_outputs(), vec![Output::Text]);
        assert!(capabilities.can(Output::Text));
        assert!(!capabilities.can(Output::Image));
        assert!(!capabilities.can(Output::ToolCall));
    }

    #[test]
    fn every_output_is_classified() {
        // Two vocabularies live on `Output`: shapes a request may ask for, and operations that only a
        // capability declaration names. The partition is `is_generation`, and this test is what makes
        // a new variant decide. `part_kind` must agree — a shape produces a part, an operation does
        // not — so the two answers cannot drift.
        let all = Output::all();
        assert_eq!(all.len(), 7, "a variant was added without listing it");

        for output in all {
            assert_eq!(
                output.is_generation(),
                output.part_kind().is_some(),
                "{output:?} is classified differently by is_generation and part_kind"
            );
        }
    }

    #[test]
    fn a_declared_embedding_width_implies_only_the_embed_output() {
        let capabilities = Capabilities {
            embedding_dimensions: Some(1024),
            ..Capabilities::default()
        };
        let outputs = capabilities.effective_outputs();
        assert!(outputs.contains(&Output::Embed));
        assert!(
            !outputs.contains(&Output::Text),
            "a declared width replaces the silent default"
        );
    }

    #[test]
    fn a_zero_embedding_width_is_not_a_declared_width() {
        let capabilities = Capabilities {
            embedding_dimensions: Some(0),
            ..Capabilities::default()
        };
        assert_eq!(capabilities.effective_outputs(), vec![Output::Text]);
        assert!(!capabilities.can(Output::Embed));
    }

    #[test]
    fn an_undeclared_input_list_filters_nothing() {
        let capabilities = Capabilities::default();
        for kind in PartKind::all() {
            assert!(capabilities.accepts(*kind));
        }
    }

    #[test]
    fn a_declared_input_list_rejects_what_it_omits() {
        let capabilities = Capabilities {
            inputs: vec![PartKind::Text],
            ..Capabilities::default()
        };
        assert!(capabilities.accepts(PartKind::Text));
        assert!(!capabilities.accepts(PartKind::Image));
    }

    #[test]
    fn an_undeclared_limit_is_not_a_zero_limit() {
        let limits = Limits::default();
        assert_eq!(limits.fits(1_000_000), None, "undeclared is not zero");
    }

    #[test]
    fn a_declared_limit_answers() {
        let limits = Limits {
            max_input_tokens: Some(100),
            ..Limits::default()
        };
        assert_eq!(limits.fits(100), Some(true));
        assert_eq!(limits.fits(101), Some(false));
    }
}
