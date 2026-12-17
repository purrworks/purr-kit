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

/// What a model is asked to do, as distinct from the modalities a call carries.
///
/// `inputs` and `outputs` describe modalities; an operation names the call kind. They are
/// orthogonal: an audio-input chat model and a transcription model can both declare audio input
/// and text output, and only [`Operation::Chat`] versus [`Operation::Transcribe`] tells them
/// apart. No operation is inferred from a modality list; a model claims one only by declaring it
/// in [`Capabilities::operations`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    /// One conversation turn: prose, tool calls, or both.
    Chat,
    /// Audio into text.
    Transcribe,
    /// Text into synthesised speech.
    Speech,
    /// Images from a prompt or an input image.
    Image,
    /// Documents into vectors.
    Embed,
    /// Answers to a batch of typed questions.
    Decide,
}

impl Operation {
    /// Every operation, in declaration order.
    ///
    /// Exists so a test can iterate the vocabulary instead of repeating it. A hand-written list in
    /// a test silently stops covering the variant someone adds next year; the serde vocabulary test
    /// also asserts the length, so a forgotten entry fails rather than shrinking the loop.
    #[must_use]
    pub fn all() -> &'static [Self] {
        &[
            Self::Chat,
            Self::Transcribe,
            Self::Speech,
            Self::Image,
            Self::Embed,
            Self::Decide,
        ]
    }
}

/// What a model accepts, produces and serves.
///
/// `inputs` and `outputs` are modalities; they say what a call carries and what it produces, not
/// what kind of task it is. `operations` names the call kinds, and the two dimensions are
/// orthogonal: an audio-input chat model and an audio transcription model can share the same
/// `inputs` and `outputs` and be told apart only by `operations`. Nothing is inferred from one to
/// the other.
///
/// Zero is the conservative declaration: `outputs` defaults to text only, while an empty
/// `operations` list claims no operation at all. A model must declare each operation it serves.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Capabilities {
    /// The input modalities it accepts.
    ///
    /// Empty means **unknown**, so nothing is filtered — not "accepts nothing".
    /// A declared list rejects an undeclared part before any provider I/O.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<PartKind>,
    /// The output kinds it produces. Empty means text only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<Output>,
    /// The call kinds it serves.
    ///
    /// Empty means **none**: no operation is inferred from `inputs`, `outputs` or
    /// `embedding_dimensions`. A model claims an operation only by listing it here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<Operation>,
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

    /// Whether it serves one call kind.
    ///
    /// Reads the declared list only: an empty list serves none, and no operation is inferred from
    /// `inputs`, `outputs` or `embedding_dimensions`.
    #[must_use]
    pub fn supports(&self, operation: Operation) -> bool {
        self.operations.contains(&operation)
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
/// `capabilities` keeps the two dimensions apart: `inputs` and `outputs` name modalities, while
/// `operations` names the call kinds the model serves. They are orthogonal, so an audio-input chat
/// model and a transcription model can share the same modalities and differ only by [`Operation`];
/// nothing is inferred from the modality lists.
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
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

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
    fn an_empty_operation_list_supports_no_operation() {
        // A silent declaration serves none, and audio input plus text output does not imply
        // transcription: both lists stay empty unless the deployment declares an operation.
        let audio_text = Capabilities {
            inputs: vec![PartKind::Audio, PartKind::Text],
            outputs: vec![Output::Text],
            ..Capabilities::default()
        };
        for capabilities in [Capabilities::default(), audio_text] {
            for operation in Operation::all() {
                assert!(
                    !capabilities.supports(*operation),
                    "{operation:?} must be declared, not inferred from the modalities"
                );
            }
        }
    }

    #[test]
    fn an_audio_input_chat_model_and_a_transcription_model_differ_by_operation() {
        let chat = Capabilities {
            inputs: vec![PartKind::Audio, PartKind::Text],
            outputs: vec![Output::Text],
            operations: vec![Operation::Chat],
            ..Capabilities::default()
        };
        let transcribe = Capabilities {
            inputs: vec![PartKind::Audio, PartKind::Text],
            outputs: vec![Output::Text],
            operations: vec![Operation::Transcribe],
            ..Capabilities::default()
        };
        assert_eq!(chat.inputs, transcribe.inputs);
        assert_eq!(chat.outputs, transcribe.outputs);
        assert_eq!(chat.effective_outputs(), transcribe.effective_outputs());

        assert!(chat.supports(Operation::Chat));
        assert!(!chat.supports(Operation::Transcribe));
        assert!(transcribe.supports(Operation::Transcribe));
        assert!(!transcribe.supports(Operation::Chat));
    }

    #[test]
    fn a_model_may_declare_several_operations() {
        let capabilities = Capabilities {
            operations: vec![Operation::Chat, Operation::Transcribe],
            ..Capabilities::default()
        };
        assert!(capabilities.supports(Operation::Chat));
        assert!(capabilities.supports(Operation::Transcribe));
        assert!(!capabilities.supports(Operation::Speech));
    }

    #[test]
    fn every_operation_has_a_stable_snake_case_name_and_round_trips() {
        let expected = [
            (Operation::Chat, "chat"),
            (Operation::Transcribe, "transcribe"),
            (Operation::Speech, "speech"),
            (Operation::Image, "image"),
            (Operation::Embed, "embed"),
            (Operation::Decide, "decide"),
        ];
        assert_eq!(
            Operation::all().len(),
            expected.len(),
            "a variant was added without listing it"
        );

        let mut seen = Vec::new();
        for (operation, name) in expected {
            assert!(!seen.contains(&operation), "{operation:?} listed twice");
            seen.push(operation);
            assert!(
                Operation::all().contains(&operation),
                "{operation:?} is missing from Operation::all()"
            );

            let json = serde_json::to_string(&operation).unwrap();
            assert_eq!(
                json,
                format!("\"{name}\""),
                "{operation:?} changed its wire name"
            );
            let decoded: Operation = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, operation, "{operation:?} did not round-trip");
        }
        assert_eq!(seen.len(), Operation::all().len());
    }

    #[test]
    fn operations_serialize_with_the_capability_set() {
        let capabilities = Capabilities {
            operations: vec![Operation::Chat, Operation::Transcribe],
            ..Capabilities::default()
        };
        let json = serde_json::to_string(&capabilities).unwrap();
        assert!(
            json.contains(r#""operations":["chat","transcribe"]"#),
            "{json}"
        );
        let decoded: Capabilities = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, capabilities);

        let empty = serde_json::to_string(&Capabilities::default()).unwrap();
        assert!(
            !empty.contains("operations"),
            "empty operations must be omitted: {empty}"
        );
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
