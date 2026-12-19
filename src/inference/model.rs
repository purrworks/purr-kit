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

/// What a model is asked to do, as distinct from the content shapes a call carries.
///
/// `inputs` and `outputs` are [`PartKind`] lists; an operation names the task. They are
/// orthogonal: an audio-input chat model and a transcription model can both declare audio input
/// and text output, and only [`Operation::Chat`] versus [`Operation::Transcribe`] tells them
/// apart. No operation is inferred from a content-shape list; a model claims one only by declaring
/// it in [`Capabilities::operations`].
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
    /// Video from a prompt or an input video.
    Video,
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
            Self::Video,
            Self::Embed,
            Self::Decide,
        ]
    }

    /// The output shape this generation operation produces, or `None` for embedding and decision.
    pub(crate) const fn output_kind(self) -> Option<PartKind> {
        match self {
            Self::Chat | Self::Transcribe => Some(PartKind::Text),
            Self::Speech => Some(PartKind::Audio),
            Self::Image => Some(PartKind::Image),
            Self::Video => Some(PartKind::Video),
            Self::Embed | Self::Decide => None,
        }
    }
}

/// What a model accepts, produces and serves.
///
/// `inputs` and `outputs` are content shapes ([`PartKind`]); they say what a call carries and
/// what it produces, not what kind of task it is. `operations` names the call kinds, and the two
/// dimensions are orthogonal: an audio-input chat model and an audio transcription model can
/// share the same `inputs` and `outputs` and be told apart only by `operations`. Nothing is
/// inferred from one to the other.
///
/// An empty list is the conservative declaration: `outputs` declares no output shape (not even
/// `Text`), and `operations` claims no operation. A model must declare each output kind and
/// operation it serves.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Capabilities {
    /// The input content kinds it accepts.
    ///
    /// Empty means **unknown**, so nothing is filtered — not "accepts nothing".
    /// A declared list rejects an undeclared part before any provider I/O.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<PartKind>,
    /// The output content kinds it produces.
    ///
    /// Empty means **none declared**: no output kind is implied, not even `Text`. A model that can
    /// call tools lists [`PartKind::ToolCall`] here as a declaration-only capability; it describes
    /// content an assistant turn can carry, not a shape a [`ModelRequest::output`] can request.
    ///
    /// [`ModelRequest::output`]: crate::inference::ModelRequest::output
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<PartKind>,
    /// The call kinds it serves.
    ///
    /// Empty means **none**: no operation is inferred from `inputs`, `outputs` or
    /// `embedding_dimensions`. A model claims an operation only by listing it here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<Operation>,
    /// Default vector width.
    ///
    /// A declared width declares neither an output kind nor an operation: list them in `outputs`
    /// and `operations`. `Some(0)` is not a width: it is ignored rather than implying a zero-length
    /// embedding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_dimensions: Option<u32>,
    /// Whether the provider offers its own web search.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hosted_web_search: bool,
}

impl Capabilities {
    /// The declared output kinds, deduplicated in declaration order.
    ///
    /// Reads `outputs` only: an empty list produces an empty list, and neither `Text` nor an
    /// embedding kind is inferred from it or from `embedding_dimensions`.
    #[must_use]
    pub fn effective_outputs(&self) -> Vec<PartKind> {
        let mut out: Vec<PartKind> = Vec::with_capacity(self.outputs.len());
        for output in &self.outputs {
            if !out.contains(output) {
                out.push(*output);
            }
        }
        out
    }

    /// Whether it declares one output content kind.
    ///
    /// Reads the declared `outputs` only: an empty list declares none. A duplicate in the list says
    /// nothing extra about membership, so this checks the list directly rather than allocating its
    /// deduplicated form for a single lookup.
    #[must_use]
    pub fn can(&self, kind: PartKind) -> bool {
        self.outputs.contains(&kind)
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
    ///
    /// The router installs this ceiling on a routed conversation (`Operation::Chat`) request when the
    /// caller left `ModelRequest.max_output_tokens` unset, and checks returned usage against it.
    /// Operations whose request shapes carry no token ceiling (image, speech, transcription) do not
    /// receive an injected value.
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

/// The caller's pre-dispatch assertion about the size of a request.
///
/// A driver ignores it; the router reads it only when a target declares the corresponding
/// [`Limits`] field. The crate neither counts tokens nor resolves or downloads URLs to measure
/// bytes; these values are caller assertions. `None` means unmeasured, never zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestMeasurement {
    /// The caller's token count for the selected model's tokenizer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u64>,
    /// The largest single binary input, in bytes, after resolving URLs.
    ///
    /// Not the total of all binary inputs. `None` means unmeasured, never zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_input_bytes: Option<u64>,
}

/// Everything a deployment declares about one model.
///
/// `capabilities` keeps the two dimensions apart: `inputs` and `outputs` name content shapes
/// ([`PartKind`]), while `operations` names the call kinds the model serves. They are orthogonal,
/// so an audio-input chat model and a transcription model can share the same shapes and differ only
/// by [`Operation`]; nothing is inferred from the shape lists.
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
    fn an_empty_output_declaration_declares_no_output() {
        let capabilities = Capabilities::default();
        assert!(capabilities.effective_outputs().is_empty());
        assert!(!capabilities.can(PartKind::Text));
        assert!(!capabilities.can(PartKind::Image));
        assert!(!capabilities.can(PartKind::ToolCall));
    }

    #[test]
    fn a_declared_output_list_is_deduplicated_in_declaration_order() {
        let capabilities = Capabilities {
            outputs: vec![
                PartKind::Image,
                PartKind::Text,
                PartKind::Image,
                PartKind::ToolCall,
            ],
            ..Capabilities::default()
        };
        assert_eq!(
            capabilities.effective_outputs(),
            vec![PartKind::Image, PartKind::Text, PartKind::ToolCall]
        );
        assert!(capabilities.can(PartKind::Image));
        assert!(capabilities.can(PartKind::Text));
        assert!(capabilities.can(PartKind::ToolCall));
        assert!(!capabilities.can(PartKind::Audio));
    }

    #[test]
    fn output_membership_ignores_duplicates_and_undeclared_kinds() {
        let capabilities = Capabilities {
            outputs: vec![PartKind::Text, PartKind::Text, PartKind::Image],
            ..Capabilities::default()
        };
        assert!(capabilities.can(PartKind::Text));
        assert!(capabilities.can(PartKind::Image));
        assert!(!capabilities.can(PartKind::Audio));
        assert!(!capabilities.can(PartKind::ToolCall));

        let empty = Capabilities {
            outputs: Vec::new(),
            ..Capabilities::default()
        };
        for kind in PartKind::all() {
            assert!(!empty.can(*kind), "{kind:?} must stay undeclared");
        }
    }

    #[test]
    fn an_embedding_width_declares_no_output_or_operation() {
        for width in [Some(1024), Some(0)] {
            let capabilities = Capabilities {
                embedding_dimensions: width,
                ..Capabilities::default()
            };
            assert!(
                capabilities.effective_outputs().is_empty(),
                "a width must not infer an output kind: {width:?}"
            );
            assert!(!capabilities.can(PartKind::Text));
            assert!(!capabilities.can(PartKind::Image));
            assert!(!capabilities.supports(Operation::Embed));
        }
    }

    #[test]
    fn a_declared_operation_does_not_declare_an_output() {
        let capabilities = Capabilities {
            operations: vec![Operation::Chat, Operation::Embed],
            ..Capabilities::default()
        };
        assert!(capabilities.effective_outputs().is_empty());
        assert!(!capabilities.can(PartKind::Text));
        assert!(capabilities.supports(Operation::Chat));
        assert!(capabilities.supports(Operation::Embed));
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
            outputs: vec![PartKind::Text],
            ..Capabilities::default()
        };
        for capabilities in [Capabilities::default(), audio_text] {
            for operation in Operation::all() {
                assert!(
                    !capabilities.supports(*operation),
                    "{operation:?} must be declared, not inferred from the content shapes"
                );
            }
        }
    }

    #[test]
    fn an_audio_input_chat_model_and_a_transcription_model_differ_by_operation() {
        let chat = Capabilities {
            inputs: vec![PartKind::Audio, PartKind::Text],
            outputs: vec![PartKind::Text],
            operations: vec![Operation::Chat],
            ..Capabilities::default()
        };
        let transcribe = Capabilities {
            inputs: vec![PartKind::Audio, PartKind::Text],
            outputs: vec![PartKind::Text],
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
            (Operation::Video, "video"),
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
    fn outputs_serialize_as_part_kind_names() {
        let capabilities = Capabilities {
            outputs: vec![PartKind::Text, PartKind::Image],
            ..Capabilities::default()
        };
        let json = serde_json::to_string(&capabilities).unwrap();
        assert!(json.contains(r#""outputs":["text","image"]"#), "{json}");
        let decoded: Capabilities = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, capabilities);

        let empty = serde_json::to_string(&Capabilities::default()).unwrap();
        assert!(
            !empty.contains("outputs"),
            "empty outputs must be omitted: {empty}"
        );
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
    fn an_unmeasured_request_round_trips_without_becoming_zero() {
        let measurement = RequestMeasurement::default();
        assert_eq!(measurement.input_tokens, None);
        assert_eq!(measurement.max_input_bytes, None);
        let json = serde_json::to_string(&measurement).unwrap();
        assert_eq!(json, "{}");
        let decoded: RequestMeasurement = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, measurement);

        let partial: RequestMeasurement = serde_json::from_str(r#"{"input_tokens":120}"#).unwrap();
        assert_eq!(partial.input_tokens, Some(120));
        assert_eq!(partial.max_input_bytes, None);

        let measured = RequestMeasurement {
            input_tokens: Some(120),
            max_input_bytes: Some(4096),
        };
        let json = serde_json::to_string(&measured).unwrap();
        assert_eq!(json, r#"{"input_tokens":120,"max_input_bytes":4096}"#);
        let decoded: RequestMeasurement = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, measured);
    }

    #[test]
    fn requests_start_unmeasured() {
        use crate::inference::{DecisionRequest, EmbedRequest, ModelRequest};

        assert_eq!(
            ModelRequest::default().measurement,
            RequestMeasurement::default()
        );
        assert_eq!(
            EmbedRequest::default().measurement,
            RequestMeasurement::default()
        );
        assert_eq!(
            DecisionRequest::default().measurement,
            RequestMeasurement::default()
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
