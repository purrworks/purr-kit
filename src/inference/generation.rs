use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{FinishReason, ModelRef, Options, RequestMeasurement, Warning};
use super::{Outcome, Usage};
use crate::message::{Content, Message, Part, PartKind, ToolDefinition};

/// One generation call.
///
/// Three `Option`s with meanings that do not overlap, and no second type for "the resolved one".
/// Everything here is the caller's decision; a driver fills in nothing. Which model answers is an
/// argument of the call rather than a field here, so one conversation can be sent to several models.
///
/// Not `Serialize`: `options` is a typed bag, and `Box<dyn Any>` has no wire form. A caller that must
/// persist a request chooses its own representation rather than the crate modelling every request
/// around a value it never reads.
#[derive(Debug, Clone, Default)]
pub struct ModelRequest {
    /// The whole conversation, byte for byte as the caller sent it.
    ///
    /// Shared rather than owned: a fallback chain sends one conversation to several models, and
    /// cloning this request increments a reference count instead of copying every media payload.
    pub messages: Arc<[Message]>,
    /// This call's instructions. Separate from messages: it is a prefix, and where a prefix goes
    /// is a dialect question.
    pub instructions: Option<Arc<Content>>,
    /// The tools to offer.
    ///
    /// Empty means none, which is the default for a model that is asked to write prose. There is no
    /// second "whatever is configured" meaning: purr-kit has no layer between the caller and the driver,
    /// so the caller's list is the list, and `None` here would only be a second way to spell empty.
    pub tools: Arc<[ToolDefinition]>,
    /// What to produce.
    ///
    /// `None` means text. Only the four generation shapes — [`PartKind::Text`], [`PartKind::Image`],
    /// [`PartKind::Audio`] and [`PartKind::Video`] — are admissible, and
    /// [`crate::inference::Provider::generate`] refuses every other `PartKind` before dispatch.
    pub output: Option<PartKind>,
    /// A driver's own options, typed by the driver.
    pub options: Options,
    /// Ceiling on generated tokens. Budget reservation is computed from it.
    pub max_output_tokens: Option<u32>,
    /// The caller's measurement of this request.
    ///
    /// Ignored by drivers; the router uses it only when a target declares the corresponding limit.
    pub measurement: RequestMeasurement,
}

/// One generation call's complete result.
///
/// `model` names the answering model rather than repeating the one that was asked for, because a
/// fallback chain may answer with another: a record built from the request would bill a model that
/// never ran.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateResponse {
    /// Which model actually answered.
    ///
    /// Not the model that was requested: a fallback chain may answer with another one, and a caller
    /// that trusted the request would attribute the spend to a model that never ran. Typed rather
    /// than named in a string, so a caller can compare it with what it asked for. A routed call
    /// requires this to equal the selected target's model reference exactly; a provider alias must
    /// be registered as the canonical model reference the provider returns.
    pub model: ModelRef,
    /// The assistant turn.
    pub message: Message,
    /// Why it stopped.
    pub finish: FinishReason,
    /// The provider's receipt and what the call spent.
    ///
    /// The answering model lives in [`GenerateResponse::model`], not here: a fallback decision
    /// compares it, and an untyped receipt could not be compared. A driver fills in both from one
    /// answer so the two cannot name different models.
    pub outcome: Outcome,
    /// Fields the provider could not honour in full.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
}

impl GenerateResponse {
    /// Check the accounting a reader and a bill will rely on.
    ///
    /// # Errors
    ///
    /// A breakdown that exceeds its total. Under-reporting leaves the rest unattributed;
    /// over-reporting is a contradiction, and a contradiction is rejected where it is produced
    /// rather than where someone finally adds it up.
    pub fn validate(&self) -> crate::error::Result<()> {
        self.outcome.validate()
    }
}

/// One step of a streaming generation.
///
/// One index space for every content variant: the index is a content part's position, so a tool
/// call is a part at its own index rather than a second sequence an assembler must reconcile.
/// [`StreamEvent::PartEnd`] closes each part that was actually streamed at that same index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum StreamEvent {
    /// Opens the stream with what is known before any content arrives.
    Start {
        /// The provider's request id.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
        /// The provider's response id.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        response_id: Option<String>,
    },
    /// Append text to the part at `index`.
    Text {
        /// Which part.
        index: u32,
        /// The fragment.
        text: String,
    },
    /// Append reasoning text, separately from visible text.
    Reasoning {
        /// Which part.
        index: u32,
        /// The fragment.
        text: String,
        /// A provider signature for verbatim replay.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
        /// The provider's id for this block.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Which provider produced it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
    },
    /// Append a fragment of one tool call.
    ToolCall {
        /// Which part.
        index: u32,
        /// The call id, normally on the first fragment.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// The raw tool-name fragment, normally present only on the first fragment. It remains a
        /// string here because a provider may split it; assembly validates the completed name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        /// Another piece of the argument object.
        args: String,
    },
    /// A whole part arrives at `index`, replacing whatever was there.
    Part {
        /// Which part.
        index: u32,
        /// The part.
        part: Part,
    },
    /// Bytes appended to the media part at `index`.
    ///
    /// The first chunk carries the media template. Later chunks need not repeat it. This is
    /// separate from `Part` because append and replace are different operations.
    Chunk {
        /// Which part.
        index: u32,
        /// The bytes.
        bytes: Vec<u8>,
        /// The template, on the first chunk only.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        template: Option<Part>,
    },
    /// Closes the content part at `index`.
    ///
    /// Exactly one `PartEnd` is emitted for each part that was actually streamed, after that part's
    /// last content event and before [`StreamEvent::End`]. A part with no content event of its own
    /// (a whole part or a redacted block) still gets one `PartEnd` when the wire closes it. A stream
    /// that closes several delta-backed parts together at its terminal frame emits their `PartEnd`
    /// events in ascending index order, while a whole part closes immediately after its `Part`
    /// event. A malformed, failed or truncated stream emits no `PartEnd` for a part it could not
    /// finish. For a tool call, `PartEnd` means its arguments were assembled and validated
    /// internally; the full [`crate::message::ToolArguments`] still comes from
    /// [`Stream::result`](crate::inference::Stream::result) rather than from the increments.
    PartEnd {
        /// Which part.
        index: u32,
    },
    /// Interim accounting.
    Usage {
        /// What has been spent so far.
        usage: Usage,
    },
    /// Closes the stream. Always last.
    End {
        /// Why it stopped.
        finish: FinishReason,
    },
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[test]
    fn cloning_a_request_shares_the_conversation_instead_of_copying_it() {
        // A fallback chain sends one conversation to several models, so a clone has to be cheap.
        let request = ModelRequest {
            messages: vec![Message::user("hi")].into(),
            max_output_tokens: Some(100),
            ..ModelRequest::default()
        };
        let copy = request.clone();
        assert_eq!(copy.messages.len(), 1);
        assert_eq!(Arc::strong_count(&request.messages), 2);
    }

    #[test]
    fn a_response_still_has_a_wire_form() {
        // The other half of the trade: requests cannot be serialised because their options are typed,
        // responses can, because nothing in them is opaque.
        let json = serde_json::to_string(&GenerateResponse {
            model: ModelRef::new("openai/gpt-5").unwrap(),
            message: Message::assistant("hi"),
            finish: FinishReason::Stop,
            outcome: Default::default(),
            warnings: Vec::new(),
        });
        assert!(json.is_ok(), "a response still has a wire form");
    }

    #[test]
    fn a_stream_event_has_a_stable_kind_tag() {
        let event = StreamEvent::Text {
            index: 2,
            text: "hello".to_owned(),
        };
        let json = serde_json::to_string(&event).unwrap();
        assert!(json.contains(r#""event":"text""#), "{json}");
        let decoded: StreamEvent = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, event);
    }

    #[test]
    fn a_part_end_event_has_its_own_kind_tag() {
        let event = StreamEvent::PartEnd { index: 1 };
        let json = serde_json::to_string(&event).unwrap();
        assert!(json.contains(r#""event":"part_end""#), "{json}");
        assert!(json.contains(r#""index":1"#), "{json}");
        let decoded: StreamEvent = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, event);
    }
}
