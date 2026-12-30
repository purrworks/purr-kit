//! A transcript while it arrives.
//!
//! Text fragments become `Text` events and the final message; language, emotion and unmodeled
//! annotations are collected onto the final text part's transcript with no data part event. A
//! usage-only frame updates the account without ending the stream; a frame with a finish reason
//! does.

use std::collections::VecDeque;

use serde_json::Value;

use super::response::{self, TranscriptionParts};
use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::frames::StreamAssembler;
use crate::inference::{GenerateResponse, ModelRef, StreamEvent};

/// Frames in, text events out, and the answer a terminal frame settles.
#[derive(Debug)]
pub(crate) struct Assembler {
    vendor: String,
    requested: ModelRef,
    request_id: Option<String>,
    model: Option<String>,
    parts: TranscriptionParts,
    pending: VecDeque<StreamEvent>,
    answer: Option<Result<GenerateResponse>>,
    failure: Option<Error>,
    started: bool,
}

impl Assembler {
    /// One per transcription call.
    pub(crate) fn new(
        vendor: impl Into<String>,
        requested: ModelRef,
        request_id: Option<String>,
    ) -> Self {
        Self {
            vendor: vendor.into(),
            requested,
            request_id,
            model: None,
            parts: TranscriptionParts::default(),
            pending: VecDeque::new(),
            answer: None,
            failure: None,
            started: false,
        }
    }

    /// Feed one `data:` payload.
    pub(crate) fn apply(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        match self.feed(data) {
            Ok(event) => Ok(event),
            Err(error) => Err(self.remember(error)),
        }
    }

    /// The next event this assembler already produced.
    pub(crate) fn drain(&mut self) -> Option<Result<StreamEvent>> {
        self.pending.pop_front().map(Ok)
    }

    /// Whether the answer is settled.
    pub(crate) fn settled(&self) -> bool {
        self.answer.is_some() || self.failure.is_some()
    }

    /// `[DONE]` ends a transcript even when the last frame named no finish reason.
    pub(crate) fn done(&mut self) -> Result<()> {
        if !self.settled()
            && let Err(error) = self.settle(&Value::Null)
        {
            return Err(self.remember(error));
        }
        Ok(())
    }

    /// The answer, once the stream is done.
    pub(crate) fn result(self) -> Result<GenerateResponse> {
        if let Some(answer) = self.answer {
            return answer;
        }
        if let Some(error) = self.failure {
            return Err(error);
        }
        Err(Error::new(
            ErrorKind::Truncated,
            "the transcription stream ended before its answer",
        )
        .at("stream"))
    }

    fn feed(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        let frame: Value = serde_json::from_str(data).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("a transcription stream frame is not JSON: {error}"),
            )
            .at("event")
        })?;
        if let Some(error) = super::super::error::body_error(&frame) {
            return Err(error);
        }
        if self.answer.is_some() {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a transcription frame arrived after the terminal frame",
            )
            .at("event"));
        }
        if let Some(id) = frame["request_id"].as_str() {
            self.request_id = Some(id.to_owned());
        }
        if let Some(model) = frame["model"].as_str() {
            self.model = Some(model.to_owned());
        }
        if !self.started {
            self.started = true;
            self.pending.push_back(StreamEvent::Start {
                request_id: self.request_id.clone(),
                response_id: None,
            });
        }
        if frame.get("usage").is_some_and(|usage| !usage.is_null()) {
            self.parts.usage = frame["usage"].clone();
        }
        let choices = frame["output"]["choices"].as_array();
        let Some(choices) = choices else {
            if frame["usage"].is_null() {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a transcription frame carries neither output.choices nor usage",
                )
                .at("event"));
            }
            response::output_parts(&frame["output"], &mut self.parts)?;
            self.pending.push_back(StreamEvent::Usage {
                usage: response::usage(&self.parts.usage)?,
            });
            return Ok(self.pending.pop_front());
        };
        if choices.is_empty() {
            if frame["usage"].is_null() {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a transcription frame carries no choice and no usage",
                )
                .at("output.choices"));
            }
            response::output_parts(&frame["output"], &mut self.parts)?;
            self.pending.push_back(StreamEvent::Usage {
                usage: response::usage(&self.parts.usage)?,
            });
            return Ok(self.pending.pop_front());
        }
        if choices.len() > 1 {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a streaming transcription carries more than one choice",
            )
            .at("output.choices"));
        }
        let choice = &choices[0];
        let finishes = match choice.get("finish_reason") {
            // This wire spells "still generating" as JSON null on some frames, as the string `"null"`
            // on others, and as an empty string on some transcription frames. None is a finish.
            None | Some(Value::Null) => false,
            Some(Value::String(reason)) if reason.is_empty() || reason == "null" => false,
            Some(Value::String(_)) => true,
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a finish_reason is not a string or null",
                )
                .at("output.choices[0].finish_reason"));
            }
        };
        match choice.get("message") {
            Some(message) if message.is_object() => {
                let before = self.parts.text.len();
                response::message_parts(message, &mut self.parts)?;
                if self.parts.text.len() > before {
                    let text = self.parts.text[before..].to_owned();
                    self.pending.push_back(StreamEvent::Text { index: 0, text });
                }
            }
            // A terminal frame may carry only its finish reason; every other frame that does not
            // carry an object is malformed rather than an empty increment.
            Some(Value::Null) | None if finishes => {}
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a transcription stream frame's message is not an object",
                )
                .at("output.choices[0].message"));
            }
            None => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a transcription stream frame carries no message object",
                )
                .at("output.choices[0].message"));
            }
        }
        response::output_parts(&frame["output"], &mut self.parts)?;
        if finishes {
            self.settle(choice)?;
        }
        Ok(self.pending.pop_front())
    }

    /// Build the answer once a terminal choice arrives.
    fn settle(&mut self, choice: &Value) -> Result<()> {
        if self.answer.is_some() {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the transcription stream carried two terminal frames",
            )
            .at("output.choices[0].finish_reason"));
        }
        let finish = response::finish_reason(&choice["finish_reason"])?;
        let has_text = !self.parts.text.is_empty();
        let parts = std::mem::take(&mut self.parts);
        let answer = response::assemble(
            parts,
            finish,
            &self.vendor,
            &self.requested,
            self.request_id.clone(),
            self.model.as_deref(),
        )?;
        if has_text {
            self.pending.push_back(StreamEvent::PartEnd { index: 0 });
        }
        let finish = answer.finish;
        self.answer = Some(Ok(answer));
        self.pending.push_back(StreamEvent::End { finish });
        Ok(())
    }

    fn remember(&mut self, error: Error) -> Error {
        if self.failure.is_none() {
            self.failure = Some(error.clone());
        }
        error
    }
}

impl StreamAssembler for Assembler {
    fn apply(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        Assembler::apply(self, data)
    }

    fn drain(&mut self) -> Option<Result<StreamEvent>> {
        Assembler::drain(self)
    }

    fn done(&mut self) -> Result<()> {
        Assembler::done(self)
    }

    fn settled(&self) -> bool {
        Assembler::settled(self)
    }

    fn result(self: Box<Self>) -> Result<GenerateResponse> {
        (*self).result()
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use serde_json::json;

    use super::*;
    use crate::inference::{FinishReason, WorkKind};
    use crate::message::Part;

    fn requested() -> ModelRef {
        ModelRef::new("dashscope/qwen3-asr-flash").unwrap()
    }

    fn assembler() -> Assembler {
        Assembler::new("dashscope", requested(), Some("req-1".to_owned()))
    }

    fn frame(value: Value) -> String {
        value.to_string()
    }

    /// Append the event `apply` returned and everything queued behind it.
    fn push_events(
        assembler: &mut Assembler,
        event: Option<StreamEvent>,
        events: &mut Vec<StreamEvent>,
    ) {
        events.extend(event);
        while let Some(event) = assembler.drain() {
            events.push(event.unwrap());
        }
    }

    #[test]
    fn text_fragments_and_annotations_become_one_answer_with_usage() {
        let mut assembler = assembler();
        let first = frame(json!({
            "output": {"choices": [{
                "finish_reason": null,
                "message": {"content": [{"text": "hel"}]}
            }]}
        }));
        let event = assembler.apply(&first).unwrap().unwrap();
        assert!(matches!(event, StreamEvent::Start { .. }));
        let text = assembler.drain().unwrap().unwrap();
        assert!(matches!(text, StreamEvent::Text { ref text, .. } if text == "hel"));

        let second = frame(json!({
            "output": {"choices": [{
                "finish_reason": null,
                "message": {
                    "content": [{
                        "text": "lo",
                        "annotations": [{
                            "language": "en",
                            "type": "audio_info",
                            "emotion": "neutral"
                        }]
                    }]
                }
            }]}
        }));
        let event = assembler.apply(&second).unwrap().unwrap();
        assert!(matches!(event, StreamEvent::Text { ref text, .. } if text == "lo"));

        let terminal = frame(json!({
            "output": {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]},
            "usage": {"seconds": 0.5}
        }));
        let event = assembler.apply(&terminal).unwrap().unwrap();
        assert_eq!(
            event,
            StreamEvent::PartEnd { index: 0 },
            "the streamed text closes first"
        );
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        assert!(
            assembler.drain().is_none(),
            "no data part events are emitted after the text"
        );
        let answer = assembler.result().unwrap();
        assert_eq!(answer.message.content.as_text(), "hello");
        assert!(
            !answer
                .message
                .content
                .0
                .iter()
                .any(|part| matches!(part, Part::Data { .. })),
            "metadata lives on the text part's transcript"
        );
        assert_eq!(answer.message.content.0.len(), 1);
        let Part::Text {
            text, transcript, ..
        } = &answer.message.content.0[0]
        else {
            panic!("{:?}", answer.message.content.0[0]);
        };
        assert_eq!(text, "hello");
        let transcript = transcript.as_ref().unwrap();
        assert_eq!(transcript.language.as_deref(), Some("en"));
        assert_eq!(transcript.emotion.as_deref(), Some("neutral"));
        assert!(transcript.additional_annotations.is_empty());
        assert_eq!(
            answer
                .outcome
                .usage
                .work
                .get(&WorkKind::AudioDurationMillis),
            Some(&500)
        );
    }

    #[test]
    fn a_usage_only_frame_does_not_end_the_stream() {
        let mut assembler = assembler();
        let usage = frame(json!({"output": {"choices": []}, "usage": {"seconds": 1.0}}));
        let event = assembler.apply(&usage).unwrap().unwrap();
        assert!(matches!(event, StreamEvent::Start { .. }));
        let event = assembler.drain().unwrap().unwrap();
        assert!(matches!(event, StreamEvent::Usage { .. }));
        assert!(!assembler.settled());
    }

    #[test]
    fn the_done_marker_settles_the_transcript_that_arrived() {
        let mut assembler = assembler();
        assembler
            .apply(&frame(json!({
                "output": {"choices": [{"finish_reason": null, "message": {"content": "hi"}}]}
            })))
            .unwrap();
        assembler.done().unwrap();
        assert!(assembler.settled());
        assert_eq!(assembler.result().unwrap().message.content.as_text(), "hi");
    }

    #[test]
    fn a_stream_without_a_terminal_frame_is_truncated() {
        let mut assembler = assembler();
        let mut events = Vec::new();
        let event = assembler
            .apply(&frame(json!({
                "output": {"choices": [{"finish_reason": null, "message": {"content": "hi"}}]}
            })))
            .unwrap();
        push_events(&mut assembler, event, &mut events);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, StreamEvent::PartEnd { .. })),
            "a truncated stream emits no PartEnd: {events:?}"
        );
        assert_eq!(assembler.result().unwrap_err().kind, ErrorKind::Truncated);
    }

    #[test]
    fn a_text_only_transcript_closes_its_part_before_end() {
        let mut assembler = assembler();
        let mut events = Vec::new();
        for data in [
            frame(json!({
                "output": {"choices": [{"finish_reason": null, "message": {"content": "hel"}}]}
            })),
            frame(json!({
                "output": {"choices": [{"finish_reason": null, "message": {"content": "lo"}}]}
            })),
            frame(json!({
                "output": {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]},
                "usage": {"seconds": 0.5}
            })),
        ] {
            let event = assembler.apply(&data).unwrap();
            push_events(&mut assembler, event, &mut events);
        }
        let part_ends: Vec<u32> = events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::PartEnd { index } => Some(*index),
                _ => None,
            })
            .collect();
        assert_eq!(part_ends, vec![0], "{events:?}");
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, StreamEvent::Part { .. })),
            "text arrived as increments, not a whole Part: {events:?}"
        );
        assert!(matches!(
            events.last(),
            Some(StreamEvent::End {
                finish: FinishReason::Stop
            })
        ));
    }

    #[test]
    fn a_metadata_only_transcript_emits_no_part_events() {
        let mut assembler = assembler();
        let mut events = Vec::new();
        let event = assembler
            .apply(&frame(json!({
                "output": {"choices": [{
                    "finish_reason": "stop",
                    "message": {"annotations": [{"text": "hi"}]}
                }]},
                "usage": {"seconds": 1.0}
            })))
            .unwrap();
        push_events(&mut assembler, event, &mut events);
        assert_eq!(events.len(), 2, "Start and End only: {events:?}");
        assert!(matches!(events[0], StreamEvent::Start { .. }));
        assert!(matches!(events[1], StreamEvent::End { .. }));
        assert!(
            !events.iter().any(|event| matches!(
                event,
                StreamEvent::Part { .. } | StreamEvent::PartEnd { .. }
            )),
            "no data part event is emitted for metadata alone: {events:?}"
        );
        let answer = assembler.result().unwrap();
        assert_eq!(answer.message.content.0.len(), 1);
        let Part::Text {
            text, transcript, ..
        } = &answer.message.content.0[0]
        else {
            panic!("{:?}", answer.message.content.0[0]);
        };
        assert_eq!(text, "");
        let transcript = transcript.as_ref().unwrap();
        assert_eq!(
            transcript.additional_annotations,
            vec![json!({"text": "hi"})]
        );
        assert!(transcript.language.is_none());
        assert!(transcript.emotion.is_none());
    }

    #[test]
    fn a_streamed_transcript_matches_the_whole_answer() {
        let annotations = json!([
            {"type": "audio_info", "language": "en", "emotion": "neutral"},
            {"type": "prosody", "value": 1},
            {"note": "missing type"},
            {"type": "audio_info", "language": "ja", "emotion": "sad"},
            {"type": "prosody", "value": 2}
        ]);
        let whole_body = json!({
            "output": {
                "language": "zh",
                "emotion": "happy",
                "annotations": annotations,
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": [{"text": "hel"}, {"text": "lo"}]}
                }]
            },
            "usage": {"seconds": 1.25, "input_tokens": 4, "output_tokens": 2}
        });
        let whole = response::parse(
            &whole_body,
            "dashscope",
            &requested(),
            Some("req-1".to_owned()),
        )
        .unwrap();

        let mut assembler = assembler();
        let mut events = Vec::new();
        for data in [
            frame(json!({
                "output": {
                    "language": "zh",
                    "emotion": "happy",
                    "annotations": annotations,
                    "choices": [{
                        "finish_reason": null,
                        "message": {"content": [{"text": "hel"}]}
                    }]
                }
            })),
            frame(json!({
                "output": {
                    "language": "zh",
                    "emotion": "happy",
                    "annotations": annotations,
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {"content": [{"text": "lo"}]}
                    }]
                },
                "usage": {"seconds": 1.25, "input_tokens": 4, "output_tokens": 2}
            })),
        ] {
            let event = assembler.apply(&data).unwrap();
            push_events(&mut assembler, event, &mut events);
        }
        let streamed = assembler.result().unwrap();
        assert_eq!(
            streamed, whole,
            "the whole and streamed paths produce the same transcript"
        );
        let deltas: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::Text { index, text } => {
                    assert_eq!(*index, 0);
                    Some(text.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(deltas, ["hel", "lo"], "text deltas are unchanged");
        let Part::Text {
            text, transcript, ..
        } = &streamed.message.content.0[0]
        else {
            panic!("{:?}", streamed.message.content.0[0]);
        };
        assert_eq!(text, "hello");
        let transcript = transcript.as_ref().unwrap();
        assert_eq!(transcript.language.as_deref(), Some("zh"));
        assert_eq!(transcript.emotion.as_deref(), Some("happy"));
        assert_eq!(
            transcript.additional_annotations,
            vec![
                json!({"type": "prosody", "value": 1}),
                json!({"note": "missing type"}),
                json!({"type": "prosody", "value": 2}),
            ]
        );
    }

    #[test]
    fn output_metadata_on_a_usage_only_frame_is_accumulated_once() {
        let mut assembler = assembler();
        let mut events = Vec::new();
        for data in [
            frame(json!({
                "output": {
                    "choices": [],
                    "language": "zh",
                    "emotion": "happy",
                    "annotations": [{"type": "prosody", "value": 1}]
                },
                "usage": {"seconds": 0.25}
            })),
            frame(json!({
                "output": {"choices": [{
                    "finish_reason": "stop",
                    "message": {"content": [{"text": "hi"}]}
                }]},
                "usage": {"seconds": 0.5}
            })),
        ] {
            let event = assembler.apply(&data).unwrap();
            push_events(&mut assembler, event, &mut events);
        }
        let answer = assembler.result().unwrap();
        let Part::Text {
            text, transcript, ..
        } = &answer.message.content.0[0]
        else {
            panic!("{:?}", answer.message.content.0[0]);
        };
        assert_eq!(text, "hi");
        let transcript = transcript.as_ref().unwrap();
        assert_eq!(transcript.language.as_deref(), Some("zh"));
        assert_eq!(transcript.emotion.as_deref(), Some("happy"));
        assert_eq!(
            transcript.additional_annotations,
            vec![json!({"type": "prosody", "value": 1})]
        );
    }

    #[test]
    fn a_non_string_output_language_or_emotion_is_unusable_at_its_coordinate() {
        for (key, value) in [("language", json!(5)), ("emotion", json!([]))] {
            let mut output = json!({
                "choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]
            });
            output[key] = value;
            let data = frame(json!({
                "output": output,
                "usage": {"seconds": 0.5}
            }));
            let mut assembler = assembler();
            let error = assembler.apply(&data).unwrap_err();
            let expected = format!("output.{key}");
            assert_eq!(error.kind, ErrorKind::Unusable);
            assert_eq!(error.field.as_deref(), Some(expected.as_str()));
            assert_eq!(assembler.result().unwrap_err().kind, ErrorKind::Unusable);
        }
    }

    #[test]
    fn a_non_object_annotation_is_refused_with_its_coordinate() {
        let mut assembler = assembler();
        let error = assembler
            .apply(&frame(json!({
                "output": {"choices": [{
                    "finish_reason": null,
                    "message": {
                        "content": [{"text": "hi"}],
                        "annotations": ["not an object"]
                    }
                }]}
            })))
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(
            error.field.as_deref(),
            Some("output.choices[0].message.annotations[0]")
        );
        assert_eq!(assembler.result().unwrap_err().kind, ErrorKind::Unusable);
    }

    #[test]
    fn a_null_or_empty_finish_reason_is_still_generating() {
        let mut assembler = assembler();
        let first = frame(json!({
            "output": {"choices": [{
                "finish_reason": "null",
                "message": {"content": [{"text": "he"}]}
            }]}
        }));
        let event = assembler.apply(&first).unwrap().unwrap();
        assert!(matches!(event, StreamEvent::Start { .. }));
        let text = assembler.drain().unwrap().unwrap();
        assert!(matches!(text, StreamEvent::Text { ref text, .. } if text == "he"));
        assert!(
            !assembler.settled(),
            "the string null is still generating: {assembler:?}"
        );

        let second = frame(json!({
            "output": {"choices": [{
                "finish_reason": "",
                "message": {"content": [{"text": "llo"}]}
            }]}
        }));
        let event = assembler.apply(&second).unwrap().unwrap();
        assert!(matches!(event, StreamEvent::Text { ref text, .. } if text == "llo"));
        assert!(
            !assembler.settled(),
            "an empty finish reason is not a finish"
        );

        let terminal = frame(json!({
            "output": {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]},
            "usage": {"seconds": 0.5}
        }));
        assembler.apply(&terminal).unwrap();
        assert!(assembler.settled());
        let answer = assembler.result().unwrap();
        assert_eq!(answer.message.content.as_text(), "hello");
        assert_eq!(answer.finish, FinishReason::Stop);
    }

    #[test]
    fn a_non_object_message_is_refused_rather_than_skipped() {
        let mut non_terminal = assembler();
        let bad = frame(json!({
            "output": {"choices": [{
                "finish_reason": null,
                "message": "not an object"
            }]}
        }));
        let error = non_terminal.apply(&bad).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output.choices[0].message"));
        assert_eq!(non_terminal.result().unwrap_err().kind, ErrorKind::Unusable);

        let mut terminal = assembler();
        let terminal_bad = frame(json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": ["not", "an", "object"]
            }]}
        }));
        let error = terminal.apply(&terminal_bad).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output.choices[0].message"));
        assert_eq!(terminal.result().unwrap_err().kind, ErrorKind::Unusable);
    }

    #[test]
    fn a_missing_message_is_tolerated_only_on_a_terminal_frame() {
        let mut terminal = assembler();
        terminal
            .apply(&frame(json!({
                "output": {"choices": [{"finish_reason": null, "message": {"content": "hi"}}]}
            })))
            .unwrap();
        terminal
            .apply(&frame(json!({
                "output": {"choices": [{"finish_reason": "stop"}]},
                "usage": {"seconds": 0.5}
            })))
            .unwrap();
        assert!(terminal.settled());
        assert_eq!(terminal.result().unwrap().message.content.as_text(), "hi");

        let mut missing = assembler();
        let error = missing
            .apply(&frame(json!({
                "output": {"choices": [{"finish_reason": null}]}
            })))
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output.choices[0].message"));
        assert_eq!(missing.result().unwrap_err().kind, ErrorKind::Unusable);

        let mut null = assembler();
        let error = null
            .apply(&frame(json!({
                "output": {"choices": [{"finish_reason": null, "message": null}]}
            })))
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output.choices[0].message"));
    }

    #[test]
    fn a_terminal_null_message_settles_the_text_that_arrived() {
        let mut terminal = assembler();
        terminal
            .apply(&frame(json!({
                "output": {"choices": [{"finish_reason": null, "message": {"content": "hi"}}]}
            })))
            .unwrap();
        terminal
            .apply(&frame(json!({
                "output": {"choices": [{"finish_reason": "stop", "message": null}]},
                "usage": {"seconds": 0.5}
            })))
            .unwrap();
        assert!(terminal.settled());
        assert_eq!(terminal.result().unwrap().message.content.as_text(), "hi");
    }

    #[test]
    fn an_error_frame_stops_the_stream() {
        let mut assembler = assembler();
        let error = assembler
            .apply(r#"{"code":"InvalidParameter","message":"bad"}"#)
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(assembler.result().unwrap_err().kind, ErrorKind::Invalid);
    }

    #[test]
    fn a_done_marker_whose_settle_fails_keeps_the_failure_for_result() {
        let mut assembler = assembler();
        let error = assembler.done().unwrap_err();
        assert_ne!(error.kind, ErrorKind::Truncated, "{error:?}");
        assert_eq!(assembler.result().unwrap_err(), error);
    }
}
