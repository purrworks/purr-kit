//! A speech answer as it arrives.
//!
//! The two dialects share the accumulated answer but not every frame name: sentence events and plain
//! audio frames both reduce to bytes, a container and the requested word timestamps. A URL is kept
//! only if no bytes ever arrive, and a final URL never replaces bytes the caller already received.

use std::collections::VecDeque;

use serde_json::Value;

use super::options::AudioFormat;
use super::response::{self, AudioParts};
use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::frames::StreamAssembler;
use crate::inference::{GenerateResponse, ModelRef, StreamEvent};
use crate::message::{MediaSource, Part};

/// Frames in, audio chunks out, and the answer a terminal frame settles.
#[derive(Debug)]
pub(crate) struct Assembler {
    vendor: String,
    requested: ModelRef,
    request_id: Option<String>,
    model: Option<String>,
    format: Option<String>,
    word_timestamps: bool,
    bytes: Vec<u8>,
    media_type: Option<String>,
    url: Option<String>,
    audio_id: Option<String>,
    data: Vec<Value>,
    usage: Value,
    pending: VecDeque<StreamEvent>,
    answer: Option<Result<GenerateResponse>>,
    failure: Option<Error>,
    started: bool,
    /// Whether a `Chunk` was emitted for the audio part, which is what earns its `PartEnd`.
    chunked: bool,
}

impl Assembler {
    /// One per speech call.
    pub(crate) fn new(
        vendor: impl Into<String>,
        requested: ModelRef,
        request_id: Option<String>,
        format: Option<AudioFormat>,
        word_timestamps: bool,
    ) -> Self {
        Self {
            vendor: vendor.into(),
            requested,
            request_id,
            model: None,
            format: format.map(|format| format.as_str().to_owned()),
            word_timestamps,
            bytes: Vec::new(),
            media_type: None,
            url: None,
            audio_id: None,
            data: Vec::new(),
            usage: Value::Null,
            pending: VecDeque::new(),
            answer: None,
            failure: None,
            started: false,
            chunked: false,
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

    /// `[DONE]` is an end marker for this surface; settle with whatever audio arrived.
    pub(crate) fn done(&mut self) -> Result<()> {
        if !self.settled()
            && let Err(error) = self.settle()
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
            "the speech stream ended before its answer",
        )
        .at("stream"))
    }

    fn feed(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        let frame: Value = serde_json::from_str(data).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("a speech stream frame is not JSON: {error}"),
            )
            .at("event")
        })?;
        if let Some(error) = super::super::error::body_error(&frame) {
            return Err(error);
        }
        if self.answer.is_some() {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a speech frame arrived after the terminal frame",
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
        let has_usage = frame.get("usage").is_some_and(|usage| !usage.is_null());
        if has_usage {
            self.usage = frame["usage"].clone();
        }

        let output = &frame["output"];
        let output_type = output["type"].as_str();
        let mut terminal = matches!(
            output_type,
            Some("finished" | "end" | "done" | "completed" | "result")
        );
        for reason in [
            &output["finish_reason"],
            &output["choices"][0]["finish_reason"],
        ] {
            match reason {
                Value::Null => {}
                Value::String(word) if word == "null" => {}
                Value::String(word) if word == "stop" => terminal = true,
                Value::String(word) => {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        format!(
                            "the speech stream stopped for a reason this crate cannot carry: {word:?}"
                        ),
                    )
                    .at("output.finish_reason"));
                }
                _ => {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        "a speech finish reason is not a string or null",
                    )
                    .at("output.finish_reason"));
                }
            }
        }
        if let Some(kind) = output_type {
            let known = matches!(
                kind,
                "sentence-begin"
                    | "sentence-synthesis"
                    | "sentence-end"
                    | "finished"
                    | "end"
                    | "done"
                    | "completed"
                    | "result"
            );
            if !known {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("a speech frame names a {kind:?} event this driver does not read"),
                )
                .at("output.type"));
            }
        }

        if self.audio_id.is_none()
            && let Some(id) = output["audio_id"].as_str()
        {
            self.audio_id = Some(id.to_owned());
        }
        let mut found_audio = false;
        if let Some(audio) = audio_value(output) {
            found_audio = true;
            self.audio(audio, "output.audio")?;
        }
        if output["sentence"]["audio"].is_object() || output["sentence"]["audio"].is_string() {
            found_audio = true;
            self.audio(&output["sentence"]["audio"], "output.sentence.audio")?;
        }
        if let Some(content) = output["choices"][0]["message"]["content"].as_array() {
            for (index, item) in content.iter().enumerate() {
                if item["audio"].is_object() || item["audio"].is_string() {
                    found_audio = true;
                    self.audio(
                        &item["audio"],
                        &format!("output.choices[0].message.content[{index}].audio"),
                    )?;
                }
            }
        }
        if self.word_timestamps {
            collect_words(output, &mut self.data);
            collect_words(&output["sentence"], &mut self.data);
        }
        if !found_audio && !has_usage && !terminal && output_type.is_none() {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a speech frame carries neither audio nor a known event",
            )
            .at("event"));
        }
        if terminal {
            self.settle()?;
        }
        Ok(self.pending.pop_front())
    }

    /// Append the audio one frame carries.
    fn audio(&mut self, value: &Value, at: &str) -> Result<()> {
        let speech = response::read_audio(value, self.format.as_deref(), at)?;
        if let Some(id) = value["id"].as_str() {
            self.audio_id = Some(id.to_owned());
        }
        match speech {
            response::SpeechAudio::None => {}
            response::SpeechAudio::Inline {
                media_type,
                bytes,
                format,
            } => {
                let format = format.or_else(|| self.format.clone());
                let media_type = if media_type == "audio/*" {
                    response::media_type_for_format(format.as_deref()).to_owned()
                } else {
                    media_type
                };
                let first = self.bytes.is_empty();
                self.bytes.extend_from_slice(&bytes);
                self.media_type = Some(media_type.clone());
                self.format = format.clone();
                self.chunked = true;
                self.pending.push_back(StreamEvent::Chunk {
                    index: 0,
                    bytes,
                    template: first.then(|| Part::Audio {
                        source: MediaSource::Inline {
                            media_type,
                            bytes: Vec::new(),
                        },
                        format,
                        duration_millis: None,
                    }),
                });
            }
            response::SpeechAudio::Url { url, format } => {
                if self.bytes.is_empty() {
                    self.url = Some(url);
                    self.format = format.or_else(|| self.format.clone());
                }
            }
        }
        Ok(())
    }

    /// Turn what arrived into the answer and queue its end.
    fn settle(&mut self) -> Result<()> {
        if self.answer.is_some() {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the speech stream carried two terminal frames",
            )
            .at("output"));
        }
        let mut parts = AudioParts::new(self.usage.clone());
        parts.bytes = std::mem::take(&mut self.bytes);
        parts.media_type = self.media_type.take();
        parts.format = self.format.take();
        parts.url = self.url.take();
        parts.id = self.audio_id.take();
        parts.data = std::mem::take(&mut self.data);
        let answer = response::assemble(
            parts,
            &self.vendor,
            &self.requested,
            self.request_id.clone(),
            self.model.as_deref(),
        )?;
        let finish = answer.finish;
        if self.chunked {
            self.pending.push_back(StreamEvent::PartEnd { index: 0 });
        }
        // A whole part never streamed an increment — a URL-only audio part or the word-timestamp
        // data appended beside it — so its `Part` and `PartEnd` are emitted here, before `End` and
        // in the same order the final message carries them.
        for (index, part) in answer.message.content.0.iter().enumerate() {
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            if self.chunked && index == 0 {
                continue;
            }
            self.pending.push_back(StreamEvent::Part {
                index,
                part: part.clone(),
            });
            self.pending.push_back(StreamEvent::PartEnd { index });
        }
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

/// The audio value at one of the shapes this wire uses.
fn audio_value(output: &Value) -> Option<&Value> {
    let audio = &output["audio"];
    (audio.is_object() || audio.is_string()).then_some(audio)
}

/// Collect word timestamps from one object.
fn collect_words(value: &Value, data: &mut Vec<Value>) {
    for key in ["words", "word_timestamps"] {
        if let Some(words) = value[key].as_array() {
            data.extend(words.iter().cloned());
        }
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
    use crate::inference::{FinishReason, Stream as _};

    fn requested() -> ModelRef {
        ModelRef::new("dashscope/qwen-tts").unwrap()
    }

    fn assembler(word_timestamps: bool) -> Assembler {
        Assembler::new(
            "dashscope",
            requested(),
            Some("req-1".to_owned()),
            Some(AudioFormat::Wav),
            word_timestamps,
        )
    }

    fn frame(value: Value) -> String {
        value.to_string()
    }

    #[test]
    fn sentence_frames_become_audio_chunks_and_a_final_part() {
        let mut assembler = assembler(true);
        let begin = frame(json!({"output": {"type": "sentence-begin", "sentence": {"index": 0}}}));
        assert!(matches!(
            assembler.apply(&begin).unwrap().unwrap(),
            StreamEvent::Start { .. }
        ));
        let synthesis = frame(json!({
            "output": {
                "type": "sentence-synthesis",
                "audio": {"data": "AQID", "format": "wav", "id": "audio-1"},
                "sentence": {
                    "index": 0,
                    "words": [{"word": "hi", "start": 0, "end": 1}]
                }
            }
        }));
        let event = assembler.apply(&synthesis).unwrap().unwrap();
        assert!(matches!(
            &event,
            StreamEvent::Chunk { index: 0, bytes, template: Some(Part::Audio { .. }) }
                if bytes == &[1, 2, 3]
        ));
        let end = frame(json!({
            "output": {"type": "sentence-end", "sentence": {"index": 0}}
        }));
        assert!(assembler.apply(&end).unwrap().is_none());
        let finished = frame(json!({
            "output": {"finish_reason": "stop"},
            "usage": {"characters": 2}
        }));
        let event = assembler.apply(&finished).unwrap().unwrap();
        assert_eq!(event, StreamEvent::PartEnd { index: 0 });
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::Part {
                index: 1,
                part: Part::Data { .. }
            }
        ));
        assert_eq!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::PartEnd { index: 1 }
        );
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        assert!(assembler.drain().is_none());
        let answer = assembler.result().unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { bytes, .. },
                ..
            } if bytes == &[1, 2, 3]
        ));
        assert!(matches!(
            &answer.message.content.0[1],
            Part::Data { value, .. } if value.as_array().is_some_and(|words| words.len() == 1)
        ));
        assert_eq!(
            answer
                .outcome
                .usage
                .work
                .get(&crate::inference::WorkKind::InputCharacters),
            Some(&2)
        );
        assert_eq!(
            answer.outcome.receipt.response_id.as_deref(),
            Some("audio-1")
        );
    }

    #[test]
    fn bare_base64_sentence_audio_is_inline_bytes() {
        let mut assembler = assembler(false);
        let begin = frame(json!({"output": {"type": "sentence-begin"}}));
        assert!(matches!(
            assembler.apply(&begin).unwrap().unwrap(),
            StreamEvent::Start { .. }
        ));
        let synthesis = frame(json!({
            "output": {
                "type": "sentence-synthesis",
                "audio": "AQID",
                "sentence": {"words": [{"word": "hi", "start": 0, "end": 1}]}
            }
        }));
        let event = assembler.apply(&synthesis).unwrap().unwrap();
        assert!(matches!(
            &event,
            StreamEvent::Chunk { bytes, template: Some(Part::Audio { .. }), .. }
                if bytes == &[1, 2, 3]
        ));
        let stop = frame(json!({"output": {"finish_reason": "stop"}}));
        assembler.apply(&stop).unwrap();
        let answer = assembler.result().unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { bytes, media_type },
                ..
            } if bytes == &[1, 2, 3] && media_type == "audio/wav"
        ));
        assert!(answer.warnings.is_empty());
    }

    #[test]
    fn a_streamed_audio_part_ends_once_after_its_last_chunk_and_before_end() {
        let mut assembler = assembler(false);
        let first = frame(json!({
            "output": {"audio": {"data": "AQID", "format": "wav"}}
        }));
        assert!(matches!(
            assembler.apply(&first).unwrap().unwrap(),
            StreamEvent::Start { .. }
        ));
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::Chunk { index: 0, .. }
        ));
        let second = frame(json!({
            "output": {"audio": {"data": "BAUG", "format": "wav"}}
        }));
        assert!(matches!(
            assembler.apply(&second).unwrap().unwrap(),
            StreamEvent::Chunk { index: 0, .. }
        ));
        let stop = frame(json!({
            "output": {"audio": {"data": ""}, "finish_reason": "stop"}
        }));
        let event = assembler.apply(&stop).unwrap().unwrap();
        assert_eq!(
            event,
            StreamEvent::PartEnd { index: 0 },
            "the media part closes before End"
        );
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        assert!(assembler.drain().is_none(), "exactly one PartEnd");
    }

    #[test]
    fn a_url_only_speech_stream_hands_over_the_whole_audio_part_before_end() {
        let mut assembler = assembler(false);
        let url = frame(json!({
            "output": {"audio": {"url": "https://example.com/a.mp3", "format": "mp3"}}
        }));
        assert!(matches!(
            assembler.apply(&url).unwrap().unwrap(),
            StreamEvent::Start { .. }
        ));
        let finished = frame(json!({"output": {"type": "finished"}}));
        let event = assembler.apply(&finished).unwrap().unwrap();
        assert!(
            matches!(
                &event,
                StreamEvent::Part {
                    index: 0,
                    part: Part::Audio {
                        source: MediaSource::Url { .. },
                        ..
                    }
                }
            ),
            "the URL audio part is not a streamed chunk: {event:?}"
        );
        assert_eq!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::PartEnd { index: 0 }
        );
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        assert!(assembler.drain().is_none());
        assert!(assembler.result().is_ok());
    }

    #[test]
    fn a_url_audio_part_and_word_timestamps_are_both_whole_parts_before_end() {
        let mut assembler = assembler(true);
        let url = frame(json!({
            "output": {
                "audio": {"url": "https://example.com/a.mp3", "format": "mp3"},
                "words": [{"word": "hi", "start": 0, "end": 1}]
            }
        }));
        assert!(matches!(
            assembler.apply(&url).unwrap().unwrap(),
            StreamEvent::Start { .. }
        ));
        let finished = frame(json!({"output": {"type": "finished"}}));
        let event = assembler.apply(&finished).unwrap().unwrap();
        assert!(matches!(
            &event,
            StreamEvent::Part {
                index: 0,
                part: Part::Audio {
                    source: MediaSource::Url { .. },
                    ..
                }
            }
        ));
        assert_eq!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::PartEnd { index: 0 }
        );
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::Part {
                index: 1,
                part: Part::Data { .. }
            }
        ));
        assert_eq!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::PartEnd { index: 1 }
        );
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        assert!(assembler.drain().is_none());
        let answer = assembler.result().unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Url { .. },
                ..
            }
        ));
        assert!(matches!(
            &answer.message.content.0[1],
            Part::Data { value, .. } if value.as_array().is_some_and(|words| words.len() == 1)
        ));
    }

    #[test]
    fn an_empty_terminal_audio_payload_does_not_change_assembled_bytes() {
        let mut assembler = assembler(false);
        let chunk = frame(json!({"output": {"audio": {"data": "AQID", "format": "wav"}}}));
        assembler.apply(&chunk).unwrap();
        assembler.drain().unwrap().unwrap();
        let stop = frame(json!({
            "output": {
                "audio": {"data": ""},
                "finish_reason": "stop"
            }
        }));
        assert_eq!(
            assembler.apply(&stop).unwrap().unwrap(),
            StreamEvent::PartEnd { index: 0 }
        );
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        let answer = assembler.result().unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { bytes, .. },
                ..
            } if bytes == &[1, 2, 3]
        ));
    }

    #[test]
    fn an_empty_terminal_payload_with_no_earlier_audio_is_still_unusable() {
        let mut assembler = assembler(false);
        let stop = frame(json!({
            "output": {"audio": {"data": ""}, "finish_reason": "stop"}
        }));
        let error = assembler.apply(&stop).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        let mut events = Vec::new();
        while let Some(event) = assembler.drain() {
            events.push(event.unwrap());
        }
        assert!(
            !events.iter().any(|event| matches!(
                event,
                StreamEvent::Part { .. } | StreamEvent::PartEnd { .. }
            )),
            "a failed settle emits no whole part: {events:?}"
        );
        assert_eq!(assembler.result().unwrap_err().kind, ErrorKind::Unusable);
    }

    #[test]
    fn a_truncated_url_and_word_timestamp_stream_emits_no_whole_part() {
        let mut assembler = assembler(true);
        assembler
            .apply(&frame(json!({
                "output": {
                    "audio": {"url": "https://example.com/a.mp3", "format": "mp3"},
                    "words": [{"word": "hi", "start": 0, "end": 1}]
                }
            })))
            .unwrap();
        let mut events = Vec::new();
        while let Some(event) = assembler.drain() {
            events.push(event.unwrap());
        }
        assert!(
            !events.iter().any(|event| matches!(
                event,
                StreamEvent::Part { .. } | StreamEvent::PartEnd { .. }
            )),
            "a truncated stream emits no whole part: {events:?}"
        );
        assert_eq!(assembler.result().unwrap_err().kind, ErrorKind::Truncated);
    }

    #[test]
    fn an_empty_url_audio_frame_is_unusable() {
        let mut assembler = assembler(false);
        let error = assembler
            .apply(&frame(json!({
                "output": {"audio": {"url": ""}}
            })))
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output.audio"));
    }

    #[test]
    fn a_null_finish_reason_does_not_end_a_speech_stream() {
        let mut assembler = assembler(false);
        let first = frame(json!({
            "output": {
                "audio": {"data": "AQID", "format": "wav"},
                "finish_reason": "null"
            }
        }));
        assert!(matches!(
            assembler.apply(&first).unwrap().unwrap(),
            StreamEvent::Start { .. }
        ));
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::Chunk { .. }
        ));
        let second = frame(json!({
            "output": {
                "audio": {"data": "BAUG", "format": "wav"},
                "finish_reason": null
            }
        }));
        assert!(matches!(
            assembler.apply(&second).unwrap().unwrap(),
            StreamEvent::Chunk { .. }
        ));
        assert!(!assembler.settled(), "null is still generating");
        let stop = frame(json!({"output": {"finish_reason": "stop"}}));
        assert_eq!(
            assembler.apply(&stop).unwrap().unwrap(),
            StreamEvent::PartEnd { index: 0 }
        );
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        let answer = assembler.result().unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { bytes, .. },
                ..
            } if bytes == &[1, 2, 3, 4, 5, 6]
        ));
    }

    #[test]
    fn an_unknown_speech_finish_reason_is_unusable() {
        let mut assembler = assembler(false);
        let error = assembler
            .apply(&frame(json!({"output": {"finish_reason": "brand_new"}})))
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
    }

    #[test]
    fn a_url_is_used_only_when_no_bytes_arrived() {
        let mut assembler = assembler(false);
        let url = frame(json!({
            "output": {"audio": {"url": "https://example.com/a.mp3", "format": "mp3"}}
        }));
        assert!(matches!(
            assembler.apply(&url).unwrap().unwrap(),
            StreamEvent::Start { .. }
        ));
        let finished = frame(json!({"output": {"type": "finished"}}));
        assembler.apply(&finished).unwrap();
        let answer = assembler.result().unwrap();
        assert!(matches!(
            answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Url { .. },
                ..
            }
        ));
        assert_eq!(answer.warnings[0].code, "expiring_url");
    }

    #[test]
    fn a_late_url_does_not_replace_audio_bytes() {
        let mut assembler = assembler(false);
        let bytes = frame(json!({"output": {"audio": {"data": "AQID", "format": "wav"}}}));
        assembler.apply(&bytes).unwrap();
        let url = frame(json!({
            "output": {"audio": {"url": "https://example.com/a.wav", "format": "wav"}}
        }));
        assembler.apply(&url).unwrap();
        let finished = frame(json!({"output": {"type": "finished"}}));
        assembler.apply(&finished).unwrap();
        let answer = assembler.result().unwrap();
        assert!(matches!(
            answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { .. },
                ..
            }
        ));
        assert!(answer.warnings.is_empty());
    }

    #[test]
    fn the_done_marker_settles_the_audio_that_arrived() {
        let mut assembler = assembler(false);
        assembler
            .apply(&frame(
                json!({"output": {"audio": {"data": "AQID", "format": "wav"}}}),
            ))
            .unwrap();
        assembler.done().unwrap();
        assert!(assembler.settled());
        assert!(matches!(
            assembler.result().unwrap().message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { .. },
                ..
            }
        ));
    }

    #[test]
    fn a_stream_without_a_terminal_frame_is_truncated() {
        let mut assembler = assembler(false);
        assembler
            .apply(&frame(json!({"output": {"audio": {"data": "AQID"}}})))
            .unwrap();
        assert_eq!(assembler.result().unwrap_err().kind, ErrorKind::Truncated);
    }

    #[test]
    fn an_error_frame_stops_the_stream() {
        let mut assembler = assembler(false);
        let error = assembler
            .apply(r#"{"code":"InvalidParameter","message":"bad"}"#)
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
    }

    #[tokio::test]
    async fn the_shared_frame_loop_accepts_an_empty_terminal_audio_payload() {
        use crate::inference::driver::frames::{List, ResponseStream};
        use eventsource_stream::Event;

        let frames = vec![
            Event {
                data: frame(json!({"output": {"audio": {"data": "AQID", "format": "wav"}}})),
                ..Event::default()
            },
            Event {
                data: frame(json!({
                    "output": {
                        "audio": {"data": ""},
                        "finish_reason": "stop"
                    }
                })),
                ..Event::default()
            },
        ];
        let mut stream = ResponseStream::new(
            assembler(false),
            List::new(frames),
            std::time::Duration::from_secs(1),
        );
        let mut ended = false;
        while let Some(event) = stream.next().await {
            if let StreamEvent::End { .. } = event.unwrap() {
                ended = true;
            }
        }
        assert!(ended);
        let answer = Box::new(stream).result().unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { bytes, .. },
                ..
            } if bytes == &[1, 2, 3]
        ));
    }

    #[tokio::test]
    async fn the_shared_frame_loop_hands_over_chunks_and_ends() {
        use crate::inference::driver::frames::{List, ResponseStream};
        use eventsource_stream::Event;

        let frames = vec![
            Event {
                data: frame(json!({"output": {"audio": {"data": "AQID"}}})),
                ..Event::default()
            },
            Event {
                data: "[DONE]".to_owned(),
                ..Event::default()
            },
        ];
        let mut stream = ResponseStream::new(
            assembler(false),
            List::new(frames),
            std::time::Duration::from_secs(1),
        );
        let mut chunks = 0;
        while let Some(event) = stream.next().await {
            if let StreamEvent::Chunk { .. } = event.unwrap() {
                chunks += 1;
            }
        }
        assert_eq!(chunks, 1);
        assert!(Box::new(stream).result().is_ok());
    }

    #[test]
    fn a_done_marker_whose_settle_fails_keeps_the_failure_for_result() {
        let mut assembler = assembler(false);
        let error = assembler.done().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{error:?}");
        assert_eq!(assembler.result().unwrap_err(), error);
    }
}
