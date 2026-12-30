//! A T2A speech stream: hex chunks in, one audio part out, and the terminal frame settles it.
//!
//! Two facts make this stream unusual. Its payload is hexadecimal, and the final frame repeats the
//! complete audio rather than one more increment; appending it to the chunks before it would double
//! the clip. So the final non-empty payload replaces what accumulated, while an empty final payload
//! (the caller asked the host to leave it out) keeps the chunks. Subtitles are segment updates: a
//! `text_begin` identifies the segment, and the latest update for a segment replaces the earlier one.
//!
//! The terminal frame settles every part the final message carries: the audio that was streamed as
//! chunks gets only its `PartEnd`, while a complete audio clip, a terminal `subtitle_file` and the
//! `extra_info` sidecar are whole parts handed over as `Part` then `PartEnd` in final content order.

use std::collections::{BTreeMap, VecDeque};

use serde_json::Value;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::frames::StreamAssembler;
use crate::inference::driver::minimax::error::{body_error, validate_envelope};
use crate::inference::driver::minimax::media;
use crate::inference::{GenerateResponse, ModelRef, StreamEvent};
use crate::message::{MediaSource, Part, TimedSpan};

use super::response::{self, SpeechAnswer};

/// Frames in, audio chunks out, and the answer a `status = 2` frame settles.
#[derive(Debug)]
pub(crate) struct Assembler {
    requested: ModelRef,
    request_id: Option<String>,
    format_hint: Option<String>,
    trace_id: Option<String>,
    bytes: Vec<u8>,
    extra_info: Value,
    subtitle_file: Option<String>,
    subtitles: BTreeMap<u64, TimedSpan>,
    final_subtitles: Option<Vec<TimedSpan>>,
    duration_millis: Option<u64>,
    pending: VecDeque<StreamEvent>,
    answer: Option<Result<GenerateResponse>>,
    failure: Option<Error>,
    started: bool,
    /// Whether a `Chunk` was emitted for the audio part, which is what earns its `PartEnd`.
    chunked: bool,
}

impl Assembler {
    /// One per speech stream.
    pub(crate) fn new(
        requested: ModelRef,
        request_id: Option<String>,
        format: Option<String>,
    ) -> Self {
        Self {
            requested,
            request_id,
            format_hint: format,
            trace_id: None,
            bytes: Vec::new(),
            extra_info: Value::Null,
            subtitle_file: None,
            subtitles: BTreeMap::new(),
            final_subtitles: None,
            duration_millis: None,
            pending: VecDeque::new(),
            answer: None,
            failure: None,
            started: false,
            chunked: false,
        }
    }

    /// Whether the answer is settled.
    pub(crate) fn settled(&self) -> bool {
        self.answer.is_some() || self.failure.is_some()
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
            "the speech stream ended before its status = 2 frame",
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
        validate_envelope(&frame, "event")?;
        if let Some(error) = body_error(&frame) {
            return Err(error);
        }
        if self.settled() {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a speech frame arrived after the terminal frame",
            )
            .at("event"));
        }
        let object = frame.as_object().ok_or_else(|| {
            Error::new(ErrorKind::Unusable, "a speech frame is not an object").at("event")
        })?;
        for key in object.keys() {
            if !matches!(
                key.as_str(),
                "data" | "trace_id" | "extra_info" | "base_resp"
            ) {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("a speech frame carries a {key:?} field this driver does not read"),
                )
                .at("event"));
            }
        }
        if !self.started {
            self.started = true;
            self.pending.push_back(StreamEvent::Start {
                request_id: self.request_id.clone(),
                response_id: None,
            });
        }
        if let Some(trace) = response::trace_id(&frame)? {
            self.trace_id = Some(trace);
        }
        if let Some(info) = frame.get("extra_info").filter(|value| !value.is_null()) {
            let object = info.as_object().ok_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    "a speech frame's extra_info is not an object",
                )
                .at("event.extra_info")
            })?;
            if let Some(value) = object.get("audio_length").filter(|value| !value.is_null()) {
                self.duration_millis = Some(value.as_u64().ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        "a speech frame's audio_length is not an integer",
                    )
                    .at("event.extra_info.audio_length")
                })?);
            }
            match &mut self.extra_info {
                Value::Object(existing) => {
                    for (key, value) in object {
                        existing.insert(key.clone(), value.clone());
                    }
                }
                other => *other = Value::Object(object.clone()),
            }
        }
        let data = frame["data"].as_object().ok_or_else(|| {
            Error::new(ErrorKind::Unusable, "a speech frame carries no data object")
                .at("event.data")
        })?;
        for key in data.keys() {
            if !matches!(
                key.as_str(),
                "audio" | "status" | "subtitle" | "subtitles" | "subtitle_file"
            ) {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!(
                        "a speech frame's data carries a {key:?} field this driver does not read"
                    ),
                )
                .at("event.data"));
            }
        }
        let status = data["status"].as_i64().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "a speech frame carries no integer status",
            )
            .at("event.data.status")
        })?;
        let audio = match data.get("audio").filter(|value| !value.is_null()) {
            None => None,
            Some(Value::String(audio)) => Some(media::decode_hex(audio, "event.data.audio")?),
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a speech frame's audio is not a string",
                )
                .at("event.data.audio"));
            }
        };
        if let Some(subtitle) = data.get("subtitle").filter(|value| !value.is_null()) {
            let (begin, span) = response::read_subtitle(subtitle, "event.data.subtitle")?;
            self.subtitles.insert(begin, span);
        }
        if let Some(subtitles) = data.get("subtitles").filter(|value| !value.is_null()) {
            if status != 2 {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a speech frame before completion carries the whole-call subtitle summary",
                )
                .at("event.data.subtitles"));
            }
            let subtitles = subtitles.as_array().ok_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    "a speech frame's subtitles is not an array",
                )
                .at("event.data.subtitles")
            })?;
            let mut checked = Vec::with_capacity(subtitles.len());
            for (index, subtitle) in subtitles.iter().enumerate() {
                let (_, span) =
                    response::read_subtitle(subtitle, &format!("event.data.subtitles[{index}]"))?;
                checked.push(span);
            }
            self.final_subtitles = Some(checked);
        }
        let subtitle_file = match data.get("subtitle_file").filter(|value| !value.is_null()) {
            None => None,
            Some(_) if status != 2 => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a speech frame before completion carries the whole-call subtitle file",
                )
                .at("event.data.subtitle_file"));
            }
            Some(Value::String(file)) if file.is_empty() => None,
            Some(Value::String(file)) => {
                Some(media::read_url(file, "event.data.subtitle_file")?.to_owned())
            }
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a speech frame's subtitle_file is not a string",
                )
                .at("event.data.subtitle_file"));
            }
        };
        self.subtitle_file = subtitle_file;
        match status {
            1 => {
                if let Some(chunk) = audio
                    && !chunk.is_empty()
                {
                    let format =
                        response::audio_format(&self.extra_info, self.format_hint.as_deref())?;
                    let media_type = media::audio_media_type(&format, "event.data.audio")?;
                    let first = self.bytes.is_empty();
                    self.bytes.extend_from_slice(&chunk);
                    self.chunked = true;
                    self.pending.push_back(StreamEvent::Chunk {
                        index: 0,
                        bytes: chunk,
                        template: first.then(|| Part::Audio {
                            source: MediaSource::Inline {
                                media_type: media_type.to_owned(),
                                bytes: Vec::new(),
                            },
                            format: Some(format),
                            duration_millis: None,
                            subtitles: None,
                        }),
                    });
                }
            }
            2 => {
                // The final payload is the complete clip, not one more increment.
                if let Some(complete) = audio
                    && !complete.is_empty()
                {
                    self.bytes = complete;
                }
                self.settle()?;
            }
            other => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!(
                        "a speech frame reports status {other}, which this driver does not read"
                    ),
                )
                .at("event.data.status"));
            }
        }
        Ok(self.pending.pop_front())
    }

    /// Turn what arrived into the answer and queue its account and end.
    fn settle(&mut self) -> Result<()> {
        if self.bytes.is_empty() {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the speech stream completed without any audio",
            )
            .at("event.data.audio"));
        }
        let format = response::audio_format(&self.extra_info, self.format_hint.as_deref())?;
        let subtitles = match self.final_subtitles.take() {
            Some(subtitles) => Some(subtitles),
            None => {
                let collected: Vec<TimedSpan> =
                    std::mem::take(&mut self.subtitles).into_values().collect();
                (!collected.is_empty()).then_some(collected)
            }
        };
        let answer = response::assemble(
            SpeechAnswer {
                bytes: std::mem::take(&mut self.bytes),
                url: None,
                format: Some(format),
                duration_millis: self.duration_millis,
                subtitle_file: self.subtitle_file.take(),
                extra_info: std::mem::take(&mut self.extra_info),
                subtitles,
            },
            &self.requested,
            self.request_id.clone(),
            self.trace_id.clone(),
        )?;
        let usage = answer.outcome.usage.clone();
        // Every part the final message carries is either audio already streamed as `Chunk`s — which
        // only needs its `PartEnd` — or a whole part (a complete clip, a terminal `subtitle_file` or
        // the `extra_info` sidecar) queued as `Part` then `PartEnd` in final content order. One rule
        // for every part keeps any part from being handed over twice.
        for (index, part) in answer.message.content.0.iter().enumerate() {
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            if self.chunked && index == 0 {
                self.pending.push_back(StreamEvent::PartEnd { index });
                continue;
            }
            self.pending.push_back(StreamEvent::Part {
                index,
                part: part.clone(),
            });
            self.pending.push_back(StreamEvent::PartEnd { index });
        }
        self.answer = Some(Ok(answer));
        self.pending.push_back(StreamEvent::Usage { usage });
        self.pending.push_back(StreamEvent::End {
            finish: crate::FinishReason::Stop,
        });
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

    fn settled(&self) -> bool {
        Assembler::settled(self)
    }

    fn result(self: Box<Self>) -> Result<GenerateResponse> {
        (*self).result()
    }
}
