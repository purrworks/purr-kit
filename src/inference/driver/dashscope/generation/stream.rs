//! An answer assembled while it arrives.
//!
//! This wire has no terminal object: the last frame carries a `finish_reason` and the increments
//! before it are the answer. So the assembler holds the half-built turn, and the answer a caller
//! collects is the same [`Message`] a whole call would have returned.
//!
//! One frame can carry more than one increment — a parallel tool-call turn names every call in its
//! first frame — so events this assembler cannot hand over in one `apply` wait in [`Assembler::drain`]
//! and the shared frame loop asks for them before reading another frame.
//!
//! Nothing is guessed. A frame that arrives for a tool call which was never opened is refused; a
//! stream that ends without a `finish_reason` is `Truncated`; and a fragment this driver cannot read
//! is named rather than skipped, because here the increments *are* the answer.

use std::collections::{BTreeMap, VecDeque};

use serde_json::{Map, Value};

use super::super::media::{self, MediaKind};
use super::response;
use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::frames::StreamAssembler;
use crate::inference::{GenerateResponse, ModelRef, Outcome, Receipt, StreamEvent, Usage, Warning};
use crate::message::{Citation, Content, MediaSource, Message, Part, Role, ToolArguments};

/// One part of the answer, as far as it has arrived.
#[derive(Debug)]
enum Slot {
    /// Prose, appended one fragment at a time.
    Text(String),
    /// A reasoning trace, kept apart from the prose.
    Reasoning(String),
    /// A tool call: named once, then argued for one fragment at a time.
    ToolCall {
        /// The wire's call id, normally on the first fragment.
        id: Option<String>,
        /// The tool's name, normally on the first fragment.
        name: Option<String>,
        /// The argument bytes, which are not JSON until the last fragment arrives.
        arguments: String,
    },
    /// Audio bytes, accumulated with the template the first chunk announced.
    Audio {
        /// The container the wire named, when it named one.
        format: Option<String>,
        /// The type the bytes claim to be.
        media_type: String,
        /// What has arrived so far.
        bytes: Vec<u8>,
    },
    /// A whole part that arrived in one piece.
    Whole(Part),
}

/// Frames in, events out, and the answer the terminal frame settles.
#[derive(Debug)]
pub(crate) struct Assembler {
    /// The label this driver's own answers are qualified with.
    vendor: String,
    /// The model the call named, for an answer that does not name one back.
    requested: ModelRef,
    /// The provider's request id, from the response headers or a frame.
    request_id: Option<String>,
    /// The model the answer named, when it named one.
    model: Option<String>,
    /// The parts, in the order their first fragment arrived.
    parts: Vec<Slot>,
    /// The text part, allocated on the first fragment.
    text: Option<u32>,
    /// The reasoning part, allocated on the first fragment.
    reasoning: Option<u32>,
    /// The audio part, allocated on the first chunk.
    audio: Option<u32>,
    /// Whether audio arrived as a URL instead of bytes.
    audio_url: bool,
    /// Tool calls, by the wire's own index.
    calls: BTreeMap<u64, u32>,
    /// The latest account, which every frame replaces rather than adds to.
    usage: Usage,
    /// What the request itself could not carry, followed by media URLs the answer returned that
    /// expire and are reported rather than downloaded.
    warnings: Vec<Warning>,
    /// Turn-level search sources reported by the frames, kept as the latest non-empty list.
    search_citations: Vec<Citation>,
    /// Events produced by one frame that have not been handed over yet.
    pending: VecDeque<StreamEvent>,
    /// The answer, or why there is none, once a terminal frame has been read.
    answer: Option<Result<GenerateResponse>>,
    /// The first failure, because it is the one that explains the rest.
    failure: Option<Error>,
    /// Whether the opening event has been produced.
    started: bool,
}

impl Assembler {
    /// One per call, with what the request itself could not carry.
    pub(crate) fn new(
        vendor: impl Into<String>,
        requested: ModelRef,
        request_id: Option<String>,
        warnings: Vec<Warning>,
    ) -> Self {
        Self {
            vendor: vendor.into(),
            requested,
            request_id,
            model: None,
            parts: Vec::new(),
            text: None,
            reasoning: None,
            audio: None,
            audio_url: false,
            calls: BTreeMap::new(),
            usage: Usage::default(),
            warnings,
            search_citations: Vec::new(),
            pending: VecDeque::new(),
            answer: None,
            failure: None,
            started: false,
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

    /// The next event this assembler has already produced.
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
            "the stream ended before the answer it was assembling",
        )
        .at("stream"))
    }

    /// One frame's work, before the failure is remembered.
    fn feed(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        let frame: Value = serde_json::from_str(data).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("a stream frame is not JSON: {error}"),
            )
            .at("event")
        })?;
        if let Some(error) = super::super::error::body_error(&frame) {
            return Err(error);
        }
        if self.answer.is_some() {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a frame arrived after the terminal frame",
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
            // The latest frame's usage is the whole call's; a stream that added them up would
            // report the input tokens once per frame.
            self.usage = response::usage(&frame["usage"])?;
        }

        let citations = response::search_citations(&frame["output"], &self.vendor)?;
        if !citations.is_empty() {
            self.search_citations = citations;
        }
        let Some(choices) = frame["output"]["choices"].as_array() else {
            if has_usage {
                self.pending.push_back(StreamEvent::Usage {
                    usage: self.usage.clone(),
                });
                return Ok(self.pending.pop_front());
            }
            return Err(Error::new(
                ErrorKind::Unusable,
                "a stream frame carries neither output.choices nor usage",
            )
            .at("event"));
        };
        if choices.is_empty() {
            if has_usage {
                self.pending.push_back(StreamEvent::Usage {
                    usage: self.usage.clone(),
                });
                return Ok(self.pending.pop_front());
            }
            return Err(Error::new(
                ErrorKind::Unusable,
                "a stream frame carries no choice and no usage",
            )
            .at("output.choices"));
        }
        if choices.len() > 1 {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "a streaming answer carries {} choices, and this stream has one",
                    choices.len()
                ),
            )
            .at("output.choices"));
        }
        let choice = &choices[0];
        let index = match choice.get("index") {
            None | Some(Value::Null) => 0,
            Some(value) => value.as_u64().ok_or_else(|| {
                Error::new(ErrorKind::Unusable, "a choice's index is not an integer")
                    .at("output.choices[0].index")
            })?,
        };
        if index != 0 {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("a streaming answer names choice {index}, and this stream has one"),
            )
            .at("output.choices[0].index"));
        }
        // A terminal frame needs only its finish reason, and some frames spell "no increment" by
        // leaving the message out. An increment frame with no message at all is the one that is
        // malformed.
        let finishes = choice
            .get("finish_reason")
            .is_some_and(|reason| !reason.is_null());
        match choice.get("message") {
            Some(Value::Null) | None if finishes => {}
            Some(message) => {
                let message = message.as_object().ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        "a stream frame's message is not an object",
                    )
                    .at("output.choices[0].message")
                })?;
                self.message_deltas(message)?;
            }
            None => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a stream frame carries no message object",
                )
                .at("output.choices[0].message"));
            }
        }

        match choice.get("finish_reason") {
            // This wire spells "still generating" as JSON null on some frames and as the string
            // `"null"` on others, and neither is a finish reason.
            None | Some(Value::Null) => {}
            Some(Value::String(reason)) if reason == "null" => {}
            Some(Value::String(reason)) => self.settle(reason)?,
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a finish_reason is not a string or null",
                )
                .at("output.choices[0].finish_reason"));
            }
        }
        Ok(self.pending.pop_front())
    }

    /// Append one frame's message increments and queue their events.
    fn message_deltas(&mut self, message: &Map<String, Value>) -> Result<()> {
        if let Some(reasoning) = message.get("reasoning_content") {
            match reasoning {
                Value::Null => {}
                Value::String(text) if text.is_empty() => {}
                Value::String(text) => {
                    let index = self.reasoning_index();
                    if let Slot::Reasoning(existing) = &mut self.parts[index as usize] {
                        existing.push_str(text);
                    }
                    self.pending.push_back(StreamEvent::Reasoning {
                        index,
                        text: text.clone(),
                        signature: None,
                        id: None,
                        source: Some(self.vendor.clone()),
                    });
                }
                _ => {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        "reasoning_content is not a string",
                    )
                    .at("output.choices[0].message.reasoning_content"));
                }
            }
        }

        match message.get("content") {
            None | Some(Value::Null) => {}
            Some(Value::String(text)) if text.is_empty() => {}
            Some(Value::String(text)) => {
                self.text_delta(text, "output.choices[0].message.content")?
            }
            Some(Value::Array(items)) => {
                for (position, item) in items.iter().enumerate() {
                    self.content_delta(
                        item,
                        &format!("output.choices[0].message.content[{position}]"),
                    )?;
                }
            }
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a streamed message's content is not a string or an array",
                )
                .at("output.choices[0].message.content"));
            }
        }

        if let Some(calls) = message.get("tool_calls") {
            let calls = calls.as_array().ok_or_else(|| {
                Error::new(ErrorKind::Unusable, "tool_calls is not an array")
                    .at("output.choices[0].message.tool_calls")
            })?;
            for (position, call) in calls.iter().enumerate() {
                self.tool_call(call, position)?;
            }
        }
        Ok(())
    }

    /// One item of a streamed content array.
    fn content_delta(&mut self, item: &Value, at: &str) -> Result<()> {
        let object = item.as_object().ok_or_else(|| {
            Error::new(ErrorKind::Unusable, "a content item is not an object").at(at)
        })?;
        let keys: Vec<&str> = object.keys().map(String::as_str).collect();
        if keys.len() != 1 {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a content item in a stream names more than one thing",
            )
            .at(at));
        }
        match keys[0] {
            "text" => {
                let text = object["text"].as_str().ok_or_else(|| {
                    Error::new(ErrorKind::Unusable, "a text content item is not a string").at(at)
                })?;
                if !text.is_empty() {
                    self.text_delta(text, at)?;
                }
                Ok(())
            }
            "audio" => self.audio_delta(&object["audio"], at),
            "image" | "video" | "file" => {
                let part = response::content_part(item, at, &mut self.warnings)?;
                let index = self.push(Slot::Whole(part.clone()));
                self.pending.push_back(StreamEvent::Part { index, part });
                self.pending.push_back(StreamEvent::PartEnd { index });
                Ok(())
            }
            other => Err(Error::new(
                ErrorKind::Unusable,
                format!("a content item carries a {other:?} field this driver does not read"),
            )
            .at(at)),
        }
    }

    /// A prose fragment.
    fn text_delta(&mut self, text: &str, at: &str) -> Result<()> {
        let index = self.text_index();
        if let Slot::Text(existing) = &mut self.parts[index as usize] {
            existing.push_str(text);
        } else {
            return Err(Error::internal("the text slot is not text").at(at));
        }
        self.pending.push_back(StreamEvent::Text {
            index,
            text: text.to_owned(),
        });
        Ok(())
    }

    /// An audio fragment: bytes become a chunk, a URL becomes one whole part.
    fn audio_delta(&mut self, value: &Value, at: &str) -> Result<()> {
        let media = media::read(value, MediaKind::Audio, at)?;
        match media.source {
            MediaSource::Inline { media_type, bytes } => {
                if self.audio_url {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        "the stream carried the same audio as a URL and as bytes",
                    )
                    .at(at));
                }
                let index = self.audio_index(&media_type, media.format.clone());
                let first = match &mut self.parts[index as usize] {
                    Slot::Audio {
                        bytes: existing, ..
                    } => {
                        let first = existing.is_empty();
                        existing.extend_from_slice(&bytes);
                        first
                    }
                    _ => return Err(Error::internal("the audio slot is not audio").at(at)),
                };
                self.pending.push_back(StreamEvent::Chunk {
                    index,
                    bytes,
                    template: first.then(|| Part::Audio {
                        source: MediaSource::Inline {
                            media_type,
                            bytes: Vec::new(),
                        },
                        format: media.format,
                        duration_millis: None,
                        subtitles: None,
                    }),
                });
                Ok(())
            }
            MediaSource::Url { media_type, url } => {
                if self.audio.is_some() {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        "the stream carried the same audio as bytes and as a URL",
                    )
                    .at(at));
                }
                self.audio_url = true;
                let part = Part::Audio {
                    source: MediaSource::Url { media_type, url },
                    format: media.format,
                    duration_millis: None,
                    subtitles: None,
                };
                self.warnings
                    .push(response::expiring_url(MediaKind::Audio, at));
                let index = self.push(Slot::Whole(part.clone()));
                self.pending.push_back(StreamEvent::Part { index, part });
                self.pending.push_back(StreamEvent::PartEnd { index });
                Ok(())
            }
        }
    }

    /// One tool-call fragment.
    fn tool_call(&mut self, call: &Value, position: usize) -> Result<()> {
        let at = format!("output.choices[0].message.tool_calls[{position}]");
        let object = call.as_object().ok_or_else(|| {
            Error::new(ErrorKind::Unusable, "a tool call is not an object").at(&at)
        })?;
        let wire_index = match object.get("index") {
            None | Some(Value::Null) => position as u64,
            Some(value) => value.as_u64().ok_or_else(|| {
                Error::new(ErrorKind::Unusable, "a tool call's index is not an integer")
                    .at(format!("{at}.index"))
            })?,
        };
        let id = match object.get("id") {
            None | Some(Value::Null) => None,
            Some(Value::String(id)) => Some(id.clone()),
            Some(_) => {
                return Err(
                    Error::new(ErrorKind::Unusable, "a tool call's id is not a string").at(&at),
                );
            }
        };
        let function = object
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    "a tool call carries no function object",
                )
                .at(&at)
            })?;
        let name = match function.get("name") {
            None | Some(Value::Null) => None,
            Some(Value::String(name)) if name.is_empty() => None,
            Some(Value::String(name)) => Some(name.clone()),
            Some(_) => {
                return Err(
                    Error::new(ErrorKind::Unusable, "a tool call's name is not a string").at(&at),
                );
            }
        };
        let fragment = match function.get("arguments") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(text)) => text.clone(),
            Some(Value::Object(_)) => function["arguments"].to_string(),
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a tool call's arguments are not a string or an object",
                )
                .at(&at));
            }
        };

        let index = match self.calls.get(&wire_index) {
            Some(index) => {
                let index = *index;
                if let Slot::ToolCall {
                    id: existing_id,
                    name: existing_name,
                    arguments,
                } = &mut self.parts[index as usize]
                {
                    if let Some(id) = &id {
                        match existing_id {
                            Some(existing) if existing != id => {
                                return Err(Error::new(
                                    ErrorKind::Unusable,
                                    format!(
                                        "tool call {wire_index} changed its id from {existing:?} to \
                                         {id:?}"
                                    ),
                                )
                                .at(&at));
                            }
                            _ => *existing_id = Some(id.clone()),
                        }
                    }
                    if let Some(name) = &name {
                        match existing_name {
                            Some(existing) if existing != name => {
                                return Err(Error::new(
                                    ErrorKind::Unusable,
                                    format!(
                                        "tool call {wire_index} changed its name from {existing:?} \
                                         to {name:?}"
                                    ),
                                )
                                .at(&at));
                            }
                            _ => *existing_name = Some(name.clone()),
                        }
                    }
                    arguments.push_str(&fragment);
                }
                index
            }
            None => {
                let index = self.push(Slot::ToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: fragment.clone(),
                });
                self.calls.insert(wire_index, index);
                index
            }
        };
        self.pending.push_back(StreamEvent::ToolCall {
            index,
            id,
            name,
            args: fragment,
        });
        Ok(())
    }

    /// Read the terminal frame and queue its end.
    fn settle(&mut self, reason: &str) -> Result<()> {
        if self.answer.is_some() {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the stream carried two terminal frames",
            )
            .at("output.choices[0].finish_reason"));
        }
        // Whole parts already ended when their `Part` event went out; the delta-backed parts close
        // here, in ascending index order, once the answer they built was validated. The indices are
        // read before the parts move into the answer.
        let ending_parts: Vec<u32> = self
            .parts
            .iter()
            .enumerate()
            .filter(|(_, slot)| !matches!(slot, Slot::Whole(_)))
            .map(|(index, _)| u32::try_from(index).unwrap_or(u32::MAX))
            .collect();
        let mut message = self.message()?;
        response::attach_turn_citations(&mut message, std::mem::take(&mut self.search_citations));
        let finish = response::finish_reason(
            &Value::String(reason.to_owned()),
            &message,
            "output.choices[0].finish_reason",
        )?;
        let model = match &self.model {
            Some(name) if !name.is_empty() => {
                crate::inference::driver::model::answering_model(&self.vendor, name).map_err(
                    |_| {
                        Error::new(
                            ErrorKind::Unusable,
                            "the answering model name is not one this crate can carry",
                        )
                        .at("model")
                    },
                )?
            }
            _ => self.requested.clone(),
        };
        let answer = GenerateResponse {
            model,
            message,
            finish,
            outcome: Outcome {
                receipt: Receipt {
                    request_id: self.request_id.clone(),
                    response_id: None,
                },
                usage: self.usage.clone(),
            },
            warnings: self.warnings.clone(),
        };
        self.answer = Some(Ok(answer));
        for index in ending_parts {
            self.pending.push_back(StreamEvent::PartEnd { index });
        }
        self.pending.push_back(StreamEvent::End { finish });
        Ok(())
    }

    /// The assembled turn, moving each slot out of the assembler.
    fn message(&mut self) -> Result<Message> {
        let slots = std::mem::take(&mut self.parts);
        let mut parts = Vec::with_capacity(slots.len());
        for (index, slot) in slots.into_iter().enumerate() {
            parts.push(match slot {
                Slot::Text(text) => Part::Text {
                    text,
                    citations: Vec::new(),
                    transcript: None,
                },
                Slot::Reasoning(text) => Part::Reasoning {
                    text,
                    signature: None,
                    id: None,
                    source: Some(self.vendor.clone()),
                },
                Slot::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    let at = || format!("output.choices[0].message.content[{index}]");
                    let id = id.ok_or_else(|| {
                        Error::new(
                            ErrorKind::Unusable,
                            "a tool call's stream ended before its id arrived",
                        )
                        .at(at())
                    })?;
                    let name = name.ok_or_else(|| {
                        Error::new(
                            ErrorKind::Unusable,
                            "a tool call's stream ended before its name arrived",
                        )
                        .at(at())
                    })?;
                    let name = crate::message::ToolName::new(name).map_err(|error| {
                        Error::new(
                            ErrorKind::Unusable,
                            format!(
                                "the model called a tool by a name this crate cannot carry: {error}"
                            ),
                        )
                        .at(at())
                    })?;
                    let arguments = if arguments.is_empty() {
                        ToolArguments::empty()
                    } else {
                        ToolArguments::new(&arguments).map_err(|_| {
                            Error::new(
                                ErrorKind::Unusable,
                                "a tool call's streamed arguments are not a JSON object",
                            )
                            .at(at())
                        })?
                    };
                    Part::ToolCall {
                        call: crate::message::ToolCall {
                            id,
                            name,
                            arguments,
                        },
                    }
                }
                Slot::Audio {
                    format,
                    media_type,
                    bytes,
                } => Part::Audio {
                    source: MediaSource::Inline { media_type, bytes },
                    format,
                    duration_millis: None,
                    subtitles: None,
                },
                Slot::Whole(part) => part,
            });
        }
        if parts.is_empty() {
            return Err(
                Error::new(ErrorKind::Unusable, "the streamed turn carries no content")
                    .at("output.choices[0].message"),
            );
        }
        Ok(Message {
            role: Role::Assistant,
            content: Content::new(parts),
            metadata: None,
        })
    }

    /// The text part, allocated on the first fragment.
    fn text_index(&mut self) -> u32 {
        if let Some(index) = self.text {
            return index;
        }
        let index = self.push(Slot::Text(String::new()));
        self.text = Some(index);
        index
    }

    /// The reasoning part, allocated on the first fragment.
    fn reasoning_index(&mut self) -> u32 {
        if let Some(index) = self.reasoning {
            return index;
        }
        let index = self.push(Slot::Reasoning(String::new()));
        self.reasoning = Some(index);
        index
    }

    /// The audio part, allocated on the first chunk.
    fn audio_index(&mut self, media_type: &str, format: Option<String>) -> u32 {
        if let Some(index) = self.audio {
            return index;
        }
        let index = self.push(Slot::Audio {
            format,
            media_type: media_type.to_owned(),
            bytes: Vec::new(),
        });
        self.audio = Some(index);
        index
    }

    /// One more part.
    fn push(&mut self, slot: Slot) -> u32 {
        let index = u32::try_from(self.parts.len()).unwrap_or(u32::MAX);
        self.parts.push(slot);
        index
    }

    /// Keep the first failure, because it is the one that explains the rest.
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
#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use serde_json::json;

    use super::*;
    use crate::inference::driver::frames::{Event, List, ResponseStream};
    use crate::inference::{FinishReason, Stream as _};

    fn requested() -> ModelRef {
        ModelRef::new("dashscope/qwen3-vl-plus").unwrap()
    }

    fn assembler() -> Assembler {
        Assembler::new(
            "dashscope",
            requested(),
            Some("req-1".to_owned()),
            Vec::new(),
        )
    }

    fn frame(value: Value) -> String {
        value.to_string()
    }

    fn text_frame(text: &str) -> String {
        frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"role": "assistant", "content": [{"text": text}]}
            }]}
        }))
    }

    fn terminal_frame(reason: &str) -> String {
        frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": reason,
                "message": {"role": "assistant", "content": ""}
            }]},
            "usage": {"input_tokens": 3, "output_tokens": 2},
            "model": "qwen3-vl-plus-2026-01-01",
            "request_id": "body-1"
        }))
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
    fn text_fragments_become_events_and_one_assembled_turn() {
        let mut assembler = assembler();
        let start = assembler.apply(&text_frame("hel")).unwrap().unwrap();
        assert!(matches!(start, StreamEvent::Start { .. }));
        let first = assembler.drain().unwrap().unwrap();
        assert!(matches!(first, StreamEvent::Text { index: 0, ref text } if text == "hel"));
        let text = assembler.apply(&text_frame("lo")).unwrap().unwrap();
        assert!(matches!(text, StreamEvent::Text { index: 0, ref text } if text == "lo"));

        let part_end = assembler.apply(&terminal_frame("stop")).unwrap().unwrap();
        assert_eq!(part_end, StreamEvent::PartEnd { index: 0 });
        let end = assembler.drain().unwrap().unwrap();
        assert!(matches!(
            end,
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        assert!(assembler.drain().is_none());
        assert!(assembler.settled());
        let answer = assembler.result().unwrap();
        assert_eq!(answer.message.content.as_text(), "hello");
        assert_eq!(answer.model.as_str(), "dashscope/qwen3-vl-plus-2026-01-01");
        assert_eq!(answer.outcome.receipt.request_id.as_deref(), Some("body-1"));
        assert_eq!(answer.outcome.usage.input_tokens, 3);
    }

    #[test]
    fn reasoning_and_text_are_separate_parts_and_separate_events() {
        let mut assembler = assembler();
        assembler.apply(&text_frame("x")).unwrap();
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::Text { ref text, .. } if text == "x"
        ));
        let reasoning = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"role": "assistant", "reasoning_content": "why"}
            }]}
        }));
        let event = assembler.apply(&reasoning).unwrap().unwrap();
        assert!(
            matches!(event, StreamEvent::Reasoning { index: 1, ref text, .. } if text == "why")
        );
        assert!(
            !assembler.settled(),
            "a stream with no terminal frame is still assembling"
        );

        // A terminal frame turns what has arrived into an answer.
        assembler.apply(&terminal_frame("stop")).unwrap();
        let answer = assembler.result().unwrap();
        let parts = &answer.message.content.0;
        assert!(matches!(&parts[0], Part::Text { text, .. } if text == "x"));
        assert!(matches!(&parts[1], Part::Reasoning { text, .. } if text == "why"));
    }

    #[test]
    fn a_tool_call_is_named_first_its_arguments_follow_and_it_replays_as_one_part() {
        let mut assembler = assembler();
        assembler.apply(&text_frame("")).unwrap();
        let first = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"role": "assistant", "content": "", "tool_calls": [{
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "read", "arguments": ""}
                }]}
            }]}
        }));
        let event = assembler.apply(&first).unwrap().unwrap();
        assert!(matches!(
            event,
            StreamEvent::ToolCall { index: 0, ref id, ref name, ref args }
                if id.as_deref() == Some("call_1") && name.as_deref() == Some("read") && args.is_empty()
        ));

        let second = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"role": "assistant", "content": "", "tool_calls": [{
                    "index": 0, "function": {"arguments": "{\"path\":\"a\"}"}
                }]}
            }]}
        }));
        let event = assembler.apply(&second).unwrap().unwrap();
        assert!(matches!(
            event,
            StreamEvent::ToolCall { index: 0, id: None, name: None, ref args }
                if args == "{\"path\":\"a\"}"
        ));

        let part_end = assembler
            .apply(&terminal_frame("tool_calls"))
            .unwrap()
            .unwrap();
        assert_eq!(part_end, StreamEvent::PartEnd { index: 0 });
        let end = assembler.drain().unwrap().unwrap();
        assert!(matches!(
            end,
            StreamEvent::End {
                finish: FinishReason::ToolCalls
            }
        ));
        assert!(assembler.drain().is_none());
        let answer = assembler.result().unwrap();
        let call = answer.message.content.tool_calls()[0];
        assert_eq!(call.id, "call_1");
        assert_eq!(call.name.as_str(), "read");
        assert_eq!(call.arguments.raw(), "{\"path\":\"a\"}");
    }

    #[test]
    fn several_tool_calls_in_one_frame_are_all_handed_over() {
        let mut assembler = assembler();
        assembler.apply(&text_frame("")).unwrap();
        let calls = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"role": "assistant", "content": "", "tool_calls": [
                    {"index": 0, "id": "call_1", "function": {"name": "a", "arguments": ""}},
                    {"index": 1, "id": "call_2", "function": {"name": "b", "arguments": ""}}
                ]}
            }]}
        }));
        let first = assembler.apply(&calls).unwrap().unwrap();
        assert!(
            matches!(first, StreamEvent::ToolCall { ref id, .. } if id.as_deref() == Some("call_1"))
        );
        let second = assembler.drain().unwrap().unwrap();
        assert!(
            matches!(second, StreamEvent::ToolCall { ref id, .. } if id.as_deref() == Some("call_2"))
        );
        assert!(assembler.drain().is_none());
    }

    #[test]
    fn a_malformed_tool_call_index_is_refused_rather_than_treated_as_missing() {
        for bad_index in [json!("zero"), json!(1.5), json!(-1)] {
            let mut assembler = assembler();
            assembler.apply(&text_frame("")).unwrap();
            let bad = frame(json!({
                "output": {"choices": [{
                    "index": 0,
                    "finish_reason": null,
                    "message": {"role": "assistant", "content": "", "tool_calls": [{
                        "index": bad_index, "id": "call_1",
                        "function": {"name": "read", "arguments": "{}"}
                    }]}
                }]}
            }));
            let error = assembler.apply(&bad).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{bad_index}");
            assert_eq!(
                error.field.as_deref(),
                Some("output.choices[0].message.tool_calls[0].index")
            );
            assert_eq!(assembler.result().unwrap_err().kind, ErrorKind::Unusable);
        }
    }

    #[test]
    fn a_tool_call_without_an_index_falls_back_to_its_position() {
        let mut assembler = assembler();
        assembler.apply(&text_frame("")).unwrap();
        let calls = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_1", "function": {"name": "a", "arguments": "{}"}},
                    {"id": "call_2", "function": {"name": "b", "arguments": "{}"}}
                ]}
            }]}
        }));
        let first = assembler.apply(&calls).unwrap().unwrap();
        assert!(
            matches!(&first, StreamEvent::ToolCall { id, .. } if id.as_deref() == Some("call_1"))
        );
        let second = assembler.drain().unwrap().unwrap();
        assert!(
            matches!(&second, StreamEvent::ToolCall { id, .. } if id.as_deref() == Some("call_2"))
        );
    }

    #[test]
    fn a_null_tool_call_index_falls_back_to_its_position_like_a_missing_one() {
        let mut assembler = assembler();
        assembler.apply(&text_frame("")).unwrap();
        let calls = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"role": "assistant", "content": "", "tool_calls": [
                    {"index": null, "id": "call_1", "function": {"name": "a", "arguments": "{}"}},
                    {"index": null, "id": "call_2", "function": {"name": "b", "arguments": "{}"}}
                ]}
            }]}
        }));
        let first = assembler.apply(&calls).unwrap().unwrap();
        assert!(
            matches!(&first, StreamEvent::ToolCall { index: 0, id, .. } if id.as_deref() == Some("call_1"))
        );
        let second = assembler.drain().unwrap().unwrap();
        assert!(
            matches!(&second, StreamEvent::ToolCall { index: 1, id, .. } if id.as_deref() == Some("call_2"))
        );
    }

    #[test]
    fn a_terminal_frame_may_carry_only_its_finish_reason() {
        let mut assembler = assembler();
        assembler.apply(&text_frame("hello")).unwrap();
        assembler.drain().unwrap().unwrap();
        let terminal = frame(json!({
            "output": {"choices": [{"index": 0, "finish_reason": "stop"}]},
            "usage": {"input_tokens": 2, "output_tokens": 1}
        }));
        let event = assembler.apply(&terminal).unwrap().unwrap();
        assert_eq!(event, StreamEvent::PartEnd { index: 0 });
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        assert_eq!(
            assembler.result().unwrap().message.content.as_text(),
            "hello"
        );
    }

    #[test]
    fn a_streaming_null_finish_reason_is_not_a_finish() {
        let mut assembler = assembler();
        let frame = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": "null",
                "message": {"role": "assistant", "content": [{"text": "still here"}]}
            }]}
        }));
        let event = assembler.apply(&frame).unwrap().unwrap();
        assert!(matches!(event, StreamEvent::Start { .. }));
        let text = assembler.drain().unwrap().unwrap();
        assert!(matches!(text, StreamEvent::Text { .. }));
        assert!(!assembler.settled());
    }

    #[test]
    fn a_usage_only_frame_is_not_a_terminal_frame_and_does_not_lose_the_usage() {
        let mut assembler = assembler();
        let usage = frame(json!({
            "output": {"choices": []},
            "usage": {"input_tokens": 9, "output_tokens": 0}
        }));
        let start = assembler.apply(&usage).unwrap().unwrap();
        assert!(matches!(start, StreamEvent::Start { .. }));
        let event = assembler.drain().unwrap().unwrap();
        assert!(matches!(event, StreamEvent::Usage { usage } if usage.input_tokens == 9));
        assert!(!assembler.settled(), "a usage frame is not the end");
        assembler.apply(&text_frame("ok")).unwrap();
        assembler.apply(&terminal_frame("stop")).unwrap();
        assert_eq!(assembler.result().unwrap().outcome.usage.input_tokens, 3);
    }

    #[test]
    fn an_audio_fragment_becomes_a_chunk_with_a_template_on_the_first_one() {
        let mut assembler = assembler();
        assembler.apply(&text_frame("")).unwrap();
        let first = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"content": [{"audio": {"data": "AQID", "format": "wav"}}]}
            }]}
        }));
        let event = assembler.apply(&first).unwrap().unwrap();
        assert!(matches!(
            &event,
            StreamEvent::Chunk { index: 0, bytes, template: Some(Part::Audio { format: Some(format), .. }) }
                if bytes == &[1, 2, 3] && format == "wav"
        ));
        let second = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"content": [{"audio": {"data": "BAUG"}}]}
            }]}
        }));
        let event = assembler.apply(&second).unwrap().unwrap();
        assert!(matches!(
            event,
            StreamEvent::Chunk { bytes, template: None, .. } if bytes == vec![4, 5, 6]
        ));
        let part_end = assembler.apply(&terminal_frame("stop")).unwrap().unwrap();
        assert_eq!(part_end, StreamEvent::PartEnd { index: 0 });
        assert!(matches!(
            assembler.drain().unwrap().unwrap(),
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        assert!(assembler.drain().is_none());
        assert!(matches!(
            assembler.result().unwrap().message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { ref bytes, .. },
                ..
            } if bytes == &[1, 2, 3, 4, 5, 6]
        ));
    }

    #[test]
    fn invalid_base64_stops_the_stream_with_unusable() {
        let mut assembler = assembler();
        let bad = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"content": [{"audio": {"data": "not base64!"}}]}
            }]}
        }));
        let error = assembler.apply(&bad).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(assembler.result().unwrap_err().kind, ErrorKind::Unusable);
    }

    #[test]
    fn an_error_frame_stops_the_stream_with_its_own_kind() {
        let mut assembler = assembler();
        let error = assembler
            .apply(r#"{"code":"InvalidParameter","message":"bad","request_id":"r1"}"#)
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.message.contains("r1"), "{error:?}");
        assert_eq!(assembler.result().unwrap_err().kind, ErrorKind::Invalid);
    }

    #[test]
    fn a_frame_with_neither_choices_nor_usage_is_refused() {
        let mut assembler = assembler();
        let error = assembler.apply(r#"{"request_id":"body-1"}"#).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        let error = assembler.apply(r#"{"output":{"choices":[]}}"#).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
    }

    #[test]
    fn a_frame_that_is_not_json_is_unusable() {
        let mut assembler = assembler();
        let error = assembler.apply("<html>bad gateway</html>").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("event"));
    }

    #[test]
    fn a_frame_after_the_terminal_one_is_refused() {
        let mut assembler = assembler();
        assembler.apply(&text_frame("hi")).unwrap();
        assembler.apply(&terminal_frame("stop")).unwrap();
        let error = assembler.apply(&text_frame("more")).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
    }

    #[test]
    fn a_tool_call_without_an_id_by_the_end_is_refused() {
        let mut assembler = assembler();
        let partial = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"content": "", "tool_calls": [{
                    "index": 0, "function": {"name": "read", "arguments": "{}"}
                }]}
            }]}
        }));
        assembler.apply(&partial).unwrap();
        let error = assembler.apply(&terminal_frame("tool_calls")).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert!(error.message.contains("id"), "{error:?}");
    }

    #[test]
    fn a_bad_argument_fragment_at_the_end_is_refused_rather_than_handed_over() {
        let mut assembler = assembler();
        let partial = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"content": "", "tool_calls": [{
                    "index": 0, "id": "call_1", "function": {"name": "read", "arguments": "{"}
                }]}
            }]}
        }));
        assembler.apply(&partial).unwrap();
        let error = assembler.apply(&terminal_frame("tool_calls")).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
    }

    #[test]
    fn delta_parts_close_in_ascending_index_order_before_end() {
        let mut assembler = assembler();
        let mut events = Vec::new();
        let reasoning = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"role": "assistant", "reasoning_content": "why"}
            }]}
        }));
        let tool = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"content": "", "tool_calls": [{
                    "index": 0, "id": "call_1", "function": {"name": "read", "arguments": "{}"}
                }]}
            }]}
        }));
        for data in [
            reasoning.clone(),
            tool.clone(),
            text_frame("hel"),
            text_frame("lo"),
        ] {
            let event = assembler.apply(&data).unwrap();
            push_events(&mut assembler, event, &mut events);
        }
        let event = assembler.apply(&terminal_frame("tool_calls")).unwrap();
        push_events(&mut assembler, event, &mut events);

        let ends: Vec<(usize, u32)> = events
            .iter()
            .enumerate()
            .filter_map(|(at, event)| match event {
                StreamEvent::PartEnd { index } => Some((at, *index)),
                _ => None,
            })
            .collect();
        assert_eq!(
            ends.iter().map(|(_, index)| *index).collect::<Vec<_>>(),
            vec![0, 1, 2],
            "ascending index order, once each: {events:?}"
        );
        let end_at = events.len() - 1;
        assert!(matches!(
            events[end_at],
            StreamEvent::End {
                finish: FinishReason::ToolCalls
            }
        ));
        for (part_end_at, index) in ends {
            let last_content = events
                .iter()
                .enumerate()
                .filter_map(|(at, event)| match event {
                    StreamEvent::Text { index: i, .. }
                    | StreamEvent::Reasoning { index: i, .. }
                    | StreamEvent::ToolCall { index: i, .. }
                        if *i == index =>
                    {
                        Some(at)
                    }
                    _ => None,
                })
                .max()
                .unwrap();
            assert!(
                last_content < part_end_at && part_end_at < end_at,
                "PartEnd({index}) follows its content and precedes End: {events:?}"
            );
        }
    }

    #[test]
    fn whole_media_parts_end_immediately_and_are_not_repeated_at_settle() {
        let mut assembler = assembler();
        let mut events = Vec::new();
        let frame_with_image_and_text = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"role": "assistant", "content": [
                    {"image": "https://example.com/a.png?sig=1"},
                    {"text": "caption"}
                ]}
            }]}
        }));
        let event = assembler.apply(&frame_with_image_and_text).unwrap();
        push_events(&mut assembler, event, &mut events);
        assert!(
            matches!(events[1], StreamEvent::Part { index: 0, .. }),
            "{events:?}"
        );
        assert_eq!(
            events[2],
            StreamEvent::PartEnd { index: 0 },
            "the whole part closes immediately after its Part: {events:?}"
        );
        assert!(matches!(events[3], StreamEvent::Text { index: 1, .. }));

        let event = assembler.apply(&terminal_frame("stop")).unwrap();
        push_events(&mut assembler, event, &mut events);
        let part_ends: Vec<u32> = events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::PartEnd { index } => Some(*index),
                _ => None,
            })
            .collect();
        assert_eq!(
            part_ends,
            vec![0, 1],
            "the whole part is not ended twice at settle: {events:?}"
        );
        assert!(matches!(
            events.last(),
            Some(StreamEvent::End {
                finish: FinishReason::Stop
            })
        ));
    }

    #[test]
    fn a_url_audio_part_ends_immediately_and_settle_emits_only_end() {
        let mut assembler = assembler();
        let frame_with_url_audio = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"content": [{"audio": {"url": "https://example.com/a.wav"}}]}
            }]}
        }));
        let mut events = Vec::new();
        let event = assembler.apply(&frame_with_url_audio).unwrap();
        push_events(&mut assembler, event, &mut events);
        assert!(
            matches!(
                &events[1],
                StreamEvent::Part {
                    index: 0,
                    part: Part::Audio { .. }
                }
            ),
            "{events:?}"
        );
        assert_eq!(events[2], StreamEvent::PartEnd { index: 0 });

        let event = assembler.apply(&terminal_frame("stop")).unwrap();
        push_events(&mut assembler, event, &mut events);
        assert_eq!(
            events.len(),
            4,
            "only End follows the whole part: {events:?}"
        );
        assert!(matches!(
            events[3],
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
    }

    #[test]
    fn settling_moves_every_part_kind_into_the_answer_before_closing_deltas() {
        let mut assembler = assembler();
        let mut events = Vec::new();
        let mixed = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {
                    "role": "assistant",
                    "reasoning_content": "why",
                    "content": [
                        {"text": "hello"},
                        {"image": "data:image/png;base64,AQID"},
                        {"audio": {"data": "BAUG", "format": "wav"}}
                    ],
                    "tool_calls": [{
                        "index": 0, "id": "call_1",
                        "function": {"name": "read", "arguments": "{\"path\":\"/a\"}"}
                    }]
                }
            }]}
        }));
        let event = assembler.apply(&mixed).unwrap();
        push_events(&mut assembler, event, &mut events);
        let event = assembler.apply(&terminal_frame("tool_calls")).unwrap();
        push_events(&mut assembler, event, &mut events);

        let part_ends: Vec<u32> = events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::PartEnd { index } => Some(*index),
                _ => None,
            })
            .collect();
        assert_eq!(
            part_ends,
            vec![2, 0, 1, 3, 4],
            "the whole part closes when it arrives, then delta parts in index order: {events:?}"
        );
        assert!(matches!(
            events.last(),
            Some(StreamEvent::End {
                finish: FinishReason::ToolCalls
            })
        ));

        let answer = assembler.result().unwrap();
        let parts = &answer.message.content.0;
        assert!(matches!(
            &parts[0],
            Part::Reasoning { text, source, .. }
                if text == "why" && source.as_deref() == Some("dashscope")
        ));
        assert!(matches!(&parts[1], Part::Text { text, .. } if text == "hello"));
        assert!(matches!(
            &parts[2],
            Part::Image {
                source: MediaSource::Inline { media_type, bytes }
            } if media_type == "image/png" && bytes == &[1, 2, 3]
        ));
        assert!(matches!(
            &parts[3],
            Part::Audio {
                source: MediaSource::Inline { bytes, .. },
                format: Some(format),
                ..
            } if bytes == &[4, 5, 6] && format == "wav"
        ));
        let call = answer.message.content.tool_calls()[0];
        assert_eq!(call.id, "call_1");
        assert_eq!(call.name.as_str(), "read");
        assert_eq!(call.arguments.raw(), "{\"path\":\"/a\"}");
    }

    #[test]
    fn failed_and_truncated_streams_emit_no_part_end() {
        let mut truncated = assembler();
        let mut events = Vec::new();
        let event = truncated.apply(&text_frame("x")).unwrap();
        push_events(&mut truncated, event, &mut events);
        assert!(truncated.drain().is_none());
        assert_eq!(truncated.result().unwrap_err().kind, ErrorKind::Truncated);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, StreamEvent::PartEnd { .. }))
        );

        let mut failed = assembler();
        let mut events = Vec::new();
        let partial = frame(json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"content": "", "tool_calls": [{
                    "index": 0, "function": {"name": "read", "arguments": "{}"}
                }]}
            }]}
        }));
        let event = failed.apply(&partial).unwrap();
        push_events(&mut failed, event, &mut events);
        let error = failed.apply(&terminal_frame("tool_calls")).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert!(
            failed.drain().is_none(),
            "a failed settle leaves no PartEnd queued"
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, StreamEvent::PartEnd { .. }))
        );
    }

    #[tokio::test]
    async fn the_shared_frame_loop_hands_over_queued_events_and_ends_cleanly() {
        let frames = vec![
            Event {
                data: text_frame("a"),
            },
            Event {
                data: text_frame("b"),
            },
            Event {
                data: String::new(),
            },
            Event {
                data: terminal_frame("stop"),
            },
        ];
        let mut stream = ResponseStream::new(
            assembler(),
            List::new(frames),
            std::time::Duration::from_secs(1),
        );
        let mut texts = String::new();
        let mut ended = false;
        while let Some(event) = stream.next().await {
            match event.unwrap() {
                StreamEvent::Text { text, .. } => texts.push_str(&text),
                StreamEvent::End { finish } => {
                    assert_eq!(finish, FinishReason::Stop);
                    ended = true;
                }
                _ => {}
            }
        }
        assert_eq!(texts, "ab");
        assert!(ended);
        let answer = Box::new(stream).result().unwrap();
        assert_eq!(answer.message.content.as_text(), "ab");
    }

    fn official_search_results() -> Value {
        json!([{
            "url": "https://www.sina.cn/news/detail/5366647989994682.html",
            "title": "杭州11 月18 日16 时三小时天气预报",
            "index": 1,
            "icon": "https://img.alicdn.com/imgextra/i2/O1CN01mvEkNg1mbgbrppM5C_!!6000000004973-55-tps-32-32.svg",
            "site_name": "新浪网"
        }])
    }

    #[test]
    fn streamed_search_sources_match_the_non_streaming_answer() {
        let results = official_search_results();
        let mut assembler = assembler();
        let first = frame(json!({
            "output": {
                "choices": [{
                    "index": 0,
                    "finish_reason": null,
                    "message": {"role": "assistant", "content": [{"text": "hello [1]"}]}
                }],
                "search_info": {"search_results": []}
            }
        }));
        let second = frame(json!({
            "output": {
                "choices": [{
                    "index": 0,
                    "finish_reason": null,
                    "message": {"role": "assistant", "content": [{"text": " world [ref_1]"}]}
                }],
                "search_info": {"search_results": results.clone()}
            }
        }));
        let terminal = frame(json!({
            "output": {
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": ""}
                }],
                "search_info": {"search_results": results.clone()}
            },
            "usage": {"input_tokens": 3, "output_tokens": 2},
            "model": "qwen3-vl-plus-2026-01-01",
            "request_id": "body-1"
        }));
        let mut events = Vec::new();
        for data in [first, second, terminal] {
            let event = assembler.apply(&data).unwrap();
            push_events(&mut assembler, event, &mut events);
        }
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, StreamEvent::Part { .. })),
            "no stream event carries citations: {events:?}"
        );
        let streamed = assembler.result().unwrap();
        let Part::Text {
            text,
            citations,
            transcript,
        } = &streamed.message.content.0[0]
        else {
            panic!("the answer should carry one text part");
        };
        assert_eq!(text, "hello [1] world [ref_1]");
        assert_eq!(transcript, &None);
        assert_eq!(
            citations.len(),
            1,
            "repeated frames do not duplicate sources: {citations:?}"
        );
        assert_eq!(
            citations[0].location,
            crate::message::CitationLocation::Unknown {
                wire_type: None,
                raw: results[0].clone(),
            }
        );

        let whole = response::parse(
            &json!({
                "output": {
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": [{"text": "hello [1] world [ref_1]"}]
                        }
                    }],
                    "search_info": {"search_results": results}
                },
                "usage": {"input_tokens": 3, "output_tokens": 2},
                "model": "qwen3-vl-plus-2026-01-01",
                "request_id": "body-1"
            }),
            "dashscope",
            &requested(),
            Some("req-1".to_owned()),
        )
        .unwrap();
        assert_eq!(
            streamed.message, whole.choices[0].message,
            "the streamed and whole answers carry the same parts and citations"
        );
    }

    #[test]
    fn streamed_search_sources_without_text_use_a_separate_empty_text_part() {
        let results = official_search_results();
        let mut assembler = assembler();
        let mut events = Vec::new();
        let reasoning = frame(json!({
            "output": {
                "choices": [{
                    "index": 0,
                    "finish_reason": null,
                    "message": {"role": "assistant", "reasoning_content": "why"}
                }],
                "search_info": {"search_results": results}
            }
        }));
        let event = assembler.apply(&reasoning).unwrap();
        push_events(&mut assembler, event, &mut events);
        let event = assembler.apply(&terminal_frame("stop")).unwrap();
        push_events(&mut assembler, event, &mut events);
        let answer = assembler.result().unwrap();
        let parts = &answer.message.content.0;
        assert_eq!(parts.len(), 2);
        assert!(matches!(&parts[0], Part::Reasoning { .. }));
        assert!(matches!(
            &parts[1],
            Part::Text { text, citations, transcript }
                if text.is_empty() && citations.len() == 1 && transcript.is_none()
        ));
    }

    #[test]
    fn a_malformed_search_info_in_a_frame_is_unusable_at_its_output_coordinate() {
        let mut assembler = assembler();
        let bad = frame(json!({
            "output": {
                "choices": [{
                    "index": 0,
                    "finish_reason": null,
                    "message": {"role": "assistant", "content": [{"text": "hi"}]}
                }],
                "search_info": "not an object"
            }
        }));
        let error = assembler.apply(&bad).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output.search_info"));
        assert_eq!(assembler.result().unwrap_err().kind, ErrorKind::Unusable);
    }
}
