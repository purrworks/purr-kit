//! An H3 image stream: one result per image, reordered by the index the event names.
//!
//! The vendor pushes completions in the order they finish, not in the order they were asked for. The
//! `image_index` on each event is the image's place in the answer, so the assembler keys its results
//! by that index and the final turn is sorted rather than appended. The streamed `Part` and
//! `PartEnd` events are emitted at `completed` in that sorted final order, so their indices are the
//! images' final content positions rather than completion order or the vendor's `image_index`. A
//! failed image is a warning, not an `Image` part, and a stream with no `completed` event is
//! `Truncated`. A `base_resp` and `trace_id` pair is tolerated defensively; the H3 documentation does
//! not promise one.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde_json::{Map, Value, json};

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::frames::StreamAssembler;
use crate::inference::driver::minimax::error::validate_envelope;
use crate::inference::driver::minimax::media;
use crate::inference::{GenerateResponse, ModelRef, StreamEvent};
use crate::message::{Content, MediaSource, Message, Part, Role};

use super::options::ImageOutputFormat;
use super::response;

/// One image that arrived, with the native facts its part does not carry.
#[derive(Debug)]
struct Record {
    part: Part,
    size: Option<String>,
    revised_prompt: Option<String>,
    output_format: Option<String>,
}

/// Frames in, image parts out, and the turn the `completed` event settles.
#[derive(Debug)]
pub(crate) struct Assembler {
    vendor: String,
    requested: ModelRef,
    request_id: Option<String>,
    prefix: &'static str,
    prompt: String,
    requested_format: Option<ImageOutputFormat>,
    expected: Option<u32>,
    images: BTreeMap<u32, Record>,
    seen: BTreeSet<u32>,
    warnings: Vec<crate::Warning>,
    failures: Vec<Error>,
    usage: Value,
    model: Option<String>,
    created: Option<Value>,
    completed_request_id: Option<String>,
    pending: VecDeque<StreamEvent>,
    answer: Option<Result<GenerateResponse>>,
    failure: Option<Error>,
    started: bool,
}

impl Assembler {
    /// One per stream.
    pub(crate) fn new(
        vendor: impl Into<String>,
        requested: ModelRef,
        request_id: Option<String>,
        prompt: String,
        requested_format: Option<ImageOutputFormat>,
        expected: Option<u32>,
        edit: bool,
    ) -> Self {
        Self {
            vendor: vendor.into(),
            requested,
            request_id,
            prefix: if edit {
                "image_edit"
            } else {
                "image_generation"
            },
            prompt,
            requested_format,
            expected,
            images: BTreeMap::new(),
            seen: BTreeSet::new(),
            warnings: Vec::new(),
            failures: Vec::new(),
            usage: Value::Null,
            model: None,
            created: None,
            completed_request_id: None,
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
            "the image stream ended before its completed event",
        )
        .at("stream"))
    }

    fn feed(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        let frame: Value = serde_json::from_str(data).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("an image stream frame is not JSON: {error}"),
            )
            .at("event")
        })?;
        if let Some(error) = crate::inference::driver::minimax::error::body_error(&frame) {
            return Err(error);
        }
        if self.settled() {
            return Err(Error::new(
                ErrorKind::Unusable,
                "an image event arrived after the stream settled",
            )
            .at("event"));
        }
        if !self.started {
            self.started = true;
            self.pending.push_back(StreamEvent::Start {
                request_id: self.request_id.clone(),
                response_id: None,
            });
        }
        self.common(&frame)?;
        let kind = frame["type"].as_str().ok_or_else(|| {
            Error::new(ErrorKind::Unusable, "an image event names no type").at("event.type")
        })?;
        let suffix = kind.strip_prefix(self.prefix).ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                format!(
                    "this stream is a {:?} stream, and an event names {kind:?}",
                    self.prefix
                ),
            )
            .at("event.type")
        })?;
        match suffix {
            ".partial_succeeded" => self.succeeded(&frame)?,
            ".partial_failed" => self.failed(&frame)?,
            ".completed" => self.completed(&frame)?,
            other => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("an image event names {other:?}, which this driver does not read"),
                )
                .at("event.type"));
            }
        }
        Ok(self.pending.pop_front())
    }

    /// The fields every event may carry.
    fn common(&mut self, frame: &Value) -> Result<()> {
        validate_envelope(frame, "event")?;
        if let Some(created) = frame.get("created").filter(|value| !value.is_null()) {
            if !created.is_u64() {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "an image event's created timestamp is not an integer",
                )
                .at("event.created"));
            }
            self.created = Some(created.clone());
        }
        if let Some(model) = frame.get("model").filter(|value| !value.is_null()) {
            let model = model.as_str().ok_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    "an image event's model is not a string",
                )
                .at("event.model")
            })?;
            self.model = Some(model.to_owned());
        }
        Ok(())
    }

    /// One image succeeded.
    fn succeeded(&mut self, frame: &Value) -> Result<()> {
        only_fields(
            frame,
            &[
                "type",
                "created",
                "model",
                "image_index",
                "url",
                "size",
                "output_format",
                "revised_prompt",
                "base_resp",
                "trace_id",
            ],
            "event",
        )?;
        let index = self.index(frame)?;
        let url = frame["url"].as_str().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "a succeeded event carries no URL string",
            )
            .at("event.url")
        })?;
        let at = format!("event[image_index={index}].url");
        let url = media::read_url(url, at.as_str())?;
        let format = match frame.get("output_format").filter(|value| !value.is_null()) {
            None => None,
            Some(value) => {
                let format = value.as_str().ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        "an image event's output format is not a string",
                    )
                    .at("event.output_format")
                })?;
                media::image_media_type(Some(format), "event.output_format")?;
                Some(format.to_owned())
            }
        };
        let chosen = format.clone().or_else(|| {
            self.requested_format
                .map(|format| format.as_str().to_owned())
        });
        let media_type = media::image_media_type(chosen.as_deref(), "event.output_format")?;
        let revised_prompt = match frame.get("revised_prompt").filter(|value| !value.is_null()) {
            None => None,
            Some(value) => Some(
                value
                    .as_str()
                    .ok_or_else(|| {
                        Error::new(
                            ErrorKind::Unusable,
                            "an image event's revised prompt is not a string",
                        )
                        .at("event.revised_prompt")
                    })?
                    .to_owned(),
            ),
        };
        let size = match frame.get("size").filter(|value| !value.is_null()) {
            None => None,
            Some(value) => Some(
                value
                    .as_str()
                    .filter(|size| !size.is_empty())
                    .ok_or_else(|| {
                        Error::new(
                            ErrorKind::Unusable,
                            "an image event's size is not a non-empty string",
                        )
                        .at("event.size")
                    })?
                    .to_owned(),
            ),
        };
        if let Some(revised) = &revised_prompt
            && revised != &self.prompt
        {
            self.warnings.push(crate::Warning {
                field: crate::Field::Messages,
                code: "prompt_revised".to_owned(),
                message: format!("image {index} was drawn from a revised prompt: {revised}"),
            });
        }
        self.warnings.push(crate::Warning {
            field: crate::Field::Output,
            code: "expiring_url".to_owned(),
            message: format!(
                "image {index} came back as a URL that may expire; save it if the conversation \
                 needs it"
            ),
        });
        self.images.insert(
            index,
            Record {
                part: Part::Image {
                    source: MediaSource::Url {
                        media_type: media_type.to_owned(),
                        url: url.to_owned(),
                    },
                },
                size,
                revised_prompt,
                output_format: format,
            },
        );
        Ok(())
    }

    /// One image failed, and the rest are unaffected.
    fn failed(&mut self, frame: &Value) -> Result<()> {
        only_fields(
            frame,
            &[
                "type",
                "created",
                "model",
                "image_index",
                "code",
                "message",
                "base_resp",
                "trace_id",
            ],
            "event",
        )?;
        let index = self.index(frame)?;
        let code = match frame.get("code") {
            Some(Value::String(code)) if !code.is_empty() => code.clone(),
            Some(Value::Number(code)) => code.to_string(),
            _ => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "a failed image event carries no code",
                )
                .at("event.code"));
            }
        };
        let message = frame["message"]
            .as_str()
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    "a failed image event carries no message string",
                )
                .at("event.message")
            })?
            .to_owned();
        self.warnings.push(crate::Warning {
            field: crate::Field::Output,
            code: "image_failed".to_owned(),
            message: format!("image {index} failed: {message} ({code})"),
        });
        self.failures.push(
            crate::inference::driver::minimax::error::item_error(&code, &message)
                .at(format!("event[image_index={index}]")),
        );
        Ok(())
    }

    /// The image index, checked against the set of answers and the request's count.
    fn index(&mut self, frame: &Value) -> Result<u32> {
        let index = frame["image_index"].as_u64().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "an image event carries no integer image_index",
            )
            .at("event.image_index")
        })?;
        let index = u32::try_from(index).map_err(|_| {
            Error::new(
                ErrorKind::Unusable,
                "an image event's index is larger than this driver can carry",
            )
            .at("event.image_index")
        })?;
        if let Some(expected) = self.expected
            && index >= expected
        {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("an image event names index {index} of {expected}"),
            )
            .at("event.image_index"));
        }
        if !self.seen.insert(index) {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("two image events name index {index}"),
            )
            .at("event.image_index"));
        }
        Ok(index)
    }

    /// The terminal event, which carries the account and the request id.
    fn completed(&mut self, frame: &Value) -> Result<()> {
        only_fields(
            frame,
            &[
                "type",
                "created",
                "model",
                "usage",
                "request_id",
                "base_resp",
                "trace_id",
            ],
            "event",
        )?;
        if let Some(expected) = self.expected
            && (self.seen.len() as u32) < expected
        {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "the image stream completed after {} of {expected} images",
                    self.seen.len()
                ),
            )
            .at("event"));
        }
        if self.images.is_empty() {
            return Err(self.failures.first().cloned().unwrap_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    "the image stream completed without a successful image",
                )
                .at("event")
            }));
        }
        self.usage = frame["usage"].clone();
        if let Some(value) = frame.get("request_id").filter(|value| !value.is_null()) {
            let request_id = value.as_str().ok_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    "the completed event's request_id is not a string",
                )
                .at("event.request_id")
            })?;
            if !request_id.is_empty() {
                self.completed_request_id = Some(request_id.to_owned());
            }
        }
        let usage = response::usage(&self.usage, self.images.len() as u64)?;
        let request_id = self
            .completed_request_id
            .clone()
            .or_else(|| self.request_id.clone());
        let model = match self.model.as_deref() {
            Some(name) if !name.is_empty() => {
                crate::inference::driver::model::answering_model(&self.vendor, name).map_err(
                    |_| {
                        Error::new(
                            ErrorKind::Unusable,
                            "the answering model name is not one this crate can carry",
                        )
                        .at("event.model")
                    },
                )?
            }
            _ => self.requested.clone(),
        };
        let mut parts = Vec::with_capacity(self.images.len() + 1);
        let mut native_images = Vec::with_capacity(self.images.len());
        for (index, record) in &self.images {
            parts.push(record.part.clone());
            let mut native = Map::new();
            native.insert("image_index".to_owned(), json!(index));
            if let Some(size) = &record.size {
                native.insert("size".to_owned(), json!(size));
            }
            if let Some(revised) = &record.revised_prompt {
                native.insert("revised_prompt".to_owned(), json!(revised));
            }
            if let Some(format) = &record.output_format {
                native.insert("output_format".to_owned(), json!(format));
            }
            native_images.push(Value::Object(native));
        }
        let mut native = Map::new();
        native.insert("images".to_owned(), Value::Array(native_images));
        if !self.usage.is_null() {
            native.insert("usage".to_owned(), self.usage.clone());
        }
        if let Some(created) = &self.created {
            native.insert("created".to_owned(), created.clone());
        }
        parts.push(Part::Data {
            media_type: Some("application/json".to_owned()),
            value: Value::Object(native),
        });
        let answer = GenerateResponse {
            model,
            message: Message {
                role: Role::Assistant,
                content: Content::new(parts),
                metadata: None,
            },
            finish: crate::FinishReason::Stop,
            outcome: crate::Outcome {
                receipt: crate::Receipt {
                    request_id,
                    response_id: None,
                },
                usage: usage.clone(),
            },
            warnings: std::mem::take(&mut self.warnings),
        };
        self.answer = Some(Ok(answer));
        // Image indices name places in the final content, which only exists once every image has
        // finished: failures compact the list and the native record is appended after the images.
        // The images themselves are already sorted by vendor image index, so their final positions
        // are 0..len and the trailing native record is never streamed.
        for (position, record) in self.images.values().enumerate() {
            let index = u32::try_from(position).unwrap_or(u32::MAX);
            self.pending.push_back(StreamEvent::Part {
                index,
                part: record.part.clone(),
            });
            self.pending.push_back(StreamEvent::PartEnd { index });
        }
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

/// Refuse a field this driver does not read in one event.
fn only_fields(frame: &Value, allowed: &[&str], at: &str) -> Result<()> {
    let object = frame
        .as_object()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "an image event is not an object").at(at))?;
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("an image event carries a {key:?} field this driver does not read"),
            )
            .at(at));
        }
    }
    Ok(())
}
