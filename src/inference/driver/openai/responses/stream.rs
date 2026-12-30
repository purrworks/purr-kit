//! An answer as it arrives, and the object it commits to at the end.
//!
//! Two jobs, deliberately kept apart. An **event** is something to show a caller — a fragment of text,
//! a tool call whose name came first and whose arguments are still arriving. The **terminal event**
//! carries the whole response object, which is the same shape a non-streaming call returns, so the
//! answer is [`response::parse`]'d there and nowhere else. Increments therefore cannot drift from the
//! answer: they were never the answer.
//!
//! That is what makes "ignore an event this driver does not recognise" safe. It would stop being safe
//! the moment the assembled answer came from the increments.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use super::response;
use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::frames::StreamAssembler;
use crate::inference::driver::openai::http;
use crate::inference::{GenerateResponse, ModelRef, StreamEvent, Warning};

/// Where a wire index becomes a part index.
///
/// purr's `index` is "the position of this part in the final assistant message". The wire's
/// `output_index` is the position of an *item*, and one item may produce zero, one or several parts: a
/// `message` contributes one part per content part, everything else contributes exactly one. So the
/// two are related and not equal, and this is the only place that knows it.
#[derive(Debug, Default)]
struct Indexer {
    next: u32,
    parts: HashMap<(u32, u32), u32>,
    ended: HashSet<u32>,
}

impl Indexer {
    /// The part index for one (output item, content part) pair, allocated on first sight.
    fn part(&mut self, output: u32, content: u32) -> u32 {
        if let Some(at) = self.parts.get(&(output, content)) {
            return *at;
        }
        let at = self.next;
        self.next += 1;
        self.parts.insert((output, content), at);
        at
    }

    /// Close one part at most once, so two completion events for the same part do not
    /// emit a second `PartEnd`.
    fn end(&mut self, output: u32, content: u32) -> Option<u32> {
        let at = self.part(output, content);
        self.ended.insert(at).then_some(at)
    }

    /// The lowest allocated part index that was never closed, if any.
    fn unclosed(&self) -> Option<u32> {
        self.parts
            .values()
            .copied()
            .filter(|at| !self.ended.contains(at))
            .min()
    }
}

/// How one reasoning item's streamed text has been laid out so far.
///
/// The final answer joins each summary entry and each content entry with a newline, and joins a
/// non-empty summary to non-empty content with one more. The stream records which entry is open and
/// whether each half has emitted text, so its increments carry the same separators.
#[derive(Debug, Default)]
struct ReasoningState {
    /// The summary entry whose deltas are arriving, if any.
    summary_entry: Option<u32>,
    /// Whether an earlier summary entry was already seen.
    summary_seen: bool,
    /// Whether summary text, including an entry boundary, has been emitted.
    summary_text: bool,
    /// The content entry whose deltas are arriving, if any.
    content_entry: Option<u32>,
    /// Whether an earlier content entry was already seen.
    content_seen: bool,
    /// Whether content text, including a boundary or the summary separator, has been emitted.
    content_text: bool,
}

impl ReasoningState {
    /// Fold one summary delta in, with the separator its entry boundary needs.
    fn summary_delta(&mut self, entry: u32, delta: &str) -> String {
        let mut text = String::new();
        if self.summary_entry != Some(entry) {
            if self.summary_seen {
                text.push('\n');
            }
            self.summary_seen = true;
            self.summary_entry = Some(entry);
        }
        text.push_str(delta);
        if !text.is_empty() {
            self.summary_text = true;
        }
        text
    }

    /// Fold one raw content delta in, with the separators its entry and half boundaries need.
    fn content_delta(&mut self, entry: u32, delta: &str) -> String {
        let mut text = String::new();
        if self.content_entry != Some(entry) {
            if self.content_seen {
                self.push_content(&mut text, "\n");
            }
            self.content_seen = true;
            self.content_entry = Some(entry);
        }
        if !delta.is_empty() {
            self.push_content(&mut text, delta);
        }
        text
    }

    /// Append content text, emitting the summary-to-content newline only when both halves have text.
    fn push_content(&mut self, text: &mut String, piece: &str) {
        if !self.content_text && self.summary_text {
            text.push('\n');
        }
        text.push_str(piece);
        self.content_text = true;
    }
}

/// Frames in, events out, and the answer that the last frame settles.
#[derive(Debug)]
#[doc(hidden)]
pub struct Assembler {
    indexer: Indexer,
    /// How each reasoning item has streamed so far, by output item index.
    reasoning: HashMap<u32, ReasoningState>,
    /// Set by the terminal event: the answer, or why there is none.
    answer: Option<Result<GenerateResponse>>,
    /// Set by an error frame that ended the stream early.
    failure: Option<Error>,
    /// The last sequence number seen, for the monotonicity check.
    sequence: Option<u64>,
    /// The model the call named, for an answer that does not name one back.
    requested: ModelRef,
    /// The vendor label this driver answers to.
    vendor: String,
    /// What the request itself could not carry, prepended to the answer's warnings.
    warnings: Vec<Warning>,
    /// The provider's request id, from the response headers, for the opening event and the receipt.
    request_id: Option<String>,
}

impl Assembler {
    /// One frame, as a bench feeds it.
    #[doc(hidden)]
    pub fn apply_for_bench(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        self.apply(data)
    }

    /// One per call.
    pub fn new(
        vendor: impl Into<String>,
        requested: ModelRef,
        request_id: Option<String>,
        warnings: Vec<Warning>,
    ) -> Self {
        Self {
            indexer: Indexer::default(),
            reasoning: HashMap::new(),
            answer: None,
            failure: None,
            sequence: None,
            requested,
            vendor: vendor.into(),
            warnings,
            request_id,
        }
    }

    /// Whether the answer is settled.
    #[doc(hidden)]
    pub fn settled(&self) -> bool {
        self.answer.is_some() || self.failure.is_some()
    }

    /// Feed one `data:` payload, and take the event it is worth showing if it is worth showing one.
    ///
    /// # Errors
    ///
    /// The payload is not an event, or its sequence number went backwards, or it reports a failure.
    #[doc(hidden)]
    pub fn apply(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        match self.feed(data) {
            Ok(event) => Ok(event),
            Err(error) => Err(self.remember(error)),
        }
    }

    /// One frame's work, before the failure is remembered.
    fn feed(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        // A frame is parsed once and borrowed throughout: the event's strings are read in place,
        // and the only clones are the fragments a caller actually takes away. The rest of the cost is
        // two integer lookups and one hash insert per new part, which is why this is linear in frames
        // and not in the size of the conversation.
        let event: Value = serde_json::from_str(data).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("a stream frame is not an event: {error}"),
            )
            .at("event")
        })?;
        if let Some(sequence) = event["sequence_number"].as_u64() {
            if self.sequence.is_some_and(|last| sequence <= last) {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("a stream event arrived out of order ({sequence})"),
                ));
            }
            self.sequence = Some(sequence);
        }

        let kind = event["type"].as_str().unwrap_or_default();
        match kind {
            "response.created" => Ok(Some(StreamEvent::Start {
                request_id: self.request_id.clone(),
                response_id: event["response"]["id"].as_str().map(str::to_owned),
            })),
            "response.output_item.added" => {
                let output = index_of(&event, "output_index")?;
                let item = &event["item"];
                match item["type"].as_str().unwrap_or_default() {
                    // A function call is one part, and the name arrives before the arguments do.
                    "function_call" => {
                        let index = self.indexer.part(output, 0);
                        Ok(Some(StreamEvent::ToolCall {
                            index,
                            id: item["call_id"].as_str().map(str::to_owned),
                            name: item["name"].as_str().map(str::to_owned),
                            args: String::new(),
                        }))
                    }
                    // A message allocates per content part as those parts arrive; an empty message
                    // item contributes no part, so reserving an index here would shift every later
                    // part. `reasoning` has one part per item.
                    "reasoning" => {
                        self.indexer.part(output, 0);
                        Ok(None)
                    }
                    "message" => Ok(None),
                    // An item type this driver does not read has no part behind it; reserving an
                    // index here would shift every later part and let its done event close nothing.
                    _ => Ok(None),
                }
            }
            "response.content_part.added" => {
                self.indexer.part(
                    index_of(&event, "output_index")?,
                    index_of(&event, "content_index")?,
                );
                Ok(None)
            }
            "response.content_part.done" => {
                let output = index_of(&event, "output_index")?;
                let content = index_of(&event, "content_index")?;
                Ok(self
                    .indexer
                    .end(output, content)
                    .map(|index| StreamEvent::PartEnd { index }))
            }
            "response.output_item.done" => {
                let output = index_of(&event, "output_index")?;
                let index = match event["item"]["type"].as_str().unwrap_or_default() {
                    "function_call" => {
                        validate_call(&event["item"], &format!("output[{output}]"))?;
                        self.indexer.end(output, 0)
                    }
                    // A message closes one content part at a time on `content_part.done`; its item
                    // completion is not a second boundary. A single-part item has no content part
                    // frame to close it.
                    "reasoning" => self.indexer.end(output, 0),
                    // An item type this driver does not read had no streamed part to close, and
                    // allocating an index here would emit a `PartEnd` for nothing.
                    _ => None,
                };
                Ok(index.map(|index| StreamEvent::PartEnd { index }))
            }
            "response.output_text.delta" | "response.refusal.delta" => {
                let index = self.indexer.part(
                    index_of(&event, "output_index")?,
                    index_of(&event, "content_index")?,
                );
                Ok(Some(StreamEvent::Text {
                    index,
                    text: event["delta"].as_str().unwrap_or_default().to_owned(),
                }))
            }
            "response.function_call_arguments.delta" => {
                let index = self.indexer.part(index_of(&event, "output_index")?, 0);
                Ok(Some(StreamEvent::ToolCall {
                    index,
                    id: None,
                    name: None,
                    args: event["delta"].as_str().unwrap_or_default().to_owned(),
                }))
            }
            "response.reasoning_summary_text.delta" => {
                let output = index_of(&event, "output_index")?;
                let summary = entry_index_of(&event, "summary_index")?;
                let index = self.indexer.part(output, 0);
                let delta = event["delta"].as_str().unwrap_or_default();
                let text = self
                    .reasoning
                    .entry(output)
                    .or_default()
                    .summary_delta(summary, delta);
                Ok(Some(StreamEvent::Reasoning {
                    index,
                    text,
                    signature: None,
                    id: event["item_id"].as_str().map(str::to_owned),
                    source: Some(self.vendor.clone()),
                }))
            }
            "response.reasoning_text.delta" => {
                // One `Reasoning` part per reasoning item. Each summary and content entry ends with
                // a newline before the next, and summary joins content with a newline only when
                // both carry text, so the increments equal the final answer's text.
                let output = index_of(&event, "output_index")?;
                let content = entry_index_of(&event, "content_index")?;
                let index = self.indexer.part(output, 0);
                let delta = event["delta"].as_str().unwrap_or_default();
                let text = self
                    .reasoning
                    .entry(output)
                    .or_default()
                    .content_delta(content, delta);
                Ok(Some(StreamEvent::Reasoning {
                    index,
                    text,
                    signature: None,
                    id: event["item_id"].as_str().map(str::to_owned),
                    source: Some(self.vendor.clone()),
                }))
            }
            "response.completed" | "response.incomplete" => self.settle(&event["response"]),
            "response.failed" => self.settle(&event["response"]),
            "error" => Err(error_frame(&event)),
            // Everything else is an event about a tool this driver does not declare, or one purr has
            // no vocabulary for. Safe to skip precisely because the terminal event carries the whole
            // object; see the module note.
            _ => Ok(None),
        }
    }

    /// Parse the terminal object and turn it into the last event of the stream.
    fn settle(&mut self, body: &Value) -> Result<Option<StreamEvent>> {
        let answer = response::parse(body, &self.vendor, &self.requested, self.request_id.clone())
            .map(|mut answer| {
                let mut warnings = std::mem::take(&mut self.warnings);
                warnings.append(&mut answer.warnings);
                answer.warnings = warnings;
                answer
            });
        match answer {
            Ok(answer) => {
                if self.indexer.unclosed().is_some() {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        "the response ended before a streamed part closed",
                    )
                    .at("stream"));
                }
                let finish = answer.finish;
                self.answer = Some(Ok(answer));
                Ok(Some(StreamEvent::End { finish }))
            }
            Err(error) => Err(error),
        }
    }

    /// Keep the first failure, because it is the one that explains the rest.
    fn remember(&mut self, error: Error) -> Error {
        if self.failure.is_none() {
            self.failure = Some(error.clone());
        }
        error
    }

    /// The answer, once the stream is done.
    ///
    /// Three endings, and the middle one is the point: a stream that produced an error reports that
    /// error rather than the truncation that followed it, and a stream nobody finished reading is
    /// truncated rather than handed over half-built.
    #[doc(hidden)]
    pub fn into_answer(self) -> Result<GenerateResponse> {
        if let Some(answer) = self.answer {
            return answer;
        }
        if let Some(error) = self.failure {
            return Err(error);
        }
        Err(Error::new(
            ErrorKind::Truncated,
            "the stream ended before the response it was assembling",
        )
        .at("stream"))
    }
}

/// Validate a function call before its part closes.
///
/// The terminal parser refuses a call with no id, a malformed name or unusable arguments; checking
/// the same three facts here means a `PartEnd` is emitted only for a call the final answer can
/// carry.
fn validate_call(item: &Value, at: &str) -> Result<()> {
    if !item
        .get("call_id")
        .and_then(Value::as_str)
        .is_some_and(|call_id| !call_id.is_empty())
    {
        return Err(Error::new(ErrorKind::Unusable, "a tool call carries no call_id").at(at));
    }
    let name = item
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "a tool call carries no name").at(at))?;
    crate::message::ToolName::new(name).map_err(|error| {
        Error::new(
            ErrorKind::Unusable,
            format!("the model called a tool by a name this crate cannot carry: {error}"),
        )
        .at(at)
    })?;
    validate_call_arguments(item, at)
}

/// Validate a function call's assembled arguments before its part closes.
///
/// A missing or non-string field is refused here just as the terminal parser refuses it, so
/// `PartEnd` means the call's arguments are usable.
fn validate_call_arguments(item: &Value, at: &str) -> Result<()> {
    match item.get("arguments") {
        None | Some(Value::Null) => Err(Error::new(
            ErrorKind::Unusable,
            "a tool call carries no arguments string",
        )
        .at(at)),
        Some(Value::String(arguments)) if arguments.is_empty() => Ok(()),
        Some(Value::String(arguments)) => crate::message::ToolArguments::new(arguments)
            .map(|_| ())
            .map_err(|_| {
                Error::new(
                    ErrorKind::Unusable,
                    "a tool call's arguments are not a JSON object",
                )
                .at(at)
            }),
        Some(_) => Err(Error::new(
            ErrorKind::Unusable,
            "a tool call's arguments are not a string",
        )
        .at(at)),
    }
}

/// An index field, which is a small non-negative integer on the wire.
fn index_of(event: &Value, key: &str) -> Result<u32> {
    let value = event.get(key).ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            format!("a stream event carries no {key}"),
        )
        .at("event")
    })?;
    value
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                format!("a stream event's {key} is not an integer index"),
            )
            .at("event")
        })
}

/// A reasoning entry index, where a single-entry event that omits it names entry 0.
///
/// The wire names `summary_index` or `content_index` on a multi-entry item; an event without one
/// belongs to the only entry, while a value that is present must still be an index.
fn entry_index_of(event: &Value, key: &str) -> Result<u32> {
    match event.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(_) => index_of(event, key),
    }
}

/// A top-level `error` frame, as one of this crate's failures.
fn error_frame(event: &Value) -> Error {
    let code = event["code"].as_str();
    let kind = code
        .and_then(http::kind_of_code)
        .unwrap_or(ErrorKind::Unavailable);
    let message = event["message"].as_str().unwrap_or("the stream failed");
    let mut error = Error::new(kind, message.to_owned());
    if let Some(param) = event["param"].as_str() {
        error = error.at(param);
    }
    error
}

/// The assembler a bench drives, with the same defaults a real call has.
#[doc(hidden)]
pub fn stream_assembler_for_bench(vendor: &str) -> Result<Assembler> {
    let requested = ModelRef::new(format!("{vendor}/gpt-5"))?;
    Ok(Assembler::new(vendor, requested, None, Vec::new()))
}

impl StreamAssembler for Assembler {
    fn apply(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        Assembler::apply(self, data)
    }

    fn settled(&self) -> bool {
        Assembler::settled(self)
    }

    fn result(self: Box<Self>) -> Result<GenerateResponse> {
        (*self).into_answer()
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use serde_json::{Value, json};

    use super::*;
    use crate::inference::FinishReason;
    use crate::message::{Citation, CitationLocation, Part, TextRange};

    fn requested() -> ModelRef {
        ModelRef::new("openai/gpt-5").unwrap()
    }

    fn assembler() -> Assembler {
        Assembler::new("openai", requested(), Some("req_1".to_owned()), Vec::new())
    }

    fn feed(assembler: &mut Assembler, frame: Value) -> Option<StreamEvent> {
        assembler.apply(&frame.to_string()).unwrap()
    }

    fn part_ends(events: &[StreamEvent]) -> Vec<u32> {
        events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::PartEnd { index } => Some(*index),
                _ => None,
            })
            .collect()
    }

    fn reasoning_text(events: &[StreamEvent]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::Reasoning { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn completed(output: Value) -> Value {
        json!({
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "object": "response",
                "status": "completed",
                "model": "gpt-5",
                "output": output,
                "usage": {"input_tokens": 1, "output_tokens": 1}
            }
        })
    }

    fn response_body(status: &str, incomplete: Option<&str>, text: &str) -> Value {
        let mut body = json!({
            "id": "resp_1",
            "object": "response",
            "status": status,
            "model": "gpt-5",
            "output": [{
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text}]
            }],
            "usage": {"input_tokens": 10, "output_tokens": 5}
        });
        if let Some(reason) = incomplete {
            body["incomplete_details"] = json!({"reason": reason});
        }
        body
    }

    #[test]
    fn a_created_frame_opens_the_stream_with_both_identifiers() {
        let mut assembler = assembler();
        let event = feed(
            &mut assembler,
            json!({
                "type": "response.created",
                "response": {"id": "resp_1"}
            }),
        )
        .unwrap();
        assert!(
            matches!(
                event,
                StreamEvent::Start {
                    request_id: Some(ref request_id),
                    response_id: Some(ref response_id),
                } if request_id == "req_1" && response_id == "resp_1"
            ),
            "{event:?}"
        );
        assert!(!assembler.settled());
    }

    #[test]
    fn text_and_refusal_deltas_follow_the_content_index_mapping() {
        let mut assembler = assembler();
        assert!(
            feed(
                &mut assembler,
                json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "message", "id": "msg_1"}
                })
            )
            .is_none()
        );
        assert!(
            feed(
                &mut assembler,
                json!({
                    "type": "response.content_part.added",
                    "output_index": 0,
                    "content_index": 0
                })
            )
            .is_none()
        );
        assert!(
            feed(
                &mut assembler,
                json!({
                    "type": "response.content_part.added",
                    "output_index": 0,
                    "content_index": 1
                })
            )
            .is_none()
        );
        assert!(
            feed(
                &mut assembler,
                json!({
                    "type": "response.output_item.added",
                    "output_index": 1,
                    "item": {"type": "message", "id": "msg_2"}
                })
            )
            .is_none()
        );
        assert!(
            feed(
                &mut assembler,
                json!({
                    "type": "response.content_part.added",
                    "output_index": 1,
                    "content_index": 0
                })
            )
            .is_none()
        );

        let first = feed(
            &mut assembler,
            json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": 0,
                "delta": "hello"
            }),
        )
        .unwrap();
        assert!(
            matches!(first, StreamEvent::Text { index: 0, ref text } if text == "hello"),
            "{first:?}"
        );

        let refusal = feed(
            &mut assembler,
            json!({
                "type": "response.refusal.delta",
                "output_index": 0,
                "content_index": 1,
                "delta": "no"
            }),
        )
        .unwrap();
        assert!(
            matches!(refusal, StreamEvent::Text { index: 1, ref text } if text == "no"),
            "{refusal:?}"
        );

        let second = feed(
            &mut assembler,
            json!({
                "type": "response.output_text.delta",
                "output_index": 1,
                "content_index": 0,
                "delta": "world"
            }),
        )
        .unwrap();
        assert!(
            matches!(second, StreamEvent::Text { index: 2, ref text } if text == "world"),
            "{second:?}"
        );
    }

    #[test]
    fn function_call_deltas_carry_the_name_and_then_the_arguments() {
        let mut assembler = assembler();
        let opening = feed(
            &mut assembler,
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "read",
                    "arguments": ""
                }
            }),
        )
        .unwrap();
        assert!(
            matches!(
                opening,
                StreamEvent::ToolCall {
                    index: 0,
                    id: Some(ref id),
                    name: Some(ref name),
                    ref args,
                } if id == "call_1" && name == "read" && args.is_empty()
            ),
            "{opening:?}"
        );

        let first = feed(
            &mut assembler,
            json!({
                "type": "response.function_call_arguments.delta",
                "output_index": 0,
                "delta": "{\"path\""
            }),
        )
        .unwrap();
        assert!(
            matches!(
                first,
                StreamEvent::ToolCall {
                    index: 0,
                    id: None,
                    name: None,
                    ref args,
                } if args == "{\"path\""
            ),
            "{first:?}"
        );

        let second = feed(
            &mut assembler,
            json!({
                "type": "response.function_call_arguments.delta",
                "output_index": 0,
                "delta": ":\"/a\"}"
            }),
        )
        .unwrap();
        assert!(
            matches!(
                second,
                StreamEvent::ToolCall {
                    index: 0,
                    id: None,
                    name: None,
                    ref args,
                } if args == ":\"/a\"}"
            ),
            "{second:?}"
        );
    }

    #[test]
    fn reasoning_deltas_share_one_part_and_keep_the_item_id() {
        let mut assembler = assembler();
        assert!(
            feed(
                &mut assembler,
                json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "reasoning", "id": "rs_1"}
                })
            )
            .is_none()
        );
        let first = feed(
            &mut assembler,
            json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "item_id": "rs_1",
                "delta": "think"
            }),
        )
        .unwrap();
        assert!(
            matches!(
                first,
                StreamEvent::Reasoning {
                    index: 0,
                    ref text,
                    signature: None,
                    id: Some(ref id),
                    source: Some(ref source),
                } if text == "think" && id == "rs_1" && source == "openai"
            ),
            "{first:?}"
        );

        let second = feed(
            &mut assembler,
            json!({
                "type": "response.reasoning_text.delta",
                "output_index": 0,
                "item_id": "rs_1",
                "delta": "ing"
            }),
        )
        .unwrap();
        assert!(
            matches!(
                second,
                StreamEvent::Reasoning { index: 0, ref text, .. } if text == "\ning"
            ),
            "the first raw delta after a summary carries the final answer's separator: {second:?}"
        );
    }

    #[test]
    fn reasoning_summary_and_content_deltas_match_the_final_answer() {
        let mut assembler = assembler();
        let item = json!({
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "gAAA",
            "summary": [{"type": "summary_text", "text": "short"}],
            "content": [{"type": "reasoning_text", "text": "raw"}]
        });
        let frames = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "reasoning", "id": "rs_1"}
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "item_id": "rs_1",
                "delta": "short"
            }),
            json!({
                "type": "response.reasoning_text.delta",
                "output_index": 0,
                "item_id": "rs_1",
                "delta": "raw"
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": item
            }),
            completed(json!([item])),
        ];
        let shown: Vec<StreamEvent> = frames
            .into_iter()
            .filter_map(|frame| feed(&mut assembler, frame))
            .collect();
        let streamed = reasoning_text(&shown);
        assert_eq!(streamed, "short\nraw", "{shown:?}");
        let answer = assembler.into_answer().unwrap();
        match &answer.message.content.0[0] {
            crate::message::Part::Reasoning { text, .. } => {
                assert_eq!(
                    text, &streamed,
                    "the stream increments equal the final reasoning text"
                )
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn multiple_reasoning_summary_and_content_entries_match_the_whole_answer() {
        let mut assembler = assembler();
        let item = json!({
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "gAAA",
            "summary": [
                {"type": "summary_text", "text": "first"},
                {"type": "summary_text", "text": "second"}
            ],
            "content": [
                {"type": "reasoning_text", "text": "one"},
                {"type": "reasoning_text", "text": "two"}
            ]
        });
        let whole_body = json!({
            "id": "resp_1",
            "object": "response",
            "status": "completed",
            "model": "gpt-5",
            "output": [item],
            "usage": {"input_tokens": 1, "output_tokens": 1}
        });
        let frames = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "reasoning", "id": "rs_1"}
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "summary_index": 0,
                "item_id": "rs_1",
                "delta": "first"
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "summary_index": 1,
                "item_id": "rs_1",
                "delta": "second"
            }),
            json!({
                "type": "response.reasoning_text.delta",
                "output_index": 0,
                "content_index": 0,
                "item_id": "rs_1",
                "delta": "one"
            }),
            json!({
                "type": "response.reasoning_text.delta",
                "output_index": 0,
                "content_index": 1,
                "item_id": "rs_1",
                "delta": "two"
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": item
            }),
            completed(json!([item])),
        ];
        let shown: Vec<StreamEvent> = frames
            .into_iter()
            .filter_map(|frame| feed(&mut assembler, frame))
            .collect();
        let streamed = reasoning_text(&shown);
        assert_eq!(streamed, "first\nsecond\none\ntwo", "{shown:?}");
        let answer = assembler.into_answer().unwrap();
        let whole = response::parse(
            &whole_body,
            "openai",
            &requested(),
            Some("req_1".to_owned()),
        )
        .unwrap();
        assert_eq!(
            answer, whole,
            "the whole and streamed paths produce the same reasoning text"
        );
    }

    #[test]
    fn an_empty_summary_delta_does_not_add_a_separator_before_content() {
        let mut assembler = assembler();
        let item = json!({
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "gAAA",
            "summary": [{"type": "summary_text", "text": ""}],
            "content": [{"type": "reasoning_text", "text": "raw"}]
        });
        let frames = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "reasoning", "id": "rs_1"}
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "summary_index": 0,
                "item_id": "rs_1",
                "delta": ""
            }),
            json!({
                "type": "response.reasoning_text.delta",
                "output_index": 0,
                "content_index": 0,
                "item_id": "rs_1",
                "delta": "raw"
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": item
            }),
            completed(json!([item])),
        ];
        let shown: Vec<StreamEvent> = frames
            .into_iter()
            .filter_map(|frame| feed(&mut assembler, frame))
            .collect();
        let streamed = reasoning_text(&shown);
        assert_eq!(streamed, "raw", "{shown:?}");
        let answer = assembler.into_answer().unwrap();
        match &answer.message.content.0[0] {
            Part::Reasoning { text, .. } => assert_eq!(text, &streamed),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn interleaved_summary_and_content_entries_match_the_final_answer() {
        let mut assembler = assembler();
        let item = json!({
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "gAAA",
            "summary": [
                {"type": "summary_text", "text": "a"},
                {"type": "summary_text", "text": "b"}
            ],
            "content": [
                {"type": "reasoning_text", "text": ""},
                {"type": "reasoning_text", "text": "c"}
            ]
        });
        let frames = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "reasoning", "id": "rs_1"}
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "summary_index": 0,
                "item_id": "rs_1",
                "delta": "a"
            }),
            json!({
                "type": "response.reasoning_text.delta",
                "output_index": 0,
                "content_index": 0,
                "item_id": "rs_1",
                "delta": ""
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "summary_index": 1,
                "item_id": "rs_1",
                "delta": "b"
            }),
            json!({
                "type": "response.reasoning_text.delta",
                "output_index": 0,
                "content_index": 1,
                "item_id": "rs_1",
                "delta": "c"
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": item
            }),
            completed(json!([item])),
        ];
        let shown: Vec<StreamEvent> = frames
            .into_iter()
            .filter_map(|frame| feed(&mut assembler, frame))
            .collect();
        let streamed = reasoning_text(&shown);
        assert_eq!(streamed, "a\nb\n\nc", "{shown:?}");
        let answer = assembler.into_answer().unwrap();
        match &answer.message.content.0[0] {
            Part::Reasoning { text, .. } => assert_eq!(text, &streamed),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_missing_or_malformed_event_index_is_unusable_and_emits_no_part_end() {
        for frame in [
            json!({"type": "response.output_text.delta", "content_index": 0, "delta": "hi"}),
            json!({"type": "response.output_text.delta", "output_index": 0, "delta": "hi"}),
            json!({
                "type": "response.output_text.delta",
                "output_index": "0",
                "content_index": 0,
                "delta": "hi"
            }),
            json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": "0",
                "delta": "hi"
            }),
        ] {
            let mut assembler = assembler();
            let outcome = assembler.apply(&frame.to_string());
            let error = match outcome {
                Err(error) => error,
                Ok(Some(StreamEvent::PartEnd { index })) => {
                    panic!("{frame} emitted PartEnd({index}) instead of failing")
                }
                Ok(other) => panic!("{frame} was accepted as {other:?}"),
            };
            assert_eq!(error.kind, ErrorKind::Unusable, "{frame}");
            assert_eq!(error.field.as_deref(), Some("event"), "{frame}");
            assert!(assembler.into_answer().is_err());
        }

        for frame in [
            json!({"type": "response.content_part.done", "content_index": 0}),
            json!({"type": "response.content_part.done", "output_index": 0}),
            json!({
                "type": "response.content_part.done",
                "output_index": -1,
                "content_index": 0
            }),
            json!({
                "type": "response.content_part.done",
                "output_index": 0,
                "content_index": 1.5
            }),
            json!({
                "type": "response.content_part.done",
                "output_index": 0,
                "content_index": 4294967296u64
            }),
        ] {
            let mut assembler = assembler();
            feed(
                &mut assembler,
                json!({
                    "type": "response.content_part.added",
                    "output_index": 0,
                    "content_index": 0
                }),
            );
            let outcome = assembler.apply(&frame.to_string());
            let error = match outcome {
                Err(error) => error,
                Ok(Some(StreamEvent::PartEnd { index })) => {
                    panic!("{frame} emitted PartEnd({index}) instead of failing")
                }
                Ok(other) => panic!("{frame} was accepted as {other:?}"),
            };
            assert_eq!(error.kind, ErrorKind::Unusable, "{frame}");
            assert_eq!(error.field.as_deref(), Some("event"), "{frame}");
            assert!(assembler.into_answer().is_err());
        }
    }

    #[test]
    fn a_sequence_number_that_does_not_advance_is_refused_and_remembered() {
        let mut assembler = assembler();
        feed(
            &mut assembler,
            json!({"type": "response.created", "sequence_number": 2, "response": {}}),
        );
        let error = assembler
            .apply(&json!({"type": "response.created", "sequence_number": 2}).to_string())
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert!(error.message.contains("out of order"), "{error:?}");
        let error = assembler
            .apply(&json!({"type": "response.created", "sequence_number": 1}).to_string())
            .unwrap_err();
        assert!(error.message.contains("out of order"), "{error:?}");
        assert!(assembler.settled());
        let remembered = assembler.into_answer().unwrap_err();
        assert_eq!(remembered.kind, ErrorKind::Unusable);
        assert!(
            remembered.message.contains("out of order"),
            "{remembered:?}"
        );
    }

    #[test]
    fn a_malformed_frame_is_unusable_and_remembered() {
        let mut assembler = assembler();
        let error = assembler.apply("{not json").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("event"));
        assert!(assembler.settled());
        let remembered = assembler.into_answer().unwrap_err();
        assert_eq!(remembered, error, "the original failure is remembered");
    }

    #[test]
    fn an_error_frame_is_reported_instead_of_truncation() {
        let mut assembler = assembler();
        let error = assembler
            .apply(
                &json!({
                    "type": "error",
                    "code": "invalid_api_key",
                    "message": "bad key",
                    "param": "api_key"
                })
                .to_string(),
            )
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Denied);
        assert_eq!(error.field.as_deref(), Some("api_key"));
        assert!(assembler.settled());
        let remembered = assembler.into_answer().unwrap_err();
        assert_eq!(remembered.kind, ErrorKind::Denied);
        assert_eq!(remembered.field.as_deref(), Some("api_key"));
    }

    #[test]
    fn a_failed_response_is_reported_instead_of_truncation() {
        let mut assembler = assembler();
        let error = assembler
            .apply(
                &json!({
                    "type": "response.failed",
                    "response": {
                        "status": "failed",
                        "error": {"code": "server_error", "message": "boom"}
                    }
                })
                .to_string(),
            )
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unavailable);
        assert!(error.message.contains("boom"), "{error:?}");
        assert!(assembler.settled());
        let remembered = assembler.into_answer().unwrap_err();
        assert_eq!(remembered.kind, ErrorKind::Unavailable);
        assert!(remembered.message.contains("boom"), "{remembered:?}");
    }

    #[test]
    fn an_incomplete_response_settles_with_its_finish_reason() {
        for (reason, expected) in [
            ("max_output_tokens", FinishReason::Length),
            ("content_filter", FinishReason::ContentFilter),
        ] {
            let mut assembler = assembler();
            let event = feed(
                &mut assembler,
                json!({
                    "type": "response.incomplete",
                    "response": response_body("incomplete", Some(reason), "half")
                }),
            )
            .unwrap();
            assert!(
                matches!(event, StreamEvent::End { finish } if finish == expected),
                "{event:?}"
            );
            let answer = assembler.into_answer().unwrap();
            assert_eq!(answer.finish, expected);
            assert_eq!(answer.message.content.as_text(), "half");
        }
    }

    #[test]
    fn a_stream_without_a_terminal_frame_is_truncated() {
        let mut assembler = assembler();
        let shown = feed(
            &mut assembler,
            json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": 0,
                "delta": "half"
            }),
        );
        assert!(!matches!(shown, Some(StreamEvent::PartEnd { .. })));
        let error = assembler.into_answer().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Truncated);
        assert_eq!(error.field.as_deref(), Some("stream"));
    }

    #[test]
    fn an_answer_takes_precedence_over_an_earlier_error_when_both_arrive() {
        let mut assembler = assembler();
        assert!(
            assembler
                .apply(&json!({"type": "error", "message": "early"}).to_string())
                .is_err()
        );
        let event = feed(
            &mut assembler,
            json!({
                "type": "response.completed",
                "response": response_body("completed", None, "done")
            }),
        )
        .unwrap();
        assert!(matches!(
            event,
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        let answer = assembler.into_answer().unwrap();
        assert_eq!(answer.message.content.as_text(), "done");
    }

    #[test]
    fn a_reasoning_delta_carries_the_configured_vendor() {
        let mut assembler = Assembler::new(
            "azure",
            ModelRef::new("azure/gpt-5").unwrap(),
            None,
            Vec::new(),
        );
        let event = feed(
            &mut assembler,
            json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "item_id": "rs_1",
                "delta": "think"
            }),
        )
        .unwrap();
        assert!(
            matches!(event, StreamEvent::Reasoning { source: Some(ref source), .. } if source == "azure"),
            "{event:?}"
        );
    }

    #[test]
    fn text_and_refusal_parts_close_after_their_content_and_before_end() {
        let mut assembler = assembler();
        let frames = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "message", "id": "msg_1"}
            }),
            json!({
                "type": "response.content_part.added",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": ""}
            }),
            json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": 0,
                "delta": "hello"
            }),
            json!({
                "type": "response.content_part.done",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "hello"}
            }),
            json!({
                "type": "response.content_part.added",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "refusal", "refusal": ""}
            }),
            json!({
                "type": "response.refusal.delta",
                "output_index": 0,
                "content_index": 1,
                "delta": "no"
            }),
            json!({
                "type": "response.content_part.done",
                "output_index": 0,
                "content_index": 1,
                "part": {"type": "refusal", "refusal": "no"}
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "hello"},
                        {"type": "refusal", "refusal": "no"}
                    ]
                }
            }),
            completed(json!([{
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": "hello"},
                    {"type": "refusal", "refusal": "no"}
                ]
            }])),
        ];
        let shown: Vec<StreamEvent> = frames
            .into_iter()
            .filter_map(|frame| feed(&mut assembler, frame))
            .collect();

        assert_eq!(
            shown.len(),
            5,
            "one boundary per part, none for the item: {shown:?}"
        );
        assert!(matches!(&shown[0], StreamEvent::Text { index: 0, text } if text == "hello"));
        assert_eq!(shown[1], StreamEvent::PartEnd { index: 0 });
        assert!(matches!(&shown[2], StreamEvent::Text { index: 1, text } if text == "no"));
        assert_eq!(shown[3], StreamEvent::PartEnd { index: 1 });
        assert!(matches!(
            shown[4],
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        let answer = assembler.into_answer().unwrap();
        assert_eq!(answer.message.content.0.len(), 2);
    }

    #[test]
    fn a_reasoning_item_closes_at_item_done_before_end() {
        let mut assembler = assembler();
        let item = json!({
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "gAAA",
            "summary": [{"type": "summary_text", "text": "think"}]
        });
        let frames = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "reasoning", "id": "rs_1"}
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "item_id": "rs_1",
                "delta": "think"
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": item
            }),
            completed(json!([item])),
        ];
        let shown: Vec<StreamEvent> = frames
            .into_iter()
            .filter_map(|frame| feed(&mut assembler, frame))
            .collect();
        assert_eq!(shown.len(), 3, "{shown:?}");
        assert!(matches!(&shown[0], StreamEvent::Reasoning { index: 0, .. }));
        assert_eq!(shown[1], StreamEvent::PartEnd { index: 0 });
        assert!(matches!(shown[2], StreamEvent::End { .. }));
        assert_eq!(assembler.into_answer().unwrap().message.content.0.len(), 1);
    }

    #[test]
    fn a_function_call_closes_at_item_done_before_end() {
        let mut assembler = assembler();
        let item = json!({
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "read",
            "arguments": "{\"path\":\"a\"}"
        });
        let frames = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "read",
                    "arguments": ""
                }
            }),
            json!({
                "type": "response.function_call_arguments.delta",
                "output_index": 0,
                "delta": "{\"path\":\"a\"}"
            }),
            json!({
                "type": "response.function_call_arguments.done",
                "output_index": 0,
                "arguments": "{\"path\":\"a\"}"
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": item
            }),
            completed(json!([item])),
        ];
        let shown: Vec<StreamEvent> = frames
            .into_iter()
            .filter_map(|frame| feed(&mut assembler, frame))
            .collect();
        assert_eq!(shown.len(), 4, "{shown:?}");
        assert!(matches!(shown[0], StreamEvent::ToolCall { index: 0, .. }));
        assert!(matches!(shown[1], StreamEvent::ToolCall { index: 0, .. }));
        assert_eq!(shown[2], StreamEvent::PartEnd { index: 0 });
        assert!(matches!(
            shown[3],
            StreamEvent::End {
                finish: FinishReason::ToolCalls
            }
        ));
        let answer = assembler.into_answer().unwrap();
        assert_eq!(answer.message.content.tool_calls().len(), 1);
    }

    #[test]
    fn mixed_items_close_each_part_once_and_map_to_the_final_content_order() {
        let mut assembler = assembler();
        let reasoning = json!({
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "gAAA",
            "summary": [{"type": "summary_text", "text": "why"}]
        });
        let message = json!({
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [
                {"type": "output_text", "text": "hello"},
                {"type": "refusal", "refusal": "no"}
            ]
        });
        let call = json!({
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "read",
            "arguments": "{\"path\":\"a\"}"
        });
        let frames = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "reasoning", "id": "rs_1"}
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "item_id": "rs_1",
                "delta": "why"
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": reasoning
            }),
            json!({
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"type": "message", "id": "msg_1"}
            }),
            json!({
                "type": "response.content_part.added",
                "output_index": 1,
                "content_index": 0
            }),
            json!({
                "type": "response.output_text.delta",
                "output_index": 1,
                "content_index": 0,
                "delta": "hello"
            }),
            json!({
                "type": "response.content_part.done",
                "output_index": 1,
                "content_index": 0
            }),
            json!({
                "type": "response.content_part.added",
                "output_index": 1,
                "content_index": 1
            }),
            json!({
                "type": "response.refusal.delta",
                "output_index": 1,
                "content_index": 1,
                "delta": "no"
            }),
            json!({
                "type": "response.content_part.done",
                "output_index": 1,
                "content_index": 1
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 1,
                "item": message
            }),
            json!({
                "type": "response.output_item.added",
                "output_index": 2,
                "item": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "read",
                    "arguments": ""
                }
            }),
            json!({
                "type": "response.function_call_arguments.delta",
                "output_index": 2,
                "delta": "{\"path\":\"a\"}"
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 2,
                "item": call
            }),
            completed(json!([reasoning, message, call])),
        ];
        let shown: Vec<StreamEvent> = frames
            .into_iter()
            .filter_map(|frame| feed(&mut assembler, frame))
            .collect();
        assert_eq!(part_ends(&shown), vec![0, 1, 2, 3], "{shown:?}");
        let end_at = shown
            .iter()
            .position(|event| matches!(event, StreamEvent::End { .. }))
            .unwrap();
        assert_eq!(end_at, shown.len() - 1, "End is last: {shown:?}");
        for (part_end_at, index) in shown
            .iter()
            .enumerate()
            .filter_map(|(at, event)| match event {
                StreamEvent::PartEnd { index } => Some((at, *index)),
                _ => None,
            })
        {
            let last_content = shown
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
                "PartEnd({index}) must follow its content and precede End: {shown:?}"
            );
        }
        let answer = assembler.into_answer().unwrap();
        assert_eq!(
            answer.message.content.0.len(),
            4,
            "indices 0..=3 are the final content positions"
        );
        assert!(matches!(answer.finish, FinishReason::ToolCalls));
    }

    #[test]
    fn a_function_call_with_invalid_arguments_emits_no_part_end() {
        let mut assembler = assembler();
        let error = assembler
            .apply(
                &json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "read",
                        "arguments": "{oops"
                    }
                })
                .to_string(),
            )
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output[0]"));
        assert!(assembler.into_answer().is_err());
    }

    #[test]
    fn a_terminal_frame_before_a_streamed_part_closes_is_refused_without_part_end() {
        let mut assembler = assembler();
        let shown = feed(
            &mut assembler,
            json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": 0,
                "delta": "hi"
            }),
        );
        assert!(
            matches!(shown, Some(StreamEvent::Text { index: 0, ref text }) if text == "hi"),
            "{shown:?}"
        );
        let error = assembler
            .apply(
                &completed(json!([{
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "hi"}]
                }]))
                .to_string(),
            )
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("stream"));
        assert!(
            !matches!(
                shown,
                Some(StreamEvent::PartEnd { .. } | StreamEvent::End { .. })
            ),
            "an unclosed part emits neither PartEnd nor End: {shown:?}"
        );
        let remembered = assembler.into_answer().unwrap_err();
        assert_eq!(remembered.kind, ErrorKind::Unusable);
        assert_eq!(remembered.field.as_deref(), Some("stream"));
    }

    #[test]
    fn a_failed_response_keeps_its_error_when_a_streamed_part_is_unclosed() {
        let mut assembler = assembler();
        feed(
            &mut assembler,
            json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": 0,
                "delta": "hi"
            }),
        );
        let error = assembler
            .apply(
                &json!({
                    "type": "response.failed",
                    "response": {
                        "status": "failed",
                        "error": {"code": "server_error", "message": "boom"}
                    }
                })
                .to_string(),
            )
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unavailable);
        assert!(error.message.contains("boom"), "{error:?}");
    }

    #[test]
    fn a_function_call_without_an_id_or_a_usable_name_emits_no_part_end() {
        for item in [
            json!({"type": "function_call", "name": "read", "arguments": "{}"}),
            json!({"type": "function_call", "call_id": "", "name": "read", "arguments": "{}"}),
            json!({"type": "function_call", "call_id": "call_1", "arguments": "{}"}),
            json!({
                "type": "function_call",
                "call_id": "call_1",
                "name": "not a tool name",
                "arguments": "{}"
            }),
        ] {
            let mut assembler = assembler();
            let error = assembler
                .apply(
                    &json!({
                        "type": "response.output_item.done",
                        "output_index": 0,
                        "item": item
                    })
                    .to_string(),
                )
                .unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{item}");
            assert_eq!(error.field.as_deref(), Some("output[0]"), "{item}");
            assert!(assembler.into_answer().is_err(), "{item}");
        }
    }

    #[test]
    fn a_raw_reasoning_delta_matches_the_content_text_the_answer_carries() {
        let mut assembler = assembler();
        let item = json!({
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "gAAA",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": "raw"}]
        });
        let frames = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "reasoning", "id": "rs_1"}
            }),
            json!({
                "type": "response.reasoning_text.delta",
                "output_index": 0,
                "item_id": "rs_1",
                "delta": "raw"
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": item
            }),
            completed(json!([item])),
        ];
        let shown: Vec<StreamEvent> = frames
            .into_iter()
            .filter_map(|frame| feed(&mut assembler, frame))
            .collect();
        assert!(
            matches!(&shown[0], StreamEvent::Reasoning { index: 0, text, .. } if text == "raw"),
            "{shown:?}"
        );
        let answer = assembler.into_answer().unwrap();
        match &answer.message.content.0[0] {
            crate::message::Part::Reasoning { text, .. } => {
                assert_eq!(text, "raw", "the streamed raw trace is the answer's trace")
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_function_call_without_arguments_emits_no_part_end() {
        for item in [
            json!({"type": "function_call", "call_id": "call_1", "name": "read"}),
            json!({
                "type": "function_call",
                "call_id": "call_1",
                "name": "read",
                "arguments": null
            }),
        ] {
            let mut assembler = assembler();
            assert!(
                feed(
                    &mut assembler,
                    json!({
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "read",
                            "arguments": ""
                        }
                    })
                )
                .is_some()
            );
            let error = assembler
                .apply(
                    &json!({
                        "type": "response.output_item.done",
                        "output_index": 0,
                        "item": item
                    })
                    .to_string(),
                )
                .unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable);
            assert_eq!(error.field.as_deref(), Some("output[0]"));
            assert!(assembler.into_answer().is_err());
        }
    }

    #[test]
    fn an_empty_message_item_does_not_shift_later_part_indices() {
        let mut assembler = assembler();
        let message = json!({
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": []
        });
        let reasoning = json!({
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "gAAA",
            "summary": [{"type": "summary_text", "text": "why"}]
        });
        let frames = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "message", "id": "msg_1"}
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": message
            }),
            json!({
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"type": "reasoning", "id": "rs_1"}
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 1,
                "item_id": "rs_1",
                "delta": "why"
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 1,
                "item": reasoning
            }),
            completed(json!([message, reasoning])),
        ];
        let shown: Vec<StreamEvent> = frames
            .into_iter()
            .filter_map(|frame| feed(&mut assembler, frame))
            .collect();
        assert!(
            matches!(&shown[0], StreamEvent::Reasoning { index: 0, .. }),
            "{shown:?}"
        );
        assert_eq!(shown[1], StreamEvent::PartEnd { index: 0 });
        assert!(matches!(
            shown[2],
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        let answer = assembler.into_answer().unwrap();
        assert_eq!(answer.message.content.0.len(), 1);
    }

    #[test]
    fn an_item_done_for_an_unknown_type_emits_no_part_end_and_reserves_no_index() {
        let mut assembler = assembler();
        assert!(
            feed(
                &mut assembler,
                json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "web_search_call", "id": "ws_1"}
                })
            )
            .is_none()
        );
        assert!(
            feed(
                &mut assembler,
                json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {"type": "web_search_call", "id": "ws_1"}
                })
            )
            .is_none()
        );
        let event = feed(
            &mut assembler,
            json!({
                "type": "response.output_text.delta",
                "output_index": 1,
                "content_index": 0,
                "delta": "hi"
            }),
        )
        .unwrap();
        assert!(
            matches!(event, StreamEvent::Text { index: 0, ref text } if text == "hi"),
            "{event:?}"
        );
    }

    #[test]
    fn a_streamed_answer_carries_citations_from_the_terminal_response() {
        let mut assembler = assembler();
        let item = json!({
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{
                "type": "output_text",
                "text": "你好🙂",
                "annotations": [{
                    "type": "url_citation",
                    "url": "https://example.com/a",
                    "title": "A",
                    "start_index": 0,
                    "end_index": 3
                }]
            }]
        });
        let frames = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "message", "id": "msg_1"}
            }),
            json!({
                "type": "response.content_part.added",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": ""}
            }),
            json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": 0,
                "delta": "你好🙂"
            }),
            json!({
                "type": "response.content_part.done",
                "output_index": 0,
                "content_index": 0,
                "part": item["content"][0]
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": item
            }),
            completed(json!([item])),
        ];
        let shown: Vec<StreamEvent> = frames
            .into_iter()
            .filter_map(|frame| feed(&mut assembler, frame))
            .collect();
        assert!(
            matches!(&shown[0], StreamEvent::Text { index: 0, text } if text == "你好🙂"),
            "{shown:?}"
        );
        assert_eq!(shown[1], StreamEvent::PartEnd { index: 0 });
        assert!(matches!(
            shown[2],
            StreamEvent::End {
                finish: FinishReason::Stop
            }
        ));
        assert_eq!(
            shown.len(),
            3,
            "no new stream event carries citations: {shown:?}"
        );
        let answer = assembler.into_answer().unwrap();
        assert!(answer.warnings.is_empty());
        match &answer.message.content.0[0] {
            Part::Text {
                text,
                citations,
                transcript,
            } => {
                assert_eq!(text, "你好🙂");
                assert!(transcript.is_none());
                assert_eq!(
                    citations,
                    &[Citation {
                        span: Some(TextRange { start: 0, end: 3 }),
                        cited_text: None,
                        location: CitationLocation::Url {
                            url: "https://example.com/a".to_owned(),
                            title: Some("A".to_owned()),
                            encrypted_index: None,
                        },
                        source: Some("openai".to_owned()),
                    }]
                );
            }
            other => panic!("{other:?}"),
        }
    }
}
