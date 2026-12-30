//! An answer assembled while it arrives.
//!
//! The opposite arrangement of the chat surface's stream, and deliberately so: there the terminal
//! event carries the whole answer, so the increments are only a preview and nothing is assembled. Here
//! `message_stop` carries nothing at all, so the increments **are** the answer and this assembler holds
//! the half-built one until the last frame arrives.
//!
//! That is what changes the meaning of an event nobody recognises. Skipping one is safe where the
//! answer arrives whole at the end; here a fragment nobody reads is content the answer loses, so the
//! events with no part behind them are named one at a time, and a fragment that arrives for a block
//! which is not open is refused rather than dropped.
//!
//! Blocks are keyed by the wire's own `content_block` index, which is already the part index: one block
//! is one part on this wire, so there is no mapping here like the chat surface's `output_index` and
//! `content_index` pair. That is the one place this driver is simpler than that one.
//!
//! The answer is not read by a second mapping. The drafts are assembled back into the message object a
//! whole call answers with, and read by [`response::parse`], so a streamed answer and a whole one
//! cannot spell the same wire two ways.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use super::response;
use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::anthropic::{Detail, refused};
use crate::inference::driver::frames::StreamAssembler;
use crate::inference::{GenerateResponse, ModelRef, StreamEvent, Warning};

/// What the SSE reader yields, boxed so the `Stream` impl does not have to name a tower of generics.
/// One block of the answer, as far as it has arrived.
///
/// One draft per wire block, because one block becomes one part: the fragments of a block are joined
/// here rather than by a caller, since only the whole of one is content.
#[derive(Debug)]
enum Draft {
    /// A run of prose, and the citations that rode along with it.
    Text {
        /// The prose so far.
        text: String,
        /// Citation objects collected from `citations_delta` frames, joined onto the block so the
        /// answer's own mapping turns them into typed citations.
        citations: Vec<Value>,
    },
    /// A reasoning trace, and the signature that arrives after the trace does.
    Thinking {
        /// The trace so far.
        text: String,
        /// The opaque blob that lets the trace be replayed, normally in its own later frame.
        signature: Option<String>,
    },
    /// A trace the host has already redacted: one opaque blob and no text to show.
    Redacted {
        /// The blob, or the absence of one, which the answer's mapping refuses.
        data: Option<String>,
    },
    /// A tool call: named once, and then argued for one fragment at a time.
    ToolUse {
        /// The wire's call id.
        id: Option<String>,
        /// The tool's name.
        name: Option<String>,
        /// The argument bytes, which are not JSON until the last fragment arrives.
        partial: String,
        /// The argument object, parsed once when the block closes and absent until then.
        input: Option<Value>,
    },
    /// A block this driver does not read, kept by name so the answer's mapping refuses it by field.
    Other {
        /// The wire's own word for the block.
        kind: String,
    },
}

impl Draft {
    /// This block as the block a whole answer would have carried.
    fn wire(&self, index: u32) -> Result<Value> {
        Ok(match self {
            Self::Text { text, citations } => {
                let mut block = json!({"type": "text", "text": text});
                if !citations.is_empty() {
                    block["citations"] = Value::Array(citations.clone());
                }
                block
            }
            // A signature that never arrived stays absent rather than becoming an empty string, and
            // the answer's mapping is what decides that a trace nobody can replay is not a part.
            Self::Thinking { text, signature } => json!({
                "type": "thinking",
                "thinking": text,
                "signature": signature,
            }),
            Self::Redacted { data } => json!({"type": "redacted_thinking", "data": data}),
            Self::ToolUse {
                id, name, input, ..
            } => {
                let input = input.as_ref().ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        "a tool call's block never closed, so its arguments are incomplete",
                    )
                    .at(format!("content[{index}]"))
                })?;
                json!({"type": "tool_use", "id": id, "name": name, "input": input})
            }
            Self::Other { kind } => json!({"type": kind}),
        })
    }
}

/// Frames in, events out, and the answer `message_stop` settles.
#[derive(Debug)]
#[doc(hidden)]
pub struct Assembler {
    /// The half-built answer, by the wire's block index.
    blocks: BTreeMap<u32, Draft>,
    /// Block indices whose `content_block_stop` has already been read.
    closed: BTreeSet<u32>,
    /// The id `message_start` named the message with, which is the answer's response id.
    message_id: Option<String>,
    /// The model that answered, as `message_start` spelled it.
    model: Option<String>,
    /// The meter, in the wire's own shape: `message_start`'s input side, replaced key by key by what
    /// `message_delta` reports.
    usage: Value,
    /// Why the answer stopped, which only `message_delta` says.
    stop: Option<String>,
    /// The answer, or why there is none, once `message_stop` has been read.
    answer: Option<Result<GenerateResponse>>,
    /// The first failure, because it is the one that explains the rest.
    failure: Option<Error>,
    /// The model the call named, for an answer that does not name one back.
    requested: ModelRef,
    /// The label this driver's own answers are qualified with.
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
    pub(crate) fn new(
        vendor: impl Into<String>,
        requested: ModelRef,
        request_id: Option<String>,
        warnings: Vec<Warning>,
    ) -> Self {
        Self {
            blocks: BTreeMap::new(),
            closed: BTreeSet::new(),
            message_id: None,
            model: None,
            usage: Value::Null,
            stop: None,
            answer: None,
            failure: None,
            requested,
            vendor: vendor.into(),
            warnings,
            request_id,
        }
    }

    /// Whether the answer is settled.
    pub(crate) fn settled(&self) -> bool {
        self.answer.is_some() || self.failure.is_some()
    }

    /// Feed one `data:` payload, and take the event it is worth showing if it is worth showing one.
    ///
    /// # Errors
    ///
    /// The payload is not an event, a block frame carries no index, a fragment arrives for a block
    /// that is not open, a closed tool call's arguments are not JSON, or the frame reports a failure.
    pub(crate) fn apply(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        match self.feed(data) {
            Ok(event) => Ok(event),
            Err(error) => Err(self.remember(error)),
        }
    }

    /// One frame's work, before the failure is remembered.
    fn feed(&mut self, data: &str) -> Result<Option<StreamEvent>> {
        let event: Value = serde_json::from_str(data).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("a stream frame is not an event: {error}"),
            )
            .at("event")
        })?;
        match event["type"].as_str().unwrap_or_default() {
            "message_start" => {
                let message = &event["message"];
                self.message_id = message["id"].as_str().map(str::to_owned);
                self.model = message["model"].as_str().map(str::to_owned);
                // The meter arrives in two halves and this is the one that says what the prompt cost,
                // so it is kept rather than reported: an account holding only the output side would
                // read as a call that spent nothing before it answered.
                self.usage = message["usage"].clone();
                Ok(Some(StreamEvent::Start {
                    request_id: self.request_id.clone(),
                    response_id: self.message_id.clone(),
                }))
            }
            "content_block_start" => {
                let index = index_of(&event)?;
                let block = &event["content_block"];
                let draft = match block["type"].as_str().unwrap_or_default() {
                    // The opening frame carries the first fragment of both fields, which is normally
                    // empty and is content that would otherwise be dropped when it is not.
                    "text" => Draft::Text {
                        text: block["text"].as_str().unwrap_or_default().to_owned(),
                        citations: Vec::new(),
                    },
                    "thinking" => Draft::Thinking {
                        text: block["thinking"].as_str().unwrap_or_default().to_owned(),
                        signature: block["signature"].as_str().map(str::to_owned),
                    },
                    "redacted_thinking" => Draft::Redacted {
                        data: block["data"].as_str().map(str::to_owned),
                    },
                    "tool_use" => Draft::ToolUse {
                        id: block["id"].as_str().map(str::to_owned),
                        name: block["name"].as_str().map(str::to_owned),
                        partial: String::new(),
                        input: None,
                    },
                    other => Draft::Other {
                        kind: other.to_owned(),
                    },
                };
                // A tool call is the one block whose name is worth an event before its content: a
                // caller dispatches on the name, and the arguments are still arriving.
                let opening = match &draft {
                    Draft::ToolUse { id, name, .. } => Some(StreamEvent::ToolCall {
                        index,
                        id: id.clone(),
                        name: name.clone(),
                        args: String::new(),
                    }),
                    _ => None,
                };
                if self.blocks.contains_key(&index) {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        "a content_block_start arrived for a block index that is already open",
                    )
                    .at(format!("content[{index}]")));
                }
                self.blocks.insert(index, draft);
                Ok(opening)
            }
            "content_block_delta" => {
                let index = index_of(&event)?;
                if self.closed.contains(&index) {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        "a fragment arrived for a block that already closed",
                    )
                    .at(format!("content[{index}]")));
                }
                let delta = &event["delta"];
                match delta["type"].as_str().unwrap_or_default() {
                    "text_delta" => {
                        let fragment = delta["text"].as_str().unwrap_or_default();
                        let Draft::Text { text, .. } = self.block(index)? else {
                            return Err(not_this_kind(index, "text"));
                        };
                        text.push_str(fragment);
                        Ok(Some(StreamEvent::Text {
                            index,
                            text: fragment.to_owned(),
                        }))
                    }
                    "thinking_delta" => {
                        let fragment = delta["thinking"].as_str().unwrap_or_default();
                        let Draft::Thinking { text, .. } = self.block(index)? else {
                            return Err(not_this_kind(index, "thinking"));
                        };
                        text.push_str(fragment);
                        Ok(Some(self.reasoning(index, fragment.to_owned(), None)))
                    }
                    "signature_delta" => {
                        let fragment = delta["signature"].as_str().unwrap_or_default();
                        let Draft::Thinking {
                            signature: draft, ..
                        } = self.block(index)?
                        else {
                            return Err(not_this_kind(index, "signature"));
                        };
                        // The signature is one string split across frames like any other fragment, so
                        // what a caller is shown is the join so far: `Reasoning` is documented as
                        // verbatim replay, and half a signature replays into a refusal.
                        let accumulated = draft.get_or_insert_with(String::new);
                        accumulated.push_str(fragment);
                        let joined = accumulated.clone();
                        Ok(Some(self.reasoning(index, String::new(), Some(joined))))
                    }
                    "input_json_delta" => {
                        let fragment = delta["partial_json"].as_str().unwrap_or_default();
                        let Draft::ToolUse { partial, .. } = self.block(index)? else {
                            return Err(not_this_kind(index, "tool call arguments"));
                        };
                        partial.push_str(fragment);
                        Ok(Some(StreamEvent::ToolCall {
                            index,
                            id: None,
                            name: None,
                            args: fragment.to_owned(),
                        }))
                    }
                    "citations_delta" => {
                        // Citations arrive one delta at a time and are kept on the block rather than
                        // shown as an event, so the answer's mapping reads them once the whole block
                        // exists. A citation delta on another kind of block, or one carrying no
                        // citation, is malformed rather than something to skip.
                        let Draft::Text { citations, .. } = self.block(index)? else {
                            return Err(not_this_kind(index, "citation"));
                        };
                        let citation = delta
                            .get("citation")
                            .filter(|citation| !citation.is_null())
                            .ok_or_else(|| {
                                Error::new(
                                    ErrorKind::Unusable,
                                    "a citations_delta carries no citation",
                                )
                                .at(format!("content[{index}]"))
                            })?;
                        citations.push(citation.clone());
                        Ok(None)
                    }
                    // A delta kind from a wire revision this driver has not read; nothing here can
                    // place it, and the block it belongs to still closes normally.
                    _ => Ok(None),
                }
            }
            "content_block_stop" => {
                let index = index_of(&event)?;
                if self.close(index)? {
                    Ok(Some(StreamEvent::PartEnd { index }))
                } else {
                    Ok(None)
                }
            }
            "message_delta" => {
                // The host repeats this delta and a later frame may carry no reason at all, which is
                // not a second answer: the first reason it named is the one that stopped it, and a
                // later null replacing it would fail the finish check on a correct call.
                if self.stop.is_none()
                    && let Some(reason) = event["delta"]["stop_reason"].as_str()
                {
                    self.stop = Some(reason.to_owned());
                }
                self.merge_usage(&event["usage"]);
                // Reported here rather than at the end: a caller watching a long answer wants to know
                // what it has spent before the answer exists.
                Ok(Some(StreamEvent::Usage {
                    usage: response::usage(&self.usage)?,
                }))
            }
            "message_stop" => self.settle(),
            "error" => Err(error_of(&event)),
            // `ping` is a keep-alive with no content, and a frame from a wire revision this driver has
            // not read is nothing it can place. Neither is skipped by accident: content arrives as the
            // three block frames above, so a frame that reaches here carried none.
            _ => Ok(None),
        }
    }

    /// The answer, once the stream is done.
    ///
    /// Three endings, and the middle one is the point: an `error` event reports that error rather than
    /// the truncation that followed it, and a stream nobody finished reading is truncated rather than
    /// handed over half-built.
    pub(crate) fn into_answer(self) -> Result<GenerateResponse> {
        if let Some(answer) = self.answer {
            return answer;
        }
        if let Some(error) = self.failure {
            return Err(error);
        }
        Err(truncated())
    }

    /// One block's draft, refusing a fragment that arrives for nothing.
    ///
    /// A fragment with no block to land in is content this answer would lose, and the wire never
    /// sends one, so it is a malformed stream rather than a frame to ignore.
    fn block(&mut self, index: u32) -> Result<&mut Draft> {
        self.blocks.get_mut(&index).ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "a fragment arrived for a block that was never opened",
            )
            .at(format!("content[{index}]"))
        })
    }

    /// One reasoning event, which is the only identity a trace has on this wire: the block is its
    /// index, and there is no provider id to carry.
    fn reasoning(&self, index: u32, text: String, signature: Option<String>) -> StreamEvent {
        StreamEvent::Reasoning {
            index,
            text,
            signature,
            id: None,
            source: Some(self.vendor.clone()),
        }
    }

    /// Close one block: the arguments it accumulated are parsed here, once.
    ///
    /// A `partial_json` fragment is not a JSON object — the first of them may be `{"pa` — so the end of
    /// the block is the first moment an object exists. Parsing earlier would fail on every frame but
    /// the last; keeping the bytes past this point would leave the answer unsure whether they are
    /// whole.
    ///
    /// Returns whether the block produced a visible part, which is what earns a `PartEnd`: a block
    /// this driver does not read stays silent, and a second stop for one block is refused rather than
    /// emitting a second end.
    fn close(&mut self, index: u32) -> Result<bool> {
        if self.closed.contains(&index) {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a content_block_stop arrived for a block that already closed",
            )
            .at(format!("content[{index}]")));
        }
        let Some(draft) = self.blocks.get_mut(&index) else {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a content_block_stop arrived for a block that was never opened",
            )
            .at(format!("content[{index}]")));
        };
        let visible = match draft {
            Draft::ToolUse {
                id,
                name,
                partial,
                input,
            } => {
                if id.is_none() {
                    return Err(Error::new(ErrorKind::Unusable, "a tool call carries no id")
                        .at(format!("content[{index}]")));
                }
                let name = name.as_deref().ok_or_else(|| {
                    Error::new(ErrorKind::Unusable, "a tool call carries no name")
                        .at(format!("content[{index}]"))
                })?;
                crate::message::ToolName::new(name).map_err(|error| {
                    Error::new(
                        ErrorKind::Unusable,
                        format!(
                            "the model called a tool by a name this crate cannot carry: {error}"
                        ),
                    )
                    .at(format!("content[{index}]"))
                })?;
                let arguments = if partial.trim().is_empty() {
                    // A tool with no parameters sends no fragment at all, and an empty object is the
                    // only thing an absent argument list can mean.
                    json!({})
                } else {
                    serde_json::from_str(partial).map_err(|error| {
                        Error::new(
                            ErrorKind::Unusable,
                            format!("a tool call's arguments are not JSON: {error}"),
                        )
                        .at(format!("content[{index}]"))
                    })?
                };
                if !arguments.is_object() {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        "a tool call's arguments are not a JSON object",
                    )
                    .at(format!("content[{index}]")));
                }
                *input = Some(arguments);
                true
            }
            Draft::Thinking { signature, .. } => {
                if !signature
                    .as_deref()
                    .is_some_and(|signature| !signature.is_empty())
                {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        "a thinking block carries no usable signature, and the answer is refused \
                         because of it: a trace nobody can replay breaks the next turn",
                    )
                    .at(format!("content[{index}]")));
                }
                true
            }
            Draft::Redacted { data } => {
                if data.is_none() {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        "a redacted thinking block carries no data",
                    )
                    .at(format!("content[{index}]")));
                }
                true
            }
            Draft::Text { .. } => true,
            // Only a tool call has arguments to settle. Every other visible block is finished when
            // its fragments are, and a block this driver does not read produces no part.
            Draft::Other { .. } => false,
        };
        self.closed.insert(index);
        Ok(visible)
    }

    /// Fold one usage report into the running one, key by key.
    ///
    /// This wire reports what has been spent *so far*, so a number replaces the one before it rather
    /// than being added to it: adding would bill the prompt again for every delta.
    fn merge_usage(&mut self, reported: &Value) {
        let Some(reported) = reported.as_object() else {
            return;
        };
        if let Some(usage) = self.usage.as_object_mut() {
            for (key, value) in reported {
                usage.insert(key.clone(), value.clone());
            }
        } else {
            // A stream that said nothing about the prompt still has an output side worth keeping.
            self.usage = Value::Object(reported.clone());
        }
    }

    /// The answer as [`response::parse`] expects to read it.
    ///
    /// The stream is assembled into the object a whole call answers with and read by that call's own
    /// mapping, so there is one reading of this wire rather than two that could disagree.
    fn message(&self) -> Result<Value> {
        if let Some(index) = self
            .blocks
            .keys()
            .find(|index| !self.closed.contains(index))
        {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a content block ended before its content_block_stop arrived",
            )
            .at(format!("content[{index}]")));
        }
        let content = self
            .blocks
            .iter()
            .map(|(index, draft)| draft.wire(*index))
            .collect::<Result<Vec<_>>>()?;
        Ok(json!({
            "id": self.message_id,
            "model": self.model,
            "content": content,
            "stop_reason": self.stop,
            "usage": self.usage,
        }))
    }

    /// Assemble the answer the fragments were making, and end the stream.
    fn settle(&mut self) -> Result<Option<StreamEvent>> {
        let parsed = self.message().and_then(|body| {
            response::parse(
                &body,
                &self.vendor,
                &self.requested,
                self.request_id.clone(),
            )
        });
        let answer = parsed.map(|mut answer| {
            // What the request could not carry comes first: it describes the call, not the answer.
            let mut warnings = std::mem::take(&mut self.warnings);
            warnings.append(&mut answer.warnings);
            answer.warnings = warnings;
            answer
        });
        match answer {
            Ok(answer) => {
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
}

/// The wire's `index`, which is a small non-negative integer and already the part's position.
///
/// A block frame that carries none has nowhere to put what it holds, and reading the absence as `0`
/// would append it to the first part and corrupt content that arrived correctly.
fn index_of(event: &Value) -> Result<u32> {
    event["index"]
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "a block frame carries no index, so what it holds has nowhere to go",
            )
            .at("event")
        })
}

/// A fragment of one kind that arrived for a block of another kind.
fn not_this_kind(index: u32, kind: &str) -> Error {
    Error::new(
        ErrorKind::Unusable,
        format!("a fragment of {kind} arrived for a block of another kind"),
    )
    .at(format!("content[{index}]"))
}

/// A stream that ended without the frame that settles the answer.
fn truncated() -> Error {
    Error::new(
        ErrorKind::Truncated,
        "the stream ended before `message_stop` arrived, so the answer was never assembled",
    )
    .at("stream")
}

/// A stream's `error` event, as one of this crate's failures.
///
/// The event carries the envelope a refusal arrives in, without the status that would name a kind when
/// the envelope names none, so it is read by the same table rather than a second one that could drift.
fn error_of(event: &Value) -> Error {
    let detail = serde_json::from_value::<Detail>(event["error"].clone()).ok();
    refused(detail.as_ref(), "the stream failed", None)
}

/// The assembler a bench drives, with the same defaults a real call has.
#[doc(hidden)]
pub fn stream_assembler_for_bench(vendor: &str) -> Result<Assembler> {
    let requested = ModelRef::new(format!("{vendor}/claude-sonnet-4-5"))?;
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
