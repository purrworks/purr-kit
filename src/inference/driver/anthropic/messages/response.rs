//! The answer, read back into purr's vocabulary.
//!
//! Nothing is invented. A stop reason this vocabulary has no word for is `Unusable`, not `Stop`; a
//! token count that was not reported stays absent rather than becoming zero, because absence and a
//! measured nothing are different facts.
//!
//! One direction is the opposite of the chat surface's: this wire's `input_tokens` **excludes** the
//! cache, so the inclusive total this crate promises is a sum.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    CacheTtl, Details, Field, FinishReason, GenerateResponse, InputTokenUsage, ModelRef, Outcome,
    OutputTokenUsage, ReasoningAccounting, Receipt, Usage, Warning,
};
use crate::message::{
    Citation, CitationLocation, Content, Message, Part, Role, ToolArguments, ToolCall, ToolName,
};

/// The blocks a driver that declares no server tools refuses by name.
///
/// Named one by one rather than matched by prefix: a prefix would also refuse a block this driver
/// reads, and a block that reaches the catch-all is still `Unusable`.
const SERVER_BLOCKS: &[&str] = &[
    "server_tool_use",
    "web_search_tool_result",
    "web_fetch_tool_result",
    "code_execution_tool_result",
    "bash_code_execution_tool_result",
    "text_editor_code_execution_tool_result",
    "tool_search_tool_result",
    "container_upload",
];

/// The parser a bench measures, without the transport.
#[doc(hidden)]
pub fn messages_parse_for_bench(
    body: &Value,
    vendor: &str,
    requested: &ModelRef,
    request_id: Option<String>,
) -> Result<GenerateResponse> {
    parse(body, vendor, requested, request_id)
}

/// Read one message object.
///
/// `requested` is the reference the call named, used only when the answer does not say which model
/// produced it; `vendor` is the label this driver answers to, which the answering model is qualified
/// with.
pub(crate) fn parse(
    body: &Value,
    vendor: &str,
    requested: &ModelRef,
    request_id: Option<String>,
) -> Result<GenerateResponse> {
    let mut parts = Vec::new();
    let mut warnings = Vec::new();
    let content = body["content"].as_array().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "the answer carries no content array").at("content")
    })?;
    for (index, block) in content.iter().enumerate() {
        let at = format!("content[{index}]");
        match block["type"].as_str().unwrap_or_default() {
            "text" => {
                let text = block["text"].as_str().ok_or_else(|| {
                    Error::new(ErrorKind::Unusable, "a text block carries no text").at(&at)
                })?;
                let citations = read_citations(block, &at, vendor)?;
                parts.push(Part::Text {
                    text: text.to_owned(),
                    citations,
                    transcript: None,
                });
            }
            "thinking" => {
                let signature = block["signature"]
                    .as_str()
                    .filter(|signature| !signature.is_empty())
                    .ok_or_else(|| {
                        Error::new(
                            ErrorKind::Unusable,
                            "a thinking block carries no usable signature, and the answer is refused \
                             because of it: a trace nobody can replay breaks the next turn",
                        )
                        .at(&at)
                    })?;
                let thinking = block["thinking"].as_str().ok_or_else(|| {
                    Error::new(ErrorKind::Unusable, "a thinking block carries no text").at(&at)
                })?;
                parts.push(Part::Reasoning {
                    text: thinking.to_owned(),
                    signature: Some(signature.to_owned()),
                    id: None,
                    source: Some(vendor.to_owned()),
                });
            }
            "redacted_thinking" => {
                let data = block["data"].as_str().ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        "a redacted thinking block carries no data",
                    )
                    .at(&at)
                })?;
                // The blob is opaque and is kept byte for byte: it is the only thing that lets the
                // conversation continue with thinking intact.
                parts.push(Part::Reasoning {
                    text: String::new(),
                    signature: Some(data.to_owned()),
                    id: None,
                    source: Some(vendor.to_owned()),
                });
            }
            "tool_use" => parts.push(Part::ToolCall {
                call: read_call(block, &at)?,
            }),
            other if SERVER_BLOCKS.contains(&other) => {
                // This driver declares no server tool, so one of these means the request was answered
                // by something that ran tools the caller never asked for; flattening it to prose would
                // hand back a structured result as a paragraph.
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("{at} is a {other:?} block, and this driver declares no server tools"),
                )
                .at(at));
            }
            other => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("{at} is a {other:?} block this driver does not read"),
                )
                .at(at));
            }
        }
    }
    if parts.is_empty() {
        return Err(
            Error::new(ErrorKind::Unusable, "the answer carries no content parts").at("content"),
        );
    }

    let asked_for_tools = parts
        .iter()
        .any(|part| matches!(part, Part::ToolCall { .. }));
    let finish = finish_reason(body["stop_reason"].as_str(), asked_for_tools, &mut warnings)?;
    if asked_for_tools && finish != FinishReason::ToolCalls {
        // The wire states both halves of a tool turn, and a caller that dispatches on the finish
        // reason would never run the calls a contradicting answer carries.
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("the answer carries a tool call and stopped with {finish:?}"),
        )
        .at("finish"));
    }

    // A name the host returns may itself carry a slash, so it is joined as a ModelId and the vendor,
    // rather than formatted into one string and parsed again.
    let answering = match body["model"].as_str() {
        Some(name) if !name.is_empty() => {
            crate::inference::driver::model::answering_model(vendor, name).map_err(|_| {
                Error::new(
                    ErrorKind::Unusable,
                    "the answering model name is not one this crate can carry",
                )
                .at("model")
            })?
        }
        _ => requested.clone(),
    };

    Ok(GenerateResponse {
        model: answering,
        message: Message {
            role: Role::Assistant,
            content: Content::new(parts),
            metadata: None,
        },
        finish,
        outcome: Outcome {
            receipt: Receipt {
                request_id,
                response_id: body["id"].as_str().map(str::to_owned),
            },
            usage: usage(&body["usage"])?,
        },
        warnings,
    })
}

/// The citations a text block carries, or an empty list when it reports none.
fn read_citations(block: &Value, at: &str, vendor: &str) -> Result<Vec<Citation>> {
    let Some(value) = block.get("citations") else {
        return Ok(Vec::new());
    };
    let entries = value.as_array().ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "a text block's citations is not an array",
        )
        .at(format!("{at}.citations"))
    })?;
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| read_citation(entry, &format!("{at}.citations[{index}]"), vendor))
        .collect()
}

/// One citation, with its recognized location or the whole object when the type is not one this
/// driver reads.
fn read_citation(value: &Value, at: &str, vendor: &str) -> Result<Citation> {
    let object = value
        .as_object()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "a citation is not a JSON object").at(at))?;
    let wire_type = object.get("type").and_then(Value::as_str);
    let location = match wire_type {
        Some("char_location") => read_char_location(object, at)?,
        Some("page_location") => read_page_location(object, at)?,
        Some("web_search_result_location") => read_web_search_location(object, at)?,
        unknown => {
            return Ok(Citation {
                span: None,
                cited_text: None,
                location: CitationLocation::Unknown {
                    wire_type: unknown.map(str::to_owned),
                    raw: value.clone(),
                },
                source: Some(vendor.to_owned()),
            });
        }
    };
    let cited_text = required_string(object, "cited_text", at)?.to_owned();
    Ok(Citation {
        span: None,
        cited_text: Some(cited_text),
        location,
        source: Some(vendor.to_owned()),
    })
}

/// A `char_location` citation, refusing reversed bounds.
fn read_char_location(object: &Map<String, Value>, at: &str) -> Result<CitationLocation> {
    let document_index = required_index(object, "document_index", at)?;
    let start_char_index = required_index(object, "start_char_index", at)?;
    let end_char_index = required_index(object, "end_char_index", at)?;
    if start_char_index > end_char_index {
        return Err(Error::new(
            ErrorKind::Unusable,
            "a char_location citation ends before it starts",
        )
        .at(at));
    }
    Ok(CitationLocation::DocumentChars {
        document_index,
        document_title: optional_string(object, "document_title", at)?,
        file_id: optional_string(object, "file_id", at)?,
        start_char_index,
        end_char_index,
    })
}

/// A `page_location` citation, refusing a zero start or a range that is not half-open.
fn read_page_location(object: &Map<String, Value>, at: &str) -> Result<CitationLocation> {
    let document_index = required_index(object, "document_index", at)?;
    let start_page_number = required_index(object, "start_page_number", at)?;
    let end_page_number = required_index(object, "end_page_number", at)?;
    if start_page_number == 0 || end_page_number <= start_page_number {
        return Err(Error::new(
            ErrorKind::Unusable,
            "a page_location citation must start at page 1 or later and end after it starts",
        )
        .at(at));
    }
    Ok(CitationLocation::DocumentPages {
        document_index,
        document_title: optional_string(object, "document_title", at)?,
        file_id: optional_string(object, "file_id", at)?,
        start_page_number,
        end_page_number,
    })
}

/// A `web_search_result_location` citation, carrying the opaque replay handle.
fn read_web_search_location(object: &Map<String, Value>, at: &str) -> Result<CitationLocation> {
    let url = required_string(object, "url", at)?;
    if url.is_empty() {
        return Err(Error::new(ErrorKind::Unusable, "a citation URL is empty").at(at));
    }
    let encrypted_index = required_string(object, "encrypted_index", at)?.to_owned();
    Ok(CitationLocation::Url {
        url: url.to_owned(),
        title: optional_string(object, "title", at)?,
        encrypted_index: Some(encrypted_index),
    })
}

/// A required string field, refusing a missing or non-string value.
fn required_string<'a>(object: &'a Map<String, Value>, key: &str, at: &str) -> Result<&'a str> {
    object.get(key).and_then(Value::as_str).ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            format!("a citation carries no {key} string"),
        )
        .at(at)
    })
}

/// An optional string field: absent or `null` is `None`, anything else non-string is refused.
fn optional_string(object: &Map<String, Value>, key: &str, at: &str) -> Result<Option<String>> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(Error::new(
            ErrorKind::Unusable,
            format!("a citation's {key} is not a string"),
        )
        .at(at)),
    }
}

/// A required non-negative integer field.
fn required_index(object: &Map<String, Value>, key: &str, at: &str) -> Result<u64> {
    object.get(key).and_then(Value::as_u64).ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            format!("a citation's {key} is not a non-negative integer"),
        )
        .at(at)
    })
}

/// One `tool_use` block.
fn read_call(block: &Value, at: &str) -> Result<ToolCall> {
    let id = block["id"]
        .as_str()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "a tool call carries no id").at(at))?;
    let name = block["name"]
        .as_str()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "a tool call carries no name").at(at))?;
    let name = ToolName::new(name).map_err(|error| {
        Error::new(
            ErrorKind::Unusable,
            format!("the model called a tool by a name this crate cannot carry: {error}"),
        )
        .at(at)
    })?;
    let input = &block["input"];
    if !input.is_object() {
        return Err(Error::new(
            ErrorKind::Unusable,
            "a tool call's input is not a JSON object",
        )
        .at(at));
    }
    // The wire sends an object and this crate keeps the bytes of one, so the object is re-serialised
    // here rather than carried as a parsed value no tool could decode without a second copy.
    let arguments = ToolArguments::new(&input.to_string()).map_err(|_| {
        Error::new(
            ErrorKind::Unusable,
            "a tool call's input is not a JSON object",
        )
        .at(at)
    })?;
    Ok(ToolCall {
        id: id.to_owned(),
        name,
        arguments,
    })
}

/// Why the answer stopped.
///
/// Two of the wire's seven reasons are not a finish reason at all, and one is a second spelling of a
/// limit: `pause_turn` waits for a long-running server tool this driver has none of, and a value this
/// table does not know is reported rather than guessed at.
fn finish_reason(
    reason: Option<&str>,
    asked_for_tools: bool,
    warnings: &mut Vec<Warning>,
) -> Result<FinishReason> {
    let finish = match reason {
        Some("end_turn") => FinishReason::Stop,
        Some("max_tokens") => FinishReason::Length,
        Some("model_context_window_exceeded") => {
            // The same fact as hitting the ceiling, with the ceiling being the model's rather than the
            // caller's; the warning is what tells the two apart afterwards.
            warnings.push(Warning {
                field: Field::Output,
                code: "context_window".to_owned(),
                message: "the conversation reached the model's context window".to_owned(),
            });
            FinishReason::Length
        }
        Some("tool_use") if asked_for_tools => FinishReason::ToolCalls,
        Some("tool_use") => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the answer stopped for tool calls and carries none",
            )
            .at("finish"));
        }
        Some("stop_sequence") => {
            // This vocabulary has no word for "one of your own strings ended it", and it is a normal
            // end rather than a fault, so it is a stop with the reason kept.
            warnings.push(Warning {
                field: Field::Output,
                code: "stop_sequence".to_owned(),
                message: "one of the caller's stop sequences ended the answer".to_owned(),
            });
            FinishReason::Stop
        }
        Some("refusal") => FinishReason::ContentFilter,
        Some("pause_turn") => {
            // A checkpoint of a server-side turn that continues on the next request. Reading it as a
            // stop would hand back half an answer as a whole one.
            return Err(Error::new(
                ErrorKind::Unusable,
                "the answer paused for a long-running server tool, which this driver cannot continue",
            )
            .at("finish"));
        }
        Some(other) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("the answer stopped for a reason this crate cannot carry: {other:?}"),
            )
            .at("finish"));
        }
        None => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the answer does not say why it stopped",
            )
            .at("finish"));
        }
    };
    Ok(finish)
}

/// One token account, normalized to inclusive totals.
///
/// Shared with the streaming surface, which reports an interim account in the same shape and must
/// normalize it the same way.
pub(crate) fn usage(value: &Value) -> Result<Usage> {
    if value.is_null() {
        // Absence is not zero: a call that reported no meter is not a call that cost nothing.
        return Ok(Usage::default());
    }
    let count = |key: &str| -> Result<u64> {
        value[key].as_u64().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                format!("the usage object has no {key}"),
            )
            .at("usage")
        })
    };
    let uncached = count("input_tokens")?;
    let output_tokens = count("output_tokens")?;
    let cache_read = value["cache_read_input_tokens"].as_u64();
    let cache_write = value["cache_creation_input_tokens"].as_u64();
    // This wire's `input_tokens` excludes the cache, so the inclusive total this crate promises is
    // what it reported plus the two buckets it reported separately. An unreported bucket adds nothing
    // because nothing was reported, not because it was measured at zero.
    let input_tokens = uncached
        .saturating_add(cache_read.unwrap_or(0))
        .saturating_add(cache_write.unwrap_or(0));

    let mut cache_writes = BTreeMap::new();
    let breakdown = &value["cache_creation"];
    if let Some(tokens) = breakdown["ephemeral_5m_input_tokens"].as_u64() {
        cache_writes.insert(CacheTtl::FiveMinutes, tokens);
    }
    if let Some(tokens) = breakdown["ephemeral_1h_input_tokens"].as_u64() {
        cache_writes.insert(CacheTtl::OneHour, tokens);
    }

    Ok(Usage {
        input_tokens,
        output_tokens,
        input: InputTokenUsage {
            cache_read_tokens: cache_read,
            cache_write_tokens: cache_write,
            uncached_tokens: Some(uncached),
        },
        details: Details {
            cache_writes,
            output: OutputTokenUsage {
                reasoning_tokens: value["output_tokens_details"]["thinking_tokens"].as_u64(),
                reasoning_accounting: ReasoningAccounting::IncludedInOutput,
            },
            ..Details::default()
        },
        ..Usage::default()
    })
}
