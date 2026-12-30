//! The answer, read back into purr's vocabulary.
//!
//! Nothing is invented. A finish reason this vocabulary has no word for is `Unusable`, not `Stop`; a
//! content item this driver does not read is refused rather than skipped, because skipping it would
//! hand a caller a partial answer as a whole one. A media URL is returned as a URL and reported with a
//! warning: the host's signed links expire, and fetching one is the application's decision.
//!
//! One parser serves a whole call and the terminal state of a streamed one, so the two paths cannot
//! spell the same wire two ways.
//!
//! Search sources in `output.search_info.search_results` become turn-level citations on the answer;
//! a source carrying any field the typed URL variant cannot hold is preserved whole as `Unknown`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::super::media::{self, MediaKind};
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    Details, Field, FinishReason, GenerateResponse, InputTokenUsage, ModelRef, Outcome,
    OutputTokenUsage, ReasoningAccounting, Receipt, Usage, Warning,
};
use crate::message::{
    Citation, CitationLocation, Content, Message, Part, PartKind, Role, ToolArguments, ToolCall,
    ToolName,
};

/// One choice of a native generation answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeChoice {
    /// The host's index for this choice.
    pub index: u32,
    /// The assistant turn it produced.
    pub message: Message,
    /// Why that turn stopped.
    pub finish: FinishReason,
}

/// A whole native generation answer, as the multi-choice route returns it.
///
/// This is the shape a canonical [`GenerateResponse`] cannot carry: that type has one assistant
/// message, while a native `n > 1` call has several. The usage is the call's, shared by every choice,
/// and is not divided or copied into them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeGenerationResponse {
    /// Which model actually answered.
    pub model: ModelRef,
    /// Every choice, in the order the host returned them.
    pub choices: Vec<NativeChoice>,
    /// Which model answered, and what the whole call spent.
    pub outcome: Outcome,
    /// Fields the provider could not honour in full, and media that expires.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
}

impl NativeGenerationResponse {
    /// The one assistant turn a canonical call can carry.
    ///
    /// # Errors
    ///
    /// The answer has no choice, or more than one. The canonical type has a single message, and
    /// quietly keeping the first choice would discard an answer the caller paid for.
    pub(crate) fn into_single(self) -> Result<GenerateResponse> {
        if self.choices.len() != 1 {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "the answer carries {} choices, and a canonical call carries one: use \
                     generate_native for several",
                    self.choices.len()
                ),
            )
            .at("output.choices"));
        }
        let choice = self
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| Error::internal("a one-choice answer carried no choice"))?;
        Ok(GenerateResponse {
            model: self.model,
            message: choice.message,
            finish: choice.finish,
            outcome: self.outcome,
            warnings: self.warnings,
        })
    }
}

/// Read one native generation answer.
pub(crate) fn parse(
    body: &Value,
    vendor: &str,
    requested: &ModelRef,
    header_request_id: Option<String>,
) -> Result<NativeGenerationResponse> {
    let choices = body["output"]["choices"].as_array().ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "the answer carries no output.choices array",
        )
        .at("output.choices")
    })?;
    if choices.is_empty() {
        return Err(
            Error::new(ErrorKind::Unusable, "the answer carries no choices").at("output.choices"),
        );
    }

    let search = search_citations(&body["output"], vendor)?;
    let mut warnings = Vec::new();
    let mut parsed = Vec::with_capacity(choices.len());
    for (position, choice) in choices.iter().enumerate() {
        let at = format!("output.choices[{position}]");
        let index = match choice.get("index") {
            Some(value) => value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| {
                    Error::new(ErrorKind::Unusable, "a choice's index is not an integer")
                        .at(format!("{at}.index"))
                })?,
            None => u32::try_from(position).unwrap_or(u32::MAX),
        };
        let mut message = message(&choice["message"], vendor, &at, &mut warnings)?;
        attach_turn_citations(&mut message, search.clone());
        let finish = finish_reason(&choice["finish_reason"], &message, &at)?;
        parsed.push(NativeChoice {
            index,
            message,
            finish,
        });
    }
    for (position, choice) in parsed.iter().enumerate() {
        if parsed[..position]
            .iter()
            .any(|earlier| earlier.index == choice.index)
        {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("two choices share index {}", choice.index),
            )
            .at("output.choices"));
        }
    }

    let model = match body["model"].as_str() {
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
    let request_id = body["request_id"]
        .as_str()
        .map(str::to_owned)
        .or(header_request_id);

    Ok(NativeGenerationResponse {
        model,
        choices: parsed,
        outcome: Outcome {
            receipt: Receipt {
                request_id,
                response_id: None,
            },
            usage: usage(&body["usage"])?,
        },
        warnings,
    })
}

/// The search sources the wire reports under `output.search_info.search_results`.
///
/// The documented shapes are `url`, `title` and a numeric `index` (plus `icon` and `site_name` in
/// the Chinese guide). A source carrying any field the typed `Url` variant cannot hold is preserved
/// whole as `Unknown`, because dropping its index or metadata would state less than the wire did.
pub(crate) fn search_citations(output: &Value, vendor: &str) -> Result<Vec<Citation>> {
    let Some(search_info) = output.get("search_info") else {
        return Ok(Vec::new());
    };
    let info = search_info.as_object().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "output.search_info is not an object")
            .at("output.search_info")
    })?;
    let results = info.get("search_results").ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "output.search_info carries no search_results array",
        )
        .at("output.search_info.search_results")
    })?;
    let results = results.as_array().ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "output.search_info.search_results is not an array",
        )
        .at("output.search_info.search_results")
    })?;
    results
        .iter()
        .enumerate()
        .map(|(index, value)| {
            read_search_result(
                value,
                vendor,
                &format!("output.search_info.search_results[{index}]"),
            )
        })
        .collect()
}

/// One search result, typed only when its keys fit the `Url` variant without losing any.
fn read_search_result(value: &Value, vendor: &str, at: &str) -> Result<Citation> {
    let object = value.as_object().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "a search result is not an object").at(at)
    })?;
    let url = object.get("url").and_then(Value::as_str).ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "a search result carries no url string")
            .at(format!("{at}.url"))
    })?;
    if url.is_empty() {
        return Err(
            Error::new(ErrorKind::Unusable, "a search result URL is empty").at(format!("{at}.url")),
        );
    }
    let title = match object.get("title") {
        None | Some(Value::Null) => None,
        Some(Value::String(title)) => Some(title.clone()),
        Some(_) => {
            return Err(
                Error::new(ErrorKind::Unusable, "a search result title is not a string")
                    .at(format!("{at}.title")),
            );
        }
    };
    let has_unmodeled_fields = object
        .keys()
        .any(|key| !matches!(key.as_str(), "url" | "title"));
    let location = if has_unmodeled_fields {
        CitationLocation::Unknown {
            wire_type: object
                .get("type")
                .and_then(Value::as_str)
                .map(str::to_owned),
            raw: value.clone(),
        }
    } else {
        CitationLocation::Url {
            url: url.to_owned(),
            title,
            encrypted_index: None,
        }
    };
    Ok(Citation {
        span: None,
        cited_text: None,
        location,
        source: Some(vendor.to_owned()),
    })
}

/// Attach turn-level search sources without guessing which prose they belong to.
///
/// A turn with exactly one text part receives them; several or none get a separate empty text part,
/// because choosing one prose run or inventing a span would assert an attribution the wire never
/// made.
pub(crate) fn attach_turn_citations(message: &mut Message, citations: Vec<Citation>) {
    if citations.is_empty() {
        return;
    }
    let mut text_parts = message
        .content
        .0
        .iter()
        .enumerate()
        .filter(|(_, part)| matches!(part, Part::Text { .. }));
    match (text_parts.next(), text_parts.next()) {
        (Some((index, _)), None) => {
            if let Part::Text {
                citations: existing,
                ..
            } = &mut message.content.0[index]
            {
                existing.extend(citations);
            }
        }
        _ => message.content.0.push(Part::Text {
            text: String::new(),
            citations,
            transcript: None,
        }),
    }
}

/// One message object.
fn message(
    value: &Value,
    vendor: &str,
    choice_at: &str,
    warnings: &mut Vec<Warning>,
) -> Result<Message> {
    let at = format!("{choice_at}.message");
    if !value.is_object() {
        return Err(Error::new(ErrorKind::Unusable, "a choice carries no message object").at(at));
    }
    let mut parts = Vec::new();
    if let Some(reasoning) = value.get("reasoning_content") {
        match reasoning {
            Value::Null => {}
            Value::String(text) if text.is_empty() => {}
            Value::String(text) => parts.push(Part::Reasoning {
                text: text.clone(),
                signature: None,
                id: None,
                source: Some(vendor.to_owned()),
            }),
            _ => {
                return Err(
                    Error::new(ErrorKind::Unusable, "reasoning_content is not a string")
                        .at(format!("{at}.reasoning_content")),
                );
            }
        }
    }
    match value.get("content") {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) if text.is_empty() => {}
        Some(Value::String(text)) => parts.push(Part::Text {
            text: text.clone(),
            citations: Vec::new(),
            transcript: None,
        }),
        Some(Value::Array(items)) => {
            for (index, item) in items.iter().enumerate() {
                parts.push(content_part(
                    item,
                    &format!("{at}.content[{index}]"),
                    warnings,
                )?);
            }
        }
        Some(_) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a message's content is not a string or an array",
            )
            .at(format!("{at}.content")));
        }
    }
    if let Some(calls) = value.get("tool_calls") {
        let calls = calls.as_array().ok_or_else(|| {
            Error::new(ErrorKind::Unusable, "tool_calls is not an array")
                .at(format!("{at}.tool_calls"))
        })?;
        for (index, call) in calls.iter().enumerate() {
            parts.push(Part::ToolCall {
                call: read_call(call, &format!("{at}.tool_calls[{index}]"))?,
            });
        }
    }
    if parts.is_empty() {
        return Err(Error::new(
            ErrorKind::Unusable,
            "the assistant turn carries no content, reasoning or tool call",
        )
        .at(format!("{at}.content")));
    }
    Ok(Message {
        role: Role::Assistant,
        content: Content::new(parts),
        metadata: None,
    })
}

/// One item of a message's content array.
pub(crate) fn content_part(value: &Value, at: &str, warnings: &mut Vec<Warning>) -> Result<Part> {
    let object = value
        .as_object()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "a content item is not an object").at(at))?;
    let mut found = 0;
    let mut part = None;
    for key in object.keys() {
        let kind = match key.as_str() {
            "text" | "image" | "audio" | "video" | "file" => key.as_str(),
            other => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("a content item carries a {other:?} field this driver does not read"),
                )
                .at(at));
            }
        };
        found += 1;
        part = Some(match kind {
            "text" => {
                let text = object.get("text").and_then(Value::as_str).ok_or_else(|| {
                    Error::new(ErrorKind::Unusable, "a text content item is not a string").at(at)
                })?;
                Part::Text {
                    text: text.to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                }
            }
            "image" => media_part(object, "image", MediaKind::Image, at, warnings)?,
            "audio" => media_part(object, "audio", MediaKind::Audio, at, warnings)?,
            "video" => media_part(object, "video", MediaKind::Video, at, warnings)?,
            "file" => media_part(object, "file", MediaKind::File, at, warnings)?,
            _ => return Err(Error::internal("a matched content key was not read")),
        });
    }
    match (found, part) {
        (1, Some(part)) => Ok(part),
        (0, _) => {
            Err(Error::new(ErrorKind::Unusable, "a content item names no text or media").at(at))
        }
        _ => Err(Error::new(
            ErrorKind::Unusable,
            "a content item names more than one thing",
        )
        .at(at)),
    }
}

/// One media content item.
fn media_part(
    object: &Map<String, Value>,
    key: &str,
    kind: MediaKind,
    at: &str,
    warnings: &mut Vec<Warning>,
) -> Result<Part> {
    let media = media::read(&object[key], kind, at)?;
    let expires = matches!(media.source, crate::message::MediaSource::Url { .. });
    let part = match kind {
        MediaKind::Image => Part::Image {
            source: media.source,
        },
        MediaKind::Audio => Part::Audio {
            source: media.source,
            format: media.format,
            duration_millis: None,
            subtitles: None,
        },
        MediaKind::Video => Part::Video {
            source: media.source,
        },
        MediaKind::File => Part::File {
            source: media.source,
            name: None,
        },
    };
    if expires {
        warnings.push(expiring_url(kind, at));
    }
    Ok(part)
}

/// The warning a signed URL deserves: the bytes are not here, and the link will stop working.
pub(crate) fn expiring_url(kind: MediaKind, at: &str) -> Warning {
    Warning {
        field: Field::Output,
        code: "expiring_url".to_owned(),
        message: format!(
            "the {kind:?} at {at} is a URL that may expire; save it if the conversation needs it"
        ),
    }
}

/// One `tool_calls` item.
fn read_call(value: &Value, at: &str) -> Result<ToolCall> {
    let object = value
        .as_object()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "a tool call is not an object").at(at))?;
    if let Some(kind) = object.get("type").and_then(Value::as_str)
        && kind != "function"
    {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("a tool call is a {kind:?}, and this driver calls functions"),
        )
        .at(at));
    }
    let id = object
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "a tool call carries no id").at(at))?;
    let function = object
        .get("function")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "a tool call carries no function object",
            )
            .at(at)
        })?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "a tool call carries no name").at(at))?;
    let name = ToolName::new(name).map_err(|error| {
        Error::new(
            ErrorKind::Unusable,
            format!("the model called a tool by a name this crate cannot carry: {error}"),
        )
        .at(at)
    })?;
    let arguments = arguments(&function["arguments"], at)?;
    Ok(ToolCall {
        id: id.to_owned(),
        name,
        arguments,
    })
}

/// A tool call's arguments, kept as the bytes of an object.
pub(crate) fn arguments(value: &Value, at: &str) -> Result<ToolArguments> {
    match value {
        Value::Null => Ok(ToolArguments::empty()),
        Value::String(text) if text.is_empty() => Ok(ToolArguments::empty()),
        Value::String(text) => ToolArguments::new(text).map_err(|_| {
            Error::new(
                ErrorKind::Unusable,
                "a tool call's arguments are not a JSON object",
            )
            .at(at)
        }),
        Value::Object(_) => ToolArguments::new(&value.to_string()).map_err(|_| {
            Error::new(
                ErrorKind::Unusable,
                "a tool call's arguments are not a JSON object",
            )
            .at(at)
        }),
        _ => Err(Error::new(
            ErrorKind::Unusable,
            "a tool call's arguments are neither a string nor an object",
        )
        .at(at)),
    }
}

/// Why one choice stopped.
pub(crate) fn finish_reason(value: &Value, message: &Message, at: &str) -> Result<FinishReason> {
    let asked_for_tools = message
        .content
        .0
        .iter()
        .any(|part| matches!(part, Part::ToolCall { .. }));
    let finish = match value.as_str() {
        Some("stop") => FinishReason::Stop,
        Some("length") => FinishReason::Length,
        Some("tool_calls" | "function_call") => FinishReason::ToolCalls,
        Some("content_filter") => FinishReason::ContentFilter,
        Some(other) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("the answer stopped for a reason this crate cannot carry: {other:?}"),
            )
            .at(format!("{at}.finish_reason")));
        }
        None => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the answer does not say why it stopped",
            )
            .at(format!("{at}.finish_reason")));
        }
    };
    if asked_for_tools && finish != FinishReason::ToolCalls {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("the answer carries a tool call and stopped with {finish:?}"),
        )
        .at(format!("{at}.finish_reason")));
    }
    if finish == FinishReason::ToolCalls && !asked_for_tools {
        return Err(Error::new(
            ErrorKind::Unusable,
            "the answer stopped for tool calls and carries none",
        )
        .at(format!("{at}.finish_reason")));
    }
    Ok(finish)
}

/// One token account, with absence left absent.
pub(crate) fn usage(value: &Value) -> Result<Usage> {
    if value.is_null() {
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
    let input_tokens = count("input_tokens")?;
    let output_tokens = count("output_tokens")?;
    let input_details = &value["input_tokens_details"];
    let prompt_details = &value["prompt_tokens_details"];
    let cache_read = input_details["cached_tokens"]
        .as_u64()
        .or_else(|| prompt_details["cached_tokens"].as_u64());
    let cache_write = input_details["cache_creation_input_tokens"]
        .as_u64()
        .or_else(|| input_details["cache_write_tokens"].as_u64());
    let mut input_kinds = std::collections::BTreeMap::new();
    for (key, kind) in [
        ("text_tokens", PartKind::Text),
        ("image_tokens", PartKind::Image),
        ("audio_tokens", PartKind::Audio),
        ("video_tokens", PartKind::Video),
        ("file_tokens", PartKind::File),
    ] {
        if let Some(tokens) = input_details[key].as_u64() {
            input_kinds.insert(kind, tokens);
        }
    }
    let output_details = &value["output_tokens_details"];
    let mut output_kinds = std::collections::BTreeMap::new();
    for (key, kind) in [
        ("text_tokens", PartKind::Text),
        ("reasoning_tokens", PartKind::Reasoning),
    ] {
        if let Some(tokens) = output_details[key].as_u64() {
            output_kinds.insert(kind, tokens);
        }
    }
    let usage = Usage {
        input_tokens,
        output_tokens,
        input: InputTokenUsage {
            cache_read_tokens: cache_read,
            cache_write_tokens: cache_write,
            uncached_tokens: match (cache_read, cache_write) {
                (Some(read), Some(write)) => {
                    let accounted = read.saturating_add(write);
                    if accounted > input_tokens {
                        return Err(Error::new(
                            ErrorKind::Unusable,
                            format!(
                                "read ({read}) and written ({write}) cache tokens exceed the prompt \
                                 total ({input_tokens})"
                            ),
                        )
                        .at("usage"));
                    }
                    Some(input_tokens - accounted)
                }
                _ => None,
            },
        },
        details: Details {
            input_kinds,
            output_kinds,
            output: OutputTokenUsage {
                reasoning_tokens: output_details["reasoning_tokens"].as_u64(),
                // This wire's generated total is the answer's, thinking included; a count reported
                // beside it describes a subset rather than a second bill.
                reasoning_accounting: ReasoningAccounting::IncludedInOutput,
            },
            ..Details::default()
        },
        ..Usage::default()
    };
    if let Err(error) = usage.validate() {
        return Err(Error::new(ErrorKind::Unusable, error.message).at("usage"));
    }
    Ok(usage)
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use serde_json::json;

    use super::*;

    fn requested() -> ModelRef {
        ModelRef::new("dashscope/qwen3-vl-plus").unwrap()
    }

    fn parse_body(body: Value) -> Result<NativeGenerationResponse> {
        parse(&body, "dashscope", &requested(), Some("req-1".to_owned()))
    }

    fn text_body() -> Value {
        json!({
            "output": {
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": [{"text": "hello"}]
                    }
                }]
            },
            "usage": {
                "input_tokens": 12,
                "output_tokens": 7,
                "input_tokens_details": {"text_tokens": 12},
                "output_tokens_details": {"text_tokens": 7, "reasoning_tokens": 2}
            },
            "model": "qwen3-vl-plus-2026-01-01",
            "request_id": "body-1"
        })
    }

    #[test]
    fn a_text_answer_becomes_an_assistant_turn_named_after_the_answering_model() {
        let answer = parse_body(text_body()).unwrap();
        assert_eq!(answer.choices.len(), 1);
        assert_eq!(answer.choices[0].message.role, Role::Assistant);
        assert_eq!(answer.choices[0].message.content.as_text(), "hello");
        assert_eq!(answer.choices[0].finish, FinishReason::Stop);
        assert_eq!(answer.model.as_str(), "dashscope/qwen3-vl-plus-2026-01-01");
        assert_eq!(answer.outcome.receipt.request_id.as_deref(), Some("body-1"));
    }

    #[test]
    fn an_answer_that_names_no_model_falls_back_to_the_one_that_was_asked() {
        let mut body = text_body();
        body["model"] = Value::Null;
        assert_eq!(parse_body(body).unwrap().model, requested());
    }

    #[test]
    fn a_model_name_with_a_slash_is_one_id_and_not_a_new_vendor() {
        let mut body = text_body();
        body["model"] = json!("meta-llama/Llama-3.3-70B-Instruct");
        let answer = parse_body(body).unwrap();
        assert_eq!(
            answer.model.as_str(),
            "dashscope/meta-llama/Llama-3.3-70B-Instruct"
        );
        assert_eq!(answer.model.vendor(), "dashscope");
    }

    #[test]
    fn reasoning_is_a_part_of_its_own_and_not_visible_text() {
        let mut body = text_body();
        body["output"]["choices"][0]["message"]["reasoning_content"] = json!("weighing");
        let answer = parse_body(body).unwrap();
        let parts = &answer.choices[0].message.content.0;
        assert!(matches!(&parts[0], Part::Reasoning { text, source, .. }
            if text == "weighing" && source.as_deref() == Some("dashscope")));
        assert!(matches!(&parts[1], Part::Text { text, .. } if text == "hello"));
    }

    #[test]
    fn a_tool_call_keeps_its_raw_argument_bytes_and_stops_for_tool_calls() {
        let mut body = text_body();
        body["output"]["choices"][0]["finish_reason"] = json!("tool_calls");
        body["output"]["choices"][0]["message"]["content"] = json!("");
        body["output"]["choices"][0]["message"]["tool_calls"] = json!([{
            "id": "call_1",
            "type": "function",
            "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}
        }]);
        let answer = parse_body(body).unwrap();
        assert_eq!(answer.choices[0].finish, FinishReason::ToolCalls);
        let call = answer.choices[0].message.content.tool_calls()[0];
        assert_eq!(call.id, "call_1");
        assert_eq!(call.arguments.raw(), "{\"path\":\"a\"}");
    }

    #[test]
    fn a_tool_call_with_no_arguments_becomes_an_empty_object() {
        let mut body = text_body();
        body["output"]["choices"][0]["finish_reason"] = json!("tool_calls");
        body["output"]["choices"][0]["message"]["content"] = json!("");
        body["output"]["choices"][0]["message"]["tool_calls"] = json!([{
            "id": "call_1",
            "function": {"name": "ping", "arguments": ""}
        }]);
        let answer = parse_body(body).unwrap();
        assert_eq!(
            answer.choices[0].message.content.tool_calls()[0]
                .arguments
                .raw(),
            "{}"
        );
    }

    #[test]
    fn a_tool_call_without_the_finish_reason_that_announces_it_is_refused() {
        let mut body = text_body();
        body["output"]["choices"][0]["message"]["tool_calls"] = json!([{
            "id": "call_1",
            "function": {"name": "read", "arguments": "{}"}
        }]);
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert!(error.field.as_deref().unwrap().ends_with("finish_reason"));
    }

    #[test]
    fn an_unknown_finish_reason_is_refused_rather_than_read_as_stop() {
        for reason in ["brand_new", "", "null"] {
            let mut body = text_body();
            body["output"]["choices"][0]["finish_reason"] = json!(reason);
            let error = parse_body(body).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{reason}");
        }
        let mut body = text_body();
        body["output"]["choices"][0]["finish_reason"] = Value::Null;
        assert!(parse_body(body).is_err(), "silence is not a reason");
    }

    #[test]
    fn an_unknown_content_item_is_refused_rather_than_dropped() {
        let mut body = text_body();
        body["output"]["choices"][0]["message"]["content"] = json!([{"video_frame": "x"}]);
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(
            error.field.as_deref(),
            Some("output.choices[0].message.content[0]")
        );
    }

    #[test]
    fn an_image_url_is_a_part_and_a_warning_because_the_link_expires() {
        let mut body = text_body();
        body["output"]["choices"][0]["message"]["content"] =
            json!([{"text": "here"}, {"image": "https://example.com/a.png?sig=1"}]);
        let answer = parse_body(body).unwrap();
        assert!(matches!(
            answer.choices[0].message.content.0[1],
            Part::Image {
                source: crate::message::MediaSource::Url { .. }
            }
        ));
        assert_eq!(answer.warnings.len(), 1);
        assert_eq!(answer.warnings[0].code, "expiring_url");
    }

    #[test]
    fn an_audio_answer_keeps_its_bytes_and_its_format() {
        let mut body = text_body();
        body["output"]["choices"][0]["message"]["content"] = json!([{
            "audio": {"data": "AQID", "format": "wav"}
        }]);
        let answer = parse_body(body).unwrap();
        assert!(matches!(
            &answer.choices[0].message.content.0[0],
            Part::Audio {
                source: crate::message::MediaSource::Inline { media_type, bytes },
                format: Some(format),
                ..
            } if media_type == "audio/*" && bytes == &[1, 2, 3] && format == "wav"
        ));
        assert!(answer.warnings.is_empty(), "bytes do not expire");
    }

    #[test]
    fn usage_keeps_every_reported_bucket_and_leaves_the_absent_ones_absent() {
        let usage = parse_body(text_body()).unwrap().outcome.usage;
        assert_eq!(usage.input_tokens, 12);
        assert_eq!(usage.output_tokens, 7);
        assert_eq!(usage.input.cache_read_tokens, None);
        assert_eq!(usage.input.uncached_tokens, None);
        assert_eq!(
            usage.details.input_kinds.get(&PartKind::Text).copied(),
            Some(12)
        );
        assert_eq!(
            usage
                .details
                .output_kinds
                .get(&PartKind::Reasoning)
                .copied(),
            Some(2)
        );
        assert_eq!(usage.details.output.reasoning_tokens, Some(2));
        usage.validate().unwrap();
    }

    #[test]
    fn a_cache_split_that_exceeds_its_total_is_refused() {
        let mut body = text_body();
        body["usage"]["input_tokens_details"] = json!({
            "cached_tokens": 10,
            "cache_creation_input_tokens": 10
        });
        body["usage"]["input_tokens"] = json!(5);
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("usage"));
    }

    #[test]
    fn a_usage_object_without_both_totals_is_refused_rather_than_read_as_zero() {
        for removed in ["input_tokens", "output_tokens"] {
            let mut body = text_body();
            body["usage"].as_object_mut().unwrap().remove(removed);
            let error = parse_body(body).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{removed}");
        }
    }

    #[test]
    fn an_unreported_usage_is_absent_rather_than_zero() {
        let mut body = text_body();
        body["usage"] = Value::Null;
        let answer = parse_body(body).unwrap();
        assert_eq!(answer.outcome.usage, Usage::default());
        assert_eq!(
            answer.outcome.receipt.request_id.as_deref(),
            Some("body-1"),
            "the receipt survives a call that reported no meter"
        );
    }

    #[test]
    fn several_choices_are_kept_and_shared_usage_is_not_copied_into_them() {
        let mut body = text_body();
        body["output"]["choices"] = json!([
            {"index": 0, "finish_reason": "stop", "message": {"content": [{"text": "a"}]}},
            {"index": 1, "finish_reason": "length", "message": {"content": [{"text": "b"}]}}
        ]);
        let answer = parse_body(body).unwrap();
        assert_eq!(answer.choices.len(), 2);
        assert_eq!(answer.choices[1].finish, FinishReason::Length);
        assert_eq!(answer.outcome.usage.input_tokens, 12);
        let error = answer.into_single().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output.choices"));
    }

    #[test]
    fn two_choices_with_one_index_are_refused() {
        let mut body = text_body();
        body["output"]["choices"] = json!([
            {"index": 0, "finish_reason": "stop", "message": {"content": [{"text": "a"}]}},
            {"index": 0, "finish_reason": "stop", "message": {"content": [{"text": "b"}]}}
        ]);
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
    }

    #[test]
    fn an_answer_with_no_choices_is_refused() {
        let mut body = text_body();
        body["output"]["choices"] = json!([]);
        assert!(parse_body(body).is_err());

        let mut body = text_body();
        body["output"] = Value::Null;
        assert!(parse_body(body).is_err());
    }

    #[test]
    fn a_message_with_nothing_in_it_is_refused() {
        let mut body = text_body();
        body["output"]["choices"][0]["message"] = json!({"role": "assistant", "content": ""});
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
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
    fn official_search_results_become_citations_with_every_field_preserved() {
        let results = official_search_results();
        let mut body = text_body();
        body["output"]["choices"][0]["message"]["content"] = json!([{"text": "杭州今天有雨 [1]"}]);
        body["output"]["search_info"] = json!({"search_results": results.clone()});
        let answer = parse_body(body).unwrap();
        let parts = &answer.choices[0].message.content.0;
        assert_eq!(parts.len(), 1);
        let Part::Text {
            text,
            citations,
            transcript,
        } = &parts[0]
        else {
            panic!("the answer should carry one text part");
        };
        assert_eq!(
            text, "杭州今天有雨 [1]",
            "the marker stays in prose verbatim"
        );
        assert_eq!(transcript, &None);
        assert_eq!(citations.len(), 1);
        let citation = &citations[0];
        assert_eq!(citation.span, None);
        assert_eq!(citation.cited_text, None);
        assert_eq!(citation.source.as_deref(), Some("dashscope"));
        assert_eq!(
            citation.location,
            CitationLocation::Unknown {
                wire_type: None,
                raw: results[0].clone(),
            },
            "index, icon and site_name stay in the raw object"
        );
        assert!(
            !matches!(citation.location, CitationLocation::Url { .. }),
            "a result with fields Url cannot hold is not truncated to Url"
        );
    }

    #[test]
    fn a_search_result_with_only_url_and_title_maps_to_a_typed_url_citation() {
        for (entry, expected_title) in [
            (
                json!({"url": "https://example.com/a", "title": "A"}),
                Some("A"),
            ),
            (json!({"url": "https://example.com/b"}), None),
            (json!({"url": "https://example.com/c", "title": null}), None),
        ] {
            let mut body = text_body();
            body["output"]["search_info"] = json!({"search_results": [entry.clone()]});
            let answer = parse(&body, "acme", &requested(), None).unwrap();
            let citations = &answer.choices[0].message.content.0;
            let Part::Text { citations, .. } = &citations[0] else {
                panic!("expected a text part");
            };
            assert_eq!(
                citations,
                &vec![Citation {
                    span: None,
                    cited_text: None,
                    location: CitationLocation::Url {
                        url: entry["url"].as_str().unwrap().to_owned(),
                        title: expected_title.map(str::to_owned),
                        encrypted_index: None,
                    },
                    source: Some("acme".to_owned()),
                }],
                "{entry}"
            );
        }
    }

    #[test]
    fn malformed_search_info_shapes_are_refused_at_their_output_coordinates() {
        let cases = [
            (json!("not an object"), "output.search_info"),
            (json!([]), "output.search_info"),
            (Value::Null, "output.search_info"),
            (json!({}), "output.search_info.search_results"),
            (
                json!({"search_results": "not an array"}),
                "output.search_info.search_results",
            ),
            (
                json!({"search_results": null}),
                "output.search_info.search_results",
            ),
            (
                json!({"search_results": {"url": "https://example.com"}}),
                "output.search_info.search_results",
            ),
            (
                json!({"search_results": ["not an object"]}),
                "output.search_info.search_results[0]",
            ),
            (
                json!({"search_results": [{"title": "no url"}]}),
                "output.search_info.search_results[0].url",
            ),
            (
                json!({"search_results": [{"url": ""}]}),
                "output.search_info.search_results[0].url",
            ),
            (
                json!({"search_results": [{"url": 7}]}),
                "output.search_info.search_results[0].url",
            ),
            (
                json!({"search_results": [{"url": "https://example.com", "title": 5}]}),
                "output.search_info.search_results[0].title",
            ),
        ];
        for (search_info, field) in cases {
            let mut body = text_body();
            body["output"]["search_info"] = search_info;
            let error = parse_body(body).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{field}");
            assert_eq!(error.field.as_deref(), Some(field), "{field}");
        }
    }

    #[test]
    fn search_sources_attach_to_the_only_text_part() {
        let results = official_search_results();
        let mut body = text_body();
        body["output"]["search_info"] = json!({"search_results": results.clone()});
        let answer = parse_body(body).unwrap();
        let parts = &answer.choices[0].message.content.0;
        assert_eq!(parts.len(), 1);
        assert!(matches!(
            &parts[0],
            Part::Text { text, citations, transcript }
                if text == "hello" && citations.len() == 1 && transcript.is_none()
        ));
    }

    #[test]
    fn search_sources_with_several_or_no_text_parts_use_a_separate_empty_text_part() {
        let results = official_search_results();
        let mut body = text_body();
        body["output"]["choices"][0]["message"]["content"] =
            json!([{"text": "one [1]"}, {"text": "two [ref_1]"}]);
        body["output"]["search_info"] = json!({"search_results": results.clone()});
        let answer = parse_body(body).unwrap();
        let parts = &answer.choices[0].message.content.0;
        assert_eq!(parts.len(), 3);
        assert!(matches!(
            &parts[0],
            Part::Text { text, citations, .. } if text == "one [1]" && citations.is_empty()
        ));
        assert!(matches!(
            &parts[1],
            Part::Text { text, citations, .. } if text == "two [ref_1]" && citations.is_empty()
        ));
        assert!(matches!(
            &parts[2],
            Part::Text { text, citations, transcript }
                if text.is_empty() && citations.len() == 1 && transcript.is_none()
        ));

        let mut body = text_body();
        body["output"]["choices"][0]["message"] =
            json!({"role": "assistant", "content": "", "reasoning_content": "why"});
        body["output"]["search_info"] = json!({"search_results": results});
        let answer = parse_body(body).unwrap();
        let parts = &answer.choices[0].message.content.0;
        assert_eq!(parts.len(), 2);
        assert!(matches!(&parts[0], Part::Reasoning { .. }));
        assert!(matches!(
            &parts[1],
            Part::Text { text, citations, transcript }
                if text.is_empty() && citations.len() == 1 && transcript.is_none()
        ));
    }

    #[test]
    fn empty_or_absent_search_results_add_no_citations() {
        for search_info in [None, Some(json!({"search_results": []}))] {
            let mut body = text_body();
            if let Some(search_info) = search_info {
                body["output"]["search_info"] = search_info;
            }
            let answer = parse_body(body).unwrap();
            let parts = &answer.choices[0].message.content.0;
            assert_eq!(parts.len(), 1);
            assert!(matches!(
                &parts[0],
                Part::Text { text, citations, .. } if text == "hello" && citations.is_empty()
            ));
        }
    }
}
