//! The answer, read back into purr's vocabulary.
//!
//! Nothing is invented. A finish reason this vocabulary has no word for is `Unusable`, not `Stop`; a
//! content item this driver does not read is refused rather than skipped, because skipping it would
//! hand a caller a partial answer as a whole one. A media URL is returned as a URL and reported with a
//! warning: the host's signed links expire, and fetching one is the application's decision.
//!
//! One parser serves a whole call and the terminal state of a streamed one, so the two paths cannot
//! spell the same wire two ways.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::super::media::{self, MediaKind};
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    Details, Field, FinishReason, GenerateResponse, InputTokenUsage, ModelRef, Outcome,
    OutputTokenUsage, ReasoningAccounting, Receipt, Usage, Warning,
};
use crate::message::{Content, Message, Part, PartKind, Role, ToolArguments, ToolCall, ToolName};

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
        let message = message(&choice["message"], vendor, &at, &mut warnings)?;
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
        Some(Value::String(text)) => parts.push(Part::Text { text: text.clone() }),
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
        assert!(matches!(&parts[1], Part::Text { text } if text == "hello"));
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
}
