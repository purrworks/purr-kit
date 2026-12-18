//! The answer, read back into purr's vocabulary.
//!
//! One function serves both paths. A non-streaming call hands it the body it received; a streaming
//! call hands it the `response` object inside the terminal event, which the wire defines as the same
//! shape. That is why there is no assembler to drift: an increment is something to show a caller, a
//! terminal object is the answer, and only one of them is parsed.
//!
//! Nothing is invented. A status this vocabulary has no word for is `Unusable`, not `Stop`; a finish
//! reason the wire does not state is derived from what came back, and never guessed.

use serde_json::Value;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::openai::http;
use crate::inference::{
    Details, FinishReason, GenerateResponse, InputTokenUsage, ModelRef, Outcome, OutputTokenUsage,
    ReasoningAccounting, Receipt, Usage, Warning,
};
use crate::message::{Content, Message, Part, Role, ToolArguments, ToolCall, ToolName};

/// The parser a bench measures, without the transport.
#[doc(hidden)]
pub fn responses_parse_for_bench(
    body: &Value,
    vendor: &str,
    requested: &ModelRef,
    request_id: Option<String>,
) -> Result<GenerateResponse> {
    parse(body, vendor, requested, request_id)
}

/// Read one response object.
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
    let status = body["status"].as_str().unwrap_or_default();
    if status == "failed" {
        // A failed response carries no assistant turn, and a `GenerateResponse` cannot exist without
        // one. Reporting it as `FinishReason::Error` would mean inventing a message to put in it.
        return Err(failed(&body["error"]));
    }

    let mut parts = Vec::new();
    let mut warnings = Vec::new();
    let output = body["output"]
        .as_array()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "the response carries no output array"))?;
    let mut asked_for_tools = false;
    for (index, item) in output.iter().enumerate() {
        let kind = item["type"].as_str().unwrap_or_default();
        match kind {
            "message" => read_message(item, index, &mut parts, &mut warnings)?,
            "reasoning" => parts.push(read_reasoning(item, vendor)),
            "function_call" => {
                parts.push(Part::ToolCall {
                    call: read_call(item, index)?,
                });
                asked_for_tools = true;
            }
            other => {
                // Skipping an item is losing part of an answer. The message names what was not read,
                // because the caller's next step is a bug report or an upgrade, not a retry.
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("output item {index} is a {other:?} this driver does not read"),
                )
                .at(format!("output[{index}]")));
            }
        }
    }
    if parts.is_empty() {
        return Err(
            Error::new(ErrorKind::Unusable, "the response carries no content parts").at("output"),
        );
    }

    let finish = finish_reason(status, &body["incomplete_details"], asked_for_tools)?;
    // A name the provider returns may itself carry a slash, so it is joined as a ModelId and the
    // vendor, rather than formatted into one string and parsed again.
    let answering = match body["model"].as_str() {
        Some(name) if !name.is_empty() => {
            crate::inference::driver::model::answering_model(vendor, name).map_err(|_| {
                Error::new(
                    ErrorKind::Unusable,
                    "the answering model name is empty".to_owned(),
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

/// One `message` item's content parts.
fn read_message(
    item: &Value,
    index: usize,
    parts: &mut Vec<Part>,
    warnings: &mut Vec<Warning>,
) -> Result<()> {
    let content = item["content"].as_array().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "an output message carries no content")
            .at(format!("output[{index}]"))
    })?;
    for (part_index, part) in content.iter().enumerate() {
        let at = format!("output[{index}].content[{part_index}]");
        match part["type"].as_str().unwrap_or_default() {
            "output_text" => {
                let text = part["text"].as_str().ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        "an output_text part carries no text string",
                    )
                    .at(&at)
                })?;
                parts.push(Part::Text {
                    text: text.to_owned(),
                });
            }
            "refusal" => {
                // The refusal text is what the model said, and it belongs in the transcript. That the
                // call was refused belongs in the report.
                let refusal = part["refusal"].as_str().ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        "a refusal part carries no refusal string",
                    )
                    .at(&at)
                })?;
                parts.push(Part::Text {
                    text: refusal.to_owned(),
                });
                warnings.push(Warning {
                    field: crate::inference::Field::Output,
                    code: "refused".to_owned(),
                    message: "the model refused part of the request".to_owned(),
                });
            }
            other => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("an output message carries a {other:?} part this driver does not read"),
                )
                .at(at));
            }
        }
    }
    Ok(())
}

/// A `reasoning` item: its summary and raw content are the prose, its encrypted content is the
/// signature.
///
/// A response may carry raw reasoning text in `content[].text` with no summary at all, and the
/// streaming surface emits both halves as `Reasoning` deltas. Reading only `summary` would hand back
/// an empty `Part::Reasoning` for a stream that showed the raw trace, and replay would then send an
/// empty summary back.
fn read_reasoning(item: &Value, vendor: &str) -> Part {
    let summary = reasoning_text(&item["summary"]);
    let content = reasoning_text(&item["content"]);
    let text = match (summary.is_empty(), content.is_empty()) {
        (false, false) => format!("{summary}\n{content}"),
        (false, true) => summary,
        (true, _) => content,
    };
    Part::Reasoning {
        text,
        signature: item["encrypted_content"].as_str().map(str::to_owned),
        id: item["id"].as_str().map(str::to_owned),
        source: Some(vendor.to_owned()),
    }
}

/// The text entries of one reasoning array, joined in order.
fn reasoning_text(value: &Value) -> String {
    value
        .as_array()
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| entry["text"].as_str())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

/// A `function_call` item.
fn read_call(item: &Value, index: usize) -> Result<ToolCall> {
    let at = || format!("output[{index}]");
    let call_id = item["call_id"]
        .as_str()
        .filter(|call_id| !call_id.is_empty())
        .ok_or_else(|| {
            Error::new(ErrorKind::Unusable, "a tool call carries no call_id").at(at())
        })?;
    let name = item["name"]
        .as_str()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "a tool call carries no name").at(at()))?;
    let name = ToolName::new(name).map_err(|error| {
        Error::new(
            ErrorKind::Unusable,
            format!("the model called a tool by a name this crate cannot carry: {error}"),
        )
        .at(at())
    })?;
    let arguments = match item["arguments"].as_str() {
        // A tool with no arguments arrives as the empty string rather than as `{}`.
        Some("") => ToolArguments::empty(),
        Some(text) => ToolArguments::new(text).map_err(|_| {
            Error::new(
                ErrorKind::Unusable,
                "a tool call's arguments are not a JSON object",
            )
            .at(at())
        })?,
        None => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a tool call carries no arguments string",
            )
            .at(at()));
        }
    };
    Ok(ToolCall {
        id: call_id.to_owned(),
        name,
        arguments,
    })
}

/// Why the answer stopped.
///
/// This wire has no `finish_reason`: `status` says whether the turn completed, and what it completed
/// with says whether the model is waiting for a tool.
fn finish_reason(status: &str, incomplete: &Value, asked_for_tools: bool) -> Result<FinishReason> {
    match status {
        "completed" => Ok(if asked_for_tools {
            FinishReason::ToolCalls
        } else {
            FinishReason::Stop
        }),
        "incomplete" => match incomplete["reason"].as_str() {
            Some("max_output_tokens") => Ok(FinishReason::Length),
            Some("content_filter") => Ok(FinishReason::ContentFilter),
            Some(other) => Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "the answer stopped incomplete for a reason this crate cannot carry: {other}"
                ),
            )
            .at("finish")),
            None => Err(Error::new(
                ErrorKind::Unusable,
                "the answer is incomplete and does not say why",
            )
            .at("finish")),
        },
        other => Err(Error::new(
            ErrorKind::Unusable,
            format!("{other:?} is not a terminal status"),
        )
        .at("finish")),
    }
}

/// One token account, normalized to inclusive totals.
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
    let input_tokens = count("input_tokens")?;
    let output_tokens = count("output_tokens")?;
    let cached = value["input_tokens_details"]["cached_tokens"].as_u64();
    let written = value["input_tokens_details"]["cache_write_tokens"].as_u64();
    let uncached = match (cached, written) {
        (Some(cached), Some(written)) => {
            let accounted = cached.saturating_add(written);
            if accounted > input_tokens {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!(
                        "cached ({cached}) and written ({written}) cache tokens exceed the prompt \
                         total ({input_tokens})"
                    ),
                )
                .at("usage"));
            }
            Some(input_tokens - accounted)
        }
        // One half unreported keeps the split unknown rather than subtracting an unknown as zero.
        _ => None,
    };
    Ok(Usage {
        input_tokens,
        output_tokens,
        input: InputTokenUsage {
            cache_read_tokens: cached,
            cache_write_tokens: written,
            uncached_tokens: uncached,
        },
        details: Details {
            output: OutputTokenUsage {
                reasoning_tokens: value["output_tokens_details"]["reasoning_tokens"].as_u64(),
                reasoning_accounting: ReasoningAccounting::IncludedInOutput,
            },
            ..Details::default()
        },
        ..Usage::default()
    })
}

/// A `status: "failed"` body, as an error rather than an answer.
fn failed(error: &Value) -> Error {
    let code = error["code"].as_str();
    let kind = code
        .and_then(http::kind_of_code)
        .unwrap_or(ErrorKind::Unavailable);
    let message = error["message"]
        .as_str()
        .unwrap_or("the model reported a failure");
    let message = match code {
        Some(code) if !message.contains(code) => format!("{message} ({code})"),
        _ => message.to_owned(),
    };
    let mut failed = Error::new(kind, message);
    if let Some(param) = error["param"].as_str() {
        failed = failed.at(param);
    }
    failed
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
        ModelRef::new("openai/gpt-5").unwrap()
    }

    fn parse_body(body: Value) -> Result<GenerateResponse> {
        parse(&body, "openai", &requested(), Some("req_1".to_owned()))
    }

    fn text_body() -> Value {
        json!({
            "id": "resp_1",
            "object": "response",
            "status": "completed",
            "model": "gpt-5-2026-08-07",
            "output": [
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "gAAA",
                 "summary": [{"type": "summary_text", "text": "thinking"}]},
                {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": "hello"}]}
            ],
            "usage": {
                "input_tokens": 36,
                "input_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 6},
                "output_tokens": 87,
                "output_tokens_details": {"reasoning_tokens": 12},
                "total_tokens": 123
            }
        })
    }

    #[test]
    fn an_answer_becomes_an_assistant_turn_with_its_parts_in_order() {
        let answer = parse_body(text_body()).unwrap();
        assert_eq!(answer.message.role, Role::Assistant);
        assert_eq!(answer.message.content.0.len(), 2);
        assert!(matches!(
            answer.message.content.0[0],
            Part::Reasoning { .. }
        ));
        assert!(matches!(answer.message.content.0[1], Part::Text { .. }));
        assert_eq!(
            answer.message.content.as_text(),
            "hello",
            "reasoning is not prose"
        );
    }

    #[test]
    fn the_answering_model_is_the_snapshot_the_server_named() {
        // Not the request's name: under a fallback chain they differ, and the spend belongs to the
        // model that answered.
        let answer = parse_body(text_body()).unwrap();
        assert_eq!(answer.model.as_str(), "openai/gpt-5-2026-08-07");
    }

    #[test]
    fn cached_tokens_are_inside_the_prompt_total_and_the_remainder_is_uncached() {
        let answer = parse_body(text_body()).unwrap();
        let usage = answer.outcome.usage;
        assert_eq!(
            usage.input_tokens, 36,
            "the wire total already includes the cache"
        );
        assert_eq!(usage.input.cache_read_tokens, Some(10));
        assert_eq!(usage.input.cache_write_tokens, Some(6));
        assert_eq!(usage.input.uncached_tokens, Some(20));
    }

    #[test]
    fn an_unreported_cache_split_is_absent_rather_than_zero() {
        let mut body = text_body();
        body["usage"]["input_tokens_details"] = json!({});
        let usage = parse_body(body).unwrap().outcome.usage;
        assert_eq!(usage.input.cache_read_tokens, None);
        assert_eq!(usage.input.uncached_tokens, None);
        assert_eq!(usage.input_tokens, 36);
    }

    #[test]
    fn an_unreported_usage_is_absent_rather_than_zero() {
        let mut body = text_body();
        body["usage"] = Value::Null;
        let outcome = parse_body(body).unwrap().outcome;
        assert_eq!(outcome.usage, Usage::default(), "{outcome:?}");
        // The receipt survives: a call that reported no meter still has an id to quote.
        assert_eq!(outcome.receipt.response_id.as_deref(), Some("resp_1"));
    }

    #[test]
    fn reasoning_tokens_are_declared_inside_the_output_total() {
        let usage = parse_body(text_body()).unwrap().outcome.usage;
        assert_eq!(usage.details.output.reasoning_tokens, Some(12));
        assert_eq!(
            usage.details.output.reasoning_accounting,
            ReasoningAccounting::IncludedInOutput
        );
        // Which is why they may not exceed it, and `Usage::validate` says so.
        usage.validate().unwrap();
    }

    #[test]
    fn a_cache_split_that_exceeds_its_total_is_refused_rather_than_subtracted() {
        let mut body = text_body();
        body["usage"]["input_tokens"] = json!(5);
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("usage"));
    }

    #[test]
    fn a_completed_answer_with_a_function_call_stops_for_tool_calls() {
        let mut body = text_body();
        body["output"] = json!([{
            "type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "read", "arguments": "{\"path\":\"a\"}"
        }]);
        let answer = parse_body(body).unwrap();
        assert_eq!(answer.finish, FinishReason::ToolCalls);
        let call = answer.message.content.tool_calls()[0];
        assert_eq!(call.id, "call_1", "the call id, not the item id");
        assert_eq!(call.arguments.raw(), "{\"path\":\"a\"}");
    }

    #[test]
    fn a_tool_call_with_no_arguments_becomes_an_empty_object() {
        let mut body = text_body();
        body["output"] = json!([{
            "type": "function_call", "call_id": "call_1", "name": "ping", "arguments": ""
        }]);
        let answer = parse_body(body).unwrap();
        assert_eq!(answer.message.content.tool_calls()[0].arguments.raw(), "{}");
    }

    #[test]
    fn an_incomplete_answer_says_length_or_content_filter_rather_than_stop() {
        for (reason, expected) in [
            ("max_output_tokens", FinishReason::Length),
            ("content_filter", FinishReason::ContentFilter),
        ] {
            let mut body = text_body();
            body["status"] = json!("incomplete");
            body["incomplete_details"] = json!({"reason": reason});
            assert_eq!(parse_body(body).unwrap().finish, expected);
        }
    }

    #[test]
    fn an_incomplete_answer_for_a_reason_this_crate_cannot_carry_is_refused() {
        let mut body = text_body();
        body["status"] = json!("incomplete");
        body["incomplete_details"] = json!({"reason": "brand_new"});
        let error = parse_body(body.clone()).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("finish"));

        body["incomplete_details"] = Value::Null;
        assert!(parse_body(body).is_err(), "silence is not a reason");
    }

    #[test]
    fn a_status_that_is_not_terminal_is_refused_rather_than_read_as_stop() {
        for status in ["in_progress", "queued", "cancelled", ""] {
            let mut body = text_body();
            body["status"] = json!(status);
            let error = parse_body(body).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{status}");
            assert_eq!(error.field.as_deref(), Some("finish"), "{status}");
        }
    }

    #[test]
    fn a_failed_response_is_an_error_without_an_invented_message() {
        let body = json!({
            "status": "failed",
            "error": {"code": "invalid_prompt", "message": "the prompt was refused", "param": null}
        });
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.message.contains("refused"), "{error:?}");
    }

    #[test]
    fn an_output_item_this_driver_does_not_read_is_refused_rather_than_skipped() {
        // The driver declares two hosted tools and no more, so any other call item means the request
        // was changed in flight; skipping it would hand back a partial answer as a whole one.
        let mut body = text_body();
        body["output"] = json!([{"type": "web_search_call", "id": "ws_1"}]);
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output[0]"));
        assert!(error.message.contains("web_search_call"), "{error:?}");
    }

    #[test]
    fn a_refusal_is_carried_as_text_and_reported_as_a_warning() {
        let mut body = text_body();
        body["output"] = json!([{
            "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "refusal", "refusal": "I cannot help with that."}]
        }]);
        let answer = parse_body(body).unwrap();
        assert_eq!(answer.message.content.as_text(), "I cannot help with that.");
        assert_eq!(answer.warnings.len(), 1);
        assert_eq!(answer.warnings[0].code, "refused");
        assert_eq!(answer.finish, FinishReason::Stop);
    }

    #[test]
    fn the_receipt_carries_both_identifiers_the_provider_gave() {
        let answer = parse_body(text_body()).unwrap();
        assert_eq!(
            answer.outcome.receipt.response_id.as_deref(),
            Some("resp_1")
        );
        assert_eq!(answer.outcome.receipt.request_id.as_deref(), Some("req_1"));
    }

    #[test]
    fn a_model_name_with_a_slash_is_still_one_id_and_not_a_new_vendor() {
        // Providers publish ids with separators in them; formatting `vendor/name` and parsing it back
        // would report the first half as the vendor, and a wrong vendor is a wrong bill.
        let mut body = text_body();
        body["model"] = json!("meta-llama/Llama-3.3-70B-Instruct");
        let answer = parse_body(body).unwrap();
        assert_eq!(
            answer.model.as_str(),
            "openai/meta-llama/Llama-3.3-70B-Instruct"
        );
        assert_eq!(answer.model.vendor(), "openai");
    }

    #[test]
    fn an_answer_that_names_no_model_falls_back_to_the_one_that_was_asked() {
        let mut body = text_body();
        body["model"] = Value::Null;
        assert_eq!(parse_body(body).unwrap().model.as_str(), "openai/gpt-5");
    }

    #[test]
    fn an_output_text_or_refusal_without_its_text_is_unusable() {
        for content in [
            json!([{"type": "output_text"}]),
            json!([{"type": "output_text", "text": 7}]),
            json!([{"type": "refusal"}]),
            json!([{"type": "refusal", "refusal": null}]),
        ] {
            let mut body = text_body();
            body["output"] = json!([{
                "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                "content": content
            }]);
            let error = parse_body(body).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{content}");
            assert_eq!(
                error.field.as_deref(),
                Some("output[0].content[0]"),
                "{content}"
            );
        }
    }

    #[test]
    fn a_tool_call_without_an_arguments_string_is_unusable() {
        for item in [
            json!({"type": "function_call", "call_id": "call_1", "name": "read"}),
            json!({"type": "function_call", "call_id": "call_1", "name": "read", "arguments": 3}),
        ] {
            let mut body = text_body();
            body["output"] = json!([item]);
            let error = parse_body(body).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable);
            assert_eq!(error.field.as_deref(), Some("output[0]"));
        }
    }

    #[test]
    fn reasoning_reads_content_text_when_the_summary_is_empty() {
        let mut body = text_body();
        body["output"] = json!([{
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "gAAA",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": "raw"}]
        }]);
        let answer = parse_body(body).unwrap();
        match &answer.message.content.0[0] {
            Part::Reasoning { text, .. } => assert_eq!(text, "raw"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn reasoning_reads_summary_and_content_text_when_both_are_present() {
        let mut body = text_body();
        body["output"] = json!([{
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "gAAA",
            "summary": [{"type": "summary_text", "text": "short"}],
            "content": [{"type": "reasoning_text", "text": "raw"}]
        }]);
        let answer = parse_body(body).unwrap();
        match &answer.message.content.0[0] {
            Part::Reasoning { text, .. } => assert_eq!(text, "short\nraw"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_tool_call_with_an_empty_call_id_is_unusable() {
        let mut body = text_body();
        body["output"] = json!([{
            "type": "function_call", "call_id": "", "name": "read", "arguments": "{}"
        }]);
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output[0]"));
    }

    #[test]
    fn reasoning_is_attributed_to_the_configured_vendor_not_a_hardcoded_one() {
        let answer = parse(
            &text_body(),
            "azure",
            &ModelRef::new("azure/gpt-5").unwrap(),
            None,
        )
        .unwrap();
        match &answer.message.content.0[0] {
            Part::Reasoning { source, .. } => {
                assert_eq!(source.as_deref(), Some("azure"));
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(answer.model.vendor(), "azure");
    }
}
