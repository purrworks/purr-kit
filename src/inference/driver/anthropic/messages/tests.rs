//! What one `messages` call promises, asserted at the boundaries a caller can see.
//!
//! Offline throughout: a body is built from a request, and an answer is read from JSON. Nothing here
//! opens a socket, so a failure is a fact about the mapping rather than about a network.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{Value, json};

use super::super::{
    Anthropic, Auth, CacheControl, Config, Effort, MessagesOptions, OutputFormat, ServiceTier,
    Speed, Thinking, ThinkingDisplay, ToolChoice, status_error,
};
use super::request::build;
use super::response::parse;
use crate::error::ErrorKind;
use crate::inference::{CacheTtl, Field, FinishReason, ModelRef, ModelRequest, ProviderOptions};
use crate::message::{
    Citation, CitationLocation, Content, MediaSource, Message, Part, PartKind, Role, TextRange,
    TimedSpan, ToolArguments, ToolCall, ToolName, ToolResult, TranscriptMeta,
};

fn config() -> Config {
    Config::new(
        Auth::Header {
            name: "x-api-key".to_owned(),
            value: "sk-ant-1".to_owned(),
        },
        Default::default(),
    )
}

fn driver() -> Anthropic {
    Anthropic::new(config()).unwrap()
}

fn request(messages: Vec<Message>) -> ModelRequest {
    ModelRequest {
        messages: Arc::from(messages),
        max_output_tokens: Some(1024),
        ..ModelRequest::default()
    }
}

fn with(options: MessagesOptions) -> ModelRequest {
    let mut request = request(vec![Message::user("hi")]);
    request.options.insert(options);
    request
}

fn body(request: &ModelRequest) -> Value {
    build(&requested(), request, &config(), false).unwrap().body
}

fn call(id: &str, arguments: &str) -> ToolCall {
    ToolCall {
        id: id.to_owned(),
        name: ToolName::new("read").unwrap(),
        arguments: ToolArguments::new(arguments).unwrap(),
    }
}

fn result(id: &str, text: &str) -> Part {
    Part::ToolResult {
        result: ToolResult::ok(id, Content::text(text)),
    }
}

fn transcribed_text(text: &str) -> Part {
    Part::Text {
        text: text.to_owned(),
        citations: Vec::new(),
        transcript: Some(TranscriptMeta {
            language: Some("transcript-language-sentinel".to_owned()),
            emotion: Some("transcript-emotion-sentinel".to_owned()),
            segments: Some(vec![TimedSpan {
                text: "transcript-segment-sentinel".to_owned(),
                start_millis: Some(0.0),
                end_millis: Some(250.0),
                text_start: Some(0),
                text_end: Some(26),
                words: None,
                additional_fields: BTreeMap::from([(
                    "segment_extra".to_owned(),
                    json!("transcript-segment-extra-sentinel"),
                )]),
            }]),
            words: Some(vec![TimedSpan {
                text: "transcript-word-sentinel".to_owned(),
                start_millis: Some(10.0),
                end_millis: Some(20.0),
                text_start: Some(0),
                text_end: Some(22),
                words: None,
                additional_fields: BTreeMap::from([(
                    "word_extra".to_owned(),
                    json!("transcript-word-extra-sentinel"),
                )]),
            }]),
            additional_annotations: vec![json!({
                "type": "transcript-annotation-sentinel"
            })],
            additional_fields: BTreeMap::from([(
                "task".to_owned(),
                json!("transcript-field-sentinel"),
            )]),
        }),
    }
}

fn assistant(parts: impl IntoIterator<Item = Part>) -> Message {
    Message {
        role: Role::Assistant,
        content: Content::new(parts),
        metadata: None,
    }
}

fn tool(parts: impl IntoIterator<Item = Part>) -> Message {
    Message {
        role: Role::Tool,
        content: Content::new(parts),
        metadata: None,
    }
}

fn requested() -> ModelRef {
    ModelRef::new("anthropic/claude-sonnet-4-5").unwrap()
}

/// A whole answer, as the host writes one.
fn answer_body() -> Value {
    json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20260401",
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {"input_tokens": 10, "output_tokens": 5}
    })
}

fn answer(body: &Value) -> crate::Result<crate::inference::GenerateResponse> {
    parse(body, "anthropic", &requested(), Some("req_1".to_owned()))
}

// ---------------------------------------------------------------- request

#[test]
fn a_system_role_message_is_refused_because_system_is_a_field_here() {
    // The host keeps its system prompt beside the conversation, not inside it: hoisting a system
    // message would move it, and dropping one would change what the model was told.
    let error = build(
        &requested(),
        &request(vec![Message::system("be terse")]),
        &config(),
        false,
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("messages[0]"));

    let mut instructions = request(vec![Message::user("hi")]);
    instructions.instructions = Some(Arc::new(Content::text("be terse")));
    let body = body(&instructions);
    assert_eq!(body["system"], "be terse");
    assert_eq!(
        body["messages"].as_array().unwrap().len(),
        1,
        "the prefix is not also a message"
    );
}

#[test]
fn a_tool_result_travels_in_a_user_message_not_a_tool_role() {
    let body = body(&request(vec![
        Message::user("read it"),
        assistant([Part::ToolCall {
            call: call("toolu_1", r#"{"path":"a"}"#),
        }]),
        tool([result("toolu_1", "done")]),
    ]));
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages[1]["role"], "assistant");
    assert_eq!(messages[2]["role"], "user", "this wire has no tool role");
    assert_eq!(messages[2]["content"][0]["type"], "tool_result");
    assert_eq!(messages[2]["content"][0]["tool_use_id"], "toolu_1");
    assert_eq!(messages[2]["content"][0]["is_error"], false);
    // The content is the blocks a result carries, so a picture in one is carried rather than
    // flattened into prose.
    assert_eq!(messages[2]["content"][0]["content"][0]["text"], "done");
}

#[test]
fn an_mcp_style_tool_result_body_is_text_then_image_block() {
    // The MCP adapter turns a text block and an inline image blob into exactly this content, in
    // that order; the offline body must carry both blocks rather than flatten the image into prose.
    let body = body(&request(vec![
        Message::user("run the tool"),
        assistant([Part::ToolCall {
            call: call("toolu_1", "{}"),
        }]),
        tool([Part::ToolResult {
            result: ToolResult::ok(
                "toolu_1",
                Content::new([
                    Part::Text {
                        text: "Here is the screenshot".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                    Part::Image {
                        source: MediaSource::Inline {
                            media_type: "image/png".to_owned(),
                            bytes: b"hello".to_vec(),
                        },
                    },
                ]),
            ),
        }]),
    ]));
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages[2]["role"], "user");
    let result = &messages[2]["content"][0];
    assert_eq!(result["type"], "tool_result");
    assert_eq!(result["tool_use_id"], "toolu_1");
    assert_eq!(
        result["content"],
        json!([
            {"type": "text", "text": "Here is the screenshot"},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "aGVsbG8="
                }
            },
        ])
    );
}

#[test]
fn two_tool_results_become_one_user_message_with_two_blocks() {
    // The wire puts every result of one assistant turn in the same user turn; two messages would be
    // a conversation the model never had.
    let body = body(&request(vec![
        Message::user("read both"),
        assistant([
            Part::ToolCall {
                call: call("toolu_1", "{}"),
            },
            Part::ToolCall {
                call: call("toolu_2", "{}"),
            },
        ]),
        tool([result("toolu_1", "a"), result("toolu_2", "b")]),
    ]));
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3, "{body}");
    assert_eq!(messages[2]["content"].as_array().unwrap().len(), 2);
    assert_eq!(messages[2]["content"][0]["tool_use_id"], "toolu_1");
    assert_eq!(messages[2]["content"][1]["tool_use_id"], "toolu_2");
}

#[test]
fn a_tool_use_input_is_an_object_not_a_json_string() {
    // The chat surface takes the arguments as a string; this one takes the object itself, and a
    // quoted object is one argument the model cannot read.
    let body = body(&request(vec![assistant([Part::ToolCall {
        call: call("toolu_1", r#"{"path":"a","depth":2}"#),
    }])]));
    let block = &body["messages"][0]["content"][0];
    assert_eq!(block["type"], "tool_use");
    assert_eq!(block["input"]["path"], "a");
    assert_eq!(block["input"]["depth"], 2);
    assert!(
        block["input"].is_object(),
        "the input must be an object: {block}"
    );
}

#[test]
fn a_reasoning_part_without_a_signature_is_dropped_and_warned_about() {
    // A thinking block without its signature is a fragment the host refuses, so it is dropped out
    // loud rather than sent and rejected.
    let prepared = build(
        &requested(),
        &request(vec![
            Message::user("hi"),
            assistant([Part::Reasoning {
                text: "thinking".to_owned(),
                signature: None,
                id: None,
                source: None,
            }]),
        ]),
        &config(),
        false,
    )
    .unwrap();
    assert_eq!(prepared.warnings.len(), 1);
    assert_eq!(prepared.warnings[0].code, "reasoning_not_replayable");
    assert!(
        prepared.body["messages"][1]["content"].is_null(),
        "a message that carried nothing to send is left out: {}",
        prepared.body
    );
}

#[test]
fn redacted_thinking_is_replayed_verbatim() {
    // A redacted trace is a blob and a signature, and passing it back unchanged is the only way the
    // conversation continues with its thinking intact.
    let mut body = answer_body();
    body["content"] = json!([{"type": "redacted_thinking", "data": "EmwKAhgBEgy3va"}]);
    let answered = answer(&body).unwrap();
    let Part::Reasoning {
        signature, text, ..
    } = &answered.message.content.0[0]
    else {
        panic!("{:?}", answered.message.content);
    };
    assert_eq!(signature.as_deref(), Some("EmwKAhgBEgy3va"));
    assert_eq!(
        text, "",
        "a redacted trace says nothing it did not already say"
    );

    let replayed = build(
        &requested(),
        &request(vec![
            Message::user("hi"),
            assistant([answered.message.content.0[0].clone()]),
        ]),
        &config(),
        false,
    )
    .unwrap();
    assert_eq!(
        replayed.body["messages"][1]["content"][0],
        json!({"type": "redacted_thinking", "data": "EmwKAhgBEgy3va"})
    );
}

#[test]
fn a_thinking_block_with_prose_is_replayed_as_thinking() {
    let body = body(&request(vec![assistant([Part::Reasoning {
        text: "let me think".to_owned(),
        signature: Some("sig_1".to_owned()),
        id: None,
        source: Some("anthropic".to_owned()),
    }])]));
    assert_eq!(
        body["messages"][0]["content"][0],
        json!({"type": "thinking", "thinking": "let me think", "signature": "sig_1"})
    );
}

#[test]
fn reasoning_from_another_vendor_is_not_replayed() {
    for text in ["thinking", ""] {
        let prepared = build(
            &requested(),
            &request(vec![
                Message::user("hi"),
                assistant([
                    Part::Reasoning {
                        text: text.to_owned(),
                        signature: Some("gAAA".to_owned()),
                        id: Some("rs_1".to_owned()),
                        source: Some("openai".to_owned()),
                    },
                    Part::Text {
                        text: "answer".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                ]),
            ]),
            &config(),
            false,
        )
        .unwrap();
        assert_eq!(prepared.warnings.len(), 1, "{text:?}");
        assert_eq!(
            prepared.warnings[0].code, "reasoning_not_replayable",
            "{text:?}"
        );
        assert!(
            prepared.warnings[0].message.contains("openai"),
            "the warning names the vendor whose signature was dropped: {:?}",
            prepared.warnings[0]
        );
        let content = prepared.body["messages"][1]["content"].as_array().unwrap();
        assert_eq!(content.len(), 1, "{text:?}: {content:?}");
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[0]["text"], "answer");
    }
}

#[test]
fn a_missing_max_tokens_defaults_and_says_so() {
    // The wire cannot express "no ceiling", so a refusal here would fail the most ordinary call
    // there is; the substitution is reported instead.
    let mut unnamed = request(vec![Message::user("hi")]);
    unnamed.max_output_tokens = None;
    let prepared = build(&requested(), &unnamed, &config(), false).unwrap();
    assert_eq!(prepared.body["max_tokens"], 4096);
    assert_eq!(prepared.warnings.len(), 1);
    assert_eq!(prepared.warnings[0].code, "max_tokens_defaulted");

    let named = build(
        &requested(),
        &request(vec![Message::user("hi")]),
        &config(),
        false,
    )
    .unwrap();
    assert_eq!(named.body["max_tokens"], 1024);
    assert!(named.warnings.is_empty());
}

#[test]
fn a_thinking_budget_below_the_floor_is_refused_by_field() {
    let error = build(
        &requested(),
        &with(MessagesOptions {
            thinking: Some(Thinking::Enabled {
                budget_tokens: 1023,
                display: None,
            }),
            ..MessagesOptions::default()
        }),
        &config(),
        false,
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.anthropic/messages.thinking.budget_tokens")
    );
}

#[test]
fn a_thinking_budget_at_or_above_max_tokens_is_refused() {
    // Thinking counts toward the answer's ceiling, so a budget at it leaves no room for the answer.
    for budget in [1024, 2048] {
        let error = build(
            &requested(),
            &with(MessagesOptions {
                thinking: Some(Thinking::Enabled {
                    budget_tokens: budget,
                    display: Some(ThinkingDisplay::Summarized),
                }),
                ..MessagesOptions::default()
            }),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid, "{budget}");
        assert_eq!(
            error.field.as_deref(),
            Some("options.anthropic/messages.thinking.budget_tokens"),
            "{budget}"
        );
    }

    // One token of room is enough, and the display travels with the budget.
    let mut roomy = with(MessagesOptions {
        thinking: Some(Thinking::Enabled {
            budget_tokens: 1024,
            display: Some(ThinkingDisplay::Omitted),
        }),
        ..MessagesOptions::default()
    });
    roomy.max_output_tokens = Some(1025);
    let body = build(&requested(), &roomy, &config(), false).unwrap().body;
    assert_eq!(body["thinking"]["type"], "enabled");
    assert_eq!(body["thinking"]["budget_tokens"], 1024);
    assert_eq!(body["thinking"]["display"], "omitted");
}

#[test]
fn temperature_with_thinking_is_refused_because_the_wire_requires_one() {
    let error = build(
        &requested(),
        &with(MessagesOptions {
            temperature: Some(0.2),
            thinking: Some(Thinking::Adaptive),
            ..MessagesOptions::default()
        }),
        &config(),
        false,
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.anthropic/messages.temperature")
    );

    // One is the value the wire accepts, and a config that cannot think says nothing about it.
    for (temperature, thinking) in [
        (Some(1.0), Some(Thinking::BetweenTools)),
        (Some(0.2), Some(Thinking::Disabled)),
        (Some(0.2), None),
    ] {
        let mut request = with(MessagesOptions {
            temperature,
            thinking,
            ..MessagesOptions::default()
        });
        request.max_output_tokens = Some(4096);
        assert!(
            build(&requested(), &request, &config(), false).is_ok(),
            "{thinking:?}"
        );
    }
}

#[test]
fn a_video_or_audio_part_is_refused_by_its_coordinate() {
    // Neither has a block on this wire, and flattening one into prose would tell the model it was
    // sent something it was not.
    for part in [
        Part::Video {
            source: MediaSource::Url {
                media_type: "video/mp4".to_owned(),
                url: "https://example.com/a.mp4".to_owned(),
            },
        },
        Part::Audio {
            source: MediaSource::Inline {
                media_type: "audio/wav".to_owned(),
                bytes: vec![1, 2, 3],
            },
            format: None,
            duration_millis: None,
            subtitles: None,
        },
    ] {
        let kind = part.kind();
        let error = build(
            &requested(),
            &request(vec![Message {
                role: Role::User,
                content: Content::new([part]),
                metadata: None,
            }]),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{kind:?}");
        assert_eq!(
            error.field.as_deref(),
            Some("messages[0].content[0]"),
            "{kind:?}"
        );
    }
}

#[test]
fn an_image_travels_inline_as_base64_and_by_url_as_a_url() {
    let body = body(&request(vec![Message {
        role: Role::User,
        content: Content::new([
            Part::Image {
                source: MediaSource::Inline {
                    media_type: "image/png".to_owned(),
                    bytes: vec![1, 2, 3],
                },
            },
            Part::Image {
                source: MediaSource::Url {
                    media_type: "image/jpeg".to_owned(),
                    url: "https://example.com/a.jpg".to_owned(),
                },
            },
        ]),
        metadata: None,
    }]));
    let content = body["messages"][0]["content"].as_array().unwrap();
    assert_eq!(content[0]["source"]["type"], "base64");
    assert_eq!(content[0]["source"]["media_type"], "image/png");
    assert_eq!(content[0]["source"]["data"], "AQID");
    assert_eq!(content[1]["source"]["type"], "url");
    assert_eq!(content[1]["source"]["url"], "https://example.com/a.jpg");
}

#[test]
fn a_document_is_a_pdf_or_plain_text_and_anything_else_is_refused() {
    let pdf = build(
        &requested(),
        &request(vec![Message {
            role: Role::User,
            content: Content::new([Part::File {
                source: MediaSource::Inline {
                    media_type: "application/pdf".to_owned(),
                    bytes: vec![1, 2, 3],
                },
                name: Some("brief.pdf".to_owned()),
            }]),
            metadata: None,
        }]),
        &config(),
        false,
    )
    .unwrap();
    let block = &pdf.body["messages"][0]["content"][0];
    assert_eq!(block["type"], "document");
    assert_eq!(block["source"]["type"], "base64");
    assert_eq!(block["source"]["media_type"], "application/pdf");
    assert_eq!(block["title"], "brief.pdf");

    let text = build(
        &requested(),
        &request(vec![Message {
            role: Role::User,
            content: Content::new([Part::File {
                source: MediaSource::Inline {
                    media_type: "text/plain".to_owned(),
                    bytes: b"a note".to_vec(),
                },
                name: None,
            }]),
            metadata: None,
        }]),
        &config(),
        false,
    )
    .unwrap();
    assert_eq!(
        text.body["messages"][0]["content"][0]["source"],
        json!({"type": "text", "media_type": "text/plain", "data": "a note"})
    );

    let error = build(
        &requested(),
        &request(vec![Message {
            role: Role::User,
            content: Content::new([Part::File {
                source: MediaSource::Inline {
                    media_type: "text/csv".to_owned(),
                    bytes: vec![1],
                },
                name: None,
            }]),
            metadata: None,
        }]),
        &config(),
        false,
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
}

#[test]
fn a_plain_text_document_that_is_not_utf8_is_unusable_rather_than_lossy() {
    let error = build(
        &requested(),
        &request(vec![Message {
            role: Role::User,
            content: Content::new([Part::File {
                source: MediaSource::Inline {
                    media_type: "text/plain".to_owned(),
                    bytes: vec![0xff, 0xfe],
                },
                name: None,
            }]),
            metadata: None,
        }]),
        &config(),
        false,
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
}

#[test]
fn every_request_level_knob_lands_in_the_object_that_carries_it() {
    let mut request = with(MessagesOptions {
        temperature: Some(0.5),
        top_p: None,
        top_k: Some(5),
        stop_sequences: vec!["END".to_owned()],
        thinking: None,
        tool_choice: Some(ToolChoice::Tool(ToolName::new("read").unwrap())),
        cache_control: Some(CacheControl {
            ttl: Some(CacheTtl::OneHour),
        }),
        metadata_user_id: Some("user-1".to_owned()),
        service_tier: Some(ServiceTier::StandardOnly),
        speed: Some(Speed::Fast),
        effort: Some(Effort::Xhigh),
        output_format: Some(OutputFormat::JsonSchema {
            schema: json!({"type": "object"}),
        }),
    });
    request.tools = Arc::from(vec![crate::message::ToolDefinition {
        name: ToolName::new("read").unwrap(),
        description: "read".to_owned(),
        input_schema: json!({"type": "object"}),
    }]);
    let body = body(&request);
    assert_eq!(body["temperature"], 0.5);
    assert_eq!(body["top_k"], 5);
    assert_eq!(body["stop_sequences"][0], "END");
    assert_eq!(body["tool_choice"], json!({"type": "tool", "name": "read"}));
    assert_eq!(
        body["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
    assert_eq!(body["metadata"]["user_id"], "user-1");
    assert_eq!(body["service_tier"], "standard_only");
    assert_eq!(body["speed"], "fast");
    assert_eq!(body["output_config"]["effort"], "xhigh");
    assert_eq!(
        body["output_config"]["format"],
        json!({"type": "json_schema", "schema": {"type": "object"}})
    );
}

#[test]
fn an_unset_option_is_absent_rather_than_null() {
    // "send null" and "say nothing" are different requests, and only one of them is what the caller
    // who set nothing meant.
    let body = body(&with(MessagesOptions::default()));
    for absent in [
        "temperature",
        "top_p",
        "thinking",
        "tool_choice",
        "cache_control",
        "metadata",
        "output_config",
        "tools",
        "system",
    ] {
        assert!(body[absent].is_null(), "{absent} was sent: {body}");
    }
}

#[test]
fn a_temperature_and_a_top_p_together_are_sent_with_a_warning() {
    let prepared = build(
        &requested(),
        &with(MessagesOptions {
            temperature: Some(0.2),
            top_p: Some(0.9),
            ..MessagesOptions::default()
        }),
        &config(),
        false,
    )
    .unwrap();
    // An `f32` widened to a JSON number is the same value the wire receives, not the shortest float.
    assert_eq!(
        prepared.body["temperature"].as_f64(),
        Some(f64::from(0.2_f32))
    );
    assert_eq!(prepared.body["top_p"].as_f64(), Some(f64::from(0.9_f32)));
    assert_eq!(prepared.warnings.len(), 1);
    assert_eq!(prepared.warnings[0].code, "temperature_and_top_p");
}

#[test]
fn a_call_that_names_another_vendor_is_refused_by_field() {
    let wrong = ModelRef::new("openai/gpt-5").unwrap();
    let error = build(
        &wrong,
        &request(vec![Message::user("hi")]),
        &config(),
        false,
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("model"));
}

#[test]
fn a_shape_this_driver_does_not_answer_is_refused_by_field() {
    // This route answers with prose and tool calls and has no field for an image. A call asking for
    // one would otherwise be built, spent, and come back as prose with nothing said about it.
    let mut refused = 0;
    for shape in [PartKind::Image, PartKind::Audio, PartKind::Video] {
        let mut request = request(vec![Message::user("a cat")]);
        request.output = Some(shape);
        let error = build(&requested(), &request, &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{shape:?}");
        assert_eq!(error.field.as_deref(), Some("output"), "{shape:?}");
        refused += 1;
    }
    assert_eq!(refused, 3, "the shapes are Image, Audio and Video");

    for kind in [
        PartKind::File,
        PartKind::Data,
        PartKind::ToolCall,
        PartKind::ToolResult,
        PartKind::Reasoning,
    ] {
        let mut request = request(vec![Message::user("a cat")]);
        request.output = Some(kind);
        let error = build(&requested(), &request, &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid, "{kind:?}");
        assert_eq!(error.field.as_deref(), Some("output"), "{kind:?}");
    }

    // Saying nothing and saying text are the same request here, so neither is refused.
    for accepted in [None, Some(PartKind::Text)] {
        let mut request = request(vec![Message::user("hi")]);
        request.output = accepted;
        assert!(
            build(&requested(), &request, &config(), false).is_ok(),
            "{accepted:?}"
        );
    }
}

#[test]
fn the_model_argument_is_the_one_the_body_names() {
    let model = ModelRef::new("anthropic/claude-haiku-4-5").unwrap();
    let prepared = build(
        &model,
        &request(vec![Message::user("hi")]),
        &config(),
        false,
    )
    .unwrap();
    assert_eq!(prepared.body["model"], "claude-haiku-4-5");
    assert_eq!(prepared.model.as_str(), "anthropic/claude-haiku-4-5");
}

#[test]
fn the_anthropic_version_header_is_always_sent() {
    // Without it this host answers 400: it is part of the wire, not a knob with a default.
    let headers = driver().header_map().unwrap();
    assert_eq!(headers["anthropic-version"], "2026-10-21");
    assert_eq!(headers["x-api-key"], "sk-ant-1");

    let mut configured = config();
    configured.extra.api_version = "2026-01-01".to_owned();
    configured
        .headers
        .insert("x-gateway".to_owned(), "yes".to_owned());
    let headers = Anthropic::new(configured).unwrap().header_map().unwrap();
    assert_eq!(headers["anthropic-version"], "2026-01-01");
    assert_eq!(headers["x-gateway"], "yes");
}

#[test]
fn a_debug_form_never_prints_the_key() {
    let built = driver();
    let printed = format!("{built:?}");
    assert!(!printed.contains("sk-ant-1"), "{printed}");
    let printed = format!("{:?}", built.config());
    assert!(!printed.contains("sk-ant-1"), "{printed}");
    assert!(
        printed.contains("api_version"),
        "the version is safe to print and a caller debugging a gateway needs it: {printed}"
    );
}

#[test]
fn the_provider_declares_the_one_route_this_driver_serves() {
    let provider = driver().provider();
    assert_eq!(
        provider.generator().unwrap().accepts(),
        &[MessagesOptions::ID]
    );
    assert_eq!(MessagesOptions::ID, "anthropic/messages");
}

#[test]
fn a_streaming_call_asks_for_a_stream_and_a_whole_one_does_not() {
    // The absent spelling is the wire's own default, so a caller that will not read a stream does not
    // ask for one; the rest of the body is the same in both.
    let whole = build(
        &requested(),
        &request(vec![Message::user("hi")]),
        &config(),
        false,
    )
    .unwrap();
    assert!(whole.body.get("stream").is_none(), "{}", whole.body);

    let streaming = build(
        &requested(),
        &request(vec![Message::user("hi")]),
        &config(),
        true,
    )
    .unwrap();
    assert_eq!(streaming.body["stream"], json!(true));
    assert_eq!(streaming.body["messages"], whole.body["messages"]);
    assert_eq!(streaming.body["max_tokens"], whole.body["max_tokens"]);
    assert_eq!(streaming.warnings.len(), whole.warnings.len());
}

#[test]
fn anthropic_replays_citations_on_the_text_block() {
    // Same-vendor and vendor-neutral citations travel back in the wire's own three shapes, and an
    // unknown object replays its raw JSON; span and transcript have no field and are omitted.
    let request = request(vec![
        Message::user("hi"),
        assistant([Part::Text {
            text: "the answer".to_owned(),
            citations: vec![
                Citation {
                    span: Some(TextRange { start: 0, end: 3 }),
                    cited_text: Some("blue".to_owned()),
                    location: CitationLocation::DocumentChars {
                        document_index: 0,
                        document_title: None,
                        file_id: None,
                        start_char_index: 0,
                        end_char_index: 4,
                    },
                    source: Some("anthropic".to_owned()),
                },
                Citation {
                    span: None,
                    cited_text: Some("sky".to_owned()),
                    location: CitationLocation::DocumentPages {
                        document_index: 1,
                        document_title: Some("Report".to_owned()),
                        file_id: Some("file-2".to_owned()),
                        start_page_number: 2,
                        end_page_number: 4,
                    },
                    source: None,
                },
                Citation {
                    span: None,
                    cited_text: Some("cloud".to_owned()),
                    location: CitationLocation::Url {
                        url: "https://example.com".to_owned(),
                        title: Some("Example".to_owned()),
                        encrypted_index: Some("enc_1".to_owned()),
                    },
                    source: Some("anthropic".to_owned()),
                },
                Citation {
                    span: None,
                    cited_text: None,
                    location: CitationLocation::Unknown {
                        wire_type: Some("content_block_location".to_owned()),
                        raw: json!({
                            "type": "content_block_location",
                            "cited_text": "x",
                            "document_index": 0,
                            "start_block_index": 1,
                            "end_block_index": 3
                        }),
                    },
                    source: None,
                },
            ],
            transcript: Some(TranscriptMeta {
                language: Some("en".to_owned()),
                ..TranscriptMeta::default()
            }),
        }]),
    ]);
    let prepared = build(&requested(), &request, &config(), false).unwrap();
    assert!(prepared.warnings.is_empty());
    let block = &prepared.body["messages"][1]["content"][0];
    assert_eq!(block["type"], "text");
    assert_eq!(block["text"], "the answer");
    assert_eq!(
        block["citations"],
        json!([
            {
                "type": "char_location",
                "cited_text": "blue",
                "document_index": 0,
                "start_char_index": 0,
                "end_char_index": 4
            },
            {
                "type": "page_location",
                "cited_text": "sky",
                "document_index": 1,
                "document_title": "Report",
                "file_id": "file-2",
                "start_page_number": 2,
                "end_page_number": 4
            },
            {
                "type": "web_search_result_location",
                "cited_text": "cloud",
                "url": "https://example.com",
                "title": "Example",
                "encrypted_index": "enc_1"
            },
            {
                "type": "content_block_location",
                "cited_text": "x",
                "document_index": 0,
                "start_block_index": 1,
                "end_block_index": 3
            }
        ])
    );
    assert!(block["citations"][0].get("span").is_none());
    assert!(block.get("transcript").is_none());
}

#[test]
fn transcript_metadata_is_not_replayed_in_user_or_assistant_history() {
    let mut request = request(vec![
        Message {
            role: Role::User,
            content: Content::new([transcribed_text("user prose")]),
            metadata: None,
        },
        Message {
            role: Role::Assistant,
            content: Content::new([transcribed_text("assistant prose")]),
            metadata: None,
        },
    ]);
    request.instructions = Some(Arc::new(Content::new([transcribed_text(
        "instruction prose",
    )])));
    let prepared = build(&requested(), &request, &config(), false).unwrap();
    assert!(prepared.warnings.is_empty(), "{:?}", prepared.warnings);
    assert_eq!(prepared.body["system"], "instruction prose");
    let messages = prepared.body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(
        messages[0]["content"],
        json!([{"type": "text", "text": "user prose"}])
    );
    assert_eq!(
        messages[1]["content"],
        json!([{"type": "text", "text": "assistant prose"}])
    );
    let serialized = prepared.body.to_string();
    for marker in [
        "transcript",
        "language",
        "emotion",
        "segments",
        "words",
        "additional_fields",
        "additional_annotations",
        "transcript-language-sentinel",
        "transcript-emotion-sentinel",
        "transcript-segment-sentinel",
        "transcript-segment-extra-sentinel",
        "transcript-word-sentinel",
        "transcript-word-extra-sentinel",
        "transcript-annotation-sentinel",
        "transcript-field-sentinel",
    ] {
        assert!(!serialized.contains(marker), "{marker}: {serialized}");
    }
}

#[test]
fn a_text_part_with_no_citations_keeps_its_wire_shape() {
    let body = body(&request(vec![Message::user("hi")]));
    assert_eq!(
        body["messages"][0]["content"][0],
        json!({"type": "text", "text": "hi"})
    );
}

#[test]
fn a_citation_from_another_vendor_is_skipped_and_warned_once() {
    let request = request(vec![
        Message::user("hi"),
        assistant([Part::Text {
            text: "answer".to_owned(),
            citations: vec![
                Citation {
                    span: None,
                    cited_text: Some("a".to_owned()),
                    location: CitationLocation::DocumentChars {
                        document_index: 0,
                        document_title: None,
                        file_id: None,
                        start_char_index: 0,
                        end_char_index: 1,
                    },
                    source: Some("openai".to_owned()),
                },
                Citation {
                    span: None,
                    cited_text: Some("b".to_owned()),
                    location: CitationLocation::DocumentChars {
                        document_index: 0,
                        document_title: None,
                        file_id: None,
                        start_char_index: 1,
                        end_char_index: 2,
                    },
                    source: Some("anthropic".to_owned()),
                },
            ],
            transcript: None,
        }]),
    ]);
    let prepared = build(&requested(), &request, &config(), false).unwrap();
    assert_eq!(prepared.warnings.len(), 1);
    assert_eq!(prepared.warnings[0].field, Field::Messages);
    assert_eq!(prepared.warnings[0].code, "citations_not_replayable");
    assert!(
        prepared.warnings[0]
            .message
            .contains("messages[1].content[0]"),
        "the warning names the text part: {:?}",
        prepared.warnings[0]
    );
    assert!(
        prepared.warnings[0].message.contains("1 of 2"),
        "the warning carries the skipped count: {:?}",
        prepared.warnings[0]
    );
    let block = &prepared.body["messages"][1]["content"][0];
    assert_eq!(block["text"], "answer");
    assert_eq!(block["citations"].as_array().unwrap().len(), 1);
    assert_eq!(block["citations"][0]["cited_text"], "b");
}

#[test]
fn citations_missing_replay_fields_are_skipped_and_counted() {
    let document_chars = |start, end, cited_text: Option<&str>| Citation {
        span: None,
        cited_text: cited_text.map(str::to_owned),
        location: CitationLocation::DocumentChars {
            document_index: 0,
            document_title: None,
            file_id: None,
            start_char_index: start,
            end_char_index: end,
        },
        source: Some("anthropic".to_owned()),
    };
    let document_pages = |cited_text: Option<&str>| Citation {
        span: None,
        cited_text: cited_text.map(str::to_owned),
        location: CitationLocation::DocumentPages {
            document_index: 0,
            document_title: None,
            file_id: None,
            start_page_number: 1,
            end_page_number: 2,
        },
        source: Some("anthropic".to_owned()),
    };
    let url = |encrypted_index: Option<&str>, cited_text: Option<&str>| Citation {
        span: None,
        cited_text: cited_text.map(str::to_owned),
        location: CitationLocation::Url {
            url: "https://example.com".to_owned(),
            title: None,
            encrypted_index: encrypted_index.map(str::to_owned),
        },
        source: Some("anthropic".to_owned()),
    };
    let request = request(vec![
        Message::user("hi"),
        assistant([Part::Text {
            text: "answer".to_owned(),
            citations: vec![
                document_chars(0, 1, None),
                document_pages(None),
                url(None, Some("x")),
                url(Some("enc"), None),
                document_chars(1, 2, Some("kept")),
                url(Some("enc"), Some("kept web")),
            ],
            transcript: None,
        }]),
    ]);
    let prepared = build(&requested(), &request, &config(), false).unwrap();
    assert_eq!(prepared.warnings.len(), 1);
    assert_eq!(prepared.warnings[0].code, "citations_not_replayable");
    assert!(
        prepared.warnings[0].message.contains("4 of 6"),
        "the warning aggregates every skip in the part: {:?}",
        prepared.warnings[0]
    );
    let block = &prepared.body["messages"][1]["content"][0];
    assert_eq!(block["text"], "answer");
    let citations = block["citations"].as_array().unwrap();
    assert_eq!(citations.len(), 2);
    assert_eq!(citations[0]["type"], "char_location");
    assert_eq!(citations[0]["cited_text"], "kept");
    assert_eq!(citations[1]["type"], "web_search_result_location");
    assert_eq!(citations[1]["cited_text"], "kept web");
}

#[test]
fn a_text_part_whose_citations_are_all_skipped_still_sends_its_text() {
    let request = request(vec![
        Message::user("hi"),
        assistant([Part::Text {
            text: "answer".to_owned(),
            citations: vec![Citation {
                span: None,
                cited_text: Some("x".to_owned()),
                location: CitationLocation::Url {
                    url: "https://example.com".to_owned(),
                    title: None,
                    encrypted_index: None,
                },
                source: Some("anthropic".to_owned()),
            }],
            transcript: None,
        }]),
    ]);
    let prepared = build(&requested(), &request, &config(), false).unwrap();
    assert_eq!(prepared.warnings.len(), 1);
    let block = &prepared.body["messages"][1]["content"][0];
    assert_eq!(block["text"], "answer");
    assert!(block.get("citations").is_none(), "{block}");
}

#[test]
fn a_prepared_request_keeps_citation_warnings_before_option_warnings() {
    let mut request = request(vec![
        Message::user("hi"),
        assistant([Part::Text {
            text: "answer".to_owned(),
            citations: vec![Citation {
                span: None,
                cited_text: Some("x".to_owned()),
                location: CitationLocation::DocumentChars {
                    document_index: 0,
                    document_title: None,
                    file_id: None,
                    start_char_index: 0,
                    end_char_index: 1,
                },
                source: Some("openai".to_owned()),
            }],
            transcript: None,
        }]),
    ]);
    request.max_output_tokens = None;
    let prepared = build(&requested(), &request, &config(), false).unwrap();
    let codes: Vec<&str> = prepared
        .warnings
        .iter()
        .map(|warning| warning.code.as_str())
        .collect();
    assert_eq!(codes, ["citations_not_replayable", "max_tokens_defaulted"]);
}

#[test]
fn citations_in_instructions_warn_at_their_coordinate() {
    let citation = |text: &str| Citation {
        span: None,
        cited_text: Some(text.to_owned()),
        location: CitationLocation::DocumentChars {
            document_index: 0,
            document_title: None,
            file_id: None,
            start_char_index: 0,
            end_char_index: 1,
        },
        source: Some("anthropic".to_owned()),
    };
    let mut request = request(vec![Message::user("hi")]);
    request.instructions = Some(Arc::new(Content::new([
        Part::Text {
            text: "plain ".to_owned(),
            citations: Vec::new(),
            transcript: None,
        },
        Part::Text {
            text: "one".to_owned(),
            citations: vec![citation("a")],
            transcript: None,
        },
        Part::Text {
            text: " two".to_owned(),
            citations: vec![citation("b"), citation("c")],
            transcript: None,
        },
    ])));
    let prepared = build(&requested(), &request, &config(), false).unwrap();
    assert_eq!(prepared.body["system"], "plain one two");
    assert_eq!(prepared.body["messages"].as_array().unwrap().len(), 1);
    assert_eq!(prepared.warnings.len(), 2, "{:?}", prepared.warnings);
    for (warning, at, count) in [
        (&prepared.warnings[0], "instructions[1]", 1),
        (&prepared.warnings[1], "instructions[2]", 2),
    ] {
        assert_eq!(warning.field, Field::Messages);
        assert_eq!(warning.code, "citations_not_replayable");
        assert!(warning.message.contains(at), "{warning:?}");
        assert!(
            warning.message.contains(&format!("{count} citation")),
            "{warning:?}"
        );
    }
}

// ---------------------------------------------------------------- response

#[test]
fn the_input_total_includes_cached_tokens_because_this_wire_excludes_them() {
    // The direction is the opposite of the chat surface's: here `input_tokens` is what was not cached,
    // so the inclusive total this crate promises is the sum.
    let mut body = answer_body();
    body["usage"] = json!({
        "input_tokens": 20,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 30,
        "cache_creation": {"ephemeral_5m_input_tokens": 30, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 7,
        "output_tokens_details": {"thinking_tokens": 4}
    });
    let usage = answer(&body).unwrap().outcome.usage;
    assert_eq!(usage.input_tokens, 150, "20 + 100 + 30");
    assert_eq!(usage.input.cache_read_tokens, Some(100));
    assert_eq!(usage.input.cache_write_tokens, Some(30));
    assert_eq!(
        usage.input.uncached_tokens,
        Some(20),
        "the wire's own number"
    );
    assert_eq!(usage.output_tokens, 7);
    assert_eq!(usage.details.output.reasoning_tokens, Some(4));
    usage.validate().unwrap();
}

#[test]
fn an_unreported_cache_bucket_adds_nothing_to_the_total_and_stays_absent() {
    let mut body = answer_body();
    body["usage"] = json!({"input_tokens": 20, "output_tokens": 7});
    let usage = answer(&body).unwrap().outcome.usage;
    assert_eq!(usage.input_tokens, 20);
    assert_eq!(usage.input.cache_read_tokens, None);
    assert_eq!(usage.input.cache_write_tokens, None);
    assert_eq!(usage.input.uncached_tokens, Some(20));
}

#[test]
fn cache_writes_are_reported_per_ttl_when_the_wire_says_so() {
    // The per-TTL breakdown is the one place this crate's own `CacheTtl` vocabulary is spent.
    let mut body = answer_body();
    body["usage"] = json!({
        "input_tokens": 1,
        "cache_creation_input_tokens": 300,
        "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
        "output_tokens": 1
    });
    let usage = answer(&body).unwrap().outcome.usage;
    assert_eq!(
        usage.details.cache_writes.get(&CacheTtl::FiveMinutes),
        Some(&100)
    );
    assert_eq!(
        usage.details.cache_writes.get(&CacheTtl::OneHour),
        Some(&200)
    );
}

#[test]
fn a_missing_cache_breakdown_is_not_a_measured_zero() {
    // The total can be there while the split is not, and inventing zeros would claim the host said
    // something it did not.
    let mut body = answer_body();
    body["usage"] = json!({
        "input_tokens": 1,
        "cache_creation_input_tokens": 300,
        "output_tokens": 1
    });
    let usage = answer(&body).unwrap().outcome.usage;
    assert_eq!(usage.input.cache_write_tokens, Some(300));
    assert!(usage.details.cache_writes.is_empty());
}

#[test]
fn an_unreported_usage_is_absent_rather_than_zero() {
    let mut body = answer_body();
    body["usage"] = Value::Null;
    let outcome = answer(&body).unwrap().outcome;
    assert_eq!(outcome.usage, crate::inference::Usage::default());
    // The receipt survives: a call that reported no meter still has an id to quote.
    assert_eq!(outcome.receipt.response_id.as_deref(), Some("msg_1"));
    assert_eq!(outcome.receipt.request_id.as_deref(), Some("req_1"));
}

#[test]
fn a_context_window_stop_is_a_length_and_says_which() {
    // Two facts with one word in this vocabulary, so the warning is what tells them apart afterwards.
    let mut body = answer_body();
    body["stop_reason"] = json!("model_context_window_exceeded");
    let answered = answer(&body).unwrap();
    assert_eq!(answered.finish, FinishReason::Length);
    assert_eq!(answered.warnings.len(), 1);
    assert_eq!(answered.warnings[0].code, "context_window");

    body["stop_reason"] = json!("max_tokens");
    let answered = answer(&body).unwrap();
    assert_eq!(answered.finish, FinishReason::Length);
    assert!(
        answered.warnings.is_empty(),
        "the caller's own ceiling needs no warning"
    );
}

#[test]
fn a_stop_sequence_stop_is_a_stop_with_a_warning() {
    // Being stopped by a string the caller wrote is a normal end, and this vocabulary has no word for
    // "which string", so the fact travels as a warning.
    let mut body = answer_body();
    body["stop_reason"] = json!("stop_sequence");
    body["stop_sequence"] = json!("END");
    let answered = answer(&body).unwrap();
    assert_eq!(answered.finish, FinishReason::Stop);
    assert_eq!(answered.warnings[0].code, "stop_sequence");
}

#[test]
fn a_refusal_is_a_content_filter() {
    let mut body = answer_body();
    body["stop_reason"] = json!("refusal");
    assert_eq!(answer(&body).unwrap().finish, FinishReason::ContentFilter);
}

#[test]
fn a_paused_turn_is_refused_rather_than_read_as_stop() {
    // A pause is a checkpoint of a turn that continues on the *next* request; reading it as a stop
    // would hand back half an answer as a whole one.
    let mut body = answer_body();
    body["stop_reason"] = json!("pause_turn");
    let error = answer(&body).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("finish"));
}

#[test]
fn an_unknown_stop_reason_is_refused_rather_than_guessed() {
    for reason in [json!("brand_new_reason"), Value::Null] {
        let mut body = answer_body();
        body["stop_reason"] = reason.clone();
        let error = answer(&body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{reason}");
        assert_eq!(error.field.as_deref(), Some("finish"), "{reason}");
    }
}

#[test]
fn tool_use_without_a_tool_use_stop_is_refused() {
    // A caller that dispatches on the finish reason would never run the call the answer carries, and
    // one that dispatches on the parts would run a call this answer says is not one.
    let mut body = answer_body();
    body["content"] = json!([{
        "type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a"}
    }]);
    body["stop_reason"] = json!("end_turn");
    let error = answer(&body).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("finish"));

    // The other half: a tool stop with nothing to run is the same contradiction.
    body["content"] = json!([{"type": "text", "text": "no call here"}]);
    body["stop_reason"] = json!("tool_use");
    assert_eq!(answer(&body).unwrap_err().field.as_deref(), Some("finish"));

    body["content"] = json!([{
        "type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a"}
    }]);
    let answered = answer(&body).unwrap();
    assert_eq!(answered.finish, FinishReason::ToolCalls);
    let call = answered.message.content.tool_calls()[0];
    assert_eq!(call.id, "toolu_1");
    assert_eq!(
        call.arguments.raw(),
        r#"{"path":"a"}"#,
        "the object is re-encoded for a crate that keeps bytes"
    );
}

#[test]
fn a_server_tool_result_is_refused_rather_than_flattened() {
    // This driver declares no server tool, so one arriving means the request was answered by
    // something that ran tools the caller never asked for.
    for (block, name) in [
        (
            json!({"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1",
                   "content": [{"type": "web_search_result", "url": "https://example.com"}]}),
            "web_search_tool_result",
        ),
        (
            json!({"type": "server_tool_use", "id": "srvtoolu_2", "name": "web_search",
                   "input": {"query": "x"}}),
            "server_tool_use",
        ),
        (
            json!({"type": "container_upload", "file_id": "file_1"}),
            "container_upload",
        ),
    ] {
        let mut body = answer_body();
        body["content"] = json!([{"type": "text", "text": "hi"}, block]);
        let error = answer(&body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{name}");
        assert_eq!(error.field.as_deref(), Some("content[1]"), "{name}");
        assert!(error.message.contains(name), "{error:?}");
    }
}

#[test]
fn known_citation_types_map_to_typed_locations() {
    let mut body = answer_body();
    body["content"] = json!([{
        "type": "text",
        "text": "the sky is blue",
        "citations": [
            {
                "type": "char_location",
                "cited_text": "blue",
                "document_index": 2,
                "document_title": "Doc",
                "file_id": "file-1",
                "start_char_index": 4,
                "end_char_index": 9
            },
            {
                "type": "page_location",
                "cited_text": "sky",
                "document_index": 1,
                "document_title": "Report",
                "file_id": "file-2",
                "start_page_number": 2,
                "end_page_number": 5
            },
            {
                "type": "web_search_result_location",
                "url": "https://example.com/a",
                "title": "Example",
                "encrypted_index": "enc_abc",
                "cited_text": "blue"
            }
        ]
    }]);
    let answered = answer(&body).unwrap();
    assert_eq!(answered.message.content.as_text(), "the sky is blue");
    assert!(answered.warnings.is_empty());
    let Part::Text {
        citations,
        transcript,
        ..
    } = &answered.message.content.0[0]
    else {
        panic!("{:?}", answered.message.content.0[0]);
    };
    assert_eq!(transcript, &None);
    assert_eq!(
        citations,
        &vec![
            Citation {
                span: None,
                cited_text: Some("blue".to_owned()),
                location: CitationLocation::DocumentChars {
                    document_index: 2,
                    document_title: Some("Doc".to_owned()),
                    file_id: Some("file-1".to_owned()),
                    start_char_index: 4,
                    end_char_index: 9,
                },
                source: Some("anthropic".to_owned()),
            },
            Citation {
                span: None,
                cited_text: Some("sky".to_owned()),
                location: CitationLocation::DocumentPages {
                    document_index: 1,
                    document_title: Some("Report".to_owned()),
                    file_id: Some("file-2".to_owned()),
                    start_page_number: 2,
                    end_page_number: 5,
                },
                source: Some("anthropic".to_owned()),
            },
            Citation {
                span: None,
                cited_text: Some("blue".to_owned()),
                location: CitationLocation::Url {
                    url: "https://example.com/a".to_owned(),
                    title: Some("Example".to_owned()),
                    encrypted_index: Some("enc_abc".to_owned()),
                },
                source: Some("anthropic".to_owned()),
            },
        ]
    );
}

#[test]
fn empty_citation_strings_are_kept_and_absent_options_stay_none() {
    let mut body = answer_body();
    body["content"] = json!([{
        "type": "text",
        "text": "answer",
        "citations": [
            {
                "type": "char_location",
                "cited_text": "",
                "document_index": 0,
                "start_char_index": 0,
                "end_char_index": 0,
                "document_title": null,
                "file_id": null
            },
            {
                "type": "web_search_result_location",
                "cited_text": "",
                "url": "https://example.com/a",
                "title": null,
                "encrypted_index": ""
            }
        ]
    }]);
    let answered = answer(&body).unwrap();
    let Part::Text { citations, .. } = &answered.message.content.0[0] else {
        panic!("{:?}", answered.message.content.0[0]);
    };
    assert_eq!(
        citations,
        &vec![
            Citation {
                span: None,
                cited_text: Some(String::new()),
                location: CitationLocation::DocumentChars {
                    document_index: 0,
                    document_title: None,
                    file_id: None,
                    start_char_index: 0,
                    end_char_index: 0,
                },
                source: Some("anthropic".to_owned()),
            },
            Citation {
                span: None,
                cited_text: Some(String::new()),
                location: CitationLocation::Url {
                    url: "https://example.com/a".to_owned(),
                    title: None,
                    encrypted_index: Some(String::new()),
                },
                source: Some("anthropic".to_owned()),
            },
        ]
    );
}

#[test]
fn unknown_citations_are_preserved_whole() {
    let mut body = answer_body();
    let raw_objects = [
        json!({
            "type": "content_block_location",
            "cited_text": "x",
            "document_index": 0,
            "start_block_index": 1,
            "end_block_index": 2
        }),
        json!({
            "type": "search_result_location",
            "cited_text": "y",
            "source": "s",
            "title": "t",
            "search_result_index": 1,
            "start_block_index": 0,
            "end_block_index": 1
        }),
        json!({"type": "brand_new_location", "value": [1, 2]}),
        json!({"cited_text": "no type", "document_index": 0}),
        json!({"type": 7, "value": true}),
    ];
    body["content"] = json!([{
        "type": "text",
        "text": "answer",
        "citations": raw_objects.clone()
    }]);
    let answered = answer(&body).unwrap();
    let Part::Text { citations, .. } = &answered.message.content.0[0] else {
        panic!("{:?}", answered.message.content.0[0]);
    };
    let expected_wire_types = [
        Some("content_block_location"),
        Some("search_result_location"),
        Some("brand_new_location"),
        None,
        None,
    ];
    assert_eq!(citations.len(), raw_objects.len());
    for (citation, (raw, wire_type)) in citations
        .iter()
        .zip(raw_objects.iter().zip(expected_wire_types))
    {
        assert_eq!(citation.span, None);
        assert_eq!(citation.cited_text, None);
        assert_eq!(citation.source.as_deref(), Some("anthropic"));
        assert_eq!(
            citation.location,
            CitationLocation::Unknown {
                wire_type: wire_type.map(str::to_owned),
                raw: raw.clone(),
            }
        );
    }
}

#[test]
fn malformed_citations_are_refused_by_coordinate() {
    let cases = [
        (
            json!("not an array"),
            "content[0].citations",
            "not an array",
        ),
        (json!([42]), "content[0].citations[0]", "not a JSON object"),
        (
            json!([{
                "type": "char_location",
                "cited_text": "x",
                "document_index": 0,
                "start_char_index": 2,
                "end_char_index": 1
            }]),
            "content[0].citations[0]",
            "ends before it starts",
        ),
        (
            json!([{
                "type": "char_location",
                "cited_text": "x",
                "document_index": -1,
                "start_char_index": 0,
                "end_char_index": 1
            }]),
            "content[0].citations[0]",
            "non-negative integer",
        ),
        (
            json!([{
                "type": "char_location",
                "cited_text": "x",
                "document_index": 0,
                "start_char_index": 0.5,
                "end_char_index": 1
            }]),
            "content[0].citations[0]",
            "non-negative integer",
        ),
        (
            json!([{
                "type": "char_location",
                "cited_text": 3,
                "document_index": 0,
                "start_char_index": 0,
                "end_char_index": 1
            }]),
            "content[0].citations[0]",
            "cited_text",
        ),
        (
            json!([{
                "type": "char_location",
                "document_index": 0,
                "start_char_index": 0,
                "end_char_index": 1
            }]),
            "content[0].citations[0]",
            "cited_text",
        ),
        (
            json!([{
                "type": "char_location",
                "cited_text": "x",
                "document_index": 0,
                "start_char_index": 0,
                "end_char_index": 1,
                "document_title": 7
            }]),
            "content[0].citations[0]",
            "document_title",
        ),
        (
            json!([{
                "type": "page_location",
                "cited_text": "x",
                "document_index": 0,
                "start_page_number": 0,
                "end_page_number": 1
            }]),
            "content[0].citations[0]",
            "page_location",
        ),
        (
            json!([{
                "type": "page_location",
                "cited_text": "x",
                "document_index": 0,
                "start_page_number": 2,
                "end_page_number": 2
            }]),
            "content[0].citations[0]",
            "page_location",
        ),
        (
            json!([{
                "type": "page_location",
                "cited_text": "x",
                "document_index": -1,
                "start_page_number": 1,
                "end_page_number": 2
            }]),
            "content[0].citations[0]",
            "non-negative integer",
        ),
        (
            json!([{
                "type": "web_search_result_location",
                "cited_text": "x",
                "url": "",
                "encrypted_index": "enc"
            }]),
            "content[0].citations[0]",
            "URL is empty",
        ),
        (
            json!([{
                "type": "web_search_result_location",
                "cited_text": "x",
                "url": "https://example.com"
            }]),
            "content[0].citations[0]",
            "encrypted_index",
        ),
        (
            json!([{
                "type": "web_search_result_location",
                "url": "https://example.com",
                "encrypted_index": "enc"
            }]),
            "content[0].citations[0]",
            "cited_text",
        ),
        (
            json!([{
                "type": "web_search_result_location",
                "cited_text": "x",
                "url": "https://example.com",
                "encrypted_index": "enc",
                "title": 1
            }]),
            "content[0].citations[0]",
            "title",
        ),
    ];
    for (citations, field, needle) in cases {
        let mut body = answer_body();
        body["content"] = json!([{
            "type": "text",
            "text": "answer",
            "citations": citations
        }]);
        let error = answer(&body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{error:?}");
        assert_eq!(error.field.as_deref(), Some(field), "{error:?}");
        assert!(error.message.contains(needle), "{error:?}");
    }
}

#[test]
fn citations_are_kept_on_the_text_part() {
    // The prose is what the model said and the sources stay beside it rather than being lost.
    let mut body = answer_body();
    body["content"] = json!([{
        "type": "text",
        "text": "the sky is blue",
        "citations": [{"type": "web_search_result_location", "url": "https://example.com",
                       "title": "sky", "cited_text": "blue", "encrypted_index": "enc_1"}]
    }]);
    let answered = answer(&body).unwrap();
    assert_eq!(answered.message.content.as_text(), "the sky is blue");
    assert!(answered.warnings.is_empty());
    let Part::Text {
        citations,
        transcript,
        ..
    } = &answered.message.content.0[0]
    else {
        panic!("{:?}", answered.message.content.0[0]);
    };
    assert_eq!(transcript, &None);
    assert_eq!(
        citations,
        &vec![Citation {
            span: None,
            cited_text: Some("blue".to_owned()),
            location: CitationLocation::Url {
                url: "https://example.com".to_owned(),
                title: Some("sky".to_owned()),
                encrypted_index: Some("enc_1".to_owned()),
            },
            source: Some("anthropic".to_owned()),
        }]
    );
}

#[test]
fn a_reasoning_block_becomes_a_part_with_a_signature_and_its_host() {
    let mut body = answer_body();
    body["content"] = json!([{"type": "thinking", "thinking": "let me think",
                             "signature": "sig_1"}]);
    let answered = answer(&body).unwrap();
    let Part::Reasoning {
        text,
        signature,
        id,
        source,
    } = &answered.message.content.0[0]
    else {
        panic!("{:?}", answered.message.content);
    };
    assert_eq!(text, "let me think");
    assert_eq!(signature.as_deref(), Some("sig_1"));
    assert_eq!(id, &None);
    assert_eq!(source.as_deref(), Some("anthropic"));
}

#[test]
fn a_thinking_block_with_no_signature_refuses_the_whole_answer() {
    // A trace that cannot be replayed breaks the tool round trip this crate exists for, so the answer
    // is refused because of it rather than handed over with a part the next request would be refused
    // for carrying.
    let mut body = answer_body();
    body["content"] = json!([
        {"type": "thinking", "thinking": "let me think"},
        {"type": "text", "text": "hello"}
    ]);
    let error = answer(&body).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
    assert!(error.message.contains("signature"), "{error:?}");
}

#[test]
fn an_answer_that_names_no_model_falls_back_to_the_one_that_was_asked() {
    let mut body = answer_body();
    body["model"] = Value::Null;
    assert_eq!(
        answer(&body).unwrap().model.as_str(),
        "anthropic/claude-sonnet-4-5"
    );

    body["model"] = json!("claude-sonnet-4-5-20260401");
    assert_eq!(
        answer(&body).unwrap().model.as_str(),
        "anthropic/claude-sonnet-4-5-20260401"
    );
}

#[test]
fn a_content_array_this_driver_does_not_read_is_refused_rather_than_skipped() {
    let mut body = answer_body();
    body["content"] = json!([{"type": "brand_new_block", "text": "x"}]);
    let error = answer(&body).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));

    body["content"] = json!([]);
    assert_eq!(answer(&body).unwrap_err().field.as_deref(), Some("content"));
}

// ---------------------------------------------------------------- errors

#[test]
fn a_refusal_is_read_from_the_envelope_the_host_uses() {
    let error = status_error(
        400,
        r#"{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: too large"}}"#,
    );
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert!(error.message.contains("max_tokens"), "{error:?}");

    for (code, kind) in [
        ("authentication_error", ErrorKind::Denied),
        ("permission_error", ErrorKind::Denied),
        ("billing_error", ErrorKind::Budget),
        ("rate_limit_error", ErrorKind::Budget),
        ("overloaded_error", ErrorKind::Unavailable),
        ("timeout_error", ErrorKind::Timeout),
        ("conflict_error", ErrorKind::Conflict),
        ("api_error", ErrorKind::Unavailable),
        ("memory_precondition_failed_error", ErrorKind::Unavailable),
    ] {
        let body = format!(r#"{{"type":"error","error":{{"type":"{code}","message":"no"}}}}"#);
        assert_eq!(status_error(400, &body).kind, kind, "{code}");
    }
}

#[test]
fn a_missing_model_is_unknown_rather_than_missing() {
    // The host answers 404 with the name in the message, and the difference decides whether a caller
    // tries another model or another endpoint.
    let named =
        r#"{"type":"error","error":{"type":"not_found_error","message":"model: claude-9"}}"#;
    assert_eq!(status_error(404, named).kind, ErrorKind::UnknownModel);

    let route = r#"{"type":"error","error":{"type":"not_found_error","message":"no such path"}}"#;
    assert_eq!(status_error(404, route).kind, ErrorKind::NotFound);
}

#[test]
fn a_body_that_is_not_an_envelope_falls_back_to_the_status() {
    let error = status_error(502, "<html>bad gateway</html>");
    assert_eq!(error.kind, ErrorKind::Unavailable);
    assert!(error.message.contains("502"), "{error:?}");

    let unknown =
        r#"{"type":"error","error":{"type":"brand_new_error","message":"something new"}}"#;
    let error = status_error(503, unknown);
    assert_eq!(error.kind, ErrorKind::Unavailable);
    assert!(
        error.message.contains("brand_new_error"),
        "the host's own word is kept: {error:?}"
    );
}

#[test]
fn an_empty_message_list_is_refused_even_with_instructions() {
    let mut request = ModelRequest {
        messages: Arc::from(Vec::new()),
        instructions: Some(Arc::new(Content::text("be helpful"))),
        ..ModelRequest::default()
    };
    let error = build(&requested(), &request, &config(), false).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("messages"));

    request.messages = vec![Message::user("hi")].into();
    assert!(build(&requested(), &request, &config(), false).is_ok());
}

#[test]
fn a_tool_definition_error_keeps_the_tool_index() {
    let mut request = request(vec![Message::user("hi")]);
    request.tools = Arc::from(vec![
        crate::message::ToolDefinition {
            name: ToolName::new("read").unwrap(),
            description: "read".to_owned(),
            input_schema: json!({"type": "object"}),
        },
        crate::message::ToolDefinition {
            name: ToolName::new("broken").unwrap(),
            description: "broken".to_owned(),
            input_schema: json!("not an object"),
        },
    ]);
    let error = build(&requested(), &request, &config(), false).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("tools[1].input_schema"));
}

#[test]
fn empty_thinking_signatures_are_refused_on_read_and_not_replayed() {
    let mut body = answer_body();
    body["content"] = json!([{"type": "thinking", "thinking": "hmm", "signature": ""}]);
    let error = parse(&body, "anthropic", &requested(), None).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));

    let request = request(vec![
        Message::user("hi"),
        assistant([Part::Reasoning {
            text: "hmm".to_owned(),
            signature: Some(String::new()),
            id: None,
            source: Some("anthropic".to_owned()),
        }]),
    ]);
    let prepared = build(&requested(), &request, &config(), false).unwrap();
    assert_eq!(prepared.warnings.len(), 1);
    assert_eq!(prepared.warnings[0].code, "reasoning_not_replayable");
    assert_eq!(prepared.body["messages"].as_array().unwrap().len(), 1);
}

#[test]
fn temperature_top_p_and_json_schema_are_checked_before_the_wire() {
    for (options, field) in [
        (
            MessagesOptions {
                temperature: Some(-0.1),
                ..MessagesOptions::default()
            },
            "temperature",
        ),
        (
            MessagesOptions {
                temperature: Some(f32::NAN),
                ..MessagesOptions::default()
            },
            "temperature",
        ),
        (
            MessagesOptions {
                top_p: Some(1.1),
                ..MessagesOptions::default()
            },
            "top_p",
        ),
        (
            MessagesOptions {
                top_p: Some(f32::INFINITY),
                ..MessagesOptions::default()
            },
            "top_p",
        ),
    ] {
        let error = build(&requested(), &with(options), &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid, "{field}");
        let expected = format!("options.anthropic/messages.{field}");
        assert_eq!(error.field.as_deref(), Some(expected.as_str()));
    }

    let error = build(
        &requested(),
        &with(MessagesOptions {
            output_format: Some(OutputFormat::JsonSchema {
                schema: json!(["not", "an", "object"]),
            }),
            ..MessagesOptions::default()
        }),
        &config(),
        false,
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.anthropic/messages.output_format.schema")
    );
}

#[test]
fn custom_headers_cannot_replace_the_credential_or_version() {
    let mut configured = config();
    configured
        .headers
        .insert("x-api-key".to_owned(), "wrong".to_owned());
    configured
        .headers
        .insert("anthropic-version".to_owned(), "wrong".to_owned());
    configured
        .headers
        .insert("accept".to_owned(), "text/plain".to_owned());
    configured
        .headers
        .insert("x-gateway".to_owned(), "yes".to_owned());
    let headers = Anthropic::new(configured).unwrap().header_map().unwrap();
    assert_eq!(headers["x-api-key"], "sk-ant-1");
    assert_eq!(headers["anthropic-version"], "2026-10-21");
    assert_eq!(headers["x-gateway"], "yes");
    assert!(headers.get("accept").is_none(), "{headers:?}");
}

#[test]
fn a_text_or_thinking_block_without_its_text_is_unusable() {
    let mut body = answer_body();
    body["content"] = json!([{"type": "text"}]);
    let error = parse(&body, "anthropic", &requested(), None).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));

    let mut body = answer_body();
    body["content"] = json!([{"type": "thinking", "signature": "sig"}]);
    let error = parse(&body, "anthropic", &requested(), None).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
}

#[test]
fn a_named_tool_choice_must_name_a_tool_the_request_offers() {
    let request = with(MessagesOptions {
        tool_choice: Some(ToolChoice::Tool(ToolName::new("read").unwrap())),
        ..MessagesOptions::default()
    });
    let error = build(&requested(), &request, &config(), false).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.anthropic/messages.tool_choice")
    );
}
