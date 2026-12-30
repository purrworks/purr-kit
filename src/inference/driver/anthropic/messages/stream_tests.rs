//! What a streamed answer promises, asserted frame by frame without a socket.
//!
//! Every frame here is written the way this host writes it, and the answer a stream assembles is
//! compared with the answer the same content produces whole: a streamed call and a whole one have to
//! agree about the parts, the finish reason and the meter, or a caller that switched between them
//! would be billed differently for the same turn.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use serde_json::{Value, json};

use super::response;
use super::stream::Assembler;
use crate::error::ErrorKind;
use crate::inference::{CacheTtl, Field, FinishReason, ModelRef, StreamEvent, Warning};
use crate::message::{Citation, CitationLocation, Part};

fn requested() -> ModelRef {
    ModelRef::new("anthropic/claude-sonnet-4-5").unwrap()
}

fn assembler() -> Assembler {
    Assembler::new(
        "anthropic",
        requested(),
        Some("req_1".to_owned()),
        Vec::new(),
    )
}

/// Feed frames, keeping the events they were worth showing.
fn feed(assembler: &mut Assembler, frames: impl IntoIterator<Item = Value>) -> Vec<StreamEvent> {
    frames
        .into_iter()
        .filter_map(|frame| assembler.apply(&frame.to_string()).unwrap())
        .collect()
}

/// The frame that opens a stream, with the input side of the meter on it.
fn message_start() -> Value {
    json!({
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5-20260401",
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 6}
        }
    })
}

fn text_start(index: u32) -> Value {
    json!({
        "type": "content_block_start",
        "index": index,
        "content_block": {"type": "text", "text": ""}
    })
}

fn text_delta(index: u32, text: &str) -> Value {
    json!({
        "type": "content_block_delta",
        "index": index,
        "delta": {"type": "text_delta", "text": text}
    })
}

fn tool_start(index: u32) -> Value {
    json!({
        "type": "content_block_start",
        "index": index,
        "content_block": {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {}}
    })
}

fn json_delta(index: u32, partial_json: &str) -> Value {
    json!({
        "type": "content_block_delta",
        "index": index,
        "delta": {"type": "input_json_delta", "partial_json": partial_json}
    })
}

fn block_stop(index: u32) -> Value {
    json!({"type": "content_block_stop", "index": index})
}

fn message_delta(stop_reason: &str, usage: Value) -> Value {
    json!({
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": null},
        "usage": usage
    })
}

fn message_stop() -> Value {
    json!({"type": "message_stop"})
}

/// A whole text stream, as the host writes one.
fn text_stream(text: &str) -> Vec<Value> {
    vec![
        message_start(),
        text_start(0),
        text_delta(0, text),
        block_stop(0),
        message_delta("end_turn", json!({"output_tokens": 5})),
        message_stop(),
    ]
}

#[test]
fn a_streamed_text_answer_matches_the_assembled_one() {
    let mut assembler = assembler();
    let shown = feed(&mut assembler, text_stream("hello"));
    assert!(
        matches!(
            shown.last(),
            Some(StreamEvent::End {
                finish: FinishReason::Stop
            })
        ),
        "{shown:?}"
    );
    let streamed = assembler.into_answer().unwrap();

    // The same content, written whole. Neither path may read this wire its own way.
    let whole = json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20260401",
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 6, "output_tokens": 5}
    });
    let whole =
        response::parse(&whole, "anthropic", &requested(), Some("req_1".to_owned())).unwrap();

    assert_eq!(streamed.message.content.as_text(), "hello");
    assert_eq!(streamed.message, whole.message);
    assert_eq!(streamed.finish, whole.finish);
    assert_eq!(streamed.outcome.usage, whole.outcome.usage);
    assert_eq!(streamed.model, whole.model);
    assert_eq!(streamed.outcome.receipt, whole.outcome.receipt);
    assert_eq!(streamed.warnings.len(), whole.warnings.len());
}

#[test]
fn partial_json_fragments_are_joined_before_they_are_parsed() {
    let mut assembler = assembler();
    let shown = feed(
        &mut assembler,
        [
            message_start(),
            tool_start(0),
            json_delta(0, "{\"path\""),
            json_delta(0, ":"),
            json_delta(0, "\"a\"}"),
            block_stop(0),
            message_delta("tool_use", json!({"output_tokens": 3})),
            message_stop(),
        ],
    );
    // A caller is shown the bytes as they arrive, and no one of them is a document: joining is what
    // makes an argument object exist, so the answer is where the parse belongs.
    assert!(
        matches!(&shown[1], StreamEvent::ToolCall { index: 0, id: Some(id), name: Some(name), args }
            if id == "toolu_1" && name == "read" && args.is_empty()),
        "{shown:?}"
    );
    assert!(
        matches!(&shown[2], StreamEvent::ToolCall { index: 0, args, .. } if args == "{\"path\""),
        "{shown:?}"
    );
    assert!(
        serde_json::from_str::<Value>("{\"path\"").is_err(),
        "a fragment is not a JSON document"
    );

    let answer = assembler.into_answer().unwrap();
    let Part::ToolCall { call } = &answer.message.content.0[0] else {
        panic!("{:?}", answer.message.content.0[0]);
    };
    assert_eq!(call.id, "toolu_1");
    assert_eq!(call.name.as_str(), "read");
    assert_eq!(call.arguments.raw(), r#"{"path":"a"}"#);
    assert_eq!(answer.finish, FinishReason::ToolCalls);
}

#[test]
fn an_empty_partial_json_is_an_empty_object() {
    // A tool with no parameters sends no fragment at all, and refusing it here would make every such
    // tool uncallable.
    let mut assembler = assembler();
    feed(
        &mut assembler,
        [
            message_start(),
            tool_start(0),
            block_stop(0),
            message_delta("tool_use", json!({"output_tokens": 3})),
            message_stop(),
        ],
    );
    let answer = assembler.into_answer().unwrap();
    assert_eq!(answer.message.content.tool_calls()[0].arguments.raw(), "{}");
}

#[test]
fn a_signature_that_arrives_after_its_thinking_is_attached_to_it() {
    let mut one_frame = assembler();
    let shown = feed(
        &mut one_frame,
        [
            message_start(),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""}
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "weighing"}
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig"}
            }),
            block_stop(0),
            message_delta("end_turn", json!({"output_tokens": 4})),
            message_stop(),
        ],
    );
    // The signature is the only thing that lets a trace be replayed, so a caller is handed the join so
    // far rather than having to assemble the frames itself.
    let signed = shown.iter().find_map(|event| match event {
        StreamEvent::Reasoning {
            signature: Some(signature),
            text,
            ..
        } => Some((signature.clone(), text.clone())),
        _ => None,
    });
    assert_eq!(signed, Some(("sig".to_owned(), String::new())));

    let answer = one_frame.into_answer().unwrap();
    assert!(
        matches!(&answer.message.content.0[0],
            Part::Reasoning { text, signature: Some(signature), .. }
                if text == "weighing" && signature == "sig"),
        "{:?}",
        answer.message.content.0[0]
    );

    // One signature split across two frames. What a caller is shown is the join so far, because the
    // field is documented as verbatim replay and half of a signature replays into a refusal.
    let mut split = assembler();
    let shown = feed(
        &mut split,
        [
            message_start(),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""}
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig"}
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "nature"}
            }),
            block_stop(0),
            message_delta("end_turn", json!({"output_tokens": 4})),
            message_stop(),
        ],
    );
    let signatures: Vec<String> = shown
        .iter()
        .filter_map(|event| match event {
            StreamEvent::Reasoning {
                signature: Some(signature),
                ..
            } => Some(signature.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        signatures,
        vec!["sig".to_owned(), "signature".to_owned()],
        "the second event carries the whole signature, not the fragment that just arrived"
    );

    let answer = split.into_answer().unwrap();
    assert!(
        matches!(&answer.message.content.0[0],
            Part::Reasoning { signature: Some(signature), .. } if signature == "signature"),
        "{:?}",
        answer.message.content.0[0]
    );
}

#[test]
fn message_delta_usage_replaces_the_input_side_rather_than_adding_to_it() {
    // This wire reports what has been spent so far and repeats the prompt count in the delta, so
    // adding the two reports would bill the prompt twice.
    let mut assembler = assembler();
    let shown = feed(
        &mut assembler,
        [
            json!({
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "model": "claude-sonnet-4-5-20260401",
                    "content": [],
                    "usage": {
                        "input_tokens": 10,
                        "cache_read_input_tokens": 6,
                        "cache_creation_input_tokens": 4,
                        "cache_creation": {
                            "ephemeral_5m_input_tokens": 4,
                            "ephemeral_1h_input_tokens": 0
                        }
                    }
                }
            }),
            text_start(0),
            text_delta(0, "hi"),
            block_stop(0),
            message_delta("end_turn", json!({"input_tokens": 10, "output_tokens": 7})),
            message_stop(),
        ],
    );
    let interim = shown
        .iter()
        .find_map(|event| match event {
            StreamEvent::Usage { usage } => Some(usage.clone()),
            _ => None,
        })
        .unwrap();
    assert_eq!(interim.input_tokens, 20, "10 + 6 + 4, not twice 10");
    assert_eq!(interim.output_tokens, 7);

    let usage = assembler.into_answer().unwrap().outcome.usage;
    assert_eq!(usage.input_tokens, 20);
    assert_eq!(usage.output_tokens, 7);
    assert_eq!(usage.input.uncached_tokens, Some(10));
    assert_eq!(usage.input.cache_read_tokens, Some(6));
    assert_eq!(usage.input.cache_write_tokens, Some(4));
    assert_eq!(usage.details.cache_writes[&CacheTtl::FiveMinutes], 4);
    assert_eq!(
        usage.details.cache_writes[&CacheTtl::OneHour],
        0,
        "reported as nothing, which is not the same as left unreported"
    );
    usage.validate().unwrap();
}

#[test]
fn a_stream_without_message_stop_is_truncated() {
    let mut frames = text_stream("half");
    frames.pop();
    let mut assembler = assembler();
    feed(&mut assembler, frames);
    let error = assembler.into_answer().unwrap_err();
    assert_eq!(error.kind, ErrorKind::Truncated);
    assert_eq!(error.field.as_deref(), Some("stream"));
}

#[test]
fn an_error_event_survives_into_result() {
    let mut assembler = assembler();
    feed(&mut assembler, [message_start()]);
    let error = assembler
        .apply(
            &json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
                .to_string(),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unavailable);

    // The failure a caller acts on is the one the host named, not the truncation that followed it.
    let answer = assembler.into_answer().unwrap_err();
    assert_eq!(answer.kind, ErrorKind::Unavailable, "not Truncated");
    assert!(answer.message.contains("busy"), "{answer:?}");
    assert!(
        answer.message.contains("overloaded_error"),
        "the host's own word is kept: {answer:?}"
    );
}

#[test]
fn a_part_is_numbered_by_the_wire_block_index_not_by_arrival_order() {
    let mut assembler = assembler();
    let shown = feed(
        &mut assembler,
        [
            message_start(),
            // Block 1 opens before block 0, and its text arrives first.
            text_start(1),
            text_start(0),
            text_delta(1, "second"),
            text_delta(0, "first"),
            block_stop(1),
            block_stop(0),
            message_delta("end_turn", json!({"output_tokens": 2})),
            message_stop(),
        ],
    );
    let numbered: Vec<(u32, String)> = shown
        .iter()
        .filter_map(|event| match event {
            StreamEvent::Text { index, text } => Some((*index, text.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        numbered,
        vec![(1, "second".to_owned()), (0, "first".to_owned())]
    );

    // The answer is assembled in the wire's order rather than in the order the frames arrived, which
    // is the same order a whole call's content array would be in.
    let answer = assembler.into_answer().unwrap();
    assert_eq!(answer.message.content.as_text(), "firstsecond");
}

#[test]
fn a_skipped_block_index_does_not_renumber_the_blocks_after_it() {
    // A stream that opens block 2 without 0 and 1 has already lost content, and what is left is still
    // named by the wire's own numbering: renumbering it would hand a caller a part the answer does not
    // claim to have.
    let mut assembler = assembler();
    let shown = feed(
        &mut assembler,
        [
            message_start(),
            text_start(2),
            text_delta(2, "third"),
            block_stop(2),
            message_delta("end_turn", json!({"output_tokens": 1})),
            message_stop(),
        ],
    );
    assert!(
        matches!(&shown[1], StreamEvent::Text { index: 2, text } if text == "third"),
        "{shown:?}"
    );
}

#[test]
fn a_fragment_for_a_block_that_was_never_opened_is_refused() {
    // A fragment with no block to land in is content this answer would lose, and the wire never sends
    // one, so it is a malformed stream rather than a frame to ignore.
    let mut assembler = assembler();
    feed(&mut assembler, [message_start()]);
    let error = assembler
        .apply(&text_delta(3, "lost").to_string())
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[3]"));
}

#[test]
fn a_block_frame_with_no_index_is_refused_rather_than_landing_on_the_first_part() {
    // Reading an absent index as `0` would append to the first part and corrupt text that arrived
    // correctly, so a frame that has to name a block and does not is a malformed stream.
    for frame in [
        json!({"type": "content_block_start", "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "x"}}),
        json!({"type": "content_block_stop"}),
    ] {
        let mut assembler = assembler();
        feed(&mut assembler, [message_start()]);
        let error = assembler.apply(&frame.to_string()).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{frame}");
        assert_eq!(error.field.as_deref(), Some("event"), "{frame}");
    }
}

#[test]
fn a_block_this_driver_does_not_read_refuses_the_answer_the_stream_was_assembling() {
    // A whole call refuses this block at `content[0]`. A stream is where it would otherwise vanish,
    // because the fragments of a block nobody reads are not an event either.
    let mut assembler = assembler();
    feed(
        &mut assembler,
        [
            message_start(),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "brand_new_block"}
            }),
            block_stop(0),
            message_delta("end_turn", json!({"output_tokens": 1})),
        ],
    );
    let error = assembler.apply(&message_stop().to_string()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
    assert!(error.message.contains("brand_new_block"), "{error:?}");
    assert_eq!(
        assembler.into_answer().unwrap_err().kind,
        ErrorKind::Unusable,
        "the stream's own answer is the failure, not a truncation"
    );
}

#[test]
fn a_citation_delta_reaches_the_answer_as_a_typed_citation() {
    // Citations arrive one delta at a time on the block, so the block carries the whole list into the
    // answer's mapping rather than dropping it as a warning.
    let mut assembler = assembler();
    feed(
        &mut assembler,
        [
            message_start(),
            text_start(0),
            text_delta(0, "the sky is blue"),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "citations_delta",
                    "citation": {
                        "type": "web_search_result_location",
                        "url": "https://example.com",
                        "title": "sky",
                        "cited_text": "blue",
                        "encrypted_index": "enc_1"
                    }
                }
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "citations_delta",
                    "citation": {
                        "type": "char_location",
                        "cited_text": "blue",
                        "document_index": 0,
                        "start_char_index": 0,
                        "end_char_index": 4
                    }
                }
            }),
            block_stop(0),
            message_delta("end_turn", json!({"output_tokens": 2})),
            message_stop(),
        ],
    );
    let answer = assembler.into_answer().unwrap();
    assert_eq!(answer.message.content.as_text(), "the sky is blue");
    assert!(answer.warnings.is_empty());
    let Part::Text {
        citations,
        transcript,
        ..
    } = &answer.message.content.0[0]
    else {
        panic!("{:?}", answer.message.content.0[0]);
    };
    assert_eq!(transcript, &None);
    assert_eq!(
        citations,
        &vec![
            Citation {
                span: None,
                cited_text: Some("blue".to_owned()),
                location: CitationLocation::Url {
                    url: "https://example.com".to_owned(),
                    title: Some("sky".to_owned()),
                    encrypted_index: Some("enc_1".to_owned()),
                },
                source: Some("anthropic".to_owned()),
            },
            Citation {
                span: None,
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
        ]
    );
}

#[test]
fn request_warnings_stay_ahead_of_answer_warnings() {
    let request_warning = Warning {
        field: Field::Messages,
        code: "citations_not_replayable".to_owned(),
        message: "messages[1].content[0] skipped 1 citation(s)".to_owned(),
    };
    let mut assembler = Assembler::new(
        "anthropic",
        requested(),
        Some("req_1".to_owned()),
        vec![request_warning],
    );
    feed(
        &mut assembler,
        [
            message_start(),
            text_start(0),
            text_delta(0, "hello"),
            block_stop(0),
            message_delta("stop_sequence", json!({"output_tokens": 1})),
            message_stop(),
        ],
    );
    let answer = assembler.into_answer().unwrap();
    let codes: Vec<&str> = answer
        .warnings
        .iter()
        .map(|warning| warning.code.as_str())
        .collect();
    assert_eq!(codes, ["citations_not_replayable", "stop_sequence"]);
}

#[test]
fn a_redacted_thinking_block_in_a_stream_is_carried_as_a_trace_and_its_blob() {
    // The blob is the only thing that lets a conversation continue with its thinking intact, so it is
    // carried byte for byte in the one field a replay reads.
    let mut assembler = assembler();
    feed(
        &mut assembler,
        [
            message_start(),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va"}
            }),
            block_stop(0),
            message_delta("end_turn", json!({"output_tokens": 1})),
            message_stop(),
        ],
    );
    let answer = assembler.into_answer().unwrap();
    assert!(
        matches!(&answer.message.content.0[0],
            Part::Reasoning { text, signature: Some(signature), .. }
                if text.is_empty() && signature == "EmwKAhgBEgy3va"),
        "{:?}",
        answer.message.content.0[0]
    );
}

#[test]
fn a_later_message_delta_with_no_reason_does_not_erase_the_one_already_recorded() {
    // The host repeats this delta, and a frame carrying no reason is not a second answer: letting it
    // overwrite the first would fail the finish check on a call that stopped normally.
    let mut assembler = assembler();
    feed(
        &mut assembler,
        [
            message_start(),
            text_start(0),
            text_delta(0, "hi"),
            block_stop(0),
            message_delta("end_turn", json!({"output_tokens": 1})),
            json!({
                "type": "message_delta",
                "delta": {"stop_reason": null, "stop_sequence": null},
                "usage": {"output_tokens": 2}
            }),
            message_stop(),
        ],
    );
    let answer = assembler.into_answer().unwrap();
    assert_eq!(answer.finish, FinishReason::Stop);
    assert_eq!(
        answer.outcome.usage.output_tokens, 2,
        "the later frame's meter still replaces the earlier one"
    );
}

#[test]
fn a_malformed_frame_is_remembered_as_the_streams_failure() {
    let mut assembler = assembler();
    let error = assembler.apply("{not json").unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("event"));
    assert!(assembler.settled());
    assert_eq!(
        assembler.into_answer().unwrap_err(),
        error,
        "the frame's own refusal is remembered rather than reporting truncation"
    );
}

#[test]
fn a_block_frame_without_an_index_is_remembered() {
    let mut assembler = assembler();
    let error = assembler
        .apply(
            &json!({
                "type": "content_block_start",
                "content_block": {"type": "text", "text": ""}
            })
            .to_string(),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("event"));
    assert_eq!(assembler.into_answer().unwrap_err(), error);
}

#[test]
fn a_fragment_for_an_unopened_block_is_remembered() {
    let mut assembler = assembler();
    feed(&mut assembler, [message_start()]);
    let error = assembler
        .apply(&text_delta(0, "orphan").to_string())
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
    assert_eq!(assembler.into_answer().unwrap_err(), error);
}

#[test]
fn a_fragment_of_the_wrong_kind_is_remembered() {
    let mut assembler = assembler();
    feed(&mut assembler, [message_start(), text_start(0)]);
    let error = assembler
        .apply(&json_delta(0, "{}").to_string())
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
    assert_eq!(assembler.into_answer().unwrap_err(), error);
}

#[test]
fn a_tool_call_whose_arguments_are_not_json_is_remembered() {
    let mut assembler = assembler();
    feed(
        &mut assembler,
        [message_start(), tool_start(0), json_delta(0, "{oops")],
    );
    let error = assembler.apply(&block_stop(0).to_string()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
    assert!(error.message.contains("not JSON"), "{error:?}");
    assert_eq!(assembler.into_answer().unwrap_err(), error);
}

#[test]
fn a_tool_call_whose_arguments_are_not_an_object_emits_no_part_end() {
    for arguments in ["[1,2]", "\"text\"", "42", "null", "true"] {
        let mut assembler = assembler();
        let shown = feed(
            &mut assembler,
            [message_start(), tool_start(0), json_delta(0, arguments)],
        );
        assert!(
            !shown
                .iter()
                .any(|event| matches!(event, StreamEvent::PartEnd { .. })),
            "{arguments}: {shown:?}"
        );
        let error = assembler.apply(&block_stop(0).to_string()).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{arguments}");
        assert_eq!(error.field.as_deref(), Some("content[0]"), "{arguments}");
        assert!(error.message.contains("object"), "{error:?}");
        assert_eq!(assembler.into_answer().unwrap_err(), error);
    }
}

#[test]
fn a_delta_for_a_closed_block_is_refused() {
    let mut assembler = assembler();
    let shown = feed(
        &mut assembler,
        [
            message_start(),
            text_start(0),
            text_delta(0, "hi"),
            block_stop(0),
        ],
    );
    assert!(
        matches!(shown.last(), Some(StreamEvent::PartEnd { index: 0 })),
        "{shown:?}"
    );
    for delta in [
        text_delta(0, "more"),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "x"}
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "unknown_delta"}
        }),
    ] {
        let error = assembler.apply(&delta.to_string()).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{delta}");
        assert_eq!(error.field.as_deref(), Some("content[0]"), "{delta}");
    }
}

#[test]
fn a_usage_frame_that_cannot_be_read_is_remembered() {
    let mut assembler = assembler();
    feed(&mut assembler, [message_start()]);
    let error = assembler
        .apply(&message_delta("end_turn", json!({})).to_string())
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("usage"));
    assert_eq!(assembler.into_answer().unwrap_err(), error);
}

#[test]
fn the_first_failure_survives_a_later_frame() {
    let mut assembler = assembler();
    let first = assembler.apply("{not json").unwrap_err();
    let later = assembler
        .apply(&json!({"type": "content_block_delta"}).to_string())
        .unwrap_err();
    assert_ne!(first, later);
    assert_eq!(
        assembler.into_answer().unwrap_err(),
        first,
        "the first failure is the one that explains the rest"
    );
}

#[test]
fn a_duplicate_content_block_start_is_refused_rather_than_overwriting() {
    let mut assembler = assembler();
    feed(&mut assembler, [message_start(), text_start(0)]);
    let event = assembler.apply(&text_delta(0, "kept").to_string()).unwrap();
    assert!(matches!(event, Some(StreamEvent::Text { ref text, .. }) if text == "kept"));

    let error = assembler.apply(&text_start(0).to_string()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
    assert_eq!(
        assembler.into_answer().unwrap_err().kind,
        ErrorKind::Unusable
    );
}

#[test]
fn a_citations_delta_on_another_block_or_without_a_citation_is_refused() {
    let mut text_assembler = assembler();
    feed(&mut text_assembler, [message_start(), text_start(0)]);
    let error = text_assembler
        .apply(
            &json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "citations_delta"}
            })
            .to_string(),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));

    let mut tool_assembler = assembler();
    feed(&mut tool_assembler, [message_start(), tool_start(0)]);
    let error = tool_assembler
        .apply(
            &json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "citations_delta", "citation": {"type": "web_search_result_location"}}
            })
            .to_string(),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
}

#[test]
fn part_end_closes_each_streamed_block_once_after_its_last_event_and_before_end() {
    let mut assembler = assembler();
    let shown = feed(
        &mut assembler,
        [
            message_start(),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""}
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "why"}
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig"}
            }),
            block_stop(0),
            text_start(1),
            text_delta(1, "hello"),
            block_stop(1),
            tool_start(2),
            json_delta(2, "{\"path\":\"a\"}"),
            block_stop(2),
            message_delta("tool_use", json!({"output_tokens": 5})),
            message_stop(),
        ],
    );

    let ends: Vec<(usize, u32)> = shown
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
        "one PartEnd per streamed block, in stop order: {shown:?}"
    );
    let end_at = shown.len() - 1;
    assert!(matches!(
        shown[end_at],
        StreamEvent::End {
            finish: FinishReason::ToolCalls
        }
    ));
    for (part_end_at, index) in ends {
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
}

#[test]
fn a_tool_call_whose_arguments_fail_validation_emits_no_part_end() {
    let mut assembler = assembler();
    let mut shown = Vec::new();
    for frame in [message_start(), tool_start(0), json_delta(0, "{oops")] {
        if let Some(event) = assembler.apply(&frame.to_string()).unwrap() {
            shown.push(event);
        }
    }
    let error = assembler.apply(&block_stop(0).to_string()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
    assert!(
        !shown
            .iter()
            .any(|event| matches!(event, StreamEvent::PartEnd { .. })),
        "{shown:?}"
    );
}

#[test]
fn a_second_stop_for_one_block_is_refused_without_a_second_part_end() {
    let mut assembler = assembler();
    let shown = feed(
        &mut assembler,
        [
            message_start(),
            text_start(0),
            text_delta(0, "hi"),
            block_stop(0),
        ],
    );
    assert!(
        matches!(shown.last(), Some(StreamEvent::PartEnd { index: 0 })),
        "{shown:?}"
    );
    let error = assembler.apply(&block_stop(0).to_string()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
    assert_eq!(
        shown
            .iter()
            .filter(|event| matches!(event, StreamEvent::PartEnd { index: 0 }))
            .count(),
        1
    );
}

#[test]
fn a_stop_for_a_block_that_never_opened_is_refused_without_a_part_end() {
    let mut assembler = assembler();
    feed(&mut assembler, [message_start()]);
    let error = assembler.apply(&block_stop(1).to_string()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[1]"));
}

#[test]
fn an_unknown_block_emits_no_part_end() {
    let mut assembler = assembler();
    let shown = feed(
        &mut assembler,
        [
            message_start(),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "brand_new_block"}
            }),
        ],
    );
    let event = assembler.apply(&block_stop(0).to_string()).unwrap();
    assert!(event.is_none(), "{event:?}");
    assert!(
        !shown
            .iter()
            .any(|event| matches!(event, StreamEvent::PartEnd { .. })),
        "{shown:?}"
    );
}

#[test]
fn a_message_stop_with_an_unclosed_block_is_refused_without_part_end() {
    let mut assembler = assembler();
    let mut shown = Vec::new();
    for frame in [
        message_start(),
        text_start(0),
        text_delta(0, "hi"),
        message_delta("end_turn", json!({"output_tokens": 1})),
    ] {
        if let Some(event) = assembler.apply(&frame.to_string()).unwrap() {
            shown.push(event);
        }
    }
    let error = assembler.apply(&message_stop().to_string()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
    assert!(
        !shown
            .iter()
            .any(|event| matches!(event, StreamEvent::PartEnd { .. })),
        "an unclosed block emits no PartEnd: {shown:?}"
    );
    let remembered = assembler.into_answer().unwrap_err();
    assert_eq!(remembered.kind, ErrorKind::Unusable);
    assert_eq!(remembered.field.as_deref(), Some("content[0]"));
}

#[test]
fn a_block_that_cannot_become_a_part_emits_no_part_end() {
    let cases = [
        vec![
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": ""}
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "why"}
            }),
        ],
        vec![json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "redacted_thinking"}
        })],
        vec![json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "name": "read", "input": {}}
        })],
        vec![json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "toolu_1", "input": {}}
        })],
        vec![json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "toolu_1", "name": "bad name", "input": {}}
        })],
    ];
    for frames in cases {
        let mut assembler = assembler();
        let mut shown = Vec::new();
        if let Some(event) = assembler.apply(&message_start().to_string()).unwrap() {
            shown.push(event);
        }
        for frame in frames {
            if let Some(event) = assembler.apply(&frame.to_string()).unwrap() {
                shown.push(event);
            }
        }
        let error = assembler.apply(&block_stop(0).to_string()).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("content[0]"), "{error:?}");
        assert!(
            !shown
                .iter()
                .any(|event| matches!(event, StreamEvent::PartEnd { .. })),
            "a block that cannot become a part emits no PartEnd: {shown:?}"
        );
    }
}
