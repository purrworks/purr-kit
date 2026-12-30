//! What the mapping costs, at the shapes a conversation actually has.
//!
//! A plain `main` rather than a criterion harness, for the same reason `benches/skill.rs` is one:
//! the numbers that decide whether this code is acceptable are two — what a body costs to build,
//! and what a stream frame costs to read — and a dependency for printing them would be the largest
//! thing in the crate.
//!
//! Run with `cargo bench --features openai --no-default-features`.
//!
//! The interesting rows are the ratios, not the absolute numbers:
//!
//! - **`build` against `read`** at the same size: the request is built from an `Arc<[Message]>`, so
//!   the interesting question is whether the cost is per call or per part.
//! - **`include` checks** are what a driver does once per call; a linear scan over a set of eight is
//!   not where the time goes, and these rows say so.
//! - **`stream.apply`** is the one path that runs once per SSE frame, and a long answer is thousands
//!   of them. This is where a second parse would show up: it is measured against `serde_json::from_str`
//!   alone, and the difference is what the index mapping costs.
//! - **`images`** is where a clone of the payload would hurt: the bench builds the body once with the
//!   payload alive, so a per-call clone would show up here.

#![expect(
    clippy::expect_used,
    reason = "a benchmark that cannot build its fixture has no number to report"
)]
#![expect(
    clippy::unwrap_used,
    reason = "a benchmark that cannot build its fixture has no number to report"
)]

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use purr_kit::inference::driver::openai::{Auth, Config, Driver, Extra, Include, ResponsesOptions};
use purr_kit::inference::{ModelRef, ModelRequest};
use purr_kit::message::{Content, Message, Part, Role, ToolArguments, ToolCall, ToolName};
use serde_json::{Value, json};

/// The median of a few runs: a single sample on a shared machine measures the machine.
fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort();
    samples[samples.len() / 2]
}

fn time<T>(runs: usize, mut work: impl FnMut() -> T) -> Duration {
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        black_box(work());
        samples.push(start.elapsed());
    }
    median(samples)
}

fn report(label: &str, elapsed: Duration) {
    let micros = elapsed.as_secs_f64() * 1e6;
    println!("{label:<52} {micros:>10.2} µs");
}

/// A conversation with `messages` turns, alternating user and assistant, each of `bytes` prose.
fn conversation(messages: usize, bytes: usize) -> Arc<[Message]> {
    let text = "a".repeat(bytes);
    (0..messages)
        .map(|index| {
            if index % 2 == 0 {
                Message::user(text.clone())
            } else {
                Message::assistant(text.clone())
            }
        })
        .collect::<Vec<_>>()
        .into()
}

/// One assistant turn that asks for a tool, so the expansion is exercised too.
fn tool_turn() -> Message {
    Message {
        role: Role::Assistant,
        content: Content::new([
            Part::Text {
                text: "reading".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
            Part::ToolCall {
                call: ToolCall {
                    id: "call_1".to_owned(),
                    name: ToolName::new("read_file").unwrap(),
                    arguments: ToolArguments::new(r#"{"path":"/tmp/a"}"#).unwrap(),
                },
            },
        ]),
        metadata: None,
    }
}

/// A terminal response with `parts` output items.
fn terminal(parts: usize) -> Value {
    let mut output = Vec::with_capacity(parts);
    for index in 0..parts {
        output.push(json!({
            "type": "message", "id": format!("msg_{index}"), "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": "hello world"}]
        }));
    }
    json!({
        "id": "resp_1",
        "object": "response",
        "status": "completed",
        "model": "gpt-5-2026-08-07",
        "output": output,
        "usage": {
            "input_tokens": 36,
            "input_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 6},
            "output_tokens": 87,
            "output_tokens_details": {"reasoning_tokens": 12},
            "total_tokens": 123
        }
    })
}

/// One streamed `response.output_text.delta` frame.
fn delta(sequence: u64, text: &str) -> String {
    json!({
        "type": "response.output_text.delta", "sequence_number": sequence,
        "output_index": 0, "content_index": 0, "delta": text
    })
    .to_string()
}

fn main() {
    let driver = Driver::new(Config::new(
        Auth::Bearer("bench".to_owned()),
        Extra::default(),
    ))
    .unwrap();
    let provider = driver.provider();
    let vendor = driver.config().vendor();
    let model = ModelRef::new("openai/gpt-5").unwrap();

    // ------------------------------------------------------------------ request building
    for (messages, bytes) in [(4, 256), (40, 256), (200, 256), (200, 4096)] {
        let mut request = ModelRequest {
            messages: conversation(messages, bytes),
            ..ModelRequest::default()
        };
        request.options.insert(ResponsesOptions::default());
        report(
            &format!("build body, {messages} messages × {bytes}B"),
            time(200, || {
                // Building is pure, so this is the whole mapping cost: no transport, no clock.
                let body =
                    purr_kit::inference::driver::openai::responses_body_for_bench(&model, &request);
                black_box(body)
            }),
        );
    }

    // A request with a tool call in it, because one message becomes three items there.
    let mut request = ModelRequest {
        messages: vec![Message::user("read it"), tool_turn()].into(),
        ..ModelRequest::default()
    };
    request.options.insert(ResponsesOptions::default());
    report(
        "build body, one tool call (expansion)",
        time(200, || {
            purr_kit::inference::driver::openai::responses_body_for_bench(&model, &request)
        }),
    );

    // The include check is a linear scan of eight values; it should be unmeasurable next to a body.
    let options = ResponsesOptions {
        include: vec![
            Include::FileSearchCallResults,
            Include::WebSearchCallResults,
            Include::WebSearchCallActionSources,
            Include::MessageInputImageImageUrl,
            Include::ComputerCallOutputImageUrl,
            Include::CodeInterpreterCallOutputs,
            Include::ReasoningEncryptedContent,
            Include::MessageOutputTextLogprobs,
        ],
        top_logprobs: Some(5),
        ..ResponsesOptions::default()
    };
    let mut request = ModelRequest {
        messages: conversation(4, 256),
        ..ModelRequest::default()
    };
    request.options.insert(options);
    report(
        "build body with every include and top_logprobs",
        time(200, || {
            purr_kit::inference::driver::openai::responses_body_for_bench(&model, &request)
        }),
    );

    // ------------------------------------------------------------------ response parsing
    for parts in [1, 8, 64, 256] {
        let body = terminal(parts);
        report(
            &format!("parse response, {parts} output items"),
            time(200, || {
                purr_kit::inference::driver::openai::responses_parse_for_bench(
                    &body,
                    vendor,
                    &ModelRef::new("openai/gpt-5").unwrap(),
                    None,
                )
                .expect("parse")
            }),
        );
    }

    // ------------------------------------------------------------------ stream frames
    for count in [64, 1024, 8192] {
        let frames: Vec<String> = (1..=count).map(|n| delta(n, "x")).collect();
        report(
            &format!("stream {count} delta frames"),
            time(20, || {
                let mut assembler =
                    purr_kit::inference::driver::openai::stream_assembler_for_bench(vendor)
                        .expect("assembler");
                for frame in &frames {
                    black_box(assembler.apply_for_bench(frame).expect("frame"));
                }
                assembler
            }),
        );

        // The floor for the same work: parse each frame and drop the value.
        report(
            &format!("serde_json only, {count} frames"),
            time(20, || {
                for frame in &frames {
                    black_box(serde_json::from_str::<Value>(frame).expect("json"));
                }
            }),
        );
    }

    // A tool call split across frames, which is where the index mapping is load-bearing.
    let mut assembler =
        purr_kit::inference::driver::openai::stream_assembler_for_bench(vendor).expect("assembler");
    for (sequence, mut event) in [
        json!({"type": "response.output_item.added", "output_index": 0,
               "item": {"type": "function_call", "call_id": "call_1", "name": "read"}}),
        json!({"type": "response.function_call_arguments.delta", "output_index": 0, "delta": "{\"pa"}),
        json!({"type": "response.function_call_arguments.delta", "output_index": 0, "delta": "th\":1}"}),
    ]
    .into_iter()
    .enumerate()
    {
        event["sequence_number"] = json!(sequence + 1);
        event["sequence_number"] = json!(sequence + 1);
        assembler
            .apply_for_bench(&event.to_string())
            .expect("tool frame");
    }
    let completed =
        json!({"type": "response.completed", "sequence_number": 99, "response": terminal(1)});
    let answer = assembler
        .apply_for_bench(&completed.to_string())
        .expect("completed");
    assert!(answer.is_some(), "the terminal event yields an End");
    report(
        "stream one tool call split across three frames",
        time(20, || {
            let mut assembler =
                purr_kit::inference::driver::openai::stream_assembler_for_bench(vendor)
                    .expect("assembler");
            for frame in [
                json!({"type": "response.output_item.added", "sequence_number": 1, "output_index": 0,
                       "item": {"type": "function_call", "call_id": "call_1", "name": "read"}}),
                json!({"type": "response.function_call_arguments.delta", "sequence_number": 2,
                       "output_index": 0, "delta": "{\"pa"}),
                json!({"type": "response.function_call_arguments.delta", "sequence_number": 3,
                       "output_index": 0, "delta": "th\":1}"}),
                completed.clone(),
            ] {
                black_box(
                    assembler
                        .apply_for_bench(&frame.to_string())
                        .expect("frame"),
                );
            }
        }),
    );

    // ------------------------------------------------------------------ media payloads
    // A large inline payload is the case a per-call clone would show up in.
    let payload = vec![7u8; 4 * 1024 * 1024];
    let message = Message {
        role: Role::User,
        content: Content::new([Part::Image {
            source: purr_kit::message::MediaSource::Inline {
                media_type: "image/png".to_owned(),
                bytes: payload.clone(),
            },
        }]),
        metadata: None,
    };
    let image_model = ModelRef::new("openai/gpt-image-1").unwrap();
    let mut request = ModelRequest {
        messages: vec![message].into(),
        ..ModelRequest::default()
    };
    request
        .options
        .insert(purr_kit::inference::driver::openai::ImagesOptions::default());
    report(
        "edit form with a 4 MiB inline image",
        time(20, || {
            purr_kit::inference::driver::openai::images_form_for_bench(&image_model, &request)
        }),
    );

    // The transport itself is not measured: this bench is about the mapping, and a network would
    // measure the network. The driver handle is built once so the config is real.
    let _ = provider;
}
