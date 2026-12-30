//! What the mapping costs, at the shapes a conversation actually has.
//!
//! A plain `main` rather than a criterion harness, for the same reason `benches/openai.rs` is one:
//! the numbers that decide whether this code is acceptable are a handful, and a dependency for
//! printing them would be the largest thing in the crate.
//!
//! Run with `cargo bench --features anthropic --no-default-features`.
//!
//! The interesting rows are the differences between neighbours, not the absolute numbers:
//!
//! - **`build` at 4, 40 and 200 messages**, with the same 256 bytes in every turn: dividing the
//!   difference between two rows by the turns between them is what one more message costs. A cost per
//!   call rather than per message would leave the three rows equal.
//! - **`build`, a tool call and its two results**: this wire has no tool role, so both results travel
//!   as blocks of *one* user message — the opposite direction to the chat surface, where one assistant
//!   turn expands into three items. Read against two plain turns of the same size, the difference is
//!   what the contraction costs.
//! - **`parse` at 1, 8 and 64 blocks** is the same subtraction as `build`, per output block.
//! - **`stream`, 64 / 1024 / 8192 frames**, measured beside `serde_json` alone over the same frames:
//!   the difference is what holding a half-built answer costs on top of reading a frame. That
//!   difference is assembly, and it is this wire's price rather than this driver's choice — the chat
//!   surface has none, because its terminal frame carries the answer whole.
//! - **`reasoning`** is a stream whose blocks each carry a trace and a signature, and it ends with
//!   `message_stop`, so it also measures building the answer out of the drafts. A signature arrives in
//!   its own frames after the trace it belongs to, which is why that path accumulates two strings per
//!   block rather than one.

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

use purr_kit::inference::ModelRef;
use purr_kit::inference::ModelRequest;
use purr_kit::inference::driver::anthropic::{
    Auth, Config, Extra, MessagesOptions, messages_body_for_bench, messages_parse_for_bench,
    stream_assembler_for_bench,
};
use purr_kit::message::{
    Content, Message, Part, Role, ToolArguments, ToolCall, ToolName, ToolResult,
};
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

fn read_file(id: &str, path: &str) -> ToolCall {
    ToolCall {
        id: id.to_owned(),
        name: ToolName::new("read_file").unwrap(),
        arguments: ToolArguments::new(&json!({"path": path}).to_string()).unwrap(),
    }
}

/// A conversation that asks for two files and answers both, which is one user message on this wire.
fn tool_round_trip() -> Arc<[Message]> {
    let calls = [
        read_file("toolu_1", "/tmp/a"),
        read_file("toolu_2", "/tmp/b"),
    ];
    let results = calls
        .iter()
        .map(|call| Part::ToolResult {
            result: ToolResult::ok(&call.id, Content::text("contents")),
        })
        .collect::<Vec<_>>();
    vec![
        Message::user("read both files"),
        Message {
            role: Role::Assistant,
            content: Content::new([
                Part::Text {
                    text: "reading both".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                Part::ToolCall {
                    call: calls[0].clone(),
                },
                Part::ToolCall {
                    call: calls[1].clone(),
                },
            ]),
            metadata: None,
        },
        Message {
            role: Role::Tool,
            content: Content::new(results),
            metadata: None,
        },
    ]
    .into()
}

/// A whole answer with `blocks` text blocks in it.
fn answer(blocks: usize) -> Value {
    let mut content = Vec::with_capacity(blocks);
    for index in 0..blocks {
        content.push(json!({"type": "text", "text": format!("block {index}")}));
    }
    json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": content,
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 36,
            "cache_read_input_tokens": 12,
            "cache_creation_input_tokens": 8,
            "cache_creation": {"ephemeral_5m_input_tokens": 6, "ephemeral_1h_input_tokens": 2},
            "output_tokens": 87,
            "output_tokens_details": {"thinking_tokens": 12}
        }
    })
}

/// One streamed answer: a block is opened, then `frames` text deltas land in it.
fn text_frames(frames: usize) -> Vec<String> {
    let mut wire = vec![
        json!({"type": "message_start", "message": {"id": "msg_1", "model": "claude-sonnet-4-5",
               "usage": {"input_tokens": 36, "output_tokens": 1, "cache_read_input_tokens": 12}}})
        .to_string(),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
            .to_string(),
    ];
    for _ in 0..frames {
        wire.push(
            json!({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "text_delta", "text": "x"}})
            .to_string(),
        );
    }
    wire
}

/// One streamed answer made of `blocks` traces, each with the signature that arrives after it.
fn reasoning_frames(blocks: usize) -> Vec<String> {
    let mut wire = vec![
        json!({"type": "message_start", "message": {"id": "msg_1", "model": "claude-sonnet-4-5",
               "usage": {"input_tokens": 36, "output_tokens": 1}}})
        .to_string(),
    ];
    for index in 0..blocks {
        let index = json!(index);
        wire.push(
            json!({"type": "content_block_start", "index": index,
                   "content_block": {"type": "thinking", "thinking": ""}})
            .to_string(),
        );
        for _ in 0..4 {
            wire.push(
                json!({"type": "content_block_delta", "index": index,
                       "delta": {"type": "thinking_delta", "thinking": "thought"}})
                .to_string(),
            );
        }
        wire.push(
            json!({"type": "content_block_delta", "index": index,
                   "delta": {"type": "signature_delta", "signature": "c2lnbmF0dXJl"}})
            .to_string(),
        );
        wire.push(json!({"type": "content_block_stop", "index": index}).to_string());
    }
    wire.push(
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
               "usage": {"input_tokens": 36, "output_tokens": 87}})
        .to_string(),
    );
    wire.push(json!({"type": "message_stop"}).to_string());
    wire
}

fn main() {
    let config = Config::new(
        Auth::Header {
            name: "x-api-key".to_owned(),
            value: "bench".to_owned(),
        },
        Extra::default(),
    );
    let vendor = config.vendor();
    let model = ModelRef::new("anthropic/claude-sonnet-4-5").unwrap();

    // ------------------------------------------------------------------ request building
    for (messages, bytes) in [(4, 256), (40, 256), (200, 256)] {
        let mut request = ModelRequest {
            messages: conversation(messages, bytes),
            ..ModelRequest::default()
        };
        request.options.insert(MessagesOptions::default());
        report(
            &format!("build body, {messages} messages × {bytes}B"),
            time(200, || messages_body_for_bench(&model, &request)),
        );
    }

    // Two calls answered in one turn, because this wire puts both results in one user message.
    let mut request = ModelRequest {
        messages: tool_round_trip(),
        ..ModelRequest::default()
    };
    request.options.insert(MessagesOptions::default());
    report(
        "build body, two tool results in one message",
        time(200, || messages_body_for_bench(&model, &request)),
    );

    // ------------------------------------------------------------------ response parsing
    for blocks in [1, 8, 64] {
        let body = answer(blocks);
        report(
            &format!("parse response, {blocks} output blocks"),
            time(200, || {
                messages_parse_for_bench(&body, vendor, &model, None).expect("parse")
            }),
        );
    }

    // ------------------------------------------------------------------ stream frames
    for count in [64, 1024, 8192] {
        let frames = text_frames(count);
        report(
            &format!("stream {count} text frames"),
            time(20, || {
                let mut assembler = stream_assembler_for_bench(vendor).expect("assembler");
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

    // A trace and its signature per block, and a settled answer at the end.
    let frames = reasoning_frames(64);
    report(
        "stream 64 reasoning blocks, settled",
        time(20, || {
            let mut assembler = stream_assembler_for_bench(vendor).expect("assembler");
            for frame in &frames {
                black_box(assembler.apply_for_bench(frame).expect("frame"));
            }
            assembler
        }),
    );
    report(
        "serde_json only, 64 reasoning blocks",
        time(20, || {
            for frame in &frames {
                black_box(serde_json::from_str::<Value>(frame).expect("json"));
            }
        }),
    );

    // The transport is not measured: this bench is about the mapping, and a network would measure the
    // network. Nothing here opens a socket, so the credential above is a placeholder.
}
