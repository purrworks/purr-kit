//! What a live answer carries back: ids, usage, and every part the model returned.
//!
//! Separate from the seven routes above on purpose: this is the file to read when the question is
//! not "does the driver work" but "what did the answer actually say", because a request id and a
//! measured zero are both easier to see printed than to reason about in the mapping code.

use super::*;
use purr_kit::inference::{GenerateResponse, ModelRequest, StreamEvent};
use purr_kit::{Content, Message, ToolDefinition, ToolName, ToolResult};
use serde_json::json;

pub(crate) async fn run(provider: &Provider) -> ExampleResult {
    let model = ModelRef::new("openai/gpt-5-mini")?;
    let mut request = ModelRequest {
        messages: vec![Message::user("Say hello in three words.")].into(),
        instructions: Some(std::sync::Arc::new(Content::text("Be very brief."))),
        max_output_tokens: Some(200),
        ..ModelRequest::default()
    };
    request.options.insert(ResponsesOptions {
        reasoning_effort: Some(ReasoningEffort::Low),
        reasoning_summary: Some(ReasoningSummary::Auto),
        ..ResponsesOptions::default()
    });

    println!("=== whole answer ===");
    let answer = provider.generate(&model, request).await?;
    dump(&answer);

    println!("\n=== streamed answer ===");
    let mut request = ModelRequest {
        messages: vec![Message::user("Say hello in three words.")].into(),
        max_output_tokens: Some(200),
        ..ModelRequest::default()
    };
    request.options.insert(ResponsesOptions {
        reasoning_effort: Some(ReasoningEffort::Low),
        ..ResponsesOptions::default()
    });
    let mut stream = provider.generate_stream(&model, request).await?;
    while let Some(event) = stream.next().await {
        match event {
            Ok(StreamEvent::Start {
                request_id,
                response_id,
            }) => println!("Start: request_id={request_id:?} response_id={response_id:?}"),
            Ok(StreamEvent::Usage { usage }) => println!("interim Usage: {usage:?}"),
            Ok(StreamEvent::Reasoning { text, id, .. }) => {
                println!("Reasoning: id={id:?} text={text:?}")
            }
            Ok(StreamEvent::Text { text, .. }) => println!("Text: {text:?}"),
            Ok(StreamEvent::End { finish }) => println!("End: {finish:?}"),
            Ok(other) => println!("{other:?}"),
            Err(error) => println!("ERR: {error}"),
        }
    }
    dump(&stream.result()?);

    println!("\n=== tool call with reasoning ===");
    let mut request = ModelRequest {
        messages: vec![Message::user("Read the file /etc/hostname for me.")].into(),
        tools: vec![ToolDefinition {
            name: ToolName::new("read_file")?,
            description: "Read a file".to_owned(),
            input_schema: json!({"type":"object","properties":{"path":{"type":"string"}}}),
        }]
        .into(),
        ..ModelRequest::default()
    };
    request.options.insert(ResponsesOptions {
        tool_choice: Some(ToolChoice::Required),
        reasoning_effort: Some(ReasoningEffort::Low),
        ..ResponsesOptions::default()
    });
    let answer = provider.generate(&model, request.clone()).await?;
    dump(&answer);

    // Second turn with a tool result, to see the cache split change.
    let mut messages = request.messages.to_vec();
    messages.push(answer.message.clone());
    for call in answer.message.content.tool_calls() {
        messages.push(Message {
            role: purr_kit::Role::Tool,
            content: Content::new([purr_kit::Part::ToolResult {
                result: ToolResult::ok(&call.id, Content::text("hostname = purr-kit")),
            }]),
            metadata: None,
        });
    }
    let second = ModelRequest {
        messages: messages.into(),
        ..request
    };
    println!("\n=== second turn (cache behaviour) ===");
    dump(&provider.generate(&model, second).await?);
    Ok(())
}

fn dump(answer: &GenerateResponse) {
    println!("model:          {}", answer.model);
    println!("request_id:     {:?}", answer.outcome.receipt.request_id);
    println!("response_id:    {:?}", answer.outcome.receipt.response_id);
    println!("finish:         {:?}", answer.finish);
    println!("input_tokens:   {}", answer.outcome.usage.input_tokens);
    println!("output_tokens:  {}", answer.outcome.usage.output_tokens);
    println!(
        "cache read/write/uncached: {:?}/{:?}/{:?}",
        answer.outcome.usage.input.cache_read_tokens,
        answer.outcome.usage.input.cache_write_tokens,
        answer.outcome.usage.input.uncached_tokens
    );
    println!(
        "reasoning tokens/accounting: {:?}/{:?}",
        answer.outcome.usage.details.output.reasoning_tokens,
        answer.outcome.usage.details.output.reasoning_accounting
    );
    println!("warnings:       {:?}", answer.warnings.len());
    for (i, part) in answer.message.content.0.iter().enumerate() {
        match part {
            purr_kit::Part::Reasoning {
                text,
                id,
                signature,
                ..
            } => println!(
                "part {i}: Reasoning id={id:?} signature={:?} text={text:?}",
                signature.as_ref().map(|s| s.len())
            ),
            purr_kit::Part::Text { text, .. } => println!("part {i}: Text {text:?}"),
            purr_kit::Part::ToolCall { call } => println!(
                "part {i}: ToolCall id={:?} name={} args={}",
                call.id,
                call.name,
                call.arguments.raw()
            ),
            other => println!("part {i}: {:?}", other.kind()),
        }
    }
    let _ = WorkKind::ImagesGenerated;
}
