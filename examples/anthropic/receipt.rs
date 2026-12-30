//! What a live answer carries back: ids, usage, and every part the model returned.
//!
//! Separate from the three calls above on purpose: this is the file to read when the question is not
//! "does the driver work" but "what did the answer actually say", because a cache write and a
//! measured zero are both easier to see printed than to reason about in the mapping code.
//!
//! Two of the numbers here exist only on this wire. `Details::cache_writes` is a per-TTL breakdown
//! that the chat surface's driver has nowhere to fill, and `input_tokens` is a **sum** here: the
//! wire's own `input_tokens` excludes both cache buckets, and this crate's total includes them. The
//! breakdown is printed as an absence when the host reported none — a prompt that was not cached and
//! a cache that was measured at zero are different facts, and the driver keeps them apart.

use super::*;
use purr_kit::inference::driver::anthropic::Effort;

pub(crate) async fn run(provider: &Provider, model: &str) -> ExampleResult {
    println!("=== whole answer ===");
    dump(
        &provider
            .generate(
                &ModelRef::new(model)?,
                request("Say hello in three words.", cached())?,
            )
            .await?,
    );

    // The same request again: the breakpoint the first call wrote is what this one reads, and a cache
    // read is only visible on a turn that finds one.
    println!("\n=== the same request again (a cache read, if it fits) ===");
    dump(
        &provider
            .generate(
                &ModelRef::new(model)?,
                request("Say hello in three words.", cached())?,
            )
            .await?,
    );

    println!("\n=== streamed answer ===");
    let mut stream = provider
        .generate_stream(
            &ModelRef::new(model)?,
            request("Say hello in three words.", MessagesOptions::default())?,
        )
        .await?;
    while let Some(event) = stream.next().await {
        match event {
            Ok(StreamEvent::Start {
                request_id,
                response_id,
            }) => println!("Start: request_id={request_id:?} response_id={response_id:?}"),
            Ok(StreamEvent::Usage { usage }) => println!(
                "interim Usage: input={} output={}",
                usage.input_tokens, usage.output_tokens
            ),
            Ok(StreamEvent::Text { index, text }) => println!("Text: index={index} text={text:?}"),
            Ok(StreamEvent::Reasoning {
                index,
                text,
                signature,
                ..
            }) => println!(
                "Reasoning: index={index} signature_bytes={:?} text={text:?}",
                signature.as_ref().map(String::len)
            ),
            Ok(StreamEvent::End { finish }) => println!("End: {finish:?}"),
            Ok(other) => println!("{other:?}"),
            Err(error) => println!("ERR: {error}"),
        }
    }
    dump(&stream.result()?);

    println!("\n=== an answer that thought first ===");
    let mut thought = request(
        "How many r's are in the word strawberry? Think it through.",
        // A manual budget is the older shape; this model line asks for adaptive thinking instead and
        // answers `enabled` with a refusal. Both are on the wire, and which one a deployment takes is
        // the deployment's fact, not the driver's.
        MessagesOptions {
            thinking: Some(Thinking::Adaptive),
            effort: Some(Effort::Medium),
            ..MessagesOptions::default()
        },
    )?;
    // A manual budget would count toward this ceiling; adaptive thinking fits inside it.
    thought.max_output_tokens = Some(4096);
    dump(&provider.generate(&ModelRef::new(model)?, thought).await?);

    println!("\n=== a tool call ===");
    let mut tool_call = request(
        "Read the file /etc/hostname.",
        MessagesOptions {
            // `Any` and `Tool` are on this wire but not on every model line: this one refuses them,
            // so the example asks for `Auto` and lets the prompt make a call likely.
            tool_choice: Some(ToolChoice::Auto),
            ..MessagesOptions::default()
        },
    )?;
    tool_call.tools = vec![read_file()?].into();
    dump(&provider.generate(&ModelRef::new(model)?, tool_call).await?);
    Ok(())
}

/// One call, with the options a section wants and nothing else set.
fn request(text: &str, options: MessagesOptions) -> ExampleResult<ModelRequest> {
    let mut request = ModelRequest {
        messages: vec![Message::user(text)].into(),
        // Named rather than left to the driver's default, so this receipt shows a chosen ceiling
        // instead of the warning a defaulted one produces.
        max_output_tokens: Some(2048),
        ..ModelRequest::default()
    };
    request.options.insert(options);
    Ok(request)
}

/// A cache breakpoint at the last cacheable block of the request, kept for five minutes.
fn cached() -> MessagesOptions {
    MessagesOptions {
        cache_control: Some(CacheControl {
            ttl: Some(CacheTtl::FiveMinutes),
        }),
        ..MessagesOptions::default()
    }
}

fn read_file() -> ExampleResult<ToolDefinition> {
    Ok(ToolDefinition {
        name: ToolName::new("read_file")?,
        description: "Read a UTF-8 text file at the given path.".to_owned(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "The file path to read" }
            },
            "required": ["path"],
            "additionalProperties": false
        }),
    })
}

fn dump(answer: &GenerateResponse) {
    println!("model:          {}", answer.model);
    println!("request_id:     {:?}", answer.outcome.receipt.request_id);
    println!("response_id:    {:?}", answer.outcome.receipt.response_id);
    println!("finish:         {:?}", answer.finish);
    println!("input_tokens:   {}", answer.outcome.usage.input_tokens);
    println!("output_tokens:  {}", answer.outcome.usage.output_tokens);
    println!(
        "  which is {:?} uncached + {:?} cache read + {:?} cache write: this wire's own count excludes the cache",
        answer.outcome.usage.input.uncached_tokens,
        answer.outcome.usage.input.cache_read_tokens,
        answer.outcome.usage.input.cache_write_tokens
    );
    println!(
        "cache writes by TTL: {:?}",
        answer.outcome.usage.details.cache_writes
    );
    println!(
        "reasoning tokens/accounting: {:?}/{:?}",
        answer.outcome.usage.details.output.reasoning_tokens,
        answer.outcome.usage.details.output.reasoning_accounting
    );
    println!("warnings:       {}", answer.warnings.len());
    for (i, part) in answer.message.content.0.iter().enumerate() {
        match part {
            Part::Reasoning {
                text,
                id,
                signature,
                source,
            } => println!(
                "part {i}: Reasoning id={id:?} source={source:?} signature_bytes={:?} text={text:?}",
                signature.as_ref().map(String::len)
            ),
            Part::Text { text, .. } => println!("part {i}: Text {text:?}"),
            Part::ToolCall { call } => println!(
                "part {i}: ToolCall id={:?} name={} args={}",
                call.id,
                call.name,
                call.arguments.raw()
            ),
            other => println!("part {i}: {:?}", other.kind()),
        }
    }
}
