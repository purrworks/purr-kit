//! A [`ModelRequest`] and a [`Config`], turned into the body `POST /v1/messages` takes.
//!
//! Two rules decide everything here. **Nothing is sent that the caller did not ask for**, except the
//! one value this wire refuses to do without (`max_tokens`) and what a replay needs to be a replay (a
//! thinking block's signature). And **nothing is dropped silently**: a part the wire cannot hold is an
//! error naming its coordinate, and a part that can only be partly carried produces a [`Warning`].

use base64::Engine;
use serde_json::{Map, Value, json};

use super::options::{
    CacheControl, Effort, MessagesOptions, OutputFormat, ServiceTier, Speed, Thinking,
    ThinkingDisplay, ToolChoice,
};
use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::anthropic::config::Config;
use crate::inference::{CacheTtl, Field, ModelRef, ModelRequest, ProviderOptions, Warning};
use crate::message::{
    Citation, CitationLocation, MediaSource, Message, Part, PartKind, Role, ToolCall,
    ToolDefinition,
};

/// What `max_tokens` becomes when the caller set no ceiling.
///
/// The wire has no way to say "no limit", so the choice is a number or a refused call. Four thousand
/// and ninety-six is enough for a turn of prose and small enough that a runaway answer is not billed
/// to the last token of a model's window; the substitution is reported so it cannot be a surprise.
const DEFAULT_MAX_TOKENS: u32 = 4096;

/// The floor this wire puts on a thinking budget.
const MIN_THINKING_BUDGET: u32 = 1024;

/// A body ready to send, with what the caller should be told about what it left behind.
#[derive(Debug)]
pub(crate) struct Prepared {
    /// The JSON body.
    pub(crate) body: Value,
    /// The model reference the call resolved to, for the answer to fall back on.
    pub(crate) model: ModelRef,
    /// Adjustments the request could not honour in full.
    pub(crate) warnings: Vec<Warning>,
}

/// The body a bench needs, without the transport.
#[doc(hidden)]
#[must_use]
pub fn messages_body_for_bench(model: &ModelRef, request: &ModelRequest) -> Value {
    let config = Config::new(
        crate::inference::driver::Auth::Header {
            name: "x-api-key".to_owned(),
            value: "bench".to_owned(),
        },
        Default::default(),
    );
    build(model, request, &config, false)
        .map(|prepared| prepared.body)
        .unwrap_or(Value::Null)
}

/// Build the body for one call.
///
/// `streaming` adds `stream: true`. Its absence is the wire's default and therefore what a whole
/// answer sends: a call that will not read a stream does not ask for one.
pub(crate) fn build(
    model: &ModelRef,
    request: &ModelRequest,
    config: &Config,
    streaming: bool,
) -> Result<Prepared> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    // This route answers with prose and tool calls, so a shape it does not produce is refused before
    // the call is spent: the alternative is a caller paying for an image and receiving a paragraph.
    if let Some(output) = request.output {
        match output {
            PartKind::Text => {}
            PartKind::File
            | PartKind::Data
            | PartKind::ToolCall
            | PartKind::ToolResult
            | PartKind::Reasoning => {
                return Err(Error::invalid(format!(
                    "{output:?} is not an output shape a generation request can ask for"
                ))
                .at("output"));
            }
            PartKind::Image | PartKind::Audio | PartKind::Video => {
                return Err(Error::unsupported(format!(
                    "this driver answers with prose and tool calls, not with {output:?}"
                ))
                .at("output"));
            }
        }
    }
    if request.messages.is_empty() {
        return Err(Error::invalid("a message request needs at least one message").at("messages"));
    }
    let options = request.options.get::<MessagesOptions>();
    let (messages, mut warnings) = conversation(&request.messages, config.vendor())?;

    let mut body = Map::new();
    body.insert("model".to_owned(), json!(model.name()));

    // Required by this wire, so "no ceiling" is not a request it can be asked: a default is sent and
    // reported instead of refusing the most ordinary call there is.
    let max_tokens = match request.max_output_tokens {
        Some(max) => max,
        None => {
            warnings.push(Warning {
                field: Field::MaxOutputTokens,
                code: "max_tokens_defaulted".to_owned(),
                message: format!(
                    "this wire requires max_tokens, so an unset ceiling was sent as \
                     {DEFAULT_MAX_TOKENS}"
                ),
            });
            DEFAULT_MAX_TOKENS
        }
    };
    body.insert("max_tokens".to_owned(), json!(max_tokens));
    body.insert("messages".to_owned(), Value::Array(messages));

    if let Some(instructions) = &request.instructions {
        // The field takes prose. Anything richer belongs in the conversation, and a dropped image
        // would be a silent change to what the model was told.
        let mut text = String::new();
        for (index, part) in instructions.0.iter().enumerate() {
            let Part::Text {
                text: fragment,
                citations,
                ..
            } = part
            else {
                return Err(Error::unsupported(format!(
                    "the system field on this wire is prose, not a {:?} part",
                    part.kind()
                ))
                .at("instructions"));
            };
            if !citations.is_empty() {
                warnings.push(Warning {
                    field: Field::Messages,
                    code: "citations_not_replayable".to_owned(),
                    message: format!(
                        "instructions[{index}] carries {} citation(s) that this wire's system field \
                         has no citations field to replay, so only its text was sent",
                        citations.len()
                    ),
                });
            }
            text.push_str(fragment);
        }
        if !text.is_empty() {
            body.insert("system".to_owned(), json!(text));
        }
    }

    let tools: Vec<Value> = request
        .tools
        .iter()
        .enumerate()
        .map(|(index, definition)| {
            function_tool(definition).map_err(|error| locate_tool(error, index))
        })
        .collect::<Result<Vec<_>>>()?;
    if !tools.is_empty() {
        // Absent rather than `[]`: an empty array is a request the host may read as "no tools allowed"
        // rather than "the caller said nothing about tools".
        body.insert("tools".to_owned(), Value::Array(tools));
    }

    if let Some(options) = options {
        validate_tool_choice(options, &request.tools)?;
        apply(&mut body, options, max_tokens, &mut warnings)?;
    }
    if streaming {
        body.insert("stream".to_owned(), json!(true));
    }

    Ok(Prepared {
        body: Value::Object(body),
        model: model.clone(),
        warnings,
    })
}

/// Refuse a named tool choice that this request does not offer.
fn validate_tool_choice(options: &MessagesOptions, tools: &[ToolDefinition]) -> Result<()> {
    if let Some(ToolChoice::Tool(name)) = &options.tool_choice
        && !tools.iter().any(|tool| &tool.name == name)
    {
        return Err(Error::invalid(format!(
            "tool_choice names {name:?}, which this request does not offer"
        ))
        .at(format!("options.{}.tool_choice", MessagesOptions::ID)));
    }
    Ok(())
}

/// Put one tool's coordinate in front of a definition failure.
fn locate_tool(mut error: Error, index: usize) -> Error {
    let field = match error.field.as_deref() {
        Some(path) => format!("tools[{index}].{path}"),
        None => format!("tools[{index}]"),
    };
    error.field = Some(field);
    error
}

/// One function definition, in the flat shape this wire uses.
fn function_tool(definition: &ToolDefinition) -> Result<Value> {
    definition.validate()?;
    Ok(json!({
        "name": definition.name.as_str(),
        "description": definition.description,
        "input_schema": definition.input_schema,
    }))
}

/// Everything a caller set, in the words this wire uses.
fn apply(
    body: &mut Map<String, Value>,
    options: &MessagesOptions,
    max_tokens: u32,
    warnings: &mut Vec<Warning>,
) -> Result<()> {
    let at = |field: &str| format!("options.{}.{field}", MessagesOptions::ID);
    if let Some(temperature) = options.temperature
        && (!temperature.is_finite() || !(0.0..=1.0).contains(&temperature))
    {
        return Err(
            Error::invalid("temperature must be a finite number between 0 and 1")
                .at(at("temperature")),
        );
    }
    if let Some(top_p) = options.top_p
        && (!top_p.is_finite() || !(0.0..=1.0).contains(&top_p))
    {
        return Err(
            Error::invalid("top_p must be a finite number between 0 and 1").at(at("top_p")),
        );
    }
    if let Some(thinking) = options.thinking {
        // The wire accepts one temperature beside a thinking config: anything else is a contradiction
        // it answers with a 400, so it is refused where the request is built.
        if thinking.permits_thinking() && options.temperature.is_some_and(|value| value != 1.0) {
            return Err(Error::invalid(
                "the wire requires a temperature of 1 when the model may think",
            )
            .at(format!("options.{}.temperature", MessagesOptions::ID)));
        }
        body.insert("thinking".to_owned(), thinking_value(thinking, max_tokens)?);
    }
    if options.temperature.is_some() && options.top_p.is_some() {
        warnings.push(Warning {
            field: Field::Extension {
                id: MessagesOptions::ID.to_owned(),
            },
            code: "temperature_and_top_p".to_owned(),
            message:
                "the host accepts a temperature and a top_p together, and what the model does \
                      with both is undefined"
                    .to_owned(),
        });
    }
    if let Some(temperature) = options.temperature {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = options.top_p {
        body.insert("top_p".to_owned(), json!(top_p));
    }
    if let Some(top_k) = options.top_k {
        body.insert("top_k".to_owned(), json!(top_k));
    }
    if !options.stop_sequences.is_empty() {
        body.insert("stop_sequences".to_owned(), json!(options.stop_sequences));
    }
    if let Some(choice) = &options.tool_choice {
        let value = match choice {
            ToolChoice::Auto => json!({"type": "auto"}),
            ToolChoice::Any => json!({"type": "any"}),
            ToolChoice::Tool(name) => json!({"type": "tool", "name": name.as_str()}),
            ToolChoice::None => json!({"type": "none"}),
        };
        body.insert("tool_choice".to_owned(), value);
    }
    if let Some(cache) = options.cache_control {
        body.insert("cache_control".to_owned(), cache_control_value(cache));
    }
    if let Some(user_id) = &options.metadata_user_id {
        body.insert("metadata".to_owned(), json!({"user_id": user_id}));
    }
    if let Some(tier) = options.service_tier {
        body.insert(
            "service_tier".to_owned(),
            json!(match tier {
                ServiceTier::Auto => "auto",
                ServiceTier::StandardOnly => "standard_only",
            }),
        );
    }
    if let Some(speed) = options.speed {
        body.insert(
            "speed".to_owned(),
            json!(match speed {
                Speed::Standard => "standard",
                Speed::Fast => "fast",
            }),
        );
    }
    let output_config = output_config_value(options)?;
    if !output_config.is_empty() {
        body.insert("output_config".to_owned(), Value::Object(output_config));
    }
    Ok(())
}

/// The `thinking` object, refusing a budget the wire would refuse.
///
/// A budget outside `1024..max_tokens` is an error rather than a clamped value: a caller that asked to
/// think for 512 tokens and was given 1024 paid for a request it did not make.
fn thinking_value(thinking: Thinking, max_tokens: u32) -> Result<Value> {
    let at = || format!("options.{}.thinking.budget_tokens", MessagesOptions::ID);
    match thinking {
        Thinking::Disabled => Ok(json!({"type": "disabled"})),
        Thinking::Adaptive => Ok(json!({"type": "adaptive"})),
        Thinking::BetweenTools => Ok(json!({"type": "between_tools"})),
        Thinking::Enabled {
            budget_tokens,
            display,
        } => {
            if budget_tokens < MIN_THINKING_BUDGET {
                return Err(Error::invalid(format!(
                    "this wire's thinking budget starts at {MIN_THINKING_BUDGET} tokens"
                ))
                .at(at()));
            }
            if budget_tokens >= max_tokens {
                // Thinking tokens are part of the answer's ceiling, so a budget at it leaves no room
                // for the answer the budget was for.
                return Err(Error::invalid(format!(
                    "a thinking budget of {budget_tokens} does not fit under a max_tokens of \
                     {max_tokens}"
                ))
                .at(at()));
            }
            let mut object = Map::new();
            object.insert("type".to_owned(), json!("enabled"));
            object.insert("budget_tokens".to_owned(), json!(budget_tokens));
            if let Some(display) = display {
                object.insert(
                    "display".to_owned(),
                    json!(match display {
                        ThinkingDisplay::Summarized => "summarized",
                        ThinkingDisplay::Omitted => "omitted",
                    }),
                );
            }
            Ok(Value::Object(object))
        }
    }
}

/// The `cache_control` object: always ephemeral, with the TTL when the caller named one.
fn cache_control_value(cache: CacheControl) -> Value {
    let mut object = Map::new();
    object.insert("type".to_owned(), json!("ephemeral"));
    if let Some(ttl) = cache.ttl {
        object.insert(
            "ttl".to_owned(),
            json!(match ttl {
                CacheTtl::FiveMinutes => "5m",
                CacheTtl::OneHour => "1h",
            }),
        );
    }
    Value::Object(object)
}

/// The `output_config` object, with only the keys the caller set.
fn output_config_value(options: &MessagesOptions) -> Result<Map<String, Value>> {
    let mut output_config = Map::new();
    if let Some(effort) = options.effort {
        output_config.insert(
            "effort".to_owned(),
            json!(match effort {
                Effort::Low => "low",
                Effort::Medium => "medium",
                Effort::High => "high",
                Effort::Xhigh => "xhigh",
                Effort::Max => "max",
            }),
        );
    }
    if let Some(format) = &options.output_format {
        let OutputFormat::JsonSchema { schema } = format;
        if !schema.is_object() {
            return Err(
                Error::invalid("a response schema on this wire must be a JSON object").at(format!(
                    "options.{}.output_format.schema",
                    MessagesOptions::ID
                )),
            );
        }
        output_config.insert(
            "format".to_owned(),
            json!({"type": "json_schema", "schema": schema}),
        );
    }
    Ok(output_config)
}

/// The `messages` array, and what had to be left behind to build it.
fn conversation(messages: &[Message], vendor: &str) -> Result<(Vec<Value>, Vec<Warning>)> {
    let mut wire = Vec::with_capacity(messages.len());
    let mut warnings = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        match message.role {
            Role::System => {
                // The host's system prompt is a field of the request, not a turn in the transcript, so
                // a system message has nowhere to go. Hoisting it would change where it sits.
                return Err(Error::unsupported(
                    "system is a top-level field on this wire, not a message: send it as the \
                     request's instructions",
                )
                .at(format!("messages[{index}]")));
            }
            Role::User | Role::Assistant => {
                let blocks = blocks(message, index, vendor, &mut warnings)?;
                if !blocks.is_empty() {
                    let role = match message.role {
                        Role::Assistant => "assistant",
                        Role::User | Role::System | Role::Tool => "user",
                    };
                    wire.push(json!({"role": role, "content": blocks}));
                }
            }
            Role::Tool => wire.push(json!({
                "role": "user",
                "content": tool_results(message, index, vendor, &mut warnings)?,
            })),
        }
    }
    Ok((wire, warnings))
}

/// One message's content blocks, in part order.
///
/// A message whose only part was dropped is left out: an empty `content` array is a request the host
/// refuses, and a turn that carried nothing but unusable reasoning carried nothing to send.
fn blocks(
    message: &Message,
    index: usize,
    vendor: &str,
    warnings: &mut Vec<Warning>,
) -> Result<Vec<Value>> {
    let mut blocks = Vec::with_capacity(message.content.0.len());
    for (part_index, part) in message.content.0.iter().enumerate() {
        let at = format!("messages[{index}].content[{part_index}]");
        if let Some(block) = block(message.role, part, &at, vendor, warnings)? {
            blocks.push(block);
        }
    }
    Ok(blocks)
}

/// The blocks one tool turn becomes, all of them going into one message.
///
/// The host has no tool role: a result is a block in a *user* turn, and every result of one assistant
/// turn belongs to the same turn, which is why this is one message with N blocks rather than N
/// messages.
fn tool_results(
    message: &Message,
    index: usize,
    vendor: &str,
    warnings: &mut Vec<Warning>,
) -> Result<Vec<Value>> {
    let mut results = Vec::with_capacity(message.content.0.len());
    for (part_index, part) in message.content.0.iter().enumerate() {
        let at = format!("messages[{index}].content[{part_index}]");
        let Part::ToolResult { result } = part else {
            return Err(cannot_carry(part, &at));
        };
        let mut content = Vec::with_capacity(result.content.0.len());
        for (inner, part) in result.content.0.iter().enumerate() {
            let inside = format!("{at}.content[{inner}]");
            if let Some(block) = block(Role::User, part, &inside, vendor, warnings)? {
                content.push(block);
            }
        }
        let mut block = Map::new();
        block.insert("type".to_owned(), json!("tool_result"));
        block.insert("tool_use_id".to_owned(), json!(result.call_id));
        if !content.is_empty() {
            // Absent rather than empty when a tool answered nothing: the field is optional, and an
            // empty array is a claim about a result that does not exist.
            block.insert("content".to_owned(), Value::Array(content));
        }
        block.insert("is_error".to_owned(), json!(result.is_error));
        results.push(Value::Object(block));
    }
    Ok(results)
}

/// One part, as the block this wire carries it in, or `None` when it cannot be replayed.
fn block(
    role: Role,
    part: &Part,
    at: &str,
    vendor: &str,
    warnings: &mut Vec<Warning>,
) -> Result<Option<Value>> {
    let block = match part {
        Part::Text {
            text, citations, ..
        } => text_block(text, citations, at, vendor, warnings),
        // The wire has no field for a JSON value, and a serialised one is what a model reads: the
        // shape goes with the text rather than being flattened away.
        Part::Data { value, .. } => text_block(&value.to_string(), &[], at, vendor, warnings),
        Part::Image { source } if role == Role::User => image_block(source),
        Part::File { source, name } if role == Role::User => {
            document_block(source, name.as_deref(), at)?
        }
        Part::ToolCall { call } if role == Role::Assistant => tool_use(call, at)?,
        Part::Reasoning {
            text,
            signature,
            source,
            ..
        } if role == Role::Assistant => {
            if let Some(source) = source.as_deref()
                && source != vendor
            {
                // A signature is the vendor's own opaque blob. Sending another vendor's blob as this
                // host's thinking signature would replay a trace this host never issued.
                warnings.push(Warning {
                    field: Field::Messages,
                    code: "reasoning_not_replayable".to_owned(),
                    message: format!(
                        "{at} carries reasoning from {source:?}, not {vendor:?}, so it was not \
                         replayed"
                    ),
                });
                return Ok(None);
            }
            match signature.as_deref() {
                // A block with no prose and a signature is a redacted trace: the wire has a shape for it,
                // and replaying its data as a thinking signature would be a block about a thought nobody
                // had.
                Some("") => {
                    warnings.push(Warning {
                        field: Field::Messages,
                        code: "reasoning_not_replayable".to_owned(),
                        message: format!(
                            "{at} carries reasoning with an empty signature, so it was not replayed"
                        ),
                    });
                    return Ok(None);
                }
                Some(signature) if text.is_empty() => {
                    json!({"type": "redacted_thinking", "data": signature})
                }
                Some(signature) => json!({
                    "type": "thinking",
                    "thinking": text,
                    "signature": signature,
                }),
                None => {
                    // Without its signature a trace is a fragment the host refuses, so it is dropped and
                    // reported rather than sent and rejected. An empty signature is no signature.
                    warnings.push(Warning {
                        field: Field::Messages,
                        code: "reasoning_not_replayable".to_owned(),
                        message: format!(
                            "{at} carries reasoning with no signature, so it was not replayed"
                        ),
                    });
                    return Ok(None);
                }
            }
        }
        other => return Err(cannot_carry(other, at)),
    };
    Ok(Some(block))
}

/// One text block, with the citations this wire can replay.
///
/// A citation whose source names another vendor, or that lacks a field this wire requires, is
/// skipped and counted rather than fabricated; one warning per part carries the count. The answer-side
/// `span` and transcription `transcript` have no field here and are silently omitted.
fn text_block(
    text: &str,
    citations: &[Citation],
    at: &str,
    vendor: &str,
    warnings: &mut Vec<Warning>,
) -> Value {
    let mut block = Map::new();
    block.insert("type".to_owned(), json!("text"));
    block.insert("text".to_owned(), json!(text));
    let mut replayed = Vec::with_capacity(citations.len());
    let mut skipped = 0usize;
    for citation in citations {
        match replay_citation(citation, vendor) {
            Some(value) => replayed.push(value),
            None => skipped += 1,
        }
    }
    if !replayed.is_empty() {
        block.insert("citations".to_owned(), Value::Array(replayed));
    }
    if skipped > 0 {
        warnings.push(Warning {
            field: Field::Messages,
            code: "citations_not_replayable".to_owned(),
            message: format!(
                "{at} skipped {skipped} of {} citation(s) that this wire cannot replay",
                citations.len()
            ),
        });
    }
    Value::Object(block)
}

/// One citation in the shape this wire reads back, or `None` when it cannot be replayed.
fn replay_citation(citation: &Citation, vendor: &str) -> Option<Value> {
    if let Some(source) = citation.source.as_deref()
        && source != vendor
    {
        return None;
    }
    match &citation.location {
        // The whole object was kept precisely so a same-vendor replay could send it back unchanged.
        CitationLocation::Unknown { raw, .. } => Some(raw.clone()),
        CitationLocation::DocumentChars {
            document_index,
            document_title,
            file_id,
            start_char_index,
            end_char_index,
        } => {
            let cited_text = citation.cited_text.as_deref()?;
            let mut block = Map::new();
            block.insert("type".to_owned(), json!("char_location"));
            block.insert("cited_text".to_owned(), json!(cited_text));
            block.insert("document_index".to_owned(), json!(document_index));
            if let Some(title) = document_title {
                block.insert("document_title".to_owned(), json!(title));
            }
            if let Some(file_id) = file_id {
                block.insert("file_id".to_owned(), json!(file_id));
            }
            block.insert("start_char_index".to_owned(), json!(start_char_index));
            block.insert("end_char_index".to_owned(), json!(end_char_index));
            Some(Value::Object(block))
        }
        CitationLocation::DocumentPages {
            document_index,
            document_title,
            file_id,
            start_page_number,
            end_page_number,
        } => {
            let cited_text = citation.cited_text.as_deref()?;
            let mut block = Map::new();
            block.insert("type".to_owned(), json!("page_location"));
            block.insert("cited_text".to_owned(), json!(cited_text));
            block.insert("document_index".to_owned(), json!(document_index));
            if let Some(title) = document_title {
                block.insert("document_title".to_owned(), json!(title));
            }
            if let Some(file_id) = file_id {
                block.insert("file_id".to_owned(), json!(file_id));
            }
            block.insert("start_page_number".to_owned(), json!(start_page_number));
            block.insert("end_page_number".to_owned(), json!(end_page_number));
            Some(Value::Object(block))
        }
        CitationLocation::Url {
            url,
            title,
            encrypted_index,
        } => {
            let cited_text = citation.cited_text.as_deref()?;
            let encrypted_index = encrypted_index.as_deref()?;
            let mut block = Map::new();
            block.insert("type".to_owned(), json!("web_search_result_location"));
            block.insert("cited_text".to_owned(), json!(cited_text));
            block.insert("url".to_owned(), json!(url));
            if let Some(title) = title {
                block.insert("title".to_owned(), json!(title));
            }
            block.insert("encrypted_index".to_owned(), json!(encrypted_index));
            Some(Value::Object(block))
        }
    }
}

/// One image block.
fn image_block(source: &MediaSource) -> Value {
    match source {
        MediaSource::Inline { media_type, bytes } => json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": base64::engine::general_purpose::STANDARD.encode(bytes),
            },
        }),
        // The URL source carries no media type: the host fetches the bytes and reads the type from
        // the answer, so a caller's guess about it has no field to go in.
        MediaSource::Url { url, .. } => json!({
            "type": "image",
            "source": {"type": "url", "url": url},
        }),
    }
}

/// One document block: a pdf or plain text, inline or by URL.
fn document_block(source: &MediaSource, name: Option<&str>, at: &str) -> Result<Value> {
    let media_type = source.media_type();
    let document_source = match source {
        MediaSource::Inline { bytes, .. } if media_type == "application/pdf" => json!({
            "type": "base64",
            "media_type": "application/pdf",
            "data": base64::engine::general_purpose::STANDARD.encode(bytes),
        }),
        MediaSource::Inline { bytes, .. } if media_type == "text/plain" => {
            // The wire's plain-text source is the text itself, not bytes: a document that does not
            // decode has no spelling here rather than a lossy one.
            let text = std::str::from_utf8(bytes).map_err(|_| {
                Error::new(
                    ErrorKind::Unusable,
                    "a plain-text document is not UTF-8, and this wire's text source is a string",
                )
                .at(at)
            })?;
            json!({"type": "text", "media_type": "text/plain", "data": text})
        }
        MediaSource::Url { url, .. } if media_type == "application/pdf" => {
            json!({"type": "url", "url": url})
        }
        MediaSource::Url { .. } if media_type == "text/plain" => {
            return Err(Error::unsupported(
                "this wire's URL document source is a PDF source: send plain text inline",
            )
            .at(at));
        }
        _ => {
            return Err(Error::unsupported(format!(
                "this wire carries a document as a pdf or as plain text, not as {media_type:?}"
            ))
            .at(at));
        }
    };
    let mut block = Map::new();
    block.insert("type".to_owned(), json!("document"));
    block.insert("source".to_owned(), document_source);
    if let Some(name) = name {
        // The wire's own display field, so a human reading the transcript sees the file's name.
        block.insert("title".to_owned(), json!(name));
    }
    Ok(Value::Object(block))
}

/// One tool call, as this wire spells it.
fn tool_use(call: &ToolCall, at: &str) -> Result<Value> {
    // This wire takes `input` as a JSON object where the chat surface takes a string: sending the raw
    // text would quote the object, and the model would read one argument instead of five.
    let input: Value = serde_json::from_str(call.arguments.raw()).map_err(|error| {
        Error::new(
            ErrorKind::Unusable,
            format!("a tool call's arguments are not JSON: {error}"),
        )
        .at(at)
    })?;
    Ok(json!({
        "type": "tool_use",
        "id": call.id,
        "name": call.name.as_str(),
        "input": input,
    }))
}

/// A part this wire cannot carry, refused where it was written.
fn cannot_carry(part: &Part, at: &str) -> Error {
    Error::unsupported(format!(
        "the messages wire has no field for a {:?} part here",
        part.kind()
    ))
    .at(at)
}
