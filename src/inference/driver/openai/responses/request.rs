//! A [`ModelRequest`] and a [`Config`], turned into the body `POST /responses` takes.
//!
//! Two rules decide everything here. **Nothing is sent that the caller did not ask for**, except what
//! the driver needs to be able to read its own answer back — the encrypted reasoning a `store: false`
//! call has to carry. And **nothing is dropped silently**: a part the wire cannot hold is an error
//! naming its coordinate, and a part that can only be partly carried produces a [`Warning`].

use serde_json::{Map, Value, json};

use super::input;
use super::options::{
    Include, PromptCacheMode, PromptCacheTtl, ReasoningEffort, ReasoningMode, ReasoningSummary,
    ResponseFormat, ResponsesOptions, ServiceTier, ToolChoice, Truncation, Verbosity,
};
use crate::error::{Error, Result};
use crate::inference::driver::openai::config::Config;
use crate::inference::{ModelRef, ModelRequest, ProviderOptions, Warning};
use crate::message::ToolDefinition;

/// A body ready to send, with everything the caller should be told about what it left behind.
#[derive(Debug)]
pub(crate) struct Prepared {
    /// The JSON body.
    pub body: Value,
    /// The model reference the call resolved to, for the answer to fall back on.
    pub model: ModelRef,
    /// Adjustments the request could not honour in full.
    pub warnings: Vec<Warning>,
}

/// The body a bench needs, without the transport.
#[doc(hidden)]
#[must_use]
pub fn responses_body_for_bench(model: &ModelRef, request: &ModelRequest) -> Value {
    let config = crate::inference::driver::openai::config::Config::new(
        crate::inference::driver::Auth::Bearer("bench".to_owned()),
        Default::default(),
    );
    build(model, request, &config, false)
        .map(|prepared| prepared.body)
        .unwrap_or(Value::Null)
}

/// Build the body for one call.
///
/// `streaming` sets `stream: true`; the absent spelling is the wire's default and is what a whole
/// answer sends, so a caller who is not streaming does not ask for a stream it will not read.
pub(crate) fn build(
    model: &ModelRef,
    request: &ModelRequest,
    config: &Config,
    streaming: bool,
) -> Result<Prepared> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    if request.messages.is_empty() {
        return Err(Error::invalid("a request needs at least one message").at("messages"));
    }
    let options = request.options.get::<ResponsesOptions>();
    let (items, warnings) = input::items(&request.messages)?;

    let mut body = Map::new();
    body.insert("model".to_owned(), json!(model.name()));
    body.insert("input".to_owned(), Value::Array(items));

    if let Some(instructions) = &request.instructions {
        // The wire takes a prefix as one string. Text is carried as prose and data as its JSON
        // text; anything richer belongs in the conversation, and a dropped image would be a silent
        // change to what the model was told.
        let mut text = String::new();
        for part in &instructions.0 {
            match part {
                crate::message::Part::Text { text: fragment } => text.push_str(fragment),
                crate::message::Part::Data { value, .. } => text.push_str(&value.to_string()),
                other => {
                    return Err(Error::unsupported(format!(
                        "instructions on this surface are prose, not a {:?} part",
                        other.kind()
                    ))
                    .at("instructions"));
                }
            }
        }
        if !text.is_empty() {
            body.insert("instructions".to_owned(), json!(text));
        }
    }

    if let Some(max) = request.max_output_tokens {
        body.insert("max_output_tokens".to_owned(), json!(max));
    }

    let tools: Vec<Value> = request
        .tools
        .iter()
        .enumerate()
        .map(|(index, definition)| {
            function_tool(definition).map_err(|error| locate_tool(error, index))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut include: Vec<Include> = options.map(|o| o.include.clone()).unwrap_or_default();
    let store = options.and_then(|o| o.store).unwrap_or(false);

    if let Some(options) = options {
        validate_options(options, &request.tools)?;
        refuse_hosted_tool_options(options)?;
        apply(&mut body, options)?;
        if options.top_logprobs.is_some() && !include.contains(&Include::MessageOutputTextLogprobs)
        {
            // A count of log probabilities nobody asked the server to keep is a knob that does
            // nothing; the include is what makes it mean something.
            include.push(Include::MessageOutputTextLogprobs);
        }
    }

    if !store && !include.contains(&Include::ReasoningEncryptedContent) {
        // Without a stored response the server keeps nothing, so the only way a reasoning part
        // survives into the next call is the encrypted blob it hands back with this one.
        include.push(Include::ReasoningEncryptedContent);
    }

    body.insert("store".to_owned(), json!(store));
    if streaming {
        body.insert("stream".to_owned(), json!(true));
    }
    if !include.is_empty() {
        body.insert(
            "include".to_owned(),
            Value::Array(
                include
                    .iter()
                    .map(|include| json!(wire_include(*include)))
                    .collect(),
            ),
        );
    }
    if !tools.is_empty() {
        // Absent rather than `[]`: an empty array is a request the provider may read as "no tools
        // allowed" rather than "the caller said nothing about tools".
        body.insert("tools".to_owned(), Value::Array(tools));
    }

    Ok(Prepared {
        body: Value::Object(body),
        model: model.clone(),
        warnings,
    })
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

/// One function definition, in the flat shape this surface uses.
fn function_tool(definition: &ToolDefinition) -> Result<Value> {
    definition.validate()?;
    let mut tool = Map::new();
    tool.insert("type".to_owned(), json!("function"));
    tool.insert("name".to_owned(), json!(definition.name.as_str()));
    tool.insert("description".to_owned(), json!(definition.description));
    tool.insert("parameters".to_owned(), definition.input_schema.clone());
    Ok(Value::Object(tool))
}

/// Refuse option values the wire would reject before any request is spent.
fn validate_options(options: &ResponsesOptions, tools: &[ToolDefinition]) -> Result<()> {
    let path = |field: &str| format!("options.{}.{field}", ResponsesOptions::ID);
    if let Some(temperature) = options.temperature
        && (!temperature.is_finite() || !(0.0..=2.0).contains(&temperature))
    {
        return Err(
            Error::invalid("temperature must be a finite number between 0 and 2")
                .at(path("temperature")),
        );
    }
    if let Some(top_p) = options.top_p
        && (!top_p.is_finite() || !(0.0..=1.0).contains(&top_p))
    {
        return Err(
            Error::invalid("top_p must be a finite number between 0 and 1").at(path("top_p")),
        );
    }
    if let Some(count) = options.top_logprobs
        && count > 20
    {
        return Err(
            Error::invalid("top_logprobs must be between 0 and 20").at(path("top_logprobs"))
        );
    }
    if let Some(ToolChoice::Named(name)) = &options.tool_choice
        && !tools.iter().any(|tool| &tool.name == name)
    {
        return Err(Error::invalid(format!(
            "tool_choice names {name:?}, which this request does not offer"
        ))
        .at(path("tool_choice")));
    }
    Ok(())
}

/// Refuse hosted tool requests and their includes before anything is sent.
///
/// This driver's answer mapping refuses the `web_search_call` and `file_search_call` items those
/// tools produce, so a call that asked for one would spend the caller's money and then fail to read
/// its own answer. The refusal happens while the body is built, before any network call.
fn refuse_hosted_tool_options(options: &ResponsesOptions) -> Result<()> {
    if !options.hosted_tools.is_empty() {
        return Err(Error::unsupported(
            "this driver does not read hosted tool call output, so hosted_tools cannot be requested",
        )
        .at("hosted_tools"));
    }
    if options.include.iter().any(|include| {
        matches!(
            include,
            Include::FileSearchCallResults
                | Include::WebSearchCallResults
                | Include::WebSearchCallActionSources
        )
    }) {
        return Err(Error::unsupported(
            "this driver does not read hosted tool call output, so a hosted call include cannot be requested",
        )
        .at("include"));
    }
    Ok(())
}

/// Everything a caller set, in the words this surface uses.
fn apply(body: &mut Map<String, Value>, options: &ResponsesOptions) -> Result<()> {
    if let Some(temperature) = options.temperature {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = options.top_p {
        body.insert("top_p".to_owned(), json!(top_p));
    }
    if let Some(count) = options.top_logprobs {
        body.insert("top_logprobs".to_owned(), json!(count));
    }
    if let Some(choice) = &options.tool_choice {
        let value = match choice {
            ToolChoice::Auto => json!("auto"),
            ToolChoice::None => json!("none"),
            ToolChoice::Required => json!("required"),
            ToolChoice::Named(name) => json!({"type": "function", "name": name.as_str()}),
        };
        body.insert("tool_choice".to_owned(), value);
    }
    if let Some(parallel) = options.parallel_tool_calls {
        body.insert("parallel_tool_calls".to_owned(), json!(parallel));
    }
    if let Some(max) = options.max_tool_calls {
        body.insert("max_tool_calls".to_owned(), json!(max));
    }

    let reasoning = reasoning_object(options);
    if !reasoning.is_empty() {
        body.insert("reasoning".to_owned(), Value::Object(reasoning));
    }

    let text = text_object(options);
    if !text.is_empty() {
        body.insert("text".to_owned(), Value::Object(text));
    }

    if let Some(truncation) = options.truncation {
        body.insert(
            "truncation".to_owned(),
            json!(match truncation {
                Truncation::Auto => "auto",
                Truncation::Disabled => "disabled",
            }),
        );
    }
    if let Some(tier) = options.service_tier {
        body.insert(
            "service_tier".to_owned(),
            json!(match tier {
                ServiceTier::Auto => "auto",
                ServiceTier::Default => "default",
                ServiceTier::Flex => "flex",
                ServiceTier::Priority => "priority",
            }),
        );
    }
    if let Some(key) = &options.prompt_cache_key {
        body.insert("prompt_cache_key".to_owned(), json!(key));
    }
    let cache = prompt_cache_object(options);
    if !cache.is_empty() {
        body.insert("prompt_cache_options".to_owned(), Value::Object(cache));
    }
    if let Some(identifier) = &options.safety_identifier {
        body.insert("safety_identifier".to_owned(), json!(identifier));
    }
    if !options.metadata.is_empty() {
        body.insert("metadata".to_owned(), json!(options.metadata));
    }
    if let Some(prompt) = &options.prompt {
        let mut object = Map::new();
        object.insert("id".to_owned(), json!(prompt.id));
        if let Some(version) = &prompt.version {
            object.insert("version".to_owned(), json!(version));
        }
        if !prompt.variables.is_empty() {
            object.insert("variables".to_owned(), json!(prompt.variables));
        }
        body.insert("prompt".to_owned(), Value::Object(object));
    }
    Ok(())
}

/// The `reasoning` object, with only the keys the caller set.
fn reasoning_object(options: &ResponsesOptions) -> Map<String, Value> {
    let mut reasoning = Map::new();
    if let Some(effort) = options.reasoning_effort {
        reasoning.insert(
            "effort".to_owned(),
            json!(match effort {
                ReasoningEffort::None => "none",
                ReasoningEffort::Minimal => "minimal",
                ReasoningEffort::Low => "low",
                ReasoningEffort::Medium => "medium",
                ReasoningEffort::High => "high",
                ReasoningEffort::Xhigh => "xhigh",
                ReasoningEffort::Max => "max",
            }),
        );
    }
    if let Some(summary) = options.reasoning_summary {
        reasoning.insert(
            "summary".to_owned(),
            json!(match summary {
                ReasoningSummary::Auto => "auto",
                ReasoningSummary::Concise => "concise",
                ReasoningSummary::Detailed => "detailed",
            }),
        );
    }
    if let Some(mode) = options.reasoning_mode {
        reasoning.insert(
            "mode".to_owned(),
            json!(match mode {
                ReasoningMode::Standard => "standard",
                ReasoningMode::Pro => "pro",
            }),
        );
    }
    reasoning
}

/// The `text` object: the shape of the answer, and how long it may be.
fn text_object(options: &ResponsesOptions) -> Map<String, Value> {
    let mut text = Map::new();
    if let Some(format) = &options.response_format {
        let value = match format {
            ResponseFormat::Text => json!({"type": "text"}),
            ResponseFormat::JsonObject => json!({"type": "json_object"}),
            ResponseFormat::JsonSchema {
                name,
                description,
                schema,
                strict,
            } => {
                let mut object = Map::new();
                object.insert("type".to_owned(), json!("json_schema"));
                object.insert("name".to_owned(), json!(name));
                object.insert("schema".to_owned(), schema.clone());
                if let Some(description) = description {
                    object.insert("description".to_owned(), json!(description));
                }
                if let Some(strict) = strict {
                    object.insert("strict".to_owned(), json!(strict));
                }
                Value::Object(object)
            }
        };
        text.insert("format".to_owned(), value);
    }
    if let Some(verbosity) = options.verbosity {
        text.insert(
            "verbosity".to_owned(),
            json!(match verbosity {
                Verbosity::Low => "low",
                Verbosity::Medium => "medium",
                Verbosity::High => "high",
            }),
        );
    }
    text
}

/// The cache object, which the wire keeps smaller than the options that build it.
fn prompt_cache_object(options: &ResponsesOptions) -> Map<String, Value> {
    let mut cache = Map::new();
    if let Some(ttl) = options.prompt_cache_ttl {
        cache.insert(
            "ttl".to_owned(),
            json!(match ttl {
                PromptCacheTtl::ThirtyMinutes => "30m",
            }),
        );
    }
    if let Some(mode) = options.prompt_cache_mode {
        cache.insert(
            "mode".to_owned(),
            json!(match mode {
                PromptCacheMode::Implicit => "implicit",
                PromptCacheMode::Explicit => "explicit",
            }),
        );
    }
    cache
}

/// The wire spelling of an include, which is a dotted path rather than a word.
const fn wire_include(include: Include) -> &'static str {
    match include {
        Include::FileSearchCallResults => "file_search_call.results",
        Include::WebSearchCallResults => "web_search_call.results",
        Include::WebSearchCallActionSources => "web_search_call.action.sources",
        Include::MessageInputImageImageUrl => "message.input_image.image_url",
        Include::ComputerCallOutputImageUrl => "computer_call_output.output.image_url",
        Include::CodeInterpreterCallOutputs => "code_interpreter_call.outputs",
        Include::ReasoningEncryptedContent => "reasoning.encrypted_content",
        Include::MessageOutputTextLogprobs => "message.output_text.logprobs",
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use std::sync::Arc;

    use super::*;
    use crate::inference::driver::openai::responses::options::{HostedTool, SearchContextSize};
    use crate::message::{Content, Message, Part, ToolArguments, ToolCall, ToolName};

    fn config() -> Config {
        Config::new(
            crate::inference::driver::Auth::Bearer("k".to_owned()),
            Default::default(),
        )
    }

    fn model() -> ModelRef {
        ModelRef::new("openai/gpt-5").unwrap()
    }

    fn request(messages: Vec<Message>) -> ModelRequest {
        ModelRequest {
            messages: Arc::from(messages),
            ..ModelRequest::default()
        }
    }

    fn with(options: ResponsesOptions) -> ModelRequest {
        let mut request = request(vec![Message::user("hi")]);
        request.options.insert(options);
        request
    }

    fn body(request: &ModelRequest) -> Value {
        build(&model(), request, &config(), false).unwrap().body
    }

    #[test]
    fn a_message_becomes_one_input_text_item() {
        // The input side is always `input_text`; `output_text` names the same shape on the way back and
        // is the mistake a caller migrating from another wire makes first.
        let body = body(&request(vec![Message::user("hi")]));
        assert_eq!(body["input"][0]["role"], "user");
        assert_eq!(body["input"][0]["content"][0]["type"], "input_text");
        assert_eq!(body["input"][0]["content"][0]["text"], "hi");
    }

    #[test]
    fn an_assistant_turn_is_replayed_as_input_text_not_output_text() {
        let body = body(&request(vec![
            Message::user("hi"),
            Message::assistant("hello"),
        ]));
        assert_eq!(body["input"][1]["role"], "assistant");
        assert_eq!(body["input"][1]["content"][0]["type"], "input_text");
    }

    #[test]
    fn an_instructions_field_is_not_a_system_message() {
        let mut request = request(vec![Message::user("hi")]);
        request.instructions = Some(Arc::new(Content::text("be terse")));
        let body = body(&request);
        assert_eq!(body["instructions"], "be terse");
        assert_eq!(body["input"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn a_tool_call_and_its_result_are_top_level_items() {
        let call = ToolCall {
            id: "call_1".to_owned(),
            name: ToolName::new("read").unwrap(),
            arguments: ToolArguments::new(r#"{"path":"a"}"#).unwrap(),
        };
        let body = body(&request(vec![
            Message::user("read it"),
            Message {
                role: crate::message::Role::Assistant,
                content: Content::new([Part::ToolCall { call }]),
                metadata: None,
            },
            Message {
                role: crate::message::Role::Tool,
                content: Content::new([Part::ToolResult {
                    result: crate::message::ToolResult::ok("call_1", Content::text("done")),
                }]),
                metadata: None,
            },
        ]));
        let items = body["input"].as_array().unwrap();
        assert_eq!(items[1]["type"], "function_call");
        assert_eq!(items[1]["call_id"], "call_1");
        assert_eq!(items[1]["name"], "read");
        assert_eq!(items[1]["arguments"], r#"{"path":"a"}"#);
        assert_eq!(items[2]["type"], "function_call_output");
        assert_eq!(items[2]["call_id"], "call_1");
        assert_eq!(items[2]["output"], "done");
    }

    #[test]
    fn a_tool_message_with_two_results_becomes_two_output_items() {
        let body = body(&request(vec![
            Message::user("read both"),
            Message {
                role: crate::message::Role::Assistant,
                content: Content::new([
                    Part::ToolCall {
                        call: ToolCall {
                            id: "call_1".to_owned(),
                            name: ToolName::new("read").unwrap(),
                            arguments: ToolArguments::empty(),
                        },
                    },
                    Part::ToolCall {
                        call: ToolCall {
                            id: "call_2".to_owned(),
                            name: ToolName::new("read").unwrap(),
                            arguments: ToolArguments::empty(),
                        },
                    },
                ]),
                metadata: None,
            },
            Message {
                role: crate::message::Role::Tool,
                content: Content::new([
                    Part::ToolResult {
                        result: crate::message::ToolResult::ok("call_1", Content::text("a")),
                    },
                    Part::ToolResult {
                        result: crate::message::ToolResult::ok("call_2", Content::text("b")),
                    },
                ]),
                metadata: None,
            },
        ]));
        let items = body["input"].as_array().unwrap();
        // The assistant turn carried no prose, so it produced no role item: two calls and two results
        // are four items beside the user message.
        assert_eq!(items.len(), 5);
        assert_eq!(items[1]["call_id"], "call_1");
        assert_eq!(items[2]["call_id"], "call_2");
        assert_eq!(items[3]["call_id"], "call_1");
        assert_eq!(items[4]["call_id"], "call_2");
    }

    #[test]
    fn a_reasoning_part_without_encrypted_content_is_dropped_and_warned_about() {
        // Sending half of an item is a 400; dropping it silently would lose something the caller
        // stored on purpose, so it is dropped out loud.
        let prepared = build(
            &model(),
            &request(vec![
                Message::user("hi"),
                Message {
                    role: crate::message::Role::Assistant,
                    content: Content::new([Part::Reasoning {
                        text: "thinking".to_owned(),
                        signature: None,
                        id: Some("rs_1".to_owned()),
                        source: None,
                    }]),
                    metadata: None,
                },
            ]),
            &config(),
            false,
        )
        .unwrap();
        assert_eq!(prepared.warnings.len(), 1);
        assert_eq!(prepared.warnings[0].code, "reasoning_not_replayable");
        assert_eq!(prepared.body["input"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn a_reasoning_part_with_both_halves_is_replayed_verbatim() {
        let body = body(&request(vec![Message {
            role: crate::message::Role::Assistant,
            content: Content::new([Part::Reasoning {
                text: "thinking".to_owned(),
                signature: Some("gAAA".to_owned()),
                id: Some("rs_1".to_owned()),
                source: Some("openai".to_owned()),
            }]),
            metadata: None,
        }]));
        assert_eq!(body["input"][0]["type"], "reasoning");
        assert_eq!(body["input"][0]["encrypted_content"], "gAAA");
        assert_eq!(body["input"][0]["summary"][0]["text"], "thinking");
    }

    #[test]
    fn a_tool_definition_is_flat_because_this_wire_has_no_function_wrapper() {
        let mut request = request(vec![Message::user("hi")]);
        request.tools = Arc::from(vec![ToolDefinition {
            name: ToolName::new("read").unwrap(),
            description: "read a file".to_owned(),
            input_schema: json!({"type": "object"}),
        }]);
        let body = body(&request);
        let tool = &body["tools"][0];
        assert_eq!(tool["type"], "function");
        assert_eq!(tool["name"], "read");
        assert!(tool["function"].is_null(), "no nesting: {tool}");
        assert_eq!(tool["parameters"]["type"], "object");
    }

    #[test]
    fn an_empty_tool_list_is_absent_rather_than_an_empty_array() {
        assert!(body(&request(vec![Message::user("hi")]))["tools"].is_null());
    }

    #[test]
    fn store_is_false_and_encrypted_reasoning_is_requested_because_nothing_is_kept() {
        let body = body(&request(vec![Message::user("hi")]));
        assert_eq!(body["store"], false);
        assert_eq!(body["include"][0], "reasoning.encrypted_content");
    }

    #[test]
    fn a_stored_call_does_not_ask_for_the_encrypted_copy() {
        let body = body(&with(ResponsesOptions {
            store: Some(true),
            ..ResponsesOptions::default()
        }));
        assert_eq!(body["store"], true);
        assert!(body["include"].is_null(), "{body}");
    }

    #[test]
    fn an_unset_option_is_absent_rather_than_null() {
        // "send null" and "say nothing" are different requests on this wire, and only one of them is
        // what the caller who set nothing meant.
        let body = body(&with(ResponsesOptions::default()));
        for absent in ["temperature", "top_p", "text", "reasoning", "truncation"] {
            assert!(body[absent].is_null(), "{absent} was sent: {body}");
        }
    }

    #[test]
    fn a_logprob_count_asks_for_the_logprobs_too() {
        let body = body(&with(ResponsesOptions {
            top_logprobs: Some(3),
            ..ResponsesOptions::default()
        }));
        let include = body["include"].as_array().unwrap();
        assert!(include.iter().any(|i| i == "message.output_text.logprobs"));
        assert!(include.iter().any(|i| i == "reasoning.encrypted_content"));
    }

    #[test]
    fn a_reasoning_effort_and_a_verbosity_land_in_their_own_objects() {
        let body = body(&with(ResponsesOptions {
            reasoning_effort: Some(ReasoningEffort::Xhigh),
            reasoning_summary: Some(ReasoningSummary::Concise),
            verbosity: Some(Verbosity::Low),
            ..ResponsesOptions::default()
        }));
        assert_eq!(body["reasoning"]["effort"], "xhigh");
        assert_eq!(body["reasoning"]["summary"], "concise");
        assert_eq!(body["text"]["verbosity"], "low");
    }

    #[test]
    fn a_named_tool_choice_is_an_object_and_the_rest_are_words() {
        let mut named_request = with(ResponsesOptions {
            tool_choice: Some(ToolChoice::Named(ToolName::new("read").unwrap())),
            ..ResponsesOptions::default()
        });
        named_request.tools = Arc::from(vec![ToolDefinition {
            name: ToolName::new("read").unwrap(),
            description: "read".to_owned(),
            input_schema: json!({"type": "object"}),
        }]);
        let named = body(&named_request);
        assert_eq!(named["tool_choice"]["type"], "function");
        assert_eq!(named["tool_choice"]["name"], "read");

        for (choice, word) in [
            (ToolChoice::Auto, "auto"),
            (ToolChoice::None, "none"),
            (ToolChoice::Required, "required"),
        ] {
            let body = body(&with(ResponsesOptions {
                tool_choice: Some(choice),
                ..ResponsesOptions::default()
            }));
            assert_eq!(body["tool_choice"], word);
        }
    }

    #[test]
    fn a_json_schema_format_carries_the_schema_it_was_given() {
        let body = body(&with(ResponsesOptions {
            response_format: Some(ResponseFormat::JsonSchema {
                name: "answer".to_owned(),
                description: None,
                schema: json!({"type": "object"}),
                strict: Some(true),
            }),
            ..ResponsesOptions::default()
        }));
        assert_eq!(body["text"]["format"]["type"], "json_schema");
        assert_eq!(body["text"]["format"]["name"], "answer");
        assert_eq!(body["text"]["format"]["schema"]["type"], "object");
        assert_eq!(body["text"]["format"]["strict"], true);
    }

    #[test]
    fn a_hosted_tool_is_refused_before_any_request_is_sent() {
        for streaming in [false, true] {
            for tool in [
                HostedTool::WebSearch {
                    allowed_domains: vec!["example.com".to_owned()],
                    context_size: Some(SearchContextSize::Low),
                },
                HostedTool::FileSearch {
                    vector_store_ids: vec!["vs_1".to_owned()],
                    max_num_results: Some(3),
                },
            ] {
                let error = build(
                    &model(),
                    &with(ResponsesOptions {
                        hosted_tools: vec![tool],
                        ..ResponsesOptions::default()
                    }),
                    &config(),
                    streaming,
                )
                .unwrap_err();
                assert_eq!(error.kind, crate::ErrorKind::Unsupported, "{error:?}");
                assert_eq!(error.field.as_deref(), Some("hosted_tools"), "{error:?}");
            }
        }
    }

    #[test]
    fn a_hosted_call_include_is_refused_before_any_request_is_sent() {
        for streaming in [false, true] {
            for include in [
                Include::FileSearchCallResults,
                Include::WebSearchCallResults,
                Include::WebSearchCallActionSources,
            ] {
                let error = build(
                    &model(),
                    &with(ResponsesOptions {
                        include: vec![include],
                        ..ResponsesOptions::default()
                    }),
                    &config(),
                    streaming,
                )
                .unwrap_err();
                assert_eq!(error.kind, crate::ErrorKind::Unsupported, "{error:?}");
                assert_eq!(error.field.as_deref(), Some("include"), "{error:?}");
            }
        }
    }

    #[test]
    fn a_model_naming_another_vendor_is_refused_by_field() {
        let wrong = ModelRef::new("anthropic/claude").unwrap();
        let error = build(
            &wrong,
            &request(vec![Message::user("hi")]),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("model"));
    }

    #[test]
    fn the_model_argument_is_the_one_the_body_names() {
        let model = ModelRef::new("openai/gpt-5-mini").unwrap();
        let prepared = build(
            &model,
            &request(vec![Message::user("hi")]),
            &config(),
            false,
        )
        .unwrap();
        assert_eq!(prepared.body["model"], "gpt-5-mini");
        assert_eq!(
            prepared.model.as_str(),
            "openai/gpt-5-mini",
            "the driver records the reference the answer falls back on"
        );
    }

    #[test]
    fn an_image_part_is_refused_by_its_coordinate() {
        // Not supported yet rather than silently flattened: a model told it received text when it was
        // sent a picture is worse than a caller who has to wait for the next version.
        let error = build(
            &model(),
            &request(vec![Message {
                role: crate::message::Role::User,
                content: Content::new([Part::Image {
                    source: crate::message::MediaSource::Url {
                        media_type: "image/png".to_owned(),
                        url: "https://example.com/a.png".to_owned(),
                    },
                }]),
                metadata: None,
            }]),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Unsupported);
        assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
    }

    #[test]
    fn a_prompt_template_carries_its_variables_as_values() {
        let mut variables = std::collections::BTreeMap::new();
        variables.insert("tone".to_owned(), json!("calm"));
        variables.insert("count".to_owned(), json!(3));
        let body = body(&with(ResponsesOptions {
            prompt: Some(super::super::options::PromptTemplate {
                id: "pmpt_1".to_owned(),
                version: Some("3".to_owned()),
                variables,
            }),
            ..ResponsesOptions::default()
        }));
        assert_eq!(body["prompt"]["id"], "pmpt_1");
        assert_eq!(body["prompt"]["version"], "3");
        assert_eq!(body["prompt"]["variables"]["count"], 3);
    }

    #[test]
    fn options_this_driver_does_not_understand_never_reach_it_here() {
        // `Provider` refuses them by name before dispatch; this is the assertion that the request
        // builder does not quietly look at a bag it was not given a type for.
        let body = body(&request(vec![Message::user("hi")]));
        assert!(body["options"].is_null());
        let prepared = build(
            &model(),
            &request(vec![Message::user("hi")]),
            &config(),
            false,
        )
        .unwrap();
        assert!(prepared.warnings.is_empty());
    }

    #[test]
    fn a_data_part_is_carried_as_its_json_text() {
        let body = body(&request(vec![Message {
            role: crate::message::Role::User,
            content: Content::new([Part::Data {
                media_type: None,
                value: json!({"a": 1}),
            }]),
            metadata: None,
        }]));
        assert_eq!(body["input"][0]["content"][0]["text"], r#"{"a":1}"#);
    }

    #[test]
    fn an_assistant_replay_keeps_its_parts_in_order() {
        let call = ToolCall {
            id: "call_1".to_owned(),
            name: ToolName::new("read").unwrap(),
            arguments: ToolArguments::new(r#"{"path":"a"}"#).unwrap(),
        };
        let body = body(&request(vec![Message {
            role: crate::message::Role::Assistant,
            content: Content::new([
                Part::Text {
                    text: "let me check".to_owned(),
                },
                Part::ToolCall { call },
                Part::Text {
                    text: "done".to_owned(),
                },
            ]),
            metadata: None,
        }]));
        let items = body["input"].as_array().unwrap();
        assert_eq!(items.len(), 3, "{items:?}");
        assert_eq!(items[0]["role"], "assistant");
        assert_eq!(items[0]["content"][0]["text"], "let me check");
        assert_eq!(items[1]["type"], "function_call");
        assert_eq!(items[2]["role"], "assistant");
        assert_eq!(items[2]["content"][0]["text"], "done");
    }

    #[test]
    fn instructions_carry_data_as_its_json_text() {
        let mut request = request(vec![Message::user("hi")]);
        request.instructions = Some(Arc::new(Content::new([Part::Data {
            media_type: Some("application/json".to_owned()),
            value: json!({"tone": "calm"}),
        }])));
        let body = body(&request);
        assert_eq!(body["instructions"], r#"{"tone":"calm"}"#);
    }

    #[test]
    fn response_options_are_range_and_finiteness_checked_before_the_wire() {
        for (options, field) in [
            (
                ResponsesOptions {
                    temperature: Some(2.1),
                    ..ResponsesOptions::default()
                },
                "temperature",
            ),
            (
                ResponsesOptions {
                    temperature: Some(f32::NAN),
                    ..ResponsesOptions::default()
                },
                "temperature",
            ),
            (
                ResponsesOptions {
                    top_p: Some(f32::INFINITY),
                    ..ResponsesOptions::default()
                },
                "top_p",
            ),
            (
                ResponsesOptions {
                    top_p: Some(1.5),
                    ..ResponsesOptions::default()
                },
                "top_p",
            ),
            (
                ResponsesOptions {
                    top_logprobs: Some(21),
                    ..ResponsesOptions::default()
                },
                "top_logprobs",
            ),
        ] {
            let error = build(&model(), &with(options), &config(), false).unwrap_err();
            assert_eq!(error.kind, crate::ErrorKind::Invalid, "{field}");
            assert_eq!(
                error.field.as_deref(),
                Some(format!("options.openai/responses.{field}").as_str()),
                "{field}"
            );
        }
        for accepted in [
            ResponsesOptions {
                temperature: Some(2.0),
                ..ResponsesOptions::default()
            },
            ResponsesOptions {
                top_logprobs: Some(20),
                ..ResponsesOptions::default()
            },
        ] {
            assert!(build(&model(), &with(accepted), &config(), false).is_ok());
        }
    }

    #[test]
    fn a_named_tool_choice_has_to_name_an_offered_tool() {
        let mut request = with(ResponsesOptions {
            tool_choice: Some(ToolChoice::Named(ToolName::new("read").unwrap())),
            ..ResponsesOptions::default()
        });
        let error = build(&model(), &request, &config(), false).unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(
            error.field.as_deref(),
            Some("options.openai/responses.tool_choice")
        );

        request.tools = Arc::from(vec![ToolDefinition {
            name: ToolName::new("read").unwrap(),
            description: "read".to_owned(),
            input_schema: json!({"type": "object"}),
        }]);
        assert!(build(&model(), &request, &config(), false).is_ok());
    }

    #[test]
    fn a_request_with_no_messages_is_refused_by_field() {
        let error = build(&model(), &ModelRequest::default(), &config(), false).unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("messages"));
    }

    #[test]
    fn an_invalid_tool_schema_is_reported_at_its_tool_and_field() {
        let mut request = request(vec![Message::user("hi")]);
        request.tools = Arc::from(vec![
            ToolDefinition {
                name: ToolName::new("good").unwrap(),
                description: "good".to_owned(),
                input_schema: json!({"type": "object"}),
            },
            ToolDefinition {
                name: ToolName::new("bad").unwrap(),
                description: "bad".to_owned(),
                input_schema: json!("not an object"),
            },
        ]);
        let error = build(&model(), &request, &config(), false).unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("tools[1].input_schema"));
    }
}
