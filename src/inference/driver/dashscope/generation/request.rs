//! A [`ModelRequest`] and a [`Config`], turned into the body a native generation route takes.
//!
//! Two rules decide everything here. **Nothing is sent that the caller did not ask for**, except the
//! two fields the driver owns because it has to read its own answer back (`result_format` and, on a
//! stream, `incremental_output`). And **nothing is dropped silently**: a part the conversation route
//! cannot carry is an error naming its coordinate, and an option that names a part which is not
//! there is refused rather than sent to a host that would ignore it.
//!
//! There is one conversation endpoint, so a model name and the media a request carries no longer
//! select anything: prose and media are both content the same native resource receives.
//!
//! A text part's citations cannot travel on this wire's message content string, so a part that
//! carries them sends prose only and reports one `citations_not_replayable` warning.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use super::super::media::{self, MediaKind};
use super::options::{
    ContentOptions, GenerationOptions, PartAddress, ReasoningEffort, ResponseFormat, SearchOptions,
    ToolChoice,
};
use crate::error::{Error, Result};
use crate::inference::driver::dashscope::config::{Config, Resource};
use crate::inference::driver::dashscope::request::Prepared;
use crate::inference::{Field, ModelRef, ModelRequest, ProviderOptions, Warning};
use crate::message::{Message, Part, Role, ToolDefinition};

/// The parameters the driver writes itself, which no extension map may replace.
const DRIVER_PARAMETERS: &[&str] = &[
    "result_format",
    "incremental_output",
    "stream",
    "max_tokens",
    "tools",
    "async",
];

/// The parameter names [`GenerationOptions`] types.
const GENERATION_PARAMETERS: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
    "n",
    "enable_thinking",
    "thinking_budget",
    "reasoning_effort",
    "preserve_thinking",
    "tool_choice",
    "parallel_tool_calls",
    "tool_stream",
    "enable_search",
    "search_options",
    "response_format",
    "partial",
    "vl_high_resolution_images",
];

/// The field names a content item owns, which an extension map may not replace.
const CONTENT_FIELDS: &[&str] = &[
    "text",
    "image",
    "audio",
    "video",
    "file",
    "detail",
    "min_pixels",
    "max_pixels",
    "fps",
    "max_frames",
    "total_pixels",
    "cache_control",
];

/// The fields [`SearchOptions`] types.
const SEARCH_FIELDS: &[&str] = &[
    "forced_search",
    "search_strategy",
    "enable_source",
    "enable_citation",
    "citation_format",
];

/// Build the body for one call.
///
/// `streaming` adds the driver-owned `incremental_output`; the request itself never carries a
/// `stream` field, because this wire says "stream" with a header. The absent spelling is the
/// non-streaming default, so a whole call does not ask for a stream it will not read.
pub(crate) fn build(
    model: &ModelRef,
    request: &ModelRequest,
    config: &Config,
    streaming: bool,
) -> Result<Prepared> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    let (messages, warnings) = conversation(request, config.vendor())?;

    let mut parameters = Map::new();
    // This driver reads answers, not the raw `text` result shape: tool calls, reasoning and replay
    // need the message object, and a second parser for the other shape would be a second set of
    // rules to keep in step.
    parameters.insert("result_format".to_owned(), json!("message"));
    if let Some(max) = request.max_output_tokens {
        parameters.insert("max_tokens".to_owned(), json!(max));
    }

    let tools = tools(request)?;
    if !tools.is_empty() {
        parameters.insert("tools".to_owned(), Value::Array(tools));
    }

    if let Some(options) = request.options.get::<GenerationOptions>() {
        if options.vl_high_resolution_images.is_some() && !has_visual_input(request) {
            return Err(option_error(
                GenerationOptions::ID,
                "vl_high_resolution_images",
                "the setting is visual, and this request carries no picture or video part",
            ));
        }
        common(
            &mut parameters,
            request,
            GenerationOptions::ID,
            Sampling {
                temperature: options.temperature,
                top_p: options.top_p,
                top_k: options.top_k,
                repetition_penalty: options.repetition_penalty,
                presence_penalty: options.presence_penalty,
                frequency_penalty: options.frequency_penalty,
                seed: options.seed,
                stop: options.stop.clone(),
                n: options.n,
            },
            &CommonOptions {
                enable_thinking: options.enable_thinking,
                thinking_budget: options.thinking_budget,
                reasoning_effort: options.reasoning_effort,
                preserve_thinking: options.preserve_thinking,
                tool_choice: options.tool_choice.as_ref(),
                parallel_tool_calls: options.parallel_tool_calls,
                tool_stream: options.tool_stream,
                enable_search: options.enable_search,
                search: options.search.as_ref(),
                response_format: options.response_format.as_ref(),
                partial: options.partial,
                additional_parameters: &options.additional_parameters,
                reserved: GENERATION_PARAMETERS,
            },
        )?;
        if let Some(high) = options.vl_high_resolution_images {
            parameters.insert("vl_high_resolution_images".to_owned(), json!(high));
        }
    }

    if streaming {
        // Increments, not a running total: a caller appending a cumulative answer would double every
        // character, and that is a property of the request rather than of the caller's loop.
        parameters.insert("incremental_output".to_owned(), json!(true));
    }

    Ok(Prepared {
        resource: Resource::Generation,
        body: json!({
            "model": model.name(),
            "input": {"messages": messages},
            "parameters": Value::Object(parameters),
        }),
        model: model.clone(),
        warnings,
    })
}

/// Whether the request carries a part the visual settings can apply to.
fn has_visual_input(request: &ModelRequest) -> bool {
    request.messages.iter().any(|message| {
        message
            .content
            .0
            .iter()
            .any(|part| matches!(part, Part::Image { .. } | Part::Video { .. }))
    })
}

/// The sampling knobs the conversation route has.
struct Sampling {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    seed: Option<u64>,
    stop: Vec<String>,
    n: Option<u32>,
}

/// The options around the conversation, after their own fields have been read.
struct CommonOptions<'a> {
    enable_thinking: Option<bool>,
    thinking_budget: Option<u32>,
    reasoning_effort: Option<ReasoningEffort>,
    preserve_thinking: Option<bool>,
    tool_choice: Option<&'a ToolChoice>,
    parallel_tool_calls: Option<bool>,
    tool_stream: Option<bool>,
    enable_search: Option<bool>,
    search: Option<&'a SearchOptions>,
    response_format: Option<&'a ResponseFormat>,
    partial: Option<bool>,
    additional_parameters: &'a BTreeMap<String, Value>,
    reserved: &'static [&'static str],
}

/// Everything one route's typed fields become, in the words this wire uses.
fn common(
    parameters: &mut Map<String, Value>,
    request: &ModelRequest,
    id: &'static str,
    sampling: Sampling,
    options: &CommonOptions<'_>,
) -> Result<()> {
    put_float(
        parameters,
        id,
        "temperature",
        sampling.temperature,
        0.0,
        f32::INFINITY,
    )?;
    put_float(parameters, id, "top_p", sampling.top_p, 0.0, 1.0)?;
    if let Some(top_k) = sampling.top_k {
        if top_k == 0 {
            return Err(option_error(id, "top_k", "top_k must be at least 1"));
        }
        parameters.insert("top_k".to_owned(), json!(top_k));
    }
    put_float(
        parameters,
        id,
        "repetition_penalty",
        sampling.repetition_penalty,
        f32::MIN_POSITIVE,
        f32::INFINITY,
    )?;
    put_float(
        parameters,
        id,
        "presence_penalty",
        sampling.presence_penalty,
        -2.0,
        2.0,
    )?;
    put_float(
        parameters,
        id,
        "frequency_penalty",
        sampling.frequency_penalty,
        -2.0,
        2.0,
    )?;
    if let Some(seed) = sampling.seed {
        parameters.insert("seed".to_owned(), json!(seed));
    }
    if !sampling.stop.is_empty() {
        if let Some(empty) = sampling.stop.iter().position(String::is_empty) {
            return Err(option_error(
                id,
                &format!("stop[{empty}]"),
                "a stop sequence cannot be empty: it would end every answer at once",
            ));
        }
        parameters.insert("stop".to_owned(), json!(sampling.stop));
    }
    if let Some(n) = sampling.n {
        if n == 0 {
            return Err(option_error(
                id,
                "n",
                "n must be at least 1: a request for zero answers has no answer to return",
            ));
        }
        parameters.insert("n".to_owned(), json!(n));
    }

    if let Some(enable) = options.enable_thinking {
        parameters.insert("enable_thinking".to_owned(), json!(enable));
    }
    if let Some(budget) = options.thinking_budget {
        if budget == 0 {
            return Err(option_error(
                id,
                "thinking_budget",
                "a thinking budget of zero asks to think and to spend nothing",
            ));
        }
        parameters.insert("thinking_budget".to_owned(), json!(budget));
    }
    if let Some(effort) = options.reasoning_effort {
        parameters.insert("reasoning_effort".to_owned(), json!(effort.as_str()));
    }
    if let Some(preserve) = options.preserve_thinking {
        parameters.insert("preserve_thinking".to_owned(), json!(preserve));
    }

    if let Some(choice) = options.tool_choice {
        if let ToolChoice::Named(name) = choice
            && !request.tools.iter().any(|tool| tool.name == *name)
        {
            return Err(option_error(
                id,
                "tool_choice",
                format!("tool {:?} is not one this request offers", name.as_str()),
            ));
        }
        parameters.insert("tool_choice".to_owned(), tool_choice_value(choice));
    }
    if let Some(parallel) = options.parallel_tool_calls {
        parameters.insert("parallel_tool_calls".to_owned(), json!(parallel));
    }
    if let Some(stream) = options.tool_stream {
        if stream && request.tools.is_empty() {
            return Err(option_error(
                id,
                "tool_stream",
                "tool_stream asks for a stream of calls, and this request offers no tools",
            ));
        }
        parameters.insert("tool_stream".to_owned(), json!(stream));
    }

    if let Some(enable) = options.enable_search {
        parameters.insert("enable_search".to_owned(), json!(enable));
    }
    if let Some(search) = options.search {
        if options.enable_search != Some(true) {
            return Err(option_error(
                id,
                "search",
                "search options need enable_search = true: a search that was never enabled would \
                 silently do nothing",
            ));
        }
        parameters.insert("search_options".to_owned(), search_value(search, id)?);
    }

    if let Some(format) = options.response_format {
        parameters.insert(
            "response_format".to_owned(),
            response_format_value(format, id)?,
        );
    }
    if let Some(partial) = options.partial {
        // The flag says the last assistant message is a prefix the answer continues; the message
        // itself is the caller's, so nothing here invents one.
        parameters.insert("partial".to_owned(), json!(partial));
    }

    merge_additional(
        parameters,
        options.additional_parameters,
        options.reserved,
        &format!("options.{id}.additional_parameters"),
    )
}

/// One tool definition, in the wrapper this wire uses.
fn tools(request: &ModelRequest) -> Result<Vec<Value>> {
    request
        .tools
        .iter()
        .enumerate()
        .map(|(index, definition)| tool(definition, index))
        .collect()
}

/// One function definition.
fn tool(definition: &ToolDefinition, index: usize) -> Result<Value> {
    definition
        .validate()
        .map_err(|error| locate_tool(error, index))?;
    Ok(json!({
        "type": "function",
        "function": {
            "name": definition.name.as_str(),
            "description": definition.description,
            "parameters": definition.input_schema,
        },
    }))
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

/// The `tool_choice` value this wire takes.
fn tool_choice_value(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Named(name) => json!({
            "type": "function",
            "function": {"name": name.as_str()},
        }),
    }
}

/// The `response_format` object, refusing a schema this wire could not read.
fn response_format_value(format: &ResponseFormat, id: &str) -> Result<Value> {
    Ok(match format {
        ResponseFormat::Text => json!({"type": "text"}),
        ResponseFormat::JsonObject => json!({"type": "json_object"}),
        ResponseFormat::JsonSchema { schema } => {
            if !schema.is_object() {
                return Err(option_error(
                    id,
                    "response_format",
                    "a JSON schema is an object, and this one is not",
                ));
            }
            json!({"type": "json_schema", "json_schema": {"schema": schema}})
        }
    })
}

/// The `search_options` object, with only the keys the caller set.
fn search_value(options: &SearchOptions, id: &str) -> Result<Value> {
    let mut search = Map::new();
    if let Some(forced) = options.forced_search {
        search.insert("forced_search".to_owned(), json!(forced));
    }
    if let Some(strategy) = options.search_strategy {
        search.insert("search_strategy".to_owned(), json!(strategy.as_str()));
    }
    if let Some(source) = options.enable_source {
        search.insert("enable_source".to_owned(), json!(source));
    }
    if let Some(citation) = options.enable_citation {
        search.insert("enable_citation".to_owned(), json!(citation));
    }
    if let Some(format) = options.citation_format {
        search.insert("citation_format".to_owned(), json!(format.as_str()));
    }
    merge_additional(
        &mut search,
        &options.additional_parameters,
        SEARCH_FIELDS,
        &format!("options.{id}.search.additional_parameters"),
    )?;
    Ok(Value::Object(search))
}

/// Put a finite float, checked against the range the protocol states rather than a model's.
fn put_float(
    parameters: &mut Map<String, Value>,
    id: &str,
    key: &str,
    value: Option<f32>,
    minimum: f32,
    maximum: f32,
) -> Result<()> {
    let Some(value) = value else {
        return Ok(());
    };
    if !value.is_finite() || value < minimum || value > maximum {
        return Err(option_error(
            id,
            key,
            format!("{key} must be a finite number in {minimum}..={maximum}, got {value}"),
        ));
    }
    parameters.insert(key.to_owned(), float(value));
    Ok(())
}

/// A finite `f32` as the shortest JSON number it can be written as.
///
/// `json!(f32)` widens to `f64` and spells `0.2` as `0.20000000298023224`; the value is the same and
/// the wire does not need the noise.
fn float(value: f32) -> Value {
    match value.to_string().parse::<serde_json::Number>() {
        Ok(number) => Value::Number(number),
        Err(_) => json!(value),
    }
}

/// Copy the extension map into a parameters object, refusing keys the driver or a typed field owns.
fn merge_additional(
    parameters: &mut Map<String, Value>,
    additional: &BTreeMap<String, Value>,
    typed: &[&str],
    at: &str,
) -> Result<()> {
    for (key, value) in additional {
        if DRIVER_PARAMETERS.contains(&key.as_str()) || typed.contains(&key.as_str()) {
            return Err(Error::invalid(format!(
                "{key:?} is a parameter this driver owns, and an extension may not replace it"
            ))
            .at(format!("{at}.{key}")));
        }
        parameters.insert(key.clone(), value.clone());
    }
    Ok(())
}

/// The conversation, in the order the caller wrote it, and what it could not carry.
fn conversation(request: &ModelRequest, vendor: &str) -> Result<(Vec<Value>, Vec<Warning>)> {
    if request.messages.is_empty() {
        return Err(Error::invalid(
            "a conversation needs at least one message, and instructions alone are not a turn",
        )
        .at("messages"));
    }
    let content_options = request
        .options
        .get::<GenerationOptions>()
        .map(|options| &options.content_options);
    let mut consumed = BTreeSet::new();
    let mut wire = Vec::with_capacity(request.messages.len() + 1);
    let mut warnings = Vec::new();

    if let Some(instructions) = &request.instructions {
        let all_prose = instructions
            .0
            .iter()
            .all(|part| matches!(part, Part::Text { .. }));
        let mut parts = Vec::with_capacity(instructions.0.len());
        for (index, part) in instructions.0.iter().enumerate() {
            match part {
                Part::Text {
                    text, citations, ..
                } => {
                    warn_citations_not_replayable(
                        &format!("instructions[{index}]"),
                        citations.len(),
                        &mut warnings,
                    );
                    parts.push(json!({"text": text}));
                }
                Part::Data { value, .. } => parts.push(json!({"text": value.to_string()})),
                other => {
                    return Err(Error::unsupported(format!(
                        "the system turn is prose on this wire, not a {:?} part",
                        other.kind()
                    ))
                    .at(format!("instructions[{index}]")));
                }
            }
        }
        if !parts.is_empty() {
            wire.push(json!({"role": "system", "content": text_or_array(parts, all_prose)}));
        }
    }

    for (message_index, message) in request.messages.iter().enumerate() {
        match message.role {
            Role::System => {
                let content = system_content(
                    message,
                    message_index,
                    content_options,
                    &mut consumed,
                    &mut warnings,
                )?;
                wire.push(json!({"role": role_word(message.role), "content": content}));
            }
            Role::User => {
                let content = user_content(
                    message,
                    message_index,
                    content_options,
                    &mut consumed,
                    &mut warnings,
                )?;
                wire.push(json!({"role": role_word(message.role), "content": content}));
            }
            Role::Assistant => {
                if let Some(message) =
                    assistant_message(message, message_index, vendor, &mut warnings)?
                {
                    wire.push(message);
                }
            }
            Role::Tool => wire.extend(tool_messages(message, message_index, &mut warnings)?),
        }
    }

    if wire.is_empty() {
        return Err(Error::invalid(
            "the request carries no messages, and this wire has nothing to answer",
        )
        .at("messages"));
    }

    if let Some(options) = content_options {
        for address in options.keys() {
            if !consumed.contains(address) {
                return Err(Error::invalid(format!(
                    "content options at messages[{}].content[{}] name no part this request sends",
                    address.message_index, address.part_index
                ))
                .at(content_options_path(address)));
            }
        }
    }

    Ok((wire, warnings))
}

/// One system message's content: prose and data only, like the instructions field.
fn system_content(
    message: &Message,
    message_index: usize,
    content_options: Option<&BTreeMap<PartAddress, ContentOptions>>,
    consumed: &mut BTreeSet<PartAddress>,
    warnings: &mut Vec<Warning>,
) -> Result<Value> {
    let mut items = Vec::with_capacity(message.content.0.len());
    let mut addressed = false;
    let all_prose = message
        .content
        .0
        .iter()
        .all(|part| matches!(part, Part::Text { .. }));
    for (part_index, part) in message.content.0.iter().enumerate() {
        if !matches!(part, Part::Text { .. } | Part::Data { .. }) {
            return Err(Error::unsupported(format!(
                "the system turn is prose on this wire, not a {:?} part",
                part.kind()
            ))
            .at(format!("messages[{message_index}].content[{part_index}]")));
        }
        if content_options.is_some_and(|options| {
            options.contains_key(&PartAddress {
                message_index,
                part_index,
            })
        }) {
            addressed = true;
        }
        items.push(content_item(
            part,
            message_index,
            part_index,
            content_options,
            consumed,
            warnings,
        )?);
    }
    Ok(text_or_array(items, all_prose && !addressed))
}

/// One message's content, carrying media through the conversation route's own spelling.
fn user_content(
    message: &Message,
    message_index: usize,
    content_options: Option<&BTreeMap<PartAddress, ContentOptions>>,
    consumed: &mut BTreeSet<PartAddress>,
    warnings: &mut Vec<Warning>,
) -> Result<Value> {
    let mut items = Vec::with_capacity(message.content.0.len());
    let mut addressed = false;
    let all_prose = message
        .content
        .0
        .iter()
        .all(|part| matches!(part, Part::Text { .. }));
    for (part_index, part) in message.content.0.iter().enumerate() {
        if content_options.is_some_and(|options| {
            options.contains_key(&PartAddress {
                message_index,
                part_index,
            })
        }) {
            addressed = true;
        }
        items.push(content_item(
            part,
            message_index,
            part_index,
            content_options,
            consumed,
            warnings,
        )?);
    }
    Ok(text_or_array(items, all_prose && !addressed))
}

/// One content item.
fn content_item(
    part: &Part,
    message_index: usize,
    part_index: usize,
    content_options: Option<&BTreeMap<PartAddress, ContentOptions>>,
    consumed: &mut BTreeSet<PartAddress>,
    warnings: &mut Vec<Warning>,
) -> Result<Value> {
    let at = format!("messages[{message_index}].content[{part_index}]");
    let address = PartAddress {
        message_index,
        part_index,
    };
    let settings = content_options
        .and_then(|options| options.get(&address))
        .inspect(|_| {
            consumed.insert(address);
        });
    let settings_path = content_settings_path(message_index, part_index);
    match part {
        Part::Text {
            text, citations, ..
        } => {
            warn_citations_not_replayable(&at, citations.len(), warnings);
            let mut item = Map::new();
            item.insert("text".to_owned(), json!(text));
            add_content_settings(
                &mut item,
                MediaKind::File,
                None,
                settings,
                &at,
                &settings_path,
            )?;
            Ok(Value::Object(item))
        }
        Part::Data { value, .. } => {
            let mut item = Map::new();
            item.insert("text".to_owned(), json!(value.to_string()));
            add_content_settings(
                &mut item,
                MediaKind::File,
                None,
                settings,
                &at,
                &settings_path,
            )?;
            Ok(Value::Object(item))
        }
        Part::Image { source } => {
            media_item(MediaKind::Image, source, settings, &at, &settings_path)
        }
        Part::Audio { source, .. } => {
            media_item(MediaKind::Audio, source, settings, &at, &settings_path)
        }
        Part::Video { source } => {
            media_item(MediaKind::Video, source, settings, &at, &settings_path)
        }
        Part::File { source, .. } => {
            media_item(MediaKind::File, source, settings, &at, &settings_path)
        }
        Part::ToolCall { .. } | Part::ToolResult { .. } | Part::Reasoning { .. } => {
            Err(Error::unsupported(format!(
                "a {:?} part does not belong in this role's content on this wire",
                part.kind()
            ))
            .at(at))
        }
    }
}

/// One media item on the conversation route.
fn media_item(
    kind: MediaKind,
    source: &crate::message::MediaSource,
    settings: Option<&ContentOptions>,
    at: &str,
    settings_path: &str,
) -> Result<Value> {
    let mut item = Map::new();
    item.insert(
        kind.wire_key().to_owned(),
        json!(media::wire_string(source)),
    );
    add_content_settings(&mut item, kind, Some(source), settings, at, settings_path)?;
    Ok(Value::Object(item))
}

/// The settings one content part carries, checked against the kind that part is.
fn add_content_settings(
    item: &mut Map<String, Value>,
    kind: MediaKind,
    source: Option<&crate::message::MediaSource>,
    settings: Option<&ContentOptions>,
    at: &str,
    settings_path: &str,
) -> Result<()> {
    let Some(settings) = settings else {
        return Ok(());
    };
    let is_image = kind == MediaKind::Image && source.is_some();
    let is_video = kind == MediaKind::Video && source.is_some();
    let conflict = |field: &str, expected: &str| {
        Error::invalid(format!(
            "{field} is a {expected} setting, and {at} is not a {expected} part"
        ))
        .at(settings_path)
    };
    if settings.detail.is_some() && !is_image {
        return Err(conflict("detail", "picture"));
    }
    if (settings.min_pixels.is_some() || settings.max_pixels.is_some()) && !is_image {
        return Err(conflict("min_pixels/max_pixels", "picture"));
    }
    if (settings.fps.is_some() || settings.max_frames.is_some() || settings.total_pixels.is_some())
        && !is_video
    {
        return Err(conflict("fps/max_frames/total_pixels", "video"));
    }
    if let (Some(minimum), Some(maximum)) = (settings.min_pixels, settings.max_pixels)
        && minimum > maximum
    {
        return Err(Error::invalid(format!(
            "min_pixels ({minimum}) exceeds max_pixels ({maximum})"
        ))
        .at(settings_path));
    }
    if settings.min_pixels == Some(0) || settings.max_pixels == Some(0) {
        return Err(
            Error::invalid("a picture's pixel window is at least one pixel").at(settings_path),
        );
    }
    if let Some(detail) = settings.detail {
        item.insert("detail".to_owned(), json!(detail.as_str()));
    }
    if let Some(pixels) = settings.min_pixels {
        item.insert("min_pixels".to_owned(), json!(pixels));
    }
    if let Some(pixels) = settings.max_pixels {
        item.insert("max_pixels".to_owned(), json!(pixels));
    }
    if let Some(fps) = settings.fps {
        if !fps.is_finite() || fps <= 0.0 {
            return Err(
                Error::invalid(format!("fps must be a positive finite number, got {fps}"))
                    .at(settings_path),
            );
        }
        item.insert("fps".to_owned(), float(fps));
    }
    if settings.max_frames == Some(0) || settings.total_pixels == Some(0) {
        return Err(
            Error::invalid("a video's frame and pixel budgets are at least one").at(settings_path),
        );
    }
    if let Some(frames) = settings.max_frames {
        item.insert("max_frames".to_owned(), json!(frames));
    }
    if let Some(pixels) = settings.total_pixels {
        item.insert("total_pixels".to_owned(), json!(pixels));
    }
    if settings.cache_control {
        item.insert("cache_control".to_owned(), json!({"type": "ephemeral"}));
    }
    for (key, value) in &settings.additional_fields {
        if CONTENT_FIELDS.contains(&key.as_str()) {
            return Err(Error::invalid(format!(
                "{key:?} is a field the content item owns, and an extension may not replace it"
            ))
            .at(format!("{settings_path}.additional_fields.{key}")));
        }
        item.insert(key.clone(), value.clone());
    }
    Ok(())
}

/// Prose and JSON data joined into one wire string.
///
/// Consecutive prose parts stay unseparated, while a JSON segment gets a newline at every boundary
/// it shares with prose or another JSON segment: two serialised values side by side would read as
/// neither.
#[derive(Default)]
struct Paragraph {
    text: String,
    trailing_json: bool,
}

impl Paragraph {
    fn new() -> Self {
        Self::default()
    }

    fn push_text(&mut self, fragment: &str) {
        if fragment.is_empty() {
            return;
        }
        if self.trailing_json {
            self.text.push('\n');
        }
        self.text.push_str(fragment);
        self.trailing_json = false;
    }

    fn push_data(&mut self, value: &Value) {
        if !self.text.is_empty() {
            self.text.push('\n');
        }
        self.text.push_str(&value.to_string());
        self.trailing_json = true;
    }

    fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    fn into_string(self) -> String {
        self.text
    }
}

/// One assistant turn: prose, a reasoning trace, and the calls it asked for.
///
/// A reasoning part this wire cannot replay is left out and reported. An assistant turn with
/// nothing else left is omitted rather than sent as an empty message.
fn assistant_message(
    message: &Message,
    message_index: usize,
    vendor: &str,
    warnings: &mut Vec<Warning>,
) -> Result<Option<Value>> {
    let mut text = Paragraph::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    let mut skipped_reasoning = false;
    for (part_index, part) in message.content.0.iter().enumerate() {
        let at = format!("messages[{message_index}].content[{part_index}]");
        match part {
            Part::Text {
                text: fragment,
                citations,
                ..
            } => {
                warn_citations_not_replayable(&at, citations.len(), warnings);
                text.push_text(fragment);
            }
            Part::Data { value, .. } => text.push_data(value),
            Part::Reasoning {
                text: fragment,
                source,
                ..
            } => {
                if let Some(source) = source.as_deref()
                    && source != vendor
                {
                    warnings.push(Warning {
                        field: Field::Messages,
                        code: "reasoning_not_replayable".to_owned(),
                        message: format!(
                            "{at} carries reasoning from {source:?}, not {vendor:?}, so it was not \
                             replayed"
                        ),
                    });
                    skipped_reasoning = true;
                    continue;
                }
                if fragment.is_empty() {
                    warnings.push(Warning {
                        field: Field::Messages,
                        code: "reasoning_not_replayable".to_owned(),
                        message: format!(
                            "{at} carries reasoning with no text, so it was not replayed"
                        ),
                    });
                    skipped_reasoning = true;
                    continue;
                }
                reasoning.push_str(fragment);
            }
            Part::ToolCall { call } => calls.push(json!({
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name.as_str(),
                    "arguments": call.arguments.raw(),
                },
            })),
            other => {
                return Err(Error::unsupported(format!(
                    "an assistant turn on this route carries prose, reasoning and tool calls, not a \
                     {:?} part",
                    other.kind()
                ))
                .at(at));
            }
        }
    }

    let mut wire = Map::new();
    wire.insert("role".to_owned(), json!("assistant"));
    if !text.is_empty() || !calls.is_empty() {
        // The replay of a tool call carries an empty content string rather than a missing field: the
        // wire's own examples spell the turn with both, and a missing `content` is a different shape.
        wire.insert("content".to_owned(), json!(text.into_string()));
    }
    if !reasoning.is_empty() {
        wire.insert("reasoning_content".to_owned(), json!(reasoning));
    }
    if !calls.is_empty() {
        wire.insert("tool_calls".to_owned(), Value::Array(calls));
    }
    if wire.len() == 1 {
        if skipped_reasoning {
            return Ok(None);
        }
        return Err(Error::unsupported(
            "an assistant turn with no prose, reasoning or tool call has nothing to replay",
        )
        .at(format!("messages[{message_index}]")));
    }
    Ok(Some(Value::Object(wire)))
}

/// One tool message's results, each as a message of its own.
fn tool_messages(
    message: &Message,
    message_index: usize,
    warnings: &mut Vec<Warning>,
) -> Result<Vec<Value>> {
    let mut wire = Vec::with_capacity(message.content.0.len());
    for (part_index, part) in message.content.0.iter().enumerate() {
        let at = format!("messages[{message_index}].content[{part_index}]");
        let Part::ToolResult { result } = part else {
            return Err(Error::unsupported(format!(
                "a tool turn on this wire carries tool results, not a {:?} part",
                part.kind()
            ))
            .at(at));
        };
        let mut content = Paragraph::new();
        for (inner_index, inner) in result.content.0.iter().enumerate() {
            let inner_at = format!("{at}.content[{inner_index}]");
            match inner {
                Part::Text {
                    text, citations, ..
                } => {
                    warn_citations_not_replayable(&inner_at, citations.len(), warnings);
                    content.push_text(text);
                }
                Part::Data { value, .. } => content.push_data(value),
                other => {
                    return Err(Error::unsupported(format!(
                        "this wire's tool result is text, and messages[{message_index}].\
                         content[{part_index}].content[{inner_index}] is a {:?} part",
                        other.kind()
                    ))
                    .at(inner_at));
                }
            }
        }
        wire.push(json!({
            "role": "tool",
            "content": content.into_string(),
            "tool_call_id": result.call_id,
        }));
    }
    Ok(wire)
}

/// A list of content items, as a string when every part is prose.
///
/// A prose-only turn is sent as one string, the shape the host accepts for plain text; several prose
/// parts are joined in the order the caller wrote them. A message that includes data or media, or
/// that has a content part addressed by `content_options`, is sent as an array, because there a
/// part's kind is part of what the model is given. The caller decides from the parts, because a data
/// item is spelled with the same `text` key as prose.
fn text_or_array(items: Vec<Value>, all_prose: bool) -> Value {
    if !all_prose {
        return Value::Array(items);
    }
    let mut text = String::new();
    for item in &items {
        match item.get("text").and_then(Value::as_str) {
            Some(fragment) => text.push_str(fragment),
            None => return Value::Array(items),
        }
    }
    json!(text)
}

/// Report one text part whose citations this wire's message string has no field to replay.
///
/// The prose is still sent; the loss is reported once per part with its coordinate and count.
fn warn_citations_not_replayable(at: &str, citation_count: usize, warnings: &mut Vec<Warning>) {
    if citation_count == 0 {
        return;
    }
    warnings.push(Warning {
        field: Field::Messages,
        code: "citations_not_replayable".to_owned(),
        message: format!(
            "{at} carries {citation_count} citation(s), and this wire's message content is a \
             string with no citations field, so only its text was sent"
        ),
    });
}

/// The wire's role word.
fn role_word(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

/// One option's coordinate, for an error a caller can act on.
fn option_error(id: &str, field: &str, message: impl Into<String>) -> Error {
    Error::invalid(message).at(format!("options.{id}.{field}"))
}

/// The coordinate of one part's settings, when the error is about what was asked for it.
fn content_settings_path(message_index: usize, part_index: usize) -> String {
    format!(
        "options.{}.content_options.{message_index}.{part_index}",
        GenerationOptions::ID
    )
}

/// The coordinate of an address, for an address that names nothing.
fn content_options_path(address: &PartAddress) -> String {
    content_settings_path(address.message_index, address.part_index)
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use std::sync::Arc;

    use super::*;
    use crate::ErrorKind;
    use crate::inference::ModelRef;
    use crate::inference::driver::dashscope::ImageDetail;
    use crate::message::{
        Citation, CitationLocation, Content, MediaSource, PartKind, TimedSpan, ToolArguments,
        ToolCall, ToolName, TranscriptMeta,
    };

    fn model() -> ModelRef {
        ModelRef::new("dashscope/qwen3-vl-plus").unwrap()
    }

    fn config() -> Config {
        Config::new(
            crate::inference::driver::Auth::Bearer("k".to_owned()),
            Default::default(),
        )
    }

    fn request(messages: Vec<Message>) -> ModelRequest {
        ModelRequest {
            messages: Arc::from(messages),
            ..ModelRequest::default()
        }
    }

    fn with_generation(options: GenerationOptions) -> ModelRequest {
        let mut request = request(vec![Message::user("hi")]);
        request.options.insert(options);
        request
    }

    fn with_options(options: GenerationOptions, messages: Vec<Message>) -> ModelRequest {
        let mut request = request(messages);
        request.options.insert(options);
        request
    }

    fn prepared(request: &ModelRequest) -> Prepared {
        build(&model(), request, &config(), false).unwrap()
    }

    fn body(request: &ModelRequest) -> Value {
        prepared(request).body
    }

    fn data(value: Value) -> Part {
        Part::Data {
            media_type: None,
            value,
        }
    }

    #[test]
    fn a_text_turn_is_one_string_message_with_the_drivers_own_result_format() {
        let body = body(&request(vec![Message::user("hi")]));
        assert_eq!(body["model"], "qwen3-vl-plus");
        assert_eq!(body["input"]["messages"][0]["role"], "user");
        assert_eq!(body["input"]["messages"][0]["content"], "hi");
        assert_eq!(body["parameters"]["result_format"], "message");
        assert!(body["parameters"]["stream"].is_null());
        assert!(body["parameters"]["incremental_output"].is_null());
    }

    #[test]
    fn several_prose_parts_are_one_string_in_the_order_they_were_written() {
        let body = body(&request(vec![Message {
            role: Role::User,
            content: Content::new([
                Part::Text {
                    text: "one ".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                Part::Text {
                    text: "two".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
            ]),
            metadata: None,
        }]));
        assert_eq!(body["input"]["messages"][0]["content"], "one two");
    }

    #[test]
    fn data_alone_in_a_system_or_user_turn_stays_a_separate_item() {
        for role in [Role::System, Role::User] {
            let body = body(&request(vec![Message {
                role,
                content: Content::new([data(json!({"answer": 42}))]),
                metadata: None,
            }]));
            assert_eq!(
                body["input"]["messages"][0]["content"],
                json!([{"text": "{\"answer\":42}"}]),
                "{role:?}"
            );
        }
    }

    #[test]
    fn consecutive_data_parts_keep_their_own_items_in_order() {
        let body = body(&request(vec![Message {
            role: Role::User,
            content: Content::new([data(json!({"a": 1})), data(json!({"b": 2}))]),
            metadata: None,
        }]));
        assert_eq!(
            body["input"]["messages"][0]["content"],
            json!([
                {"text": "{\"a\":1}"},
                {"text": "{\"b\":2}"},
            ])
        );
    }

    #[test]
    fn mixed_prose_and_data_keep_their_order_as_separate_items() {
        let body = body(&request(vec![Message {
            role: Role::User,
            content: Content::new([
                Part::Text {
                    text: "before".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                data(json!({"k": 1})),
                Part::Text {
                    text: "after".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
            ]),
            metadata: None,
        }]));
        assert_eq!(
            body["input"]["messages"][0]["content"],
            json!([
                {"text": "before"},
                {"text": "{\"k\":1}"},
                {"text": "after"},
            ])
        );
    }

    #[test]
    fn an_instructions_field_becomes_the_first_system_message() {
        let mut request = request(vec![
            Message::system("in the transcript"),
            Message::user("hi"),
        ]);
        request.instructions = Some(Arc::new(Content::text("be terse")));
        let body = body(&request);
        let messages = body["input"]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[0]["content"], "be terse");
        assert_eq!(
            messages[1]["content"], "in the transcript",
            "an existing system message keeps its place"
        );
    }

    #[test]
    fn instructions_with_data_use_an_item_array_and_keep_order() {
        let mut request = request(vec![Message::user("hi")]);
        request.instructions = Some(Arc::new(Content::new([
            Part::Text {
                text: "be ".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
            data(json!({"tone": "terse"})),
            Part::Text {
                text: " terse".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
        ])));
        let body = body(&request);
        assert_eq!(
            body["input"]["messages"][0]["content"],
            json!([
                {"text": "be "},
                {"text": "{\"tone\":\"terse\"}"},
                {"text": " terse"},
            ])
        );
    }

    #[test]
    fn a_system_turn_of_pure_prose_is_one_string_message_and_keeps_its_role() {
        let body = body(&request(vec![Message {
            role: Role::System,
            content: Content::new([
                Part::Text {
                    text: "be ".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                Part::Text {
                    text: "terse".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
            ]),
            metadata: None,
        }]));
        assert_eq!(body["input"]["messages"][0]["role"], "system");
        assert_eq!(body["input"]["messages"][0]["content"], "be terse");
    }

    #[test]
    fn a_system_turn_keeps_prose_and_data_as_separate_items_in_order() {
        let body = body(&request(vec![Message {
            role: Role::System,
            content: Content::new([
                Part::Text {
                    text: "be ".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                data(json!({"tone": "terse"})),
                Part::Text {
                    text: " terse".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
            ]),
            metadata: None,
        }]));
        assert_eq!(
            body["input"]["messages"][0]["content"],
            json!([
                {"text": "be "},
                {"text": "{\"tone\":\"terse\"}"},
                {"text": " terse"},
            ])
        );
        assert_eq!(body["input"]["messages"][0]["role"], "system");
    }

    #[test]
    fn a_system_turn_refuses_every_media_kind_at_its_part_coordinate() {
        let media = |kind: &str, source| match kind {
            "image" => Part::Image { source },
            "audio" => Part::Audio {
                source,
                format: Some("mp3".to_owned()),
                duration_millis: None,
                subtitles: None,
            },
            "video" => Part::Video { source },
            "file" => Part::File { source, name: None },
            _ => unreachable!(),
        };
        for (name, part) in [
            (
                "Image",
                media(
                    "image",
                    MediaSource::Url {
                        media_type: "image/png".to_owned(),
                        url: "https://example.com/a.png".to_owned(),
                    },
                ),
            ),
            (
                "Audio",
                media(
                    "audio",
                    MediaSource::Inline {
                        media_type: "audio/mpeg".to_owned(),
                        bytes: vec![1, 2, 3],
                    },
                ),
            ),
            (
                "Video",
                media(
                    "video",
                    MediaSource::Url {
                        media_type: "video/mp4".to_owned(),
                        url: "https://example.com/a.mp4".to_owned(),
                    },
                ),
            ),
            (
                "File",
                media(
                    "file",
                    MediaSource::Url {
                        media_type: "application/pdf".to_owned(),
                        url: "https://example.com/a.pdf".to_owned(),
                    },
                ),
            ),
        ] {
            let error = build(
                &model(),
                &request(vec![Message {
                    role: Role::System,
                    content: Content::new([
                        Part::Text {
                            text: "describe".to_owned(),
                            citations: Vec::new(),
                            transcript: None,
                        },
                        part,
                    ]),
                    metadata: None,
                }]),
                &config(),
                false,
            )
            .unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unsupported, "{name}");
            assert_eq!(
                error.field.as_deref(),
                Some("messages[0].content[1]"),
                "{name}"
            );
            assert!(error.message.contains(name), "{name}: {error:?}");
        }
    }

    #[test]
    fn a_system_turn_refuses_the_same_kinds_instructions_refuse() {
        let image = Part::Image {
            source: MediaSource::Url {
                media_type: "image/png".to_owned(),
                url: "https://example.com/a.png".to_owned(),
            },
        };
        let mut with_instructions = request(vec![Message::user("hi")]);
        with_instructions.instructions = Some(Arc::new(Content::new([image.clone()])));
        let error = build(&model(), &with_instructions, &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert_eq!(error.field.as_deref(), Some("instructions[0]"));

        let with_system = request(vec![Message {
            role: Role::System,
            content: Content::new([image]),
            metadata: None,
        }]);
        let error = build(&model(), &with_system, &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
    }

    #[test]
    fn content_options_on_a_system_turn_apply_and_are_consumed() {
        let mut options = GenerationOptions::default();
        options.content_options.insert(
            PartAddress {
                message_index: 0,
                part_index: 0,
            },
            ContentOptions {
                cache_control: true,
                ..ContentOptions::default()
            },
        );
        options.content_options.insert(
            PartAddress {
                message_index: 0,
                part_index: 1,
            },
            ContentOptions {
                cache_control: true,
                ..ContentOptions::default()
            },
        );
        let body = body(&with_options(
            options,
            vec![Message {
                role: Role::System,
                content: Content::new([
                    Part::Text {
                        text: "be ".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                    data(json!({"tone": "terse"})),
                ]),
                metadata: None,
            }],
        ));
        assert_eq!(
            body["input"]["messages"][0]["content"],
            json!([
                {"text": "be ", "cache_control": {"type": "ephemeral"}},
                {"text": "{\"tone\":\"terse\"}", "cache_control": {"type": "ephemeral"}},
            ])
        );
        assert_eq!(body["input"]["messages"][0]["role"], "system");
    }

    #[test]
    fn max_output_tokens_and_tools_land_where_the_native_wire_puts_them() {
        let mut request = request(vec![Message::user("hi")]);
        request.max_output_tokens = Some(64);
        request.tools = Arc::from(vec![ToolDefinition {
            name: ToolName::new("read").unwrap(),
            description: "read a file".to_owned(),
            input_schema: json!({"type": "object"}),
        }]);
        let body = body(&request);
        assert_eq!(body["parameters"]["max_tokens"], 64);
        assert_eq!(body["parameters"]["tools"][0]["type"], "function");
        assert_eq!(body["parameters"]["tools"][0]["function"]["name"], "read");
        assert_eq!(
            body["parameters"]["tools"][0]["function"]["parameters"]["type"],
            "object"
        );
    }

    #[test]
    fn a_tool_call_and_its_result_replay_by_id() {
        let call = ToolCall {
            id: "call_1".to_owned(),
            name: ToolName::new("read").unwrap(),
            arguments: ToolArguments::new(r#"{"path":"a"}"#).unwrap(),
        };
        let body = body(&request(vec![
            Message::user("read it"),
            Message {
                role: Role::Assistant,
                content: Content::new([Part::ToolCall { call }]),
                metadata: None,
            },
            Message {
                role: Role::Tool,
                content: Content::new([Part::ToolResult {
                    result: crate::message::ToolResult::ok("call_1", Content::text("done")),
                }]),
                metadata: None,
            },
        ]));
        let messages = body["input"]["messages"].as_array().unwrap();
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[1]["content"], "");
        assert_eq!(messages[1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(
            messages[1]["tool_calls"][0]["function"]["arguments"],
            r#"{"path":"a"}"#
        );
        assert_eq!(messages[2]["role"], "tool");
        assert_eq!(messages[2]["tool_call_id"], "call_1");
        assert_eq!(messages[2]["content"], "done");
    }

    #[test]
    fn tool_result_prose_and_data_are_joined_with_newline_boundaries() {
        let body = body(&request(vec![
            Message::user("read it"),
            Message {
                role: Role::Tool,
                content: Content::new([Part::ToolResult {
                    result: crate::message::ToolResult::ok(
                        "call_1",
                        Content::new([
                            Part::Text {
                                text: "one ".to_owned(),
                                citations: Vec::new(),
                                transcript: None,
                            },
                            Part::Text {
                                text: "two".to_owned(),
                                citations: Vec::new(),
                                transcript: None,
                            },
                            data(json!({"a": 1})),
                            data(json!({"b": 2})),
                            Part::Text {
                                text: "three ".to_owned(),
                                citations: Vec::new(),
                                transcript: None,
                            },
                            Part::Text {
                                text: "four".to_owned(),
                                citations: Vec::new(),
                                transcript: None,
                            },
                        ]),
                    ),
                }]),
                metadata: None,
            },
        ]));
        assert_eq!(
            body["input"]["messages"][1]["content"],
            "one two\n{\"a\":1}\n{\"b\":2}\nthree four"
        );
    }

    #[test]
    fn tool_result_data_alone_is_its_json_text() {
        let body = body(&request(vec![
            Message::user("read it"),
            Message {
                role: Role::Tool,
                content: Content::new([Part::ToolResult {
                    result: crate::message::ToolResult::ok(
                        "call_1",
                        Content::new([data(json!({"a": 1}))]),
                    ),
                }]),
                metadata: None,
            },
        ]));
        assert_eq!(body["input"]["messages"][1]["content"], "{\"a\":1}");
    }

    #[test]
    fn a_tool_result_image_is_refused_as_unsupported() {
        let error = build(
            &model(),
            &request(vec![
                Message::user("read it"),
                Message {
                    role: Role::Tool,
                    content: Content::new([Part::ToolResult {
                        result: crate::message::ToolResult::ok(
                            "call_1",
                            Content::new([
                                Part::Text {
                                    text: "screenshot".to_owned(),
                                    citations: Vec::new(),
                                    transcript: None,
                                },
                                Part::Image {
                                    source: MediaSource::Inline {
                                        media_type: "image/png".to_owned(),
                                        bytes: vec![1, 2, 3],
                                    },
                                },
                            ]),
                        ),
                    }]),
                    metadata: None,
                },
            ]),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert_eq!(
            error.field.as_deref(),
            Some("messages[1].content[0].content[1]")
        );
    }

    #[test]
    fn reasoning_replays_in_its_own_field_and_not_in_the_visible_content() {
        let prepared = prepared(&request(vec![
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: Content::new([
                    Part::Reasoning {
                        text: "weighing".to_owned(),
                        signature: None,
                        id: None,
                        source: Some("dashscope".to_owned()),
                    },
                    Part::Text {
                        text: "hello".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                ]),
                metadata: None,
            },
        ]));
        assert!(prepared.warnings.is_empty());
        let message = &prepared.body["input"]["messages"][1];
        assert_eq!(message["content"], "hello");
        assert_eq!(message["reasoning_content"], "weighing");
    }

    #[test]
    fn reasoning_with_no_source_replays_without_a_warning() {
        let prepared = prepared(&request(vec![
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: Content::new([
                    Part::Reasoning {
                        text: "weighing".to_owned(),
                        signature: None,
                        id: None,
                        source: None,
                    },
                    Part::Text {
                        text: "hello".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                ]),
                metadata: None,
            },
        ]));
        assert!(prepared.warnings.is_empty());
        let message = &prepared.body["input"]["messages"][1];
        assert_eq!(message["content"], "hello");
        assert_eq!(message["reasoning_content"], "weighing");
    }

    #[test]
    fn an_empty_signature_does_not_block_non_empty_reasoning_replay() {
        let prepared = prepared(&request(vec![
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: Content::new([Part::Reasoning {
                    text: "weighing".to_owned(),
                    signature: Some(String::new()),
                    id: Some("rs_1".to_owned()),
                    source: Some("dashscope".to_owned()),
                }]),
                metadata: None,
            },
        ]));
        assert!(prepared.warnings.is_empty());
        assert_eq!(
            prepared.body["input"]["messages"][1]["reasoning_content"],
            "weighing"
        );
    }

    #[test]
    fn reasoning_from_another_vendor_is_skipped_and_warned_about() {
        let prepared = prepared(&request(vec![
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: Content::new([
                    Part::Text {
                        text: "answer".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                    Part::Reasoning {
                        text: "weighing".to_owned(),
                        signature: Some("sig".to_owned()),
                        id: Some("rs_1".to_owned()),
                        source: Some("openai".to_owned()),
                    },
                ]),
                metadata: None,
            },
        ]));
        assert_eq!(prepared.warnings.len(), 1);
        let warning = &prepared.warnings[0];
        assert_eq!(warning.field, Field::Messages);
        assert_eq!(warning.code, "reasoning_not_replayable");
        assert!(
            warning.message.contains("messages[1].content[1]"),
            "{warning:?}"
        );
        assert!(warning.message.contains("openai"), "{warning:?}");
        assert!(warning.message.contains("dashscope"), "{warning:?}");
        let message = &prepared.body["input"]["messages"][1];
        assert_eq!(message["content"], "answer");
        assert!(message.get("reasoning_content").is_none());
    }

    #[test]
    fn reasoning_with_empty_text_is_skipped_and_warned_about() {
        for source in [None, Some("dashscope".to_owned())] {
            let prepared = prepared(&request(vec![
                Message::user("hi"),
                Message {
                    role: Role::Assistant,
                    content: Content::new([
                        Part::Text {
                            text: "answer".to_owned(),
                            citations: Vec::new(),
                            transcript: None,
                        },
                        Part::Reasoning {
                            text: String::new(),
                            signature: Some("sig".to_owned()),
                            id: Some("rs_1".to_owned()),
                            source: source.clone(),
                        },
                    ]),
                    metadata: None,
                },
            ]));
            assert_eq!(prepared.warnings.len(), 1, "{source:?}");
            let warning = &prepared.warnings[0];
            assert_eq!(warning.field, Field::Messages, "{source:?}");
            assert_eq!(warning.code, "reasoning_not_replayable", "{source:?}");
            assert!(
                warning.message.contains("messages[1].content[1]"),
                "{source:?}: {warning:?}"
            );
            assert!(
                warning.message.contains("no text"),
                "{source:?}: {warning:?}"
            );
            let message = &prepared.body["input"]["messages"][1];
            assert_eq!(message["content"], "answer", "{source:?}");
            assert!(message.get("reasoning_content").is_none(), "{source:?}");
        }
    }

    #[test]
    fn an_assistant_turn_with_only_skipped_reasoning_is_omitted_and_warned_about() {
        for reasoning in [
            Part::Reasoning {
                text: "weighing".to_owned(),
                signature: None,
                id: None,
                source: Some("openai".to_owned()),
            },
            Part::Reasoning {
                text: String::new(),
                signature: Some("sig".to_owned()),
                id: Some("rs_1".to_owned()),
                source: Some("dashscope".to_owned()),
            },
        ] {
            let prepared = prepared(&request(vec![
                Message::user("hi"),
                Message {
                    role: Role::Assistant,
                    content: Content::new([reasoning.clone()]),
                    metadata: None,
                },
            ]));
            assert_eq!(prepared.warnings.len(), 1);
            assert_eq!(prepared.warnings[0].code, "reasoning_not_replayable");
            assert_eq!(
                prepared.body["input"]["messages"].as_array().unwrap().len(),
                1,
                "only the user turn is sent: {}",
                prepared.body
            );
            assert_eq!(prepared.body["input"]["messages"][0]["role"], "user");
        }
    }

    #[test]
    fn a_request_with_only_skipped_reasoning_uses_the_empty_request_error() {
        let error = build(
            &model(),
            &request(vec![Message {
                role: Role::Assistant,
                content: Content::new([Part::Reasoning {
                    text: String::new(),
                    signature: Some("sig".to_owned()),
                    id: Some("rs_1".to_owned()),
                    source: Some("dashscope".to_owned()),
                }]),
                metadata: None,
            }]),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("messages"));
        assert!(error.message.contains("no messages"), "{error:?}");
    }

    #[test]
    fn assistant_prose_and_data_are_joined_with_newline_boundaries() {
        let body = body(&request(vec![
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: Content::new([
                    Part::Text {
                        text: "one ".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                    Part::Text {
                        text: "two".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                    data(json!({"a": 1})),
                    data(json!({"b": 2})),
                    Part::Text {
                        text: "three ".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                    Part::Text {
                        text: "four".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                ]),
                metadata: None,
            },
        ]));
        assert_eq!(
            body["input"]["messages"][1]["content"],
            "one two\n{\"a\":1}\n{\"b\":2}\nthree four"
        );
    }

    #[test]
    fn assistant_data_alone_is_its_json_text() {
        let body = body(&request(vec![
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: Content::new([data(json!({"a": 1}))]),
                metadata: None,
            },
        ]));
        assert_eq!(body["input"]["messages"][1]["content"], "{\"a\":1}");
    }

    #[test]
    fn a_picture_is_content_the_sole_conversation_route_carries_without_options() {
        let body = body(&request(vec![Message {
            role: Role::User,
            content: Content::new([Part::Image {
                source: MediaSource::Url {
                    media_type: "image/png".to_owned(),
                    url: "https://example.com/a.png".to_owned(),
                },
            }]),
            metadata: None,
        }]));
        assert_eq!(
            body["input"]["messages"][0]["content"][0]["image"],
            "https://example.com/a.png"
        );
    }

    #[test]
    fn every_media_kind_reaches_the_conversation_route_as_a_url_or_a_data_uri() {
        let media = |kind: &str, source| match kind {
            "image" => Part::Image { source },
            "audio" => Part::Audio {
                source,
                format: Some("mp3".to_owned()),
                duration_millis: None,
                subtitles: None,
            },
            "video" => Part::Video { source },
            "file" => Part::File { source, name: None },
            _ => unreachable!(),
        };
        let body = body(&with_options(
            GenerationOptions::default(),
            vec![Message {
                role: Role::User,
                content: Content::new([
                    media(
                        "image",
                        MediaSource::Url {
                            media_type: "image/png".to_owned(),
                            url: "https://example.com/a.png".to_owned(),
                        },
                    ),
                    media(
                        "audio",
                        MediaSource::Inline {
                            media_type: "audio/mpeg".to_owned(),
                            bytes: vec![1, 2, 3],
                        },
                    ),
                    media(
                        "video",
                        MediaSource::Url {
                            media_type: "video/mp4".to_owned(),
                            url: "https://example.com/a.mp4".to_owned(),
                        },
                    ),
                    media(
                        "file",
                        MediaSource::Url {
                            media_type: "application/pdf".to_owned(),
                            url: "https://example.com/a.pdf".to_owned(),
                        },
                    ),
                ]),
                metadata: None,
            }],
        ));
        let content = body["input"]["messages"][0]["content"].as_array().unwrap();
        assert_eq!(content[0]["image"], "https://example.com/a.png");
        assert_eq!(content[1]["audio"], "data:audio/mpeg;base64,AQID");
        assert_eq!(content[2]["video"], "https://example.com/a.mp4");
        assert_eq!(content[3]["file"], "https://example.com/a.pdf");
    }

    #[test]
    fn content_options_attach_to_the_part_they_name() {
        let mut options = GenerationOptions::default();
        options.content_options.insert(
            PartAddress {
                message_index: 0,
                part_index: 0,
            },
            ContentOptions {
                min_pixels: Some(128),
                max_pixels: Some(1024),
                detail: Some(ImageDetail::High),
                cache_control: true,
                ..ContentOptions::default()
            },
        );
        let body = body(&with_options(
            options,
            vec![Message {
                role: Role::User,
                content: Content::new([Part::Image {
                    source: MediaSource::Url {
                        media_type: "image/png".to_owned(),
                        url: "https://example.com/a.png".to_owned(),
                    },
                }]),
                metadata: None,
            }],
        ));
        let item = &body["input"]["messages"][0]["content"][0];
        assert_eq!(item["detail"], "high");
        assert_eq!(item["min_pixels"], 128);
        assert_eq!(item["max_pixels"], 1024);
        assert_eq!(item["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn content_options_on_prose_force_an_item_array_instead_of_a_string() {
        let mut options = GenerationOptions::default();
        options.content_options.insert(
            PartAddress {
                message_index: 0,
                part_index: 0,
            },
            ContentOptions {
                cache_control: true,
                ..ContentOptions::default()
            },
        );
        let body = body(&with_options(
            options,
            vec![Message {
                role: Role::User,
                content: Content::new([
                    Part::Text {
                        text: "one ".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                    Part::Text {
                        text: "two".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                ]),
                metadata: None,
            }],
        ));
        assert_eq!(
            body["input"]["messages"][0]["content"],
            json!([
                {"text": "one ", "cache_control": {"type": "ephemeral"}},
                {"text": "two"},
            ])
        );
    }

    #[test]
    fn content_options_on_data_keep_it_an_item_with_its_settings() {
        let mut options = GenerationOptions::default();
        options.content_options.insert(
            PartAddress {
                message_index: 0,
                part_index: 1,
            },
            ContentOptions {
                cache_control: true,
                ..ContentOptions::default()
            },
        );
        let body = body(&with_options(
            options,
            vec![Message {
                role: Role::User,
                content: Content::new([
                    Part::Text {
                        text: "note".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                    data(json!({"note": "cached"})),
                ]),
                metadata: None,
            }],
        ));
        assert_eq!(
            body["input"]["messages"][0]["content"],
            json!([
                {"text": "note"},
                {"text": "{\"note\":\"cached\"}", "cache_control": {"type": "ephemeral"}},
            ])
        );
    }

    #[test]
    fn a_content_extension_field_is_sent_and_a_part_owned_key_is_refused() {
        let mut options = GenerationOptions::default();
        options.content_options.insert(
            PartAddress {
                message_index: 0,
                part_index: 0,
            },
            ContentOptions {
                additional_fields: BTreeMap::from([("custom_field".to_owned(), json!(7))]),
                ..ContentOptions::default()
            },
        );
        let image = Message {
            role: Role::User,
            content: Content::new([Part::Image {
                source: MediaSource::Url {
                    media_type: "image/png".to_owned(),
                    url: "https://example.com/a.png".to_owned(),
                },
            }]),
            metadata: None,
        };
        let body = body(&with_options(options.clone(), vec![image.clone()]));
        assert_eq!(
            body["input"]["messages"][0]["content"][0]["custom_field"],
            7
        );

        options.content_options.insert(
            PartAddress {
                message_index: 0,
                part_index: 0,
            },
            ContentOptions {
                additional_fields: BTreeMap::from([("image".to_owned(), json!("won"))]),
                ..ContentOptions::default()
            },
        );
        let error = build(
            &model(),
            &with_options(options, vec![image]),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/generation.content_options.0.0.additional_fields.image")
        );
    }

    #[test]
    fn a_picture_setting_on_a_video_is_refused_rather_than_ignored() {
        let mut options = GenerationOptions::default();
        options.content_options.insert(
            PartAddress {
                message_index: 0,
                part_index: 0,
            },
            ContentOptions {
                detail: Some(ImageDetail::High),
                ..ContentOptions::default()
            },
        );
        let error = build(
            &model(),
            &with_options(
                options,
                vec![Message {
                    role: Role::User,
                    content: Content::new([Part::Video {
                        source: MediaSource::Url {
                            media_type: "video/mp4".to_owned(),
                            url: "https://example.com/a.mp4".to_owned(),
                        },
                    }]),
                    metadata: None,
                }],
            ),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.field.as_deref().unwrap().contains("content_options"));
    }

    #[test]
    fn an_address_that_names_no_part_is_refused() {
        let mut options = GenerationOptions::default();
        options.content_options.insert(
            PartAddress {
                message_index: 3,
                part_index: 0,
            },
            ContentOptions::default(),
        );
        let error = build(
            &model(),
            &with_options(options, vec![Message::user("hi")]),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/generation.content_options.3.0")
        );
    }

    #[test]
    fn contradictory_picture_bounds_are_refused_locally() {
        let mut options = GenerationOptions::default();
        options.content_options.insert(
            PartAddress {
                message_index: 0,
                part_index: 0,
            },
            ContentOptions {
                min_pixels: Some(4096),
                max_pixels: Some(1024),
                ..ContentOptions::default()
            },
        );
        let error = build(
            &model(),
            &with_options(
                options,
                vec![Message {
                    role: Role::User,
                    content: Content::new([Part::Image {
                        source: MediaSource::Url {
                            media_type: "image/png".to_owned(),
                            url: "https://example.com/a.png".to_owned(),
                        },
                    }]),
                    metadata: None,
                }],
            ),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
    }

    #[test]
    fn a_visual_only_option_on_pure_text_is_refused_before_the_call() {
        for value in [true, false] {
            let error = build(
                &model(),
                &with_generation(GenerationOptions {
                    vl_high_resolution_images: Some(value),
                    ..GenerationOptions::default()
                }),
                &config(),
                false,
            )
            .unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid);
            assert_eq!(
                error.field.as_deref(),
                Some("options.dashscope/generation.vl_high_resolution_images")
            );
        }
    }

    #[test]
    fn a_visual_option_is_sent_when_a_picture_is_present() {
        let body = body(&with_options(
            GenerationOptions {
                vl_high_resolution_images: Some(true),
                ..GenerationOptions::default()
            },
            vec![Message {
                role: Role::User,
                content: Content::new([Part::Image {
                    source: MediaSource::Url {
                        media_type: "image/png".to_owned(),
                        url: "https://example.com/a.png".to_owned(),
                    },
                }]),
                metadata: None,
            }],
        ));
        assert_eq!(body["parameters"]["vl_high_resolution_images"], true);
    }

    #[test]
    fn typed_generation_options_reach_the_parameters_object() {
        let body = body(&with_generation(GenerationOptions {
            temperature: Some(0.2),
            top_p: Some(0.9),
            top_k: Some(40),
            repetition_penalty: Some(1.1),
            seed: Some(7),
            stop: vec!["END".to_owned()],
            n: Some(1),
            enable_thinking: Some(true),
            thinking_budget: Some(512),
            reasoning_effort: Some(ReasoningEffort::High),
            preserve_thinking: Some(true),
            tool_choice: Some(ToolChoice::Auto),
            parallel_tool_calls: Some(true),
            enable_search: Some(true),
            search: Some(SearchOptions {
                forced_search: Some(true),
                ..SearchOptions::default()
            }),
            response_format: Some(ResponseFormat::JsonObject),
            ..GenerationOptions::default()
        }));
        let parameters = &body["parameters"];
        assert_eq!(parameters["temperature"], 0.2);
        assert_eq!(parameters["top_p"], 0.9);
        assert_eq!(parameters["top_k"], 40);
        assert_eq!(parameters["repetition_penalty"], 1.1);
        assert_eq!(parameters["seed"], 7);
        assert_eq!(parameters["stop"][0], "END");
        assert_eq!(parameters["n"], 1);
        assert_eq!(parameters["enable_thinking"], true);
        assert_eq!(parameters["thinking_budget"], 512);
        assert_eq!(parameters["reasoning_effort"], "high");
        assert_eq!(parameters["preserve_thinking"], true);
        assert_eq!(parameters["tool_choice"], "auto");
        assert_eq!(parameters["parallel_tool_calls"], true);
        assert_eq!(parameters["enable_search"], true);
        assert_eq!(parameters["search_options"]["forced_search"], true);
        assert_eq!(parameters["response_format"]["type"], "json_object");
    }

    #[test]
    fn a_json_schema_carries_the_schema_it_was_given() {
        let body = body(&with_generation(GenerationOptions {
            response_format: Some(ResponseFormat::JsonSchema {
                schema: json!({"type": "object", "properties": {}}),
            }),
            ..GenerationOptions::default()
        }));
        assert_eq!(body["parameters"]["response_format"]["type"], "json_schema");
        assert_eq!(
            body["parameters"]["response_format"]["json_schema"]["schema"]["type"],
            "object"
        );
    }

    #[test]
    fn a_schema_that_is_not_an_object_is_refused() {
        let error = build(
            &model(),
            &with_generation(GenerationOptions {
                response_format: Some(ResponseFormat::JsonSchema {
                    schema: json!("not an object"),
                }),
                ..GenerationOptions::default()
            }),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.field.as_deref().unwrap().contains("response_format"));
    }

    #[test]
    fn extension_parameters_are_sent_and_a_driver_owned_key_is_refused() {
        let mut options = GenerationOptions::default();
        options
            .additional_parameters
            .insert("custom_knob".to_owned(), json!(3));
        let body = body(&with_generation(options));
        assert_eq!(body["parameters"]["custom_knob"], 3);

        for key in [
            "result_format",
            "incremental_output",
            "tools",
            "temperature",
            "vl_high_resolution_images",
        ] {
            let mut options = GenerationOptions::default();
            options
                .additional_parameters
                .insert(key.to_owned(), json!("won"));
            let error = build(&model(), &with_generation(options), &config(), false).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid, "{key}");
            let expected = format!("options.dashscope/generation.additional_parameters.{key}");
            assert_eq!(error.field.as_deref(), Some(expected.as_str()), "{key}");
        }
    }

    #[test]
    fn a_float_that_is_not_finite_or_in_range_is_refused_before_the_call() {
        for (temperature, top_p) in [
            (Some(f32::NAN), None),
            (Some(f32::INFINITY), None),
            (Some(-1.0), None),
            (None, Some(1.5)),
            (None, Some(-0.1)),
        ] {
            let error = build(
                &model(),
                &with_generation(GenerationOptions {
                    temperature,
                    top_p,
                    ..GenerationOptions::default()
                }),
                &config(),
                false,
            )
            .unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid);
        }
    }

    #[test]
    fn a_penalty_outside_the_wires_range_is_refused() {
        let error = build(
            &model(),
            &with_generation(GenerationOptions {
                presence_penalty: Some(2.5),
                ..GenerationOptions::default()
            }),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/generation.presence_penalty")
        );
    }

    #[test]
    fn a_search_extension_field_is_sent_and_a_search_field_is_refused() {
        let mut search = SearchOptions::default();
        search
            .additional_parameters
            .insert("custom_search".to_owned(), json!(true));
        let body = body(&with_generation(GenerationOptions {
            enable_search: Some(true),
            search: Some(search),
            ..GenerationOptions::default()
        }));
        assert_eq!(body["parameters"]["search_options"]["custom_search"], true);

        let mut search = SearchOptions::default();
        search
            .additional_parameters
            .insert("forced_search".to_owned(), json!(true));
        let error = build(
            &model(),
            &with_generation(GenerationOptions {
                enable_search: Some(true),
                search: Some(search),
                ..GenerationOptions::default()
            }),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/generation.search.additional_parameters.forced_search")
        );
    }

    #[test]
    fn a_search_configuration_that_is_not_enabled_is_refused() {
        let error = build(
            &model(),
            &with_generation(GenerationOptions {
                search: Some(SearchOptions::default()),
                ..GenerationOptions::default()
            }),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/generation.search")
        );
    }

    #[test]
    fn an_empty_stop_sequence_or_zero_choice_is_refused() {
        for options in [
            GenerationOptions {
                stop: vec![String::new()],
                ..GenerationOptions::default()
            },
            GenerationOptions {
                n: Some(0),
                ..GenerationOptions::default()
            },
            GenerationOptions {
                thinking_budget: Some(0),
                ..GenerationOptions::default()
            },
            GenerationOptions {
                top_k: Some(0),
                ..GenerationOptions::default()
            },
        ] {
            assert!(
                build(&model(), &with_generation(options), &config(), false).is_err(),
                "an impossible option was accepted"
            );
        }
    }

    #[test]
    fn a_named_tool_choice_must_name_a_tool_the_request_offers() {
        let mut request = with_generation(GenerationOptions {
            tool_choice: Some(ToolChoice::Named(ToolName::new("read").unwrap())),
            ..GenerationOptions::default()
        });
        let error = build(&model(), &request, &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.field.as_deref().unwrap().ends_with("tool_choice"));

        request.tools = Arc::from(vec![ToolDefinition {
            name: ToolName::new("read").unwrap(),
            description: "read a file".to_owned(),
            input_schema: json!({"type": "object"}),
        }]);
        assert!(build(&model(), &request, &config(), false).is_ok());
    }

    #[test]
    fn a_streaming_request_says_incremental_output_and_never_a_stream_field() {
        let prepared = build(
            &model(),
            &request(vec![Message::user("hi")]),
            &config(),
            true,
        )
        .unwrap();
        assert_eq!(prepared.body["parameters"]["incremental_output"], true);
        assert!(prepared.body["parameters"]["stream"].is_null());
    }

    #[test]
    fn a_model_naming_another_vendor_is_refused_by_field() {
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
    fn a_model_id_is_passed_through_with_its_slash_intact() {
        let model = ModelRef::new("dashscope/meta-llama/Llama-3.3-70B-Instruct").unwrap();
        let prepared = build(
            &model,
            &request(vec![Message::user("hi")]),
            &config(),
            false,
        )
        .unwrap();
        assert_eq!(prepared.body["model"], "meta-llama/Llama-3.3-70B-Instruct");
    }

    #[test]
    fn a_request_with_no_messages_and_no_instructions_is_refused() {
        let error = build(&model(), &request(Vec::new()), &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("messages"));
    }

    #[test]
    fn the_builder_does_not_read_output_because_the_route_check_does() {
        // There is one endpoint, so `output` cannot select one; `route::check` is where a shape the
        // endpoint does not produce is refused.
        let request = ModelRequest {
            output: Some(PartKind::Text),
            ..request(vec![Message::user("hi")])
        };
        assert!(body(&request)["input"]["messages"][0]["content"] == "hi");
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
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("tools[1].input_schema"));
    }

    fn citation() -> Citation {
        Citation {
            span: None,
            cited_text: None,
            location: CitationLocation::Url {
                url: "https://example.com/a".to_owned(),
                title: Some("A".to_owned()),
                encrypted_index: None,
            },
            source: Some("dashscope".to_owned()),
        }
    }

    fn text_with_citations(text: &str, citations: usize) -> Part {
        Part::Text {
            text: text.to_owned(),
            citations: vec![citation(); citations],
            transcript: None,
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

    fn assert_citation_warning(warning: &Warning, at: &str, count: usize) {
        assert_eq!(warning.field, Field::Messages);
        assert_eq!(warning.code, "citations_not_replayable");
        assert!(warning.message.contains(at), "{warning:?}");
        assert!(warning.message.contains(&count.to_string()), "{warning:?}");
    }

    #[test]
    fn assistant_prose_with_citations_sends_prose_only_and_warns_once_per_part() {
        let prepared = prepared(&request(vec![
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: Content::new([
                    text_with_citations("one ", 1),
                    data(json!({"a": 1})),
                    text_with_citations("two ", 2),
                    text_with_citations("three", 0),
                ]),
                metadata: None,
            },
        ]));
        assert_eq!(
            prepared.body["input"]["messages"][1]["content"],
            "one \n{\"a\":1}\ntwo three"
        );
        assert_eq!(prepared.warnings.len(), 2);
        assert_citation_warning(&prepared.warnings[0], "messages[1].content[0]", 1);
        assert_citation_warning(&prepared.warnings[1], "messages[1].content[2]", 2);
    }

    #[test]
    fn user_and_system_prose_with_citations_warn_at_their_part_coordinates() {
        let prepared = prepared(&request(vec![
            Message {
                role: Role::System,
                content: Content::new([text_with_citations("rules", 2)]),
                metadata: None,
            },
            Message {
                role: Role::User,
                content: Content::new([
                    data(json!({"k": 1})),
                    text_with_citations("question", 1),
                    text_with_citations("plain", 0),
                ]),
                metadata: None,
            },
        ]));
        assert_eq!(prepared.body["input"]["messages"][0]["content"], "rules");
        assert_eq!(
            prepared.body["input"]["messages"][1]["content"],
            json!([
                {"text": "{\"k\":1}"},
                {"text": "question"},
                {"text": "plain"},
            ])
        );
        assert_eq!(prepared.warnings.len(), 2);
        assert_citation_warning(&prepared.warnings[0], "messages[0].content[0]", 2);
        assert_citation_warning(&prepared.warnings[1], "messages[1].content[1]", 1);
    }

    #[test]
    fn instructions_with_citations_warn_at_the_instruction_coordinate() {
        let mut request = request(vec![Message::user("hi")]);
        request.instructions = Some(Arc::new(Content::new([
            text_with_citations("be ", 1),
            data(json!({"tone": "terse"})),
            text_with_citations(" terse", 2),
            text_with_citations("", 0),
        ])));
        let prepared = prepared(&request);
        assert_eq!(
            prepared.body["input"]["messages"][0]["content"],
            json!([
                {"text": "be "},
                {"text": "{\"tone\":\"terse\"}"},
                {"text": " terse"},
                {"text": ""},
            ])
        );
        assert_eq!(prepared.warnings.len(), 2);
        assert_citation_warning(&prepared.warnings[0], "instructions[0]", 1);
        assert_citation_warning(&prepared.warnings[1], "instructions[2]", 2);
    }

    #[test]
    fn tool_result_prose_with_citations_warns_at_the_nested_coordinate_and_keeps_paragraph_layout()
    {
        let prepared = prepared(&request(vec![
            Message::user("read it"),
            Message {
                role: Role::Tool,
                content: Content::new([Part::ToolResult {
                    result: crate::message::ToolResult::ok(
                        "call_1",
                        Content::new([
                            text_with_citations("one ", 1),
                            data(json!({"a": 1})),
                            text_with_citations("two ", 2),
                            text_with_citations("three", 0),
                        ]),
                    ),
                }]),
                metadata: None,
            },
        ]));
        assert_eq!(
            prepared.body["input"]["messages"][1]["content"],
            "one \n{\"a\":1}\ntwo three"
        );
        assert_eq!(prepared.warnings.len(), 2);
        assert_citation_warning(
            &prepared.warnings[0],
            "messages[1].content[0].content[0]",
            1,
        );
        assert_citation_warning(
            &prepared.warnings[1],
            "messages[1].content[0].content[2]",
            2,
        );
    }

    #[test]
    fn a_transcript_is_not_replayed_and_produces_no_warning() {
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
        let prepared = prepared(&request);
        assert!(prepared.warnings.is_empty(), "{:?}", prepared.warnings);
        let messages = prepared.body["input"]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[0]["content"], "instruction prose");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[1]["content"], "user prose");
        assert_eq!(messages[2]["role"], "assistant");
        assert_eq!(messages[2]["content"], "assistant prose");
        let body = prepared.body.to_string();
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
            assert!(!body.contains(marker), "{marker}: {body}");
        }
    }

    #[test]
    fn an_openai_source_citation_in_history_is_skipped_and_warned() {
        let openai_citation = Citation {
            span: None,
            cited_text: None,
            location: CitationLocation::Url {
                url: "https://example.com/openai".to_owned(),
                title: Some("OpenAI source".to_owned()),
                encrypted_index: None,
            },
            source: Some("openai".to_owned()),
        };
        let prepared = prepared(&request(vec![
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: Content::new([Part::Text {
                    text: "answer".to_owned(),
                    citations: vec![openai_citation.clone()],
                    transcript: None,
                }]),
                metadata: None,
            },
            Message {
                role: Role::User,
                content: Content::new([Part::Text {
                    text: "question".to_owned(),
                    citations: vec![openai_citation],
                    transcript: None,
                }]),
                metadata: None,
            },
        ]));
        assert_eq!(prepared.body["input"]["messages"][1]["content"], "answer");
        assert_eq!(prepared.body["input"]["messages"][2]["content"], "question");
        assert_eq!(prepared.warnings.len(), 2);
        assert_citation_warning(&prepared.warnings[0], "messages[1].content[0]", 1);
        assert_citation_warning(&prepared.warnings[1], "messages[2].content[0]", 1);
    }
}
