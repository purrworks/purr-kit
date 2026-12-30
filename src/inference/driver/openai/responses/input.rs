//! A conversation, turned into the `input` array.
//!
//! One purr message becomes zero, one or several wire items, because the two models disagree about
//! what a turn is: purr keeps a tool call inside the assistant message that asked for it, and the wire
//! makes every item top level. The translation is therefore a small expansion, and the order of the
//! parts is the order of the items.
//!
//! Nothing here is guessed. A part the wire can carry is carried; a part it cannot is an error naming
//! the message and the part, because flattening an image into prose is a request the caller did not
//! make and cannot see afterwards.
//!
//! Media wire shapes are pinned to OpenAI's official Responses API reference, its images and file
//! inputs guides, and the official SDK types. A user `input_image` uses `image_url` for both a URL
//! and a `data:<media-type>;base64,<base64>` data URL; there is no separate inline base64 field, and
//! `MediaSource` has no `file_id`, so none is ever sent. A user `input_file` uses `file_url` for a
//! URL, or `file_data` (a data URL) with `filename` for inline bytes; `filename` comes only from
//! `Part::File.name` and is never invented, and `file_id` is never guessed. A
//! `function_call_output.output` is a plain string for prose and an array of `input_text` and
//! `input_image` blocks once the result carries an image; image blocks use the same `image_url`
//! spelling and an optional `detail`. The wire schema also names `input_file` and `input_audio`
//! blocks in that array, but this driver does not map a tool result's file or audio part and
//! refuses them as `Unsupported` at the nested part coordinate.
//! `Include::MessageInputImageImageUrl` (`message.input_image.image_url`) is response-side output
//! data asking to include image URLs from input messages; it does not change the request image block
//! and is not auto-added. The schema does not restrict message content by role, but guide examples
//! are user-only and this driver takes the explicit application-layer contract for assistant media:
//! when a response carries an `Image`, `Audio`, `Video` or `File` part in an assistant message and
//! the caller wants the model to see that media again, the application must construct a new
//! `Role::User` message carrying the needed `Part`. The driver never reclassifies assistant media
//! as user content and never flattens it into descriptive text. Native assistant media replay is
//! not implemented in this milestone, so an assistant media part stays an `Unsupported` error at
//! its exact `messages[index].content[part]` coordinate. `Reasoning` replay is a separate
//! vendor-native exception: a part is replayed only when its `source` is absent or names this
//! vendor and both `id` and `signature` are present, otherwise it is dropped with a
//! `reasoning_not_replayable` warning. A tool returning an image is a `Role::Tool` message whose
//! `ToolResult` becomes the `function_call_output` array above, not assistant media replay. URLs
//! are never downloaded, and a part or wire shape not verified against those sources is refused as
//! `Unsupported` at its message coordinate rather than dropped or flattened.

use base64::Engine;
use serde_json::{Map, Value, json};

use crate::error::{Error, Result};
use crate::inference::{Field, Warning};
use crate::message::{Content, MediaSource, Message, Part, Role};

/// The `input` array, and what had to be left behind to build it.
pub(crate) fn items(messages: &[Message], vendor: &str) -> Result<(Vec<Value>, Vec<Warning>)> {
    let mut items = Vec::with_capacity(messages.len());
    let mut warnings = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        append(&mut items, message, index, vendor, &mut warnings)?;
    }
    Ok((items, warnings))
}

/// One message's items, appended in part order.
fn append(
    items: &mut Vec<Value>,
    message: &Message,
    index: usize,
    vendor: &str,
    warnings: &mut Vec<Warning>,
) -> Result<()> {
    match message.role {
        Role::System | Role::User => {
            items.push(role_message(message, index, warnings)?);
        }
        Role::Assistant => {
            // Text and data stay in one assistant item; a tool call and a reasoning part are items of
            // their own, and the wire has no nesting that would keep them together. The order of
            // the parts is the order of the items, so a run of prose is flushed before a call or a
            // reasoning part and a later run starts a second assistant item rather than jumping
            // ahead of them.
            let mut content = Vec::new();
            for (part_index, part) in message.content.0.iter().enumerate() {
                match part {
                    Part::Text {
                        text, citations, ..
                    } => {
                        if !citations.is_empty() {
                            warn_citations_not_replayable(
                                &format!("messages[{index}].content[{part_index}]"),
                                citations.len(),
                                warnings,
                            );
                        }
                        content.push(json!({"type": "input_text", "text": text}))
                    }
                    Part::Data { value, .. } => {
                        content.push(json!({"type": "input_text", "text": value.to_string()}));
                    }
                    Part::ToolCall { call } => {
                        flush_assistant(items, &mut content);
                        items.push(json!({
                            "type": "function_call",
                            "call_id": call.id,
                            "name": call.name.as_str(),
                            "arguments": call.arguments.raw(),
                        }));
                    }
                    Part::Reasoning {
                        text,
                        signature,
                        id,
                        source,
                    } => {
                        if let Some(source) = source.as_deref()
                            && source != vendor
                        {
                            warnings.push(Warning {
                                field: Field::Messages,
                                code: "reasoning_not_replayable".to_owned(),
                                message: format!(
                                    "message {index} part {part_index} carries reasoning from \
                                     {source:?}, not {vendor:?}, so it was not replayed"
                                ),
                            });
                            continue;
                        }
                        flush_assistant(items, &mut content);
                        // Replay needs both halves: the id names the item and the encrypted content is
                        // its body. One without the other is a fragment the provider refuses, so it is
                        // dropped and reported rather than sent and rejected.
                        match (id, signature) {
                            (Some(id), Some(signature)) => items.push(json!({
                                "type": "reasoning",
                                "id": id,
                                "encrypted_content": signature,
                                "summary": [{"type": "summary_text", "text": text}],
                            })),
                            _ => warnings.push(Warning {
                                field: Field::Messages,
                                code: "reasoning_not_replayable".to_owned(),
                                message: format!(
                                    "message {index} part {part_index} carries reasoning without an id \
                                     and its encrypted content, so it was not replayed"
                                ),
                            }),
                        }
                    }
                    other => return Err(cannot_carry(other, index, part_index)),
                }
            }
            flush_assistant(items, &mut content);
        }
        Role::Tool => {
            for (part_index, part) in message.content.0.iter().enumerate() {
                match part {
                    Part::ToolResult { result } => {
                        let at = format!("messages[{index}].content[{part_index}]");
                        items.push(json!({
                            "type": "function_call_output",
                            "call_id": result.call_id,
                            "output": tool_output(&result.content, &at, warnings)?,
                        }));
                    }
                    other => return Err(cannot_carry(other, index, part_index)),
                }
            }
        }
    }
    Ok(())
}

/// Emit the assistant prose accumulated so far, if any, in its own message item.
fn flush_assistant(items: &mut Vec<Value>, content: &mut Vec<Value>) {
    if !content.is_empty() {
        items.push(json!({
            "role": "assistant",
            "content": std::mem::take(content),
        }));
    }
}

/// A system or user message: one item, its parts as content.
///
/// Only user messages carry media by contract: the application re-sends assistant media in a new
/// user message, and any other part stays refused at its coordinate.
fn role_message(message: &Message, index: usize, warnings: &mut Vec<Warning>) -> Result<Value> {
    let role = match message.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant | Role::Tool => "user",
    };
    let mut content = Vec::with_capacity(message.content.0.len());
    for (part_index, part) in message.content.0.iter().enumerate() {
        match part {
            Part::Text {
                text, citations, ..
            } => {
                if !citations.is_empty() {
                    warn_citations_not_replayable(
                        &format!("messages[{index}].content[{part_index}]"),
                        citations.len(),
                        warnings,
                    );
                }
                content.push(json!({"type": "input_text", "text": text}))
            }
            Part::Data { value, .. } => {
                content.push(json!({"type": "input_text", "text": value.to_string()}));
            }
            Part::Image { source } if message.role == Role::User => {
                let at = format!("messages[{index}].content[{part_index}]");
                content.push(image_block(source, &at)?);
            }
            Part::File { source, name } if message.role == Role::User => {
                let at = format!("messages[{index}].content[{part_index}]");
                content.push(file_block(source, name.as_deref(), &at)?);
            }
            other => return Err(cannot_carry(other, index, part_index)),
        }
    }
    Ok(json!({"role": role, "content": content}))
}

/// A media source as the string this wire takes: a URL as given, inline bytes as a data URL.
///
/// Shared by images and files so both spell a data URL the same way, and reusable by any other
/// content block that carries a [`MediaSource`]. An empty source is refused where it was written
/// rather than sent as a string the provider cannot decode; nothing is fetched.
fn media_url(source: &MediaSource, at: &str) -> Result<String> {
    if source.media_type().is_empty() {
        return Err(Error::invalid("a media part names an empty media type").at(at));
    }
    match source {
        MediaSource::Inline { media_type, bytes } => {
            if bytes.is_empty() {
                return Err(Error::invalid("an inline media part carries no bytes").at(at));
            }
            Ok(format!(
                "data:{media_type};base64,{}",
                base64::engine::general_purpose::STANDARD.encode(bytes)
            ))
        }
        MediaSource::Url { url, .. } => {
            if url.is_empty() {
                return Err(Error::invalid("a media part carries an empty URL").at(at));
            }
            Ok(url.clone())
        }
    }
}

/// One image content block, shared by user messages and tool result outputs.
///
/// `detail` is omitted: the guide examples omit it and the wire defaults it to `auto`, so a value
/// here would be a guess the caller did not make. `file_id` has no source in [`MediaSource`].
fn image_block(source: &MediaSource, at: &str) -> Result<Value> {
    Ok(json!({"type": "input_image", "image_url": media_url(source, at)?}))
}

/// One user file: a URL as `file_url`, or inline bytes as a `file_data` data URL.
///
/// `filename` is the name the part carried and nothing else; inventing one from the media type
/// would name a file the caller never named, and `file_id` is never guessed.
fn file_block(source: &MediaSource, name: Option<&str>, at: &str) -> Result<Value> {
    let encoded = media_url(source, at)?;
    let mut block = Map::new();
    block.insert("type".to_owned(), json!("input_file"));
    match source {
        MediaSource::Url { .. } => {
            block.insert("file_url".to_owned(), json!(encoded));
        }
        MediaSource::Inline { .. } => {
            block.insert("file_data".to_owned(), json!(encoded));
        }
    }
    if let Some(name) = name {
        block.insert("filename".to_owned(), json!(name));
    }
    Ok(Value::Object(block))
}

/// A tool result's output: a plain string for prose, an ordered block array once it carries an image.
///
/// The wire takes either a string or an array of `input_text`, `input_image` and `input_file`
/// blocks. Prose stays the string it has always been, joining text and data parts without a
/// separator; once any part is an image, every part becomes its own block in order so text
/// boundaries survive. `input_file` and `input_audio` are named by the wire schema but not mapped
/// here, and every unmapped part is refused at its nested coordinate rather than dropped or
/// flattened into prose.
fn tool_output(content: &Content, at: &str, warnings: &mut Vec<Warning>) -> Result<Value> {
    if content
        .0
        .iter()
        .any(|part| matches!(part, Part::Image { .. }))
    {
        let mut blocks = Vec::with_capacity(content.0.len());
        for (part_index, part) in content.0.iter().enumerate() {
            blocks.push(match part {
                Part::Text {
                    text, citations, ..
                } => {
                    if !citations.is_empty() {
                        warn_citations_not_replayable(
                            &format!("{at}.content[{part_index}]"),
                            citations.len(),
                            warnings,
                        );
                    }
                    json!({"type": "input_text", "text": text})
                }
                Part::Data { value, .. } => {
                    json!({"type": "input_text", "text": value.to_string()})
                }
                Part::Image { source } => {
                    image_block(source, &format!("{at}.content[{part_index}]"))?
                }
                other => return Err(cannot_carry_result_part(other, at, part_index)),
            });
        }
        return Ok(Value::Array(blocks));
    }
    let mut text = String::new();
    for (part_index, part) in content.0.iter().enumerate() {
        match part {
            Part::Text {
                text: fragment,
                citations,
                ..
            } => {
                if !citations.is_empty() {
                    warn_citations_not_replayable(
                        &format!("{at}.content[{part_index}]"),
                        citations.len(),
                        warnings,
                    );
                }
                text.push_str(fragment);
            }
            Part::Data { value, .. } => text.push_str(&value.to_string()),
            other => return Err(cannot_carry_result_part(other, at, part_index)),
        }
    }
    Ok(Value::String(text))
}

/// Report one text part whose citations this input wire has no field to replay.
///
/// `ResponseInputText` carries no `annotations`, so even a same-vendor citation cannot ride back;
/// the prose is still sent and the loss is reported once per part.
pub(super) fn warn_citations_not_replayable(
    at: &str,
    citation_count: usize,
    warnings: &mut Vec<Warning>,
) {
    warnings.push(Warning {
        field: Field::Messages,
        code: "citations_not_replayable".to_owned(),
        message: format!(
            "{at} carries {citation_count} citation(s) that the OpenAI Responses input_text has no \
             annotations field to replay, so only its text was sent"
        ),
    });
}

/// A tool result part this surface cannot carry, refused at its nested coordinate.
fn cannot_carry_result_part(part: &Part, at: &str, index: usize) -> Error {
    Error::unsupported(format!(
        "the responses wire has no field for a {:?} part in a tool result",
        part.kind()
    ))
    .at(format!("{at}.content[{index}]"))
}

/// A part this surface cannot carry, refused where it was written.
fn cannot_carry(part: &Part, message: usize, index: usize) -> Error {
    Error::unsupported(format!(
        "the responses wire has no field for a {:?} part",
        part.kind()
    ))
    .at(format!("messages[{message}].content[{index}]"))
}
