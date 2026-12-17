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

use serde_json::{Value, json};

use crate::error::{Error, Result};
use crate::inference::{Field, Warning};
use crate::message::{Content, Message, Part, Role};

/// The `input` array, and what had to be left behind to build it.
pub(crate) fn items(messages: &[Message]) -> Result<(Vec<Value>, Vec<Warning>)> {
    let mut items = Vec::with_capacity(messages.len());
    let mut warnings = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        append(&mut items, message, index, &mut warnings)?;
    }
    Ok((items, warnings))
}

/// One message's items, appended in part order.
fn append(
    items: &mut Vec<Value>,
    message: &Message,
    index: usize,
    warnings: &mut Vec<Warning>,
) -> Result<()> {
    match message.role {
        Role::System | Role::User => {
            items.push(role_message(message, index)?);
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
                    Part::Text { text } => {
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
                        ..
                    } => {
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
                    Part::ToolResult { result } => items.push(json!({
                        "type": "function_call_output",
                        "call_id": result.call_id,
                        "output": text_of(&result.content).ok_or_else(|| {
                            Error::unsupported(format!(
                                "message {index} part {part_index} carries a tool result the \
                                 responses wire has no field for"
                            ))
                            .at(format!("messages[{index}].content[{part_index}]"))
                        })?,
                    })),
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
fn role_message(message: &Message, index: usize) -> Result<Value> {
    let role = match message.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant | Role::Tool => "user",
    };
    let mut content = Vec::with_capacity(message.content.0.len());
    for (part_index, part) in message.content.0.iter().enumerate() {
        match part {
            Part::Text { text } => content.push(json!({"type": "input_text", "text": text})),
            Part::Data { value, .. } => {
                content.push(json!({"type": "input_text", "text": value.to_string()}));
            }
            other => return Err(cannot_carry(other, index, part_index)),
        }
    }
    Ok(json!({"role": role, "content": content}))
}

/// The parts of a result, joined when they are prose.
///
/// `None` when any of them is not: a tool result that carries an image has no home on this surface in
/// this version of the driver, and a silent flattening would tell the model it returned text.
fn text_of(content: &Content) -> Option<String> {
    let mut text = String::new();
    for part in &content.0 {
        match part {
            Part::Text { text: fragment, .. } => text.push_str(fragment),
            Part::Data { value, .. } => text.push_str(&value.to_string()),
            _ => return None,
        }
    }
    Some(text)
}

/// A part this surface cannot carry, refused where it was written.
fn cannot_carry(part: &Part, message: usize, index: usize) -> Error {
    Error::unsupported(format!(
        "the responses wire has no field for a {:?} part",
        part.kind()
    ))
    .at(format!("messages[{message}].content[{index}]"))
}
