use super::*;

/// Check that a conversation is **well formed** before it is forwarded.
///
/// Two rules, both about structure rather than policy:
///
/// 1. every message passes [`Message::validate`];
/// 2. every tool call is answered — an `assistant` message carrying `ToolCall`
///    parts must be followed by `Tool` messages whose results name those ids, a
///    result may not name a call that was never issued, and no assistant turn may
///    begin while calls are pending.
///
/// A provider answers a violation with a 400 that says "invalid request"; naming the
/// message index and the call id is the difference between a fix and a hunt.
pub fn validate_well_formed(messages: &[Message]) -> crate::error::Result<()> {
    let mut pending: Vec<(&str, usize)> = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        message
            .validate()
            .map_err(|error| locate_message(error, index))?;
        match message.role {
            Role::Assistant => {
                // A new assistant turn cannot begin while calls are unanswered, whether it calls
                // tools or only adds prose or reasoning.
                if !pending.is_empty() {
                    return Err(crate::error::Error::invalid(format!(
                        "message {index} is an assistant turn while {} earlier call(s) are still unanswered",
                        pending.len()
                    ))
                    .at(format!("messages[{index}]")));
                }
                for call in message.content.tool_calls() {
                    pending.push((&call.id, index));
                }
            }
            Role::Tool => {
                for (part_index, part) in message.content.0.iter().enumerate() {
                    if let Part::ToolResult { result } = part {
                        match pending.iter().position(|(id, _)| *id == result.call_id) {
                            Some(position) => {
                                pending.remove(position);
                            }
                            None => {
                                return Err(crate::error::Error::invalid(format!(
                                    "message {index} answers call {:?}, which was never issued",
                                    result.call_id
                                ))
                                .at(format!("messages[{index}].content[{part_index}]")));
                            }
                        }
                    }
                }
            }
            Role::System | Role::User => {
                if !pending.is_empty() {
                    return Err(crate::error::Error::invalid(format!(
                        "message {index} continues the conversation with {} call(s) unanswered",
                        pending.len()
                    ))
                    .at(format!("messages[{index}]")));
                }
            }
        }
    }
    if let Some((_, index)) = pending.first() {
        return Err(crate::error::Error::invalid(format!(
            "{} tool call(s) are never answered: {:?}",
            pending.len(),
            pending.iter().map(|(id, _)| *id).collect::<Vec<_>>()
        ))
        .at(format!("messages[{index}]")));
    }
    Ok(())
}

/// Prefix a message-local coordinate with the message's own index.
fn locate_message(mut error: crate::error::Error, index: usize) -> crate::error::Error {
    let field = match error.field.as_deref() {
        Some(path) => format!("messages[{index}].{path}"),
        None => format!("messages[{index}]"),
    };
    error.field = Some(field);
    error
}

/// Check that every tool the conversation names is one this caller offers.
///
/// Separate from [`validate_well_formed`] because the two fail for different reasons: structure is a
/// bug in the caller, a name is a question about what this program can do. A conversation imported
/// from elsewhere names tools this program may not have, and it is refused rather than forwarded to
/// a model that cannot call them.
pub fn validate_callable(
    messages: &[Message],
    callable: impl Fn(&str) -> bool,
) -> crate::error::Result<()> {
    for (index, message) in messages.iter().enumerate() {
        for (part_index, part) in message.content.0.iter().enumerate() {
            if let Part::ToolCall { call } = part
                && !callable(call.name.as_str())
            {
                return Err(crate::error::Error::invalid(format!(
                    "message {index} calls tool {:?}, which this session cannot use",
                    call.name
                ))
                .at(format!("messages[{index}].content[{part_index}]")));
            }
        }
    }
    Ok(())
}
