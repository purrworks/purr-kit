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
    let mut pending: Vec<&str> = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        message.validate()?;
        match message.role {
            Role::Assistant => {
                // A new assistant turn cannot begin while calls are unanswered, whether it calls
                // tools or only adds prose or reasoning.
                if !pending.is_empty() {
                    return Err(crate::error::Error::invalid(format!(
                        "message {index} is an assistant turn while {} earlier call(s) are still unanswered",
                        pending.len()
                    )));
                }
                for call in message.content.tool_calls() {
                    pending.push(&call.id);
                }
            }
            Role::Tool => {
                for part in &message.content.0 {
                    if let Part::ToolResult { result } = part {
                        match pending.iter().position(|id| *id == result.call_id) {
                            Some(position) => {
                                pending.remove(position);
                            }
                            None => {
                                return Err(crate::error::Error::invalid(format!(
                                    "message {index} answers call {:?}, which was never issued",
                                    result.call_id
                                )));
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
                    )));
                }
            }
        }
    }
    if !pending.is_empty() {
        return Err(crate::error::Error::invalid(format!(
            "{} tool call(s) are never answered: {:?}",
            pending.len(),
            pending
        )));
    }
    Ok(())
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
        for call in message.content.tool_calls() {
            if !callable(call.name.as_str()) {
                return Err(crate::error::Error::invalid(format!(
                    "message {index} calls tool {:?}, which this session cannot use",
                    call.name
                )));
            }
        }
    }
    Ok(())
}
