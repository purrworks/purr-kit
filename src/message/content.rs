use super::*;
use serde::{Deserialize, Serialize};

/// An ordered run of parts.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Content(pub Vec<Part>);

impl Content {
    /// Wrap parts.
    #[must_use]
    pub fn new(parts: impl IntoIterator<Item = Part>) -> Self {
        Self(parts.into_iter().collect())
    }

    /// One text part.
    #[must_use]
    pub fn text(value: impl Into<String>) -> Self {
        Self(vec![Part::Text {
            text: value.into(),
            citations: Vec::new(),
            transcript: None,
        }])
    }

    /// Concatenated prose parts.
    ///
    /// Reasoning, media, data and tool parts contribute nothing: this is the
    /// answer's prose, and a model's hidden reasoning is not prose.
    #[must_use]
    pub fn as_text(&self) -> String {
        let mut out = String::new();
        for part in &self.0 {
            if let Part::Text { text, .. } = part {
                out.push_str(text);
            }
        }
        out
    }

    /// Whether there is nothing here.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The tool calls this content asks for, in order.
    #[must_use]
    pub fn tool_calls(&self) -> Vec<&ToolCall> {
        self.0
            .iter()
            .filter_map(|part| match part {
                Part::ToolCall { call } => Some(call),
                _ => None,
            })
            .collect()
    }
}
