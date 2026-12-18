//! The tool nouns: what a tool is called, what it claims to accept, one call, and its result.
//!
//! All of them are declarative, which is why they live in `message` rather than in `tool`: they are
//! input a model reads, or the answer it produced. What lives in `tool` is the code that runs one.

use serde::{Deserialize, Serialize};

use super::Content;
use crate::error::{Error, Result};

/// What a model is told a tool accepts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// The name the model calls.
    pub name: ToolName,
    /// One or two sentences: what it does, when to use it.
    pub description: String,
    /// A JSON Schema **object**. Kept as raw JSON so a request never exposes an untyped
    /// provider-parameter map.
    #[serde(default = "empty_object")]
    pub input_schema: serde_json::Value,
}

fn empty_object() -> serde_json::Value {
    serde_json::Value::Object(serde_json::Map::new())
}

impl ToolDefinition {
    /// Check the shape a provider will rely on.
    pub fn validate(&self) -> Result<()> {
        if !self.input_schema.is_object() {
            return Err(Error::invalid(format!(
                "tool {:?} input schema must be a JSON object",
                self.name
            ))
            .at("input_schema"));
        }
        Ok(())
    }
}

/// The validated name a tool definition and a tool call both use.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct ToolName(String);

impl ToolName {
    /// Validate and wrap a tool name.
    ///
    /// The alphabet is the one every provider this crate speaks accepts: ASCII letters, digits,
    /// `_` and `-`, at most 128 bytes. A name outside it cannot cross a vendor boundary, so it is
    /// refused here rather than left for a provider to reject after a call is spent.
    pub fn new(value: impl Into<String>) -> Result<Self> {
        let value = value.into();
        if value.is_empty() {
            return Err(Error::invalid("a tool name must not be empty").at("name"));
        }
        if value.len() > 128 {
            return Err(Error::invalid("a tool name must be at most 128 bytes").at("name"));
        }
        if !value.chars().all(|character| {
            character.is_ascii_alphanumeric() || character == '_' || character == '-'
        }) {
            return Err(
                Error::invalid("a tool name is letters, digits, `_` and `-` only").at("name"),
            );
        }
        Ok(Self(value))
    }

    /// The registered name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ToolName {
    type Error = Error;

    fn try_from(value: String) -> Result<Self> {
        Self::new(value)
    }
}

impl std::fmt::Display for ToolName {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// The argument object of one call, exactly as it arrived.
///
/// Kept as raw JSON rather than as a parsed value, so a call can be forwarded without being
/// re-encoded. `{"a":1}` and `{"a": 1}` are the same object and different bytes, and re-encoding
/// would quietly pick one for the caller — which matters when the argument object is the thing a
/// remote executor is asked to run.
///
/// Equality is therefore **byte** equality, not semantic equality. Two objects that differ only in
/// whitespace compare unequal, because they are not the same bytes.
///
/// A tool decodes this into its own type; the crate never guesses which.
#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "Box<serde_json::value::RawValue>")]
pub struct ToolArguments(Option<Box<serde_json::value::RawValue>>);

impl PartialEq for ToolArguments {
    fn eq(&self, other: &Self) -> bool {
        self.raw() == other.raw()
    }
}

impl Default for ToolArguments {
    fn default() -> Self {
        Self::empty()
    }
}

impl Serialize for ToolArguments {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match &self.0 {
            Some(raw) => raw.serialize(serializer),
            // `None` is the empty object; serialise it without a fallible raw construction.
            None => {
                use serde::ser::SerializeMap;
                serializer.serialize_map(Some(0))?.end()
            }
        }
    }
}

impl TryFrom<Box<serde_json::value::RawValue>> for ToolArguments {
    type Error = Error;

    fn try_from(raw: Box<serde_json::value::RawValue>) -> Result<Self> {
        if !is_object(raw.get()) {
            return Err(Error::invalid("tool arguments must be a JSON object").at("arguments"));
        }
        Ok(Self(Some(raw)))
    }
}

/// Whether raw JSON text begins with an object, without parsing it.
///
/// `RawValue` is already valid JSON. Parsing the whole value just to look at its first token would
/// allocate the entire argument tree and reject legal JSON numbers such as `1e400` that the raw form
/// can carry forward unchanged.
fn is_object(raw: &str) -> bool {
    raw.bytes()
        .find(|byte| !matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
        .is_some_and(|byte| byte == b'{')
}

impl ToolArguments {
    /// Wrap an argument object, checking that it is a JSON object.
    ///
    /// # Errors
    ///
    /// The text is not valid JSON, or it is valid JSON that is not an object.
    pub fn new(json: &str) -> Result<Self> {
        let raw = Self::keep(json.to_owned())?;
        Self::try_from(raw)
    }

    /// An empty object.
    #[must_use]
    pub fn empty() -> Self {
        Self(None)
    }

    /// The object as it was written.
    #[must_use]
    pub fn raw(&self) -> &str {
        match &self.0 {
            Some(raw) => raw.get(),
            None => "{}",
        }
    }

    /// Decode into a caller's type.
    ///
    /// # Errors
    ///
    /// The bytes do not decode into that type. The error names the field, not the tool.
    pub fn decode<T: for<'de> Deserialize<'de>>(&self) -> Result<T> {
        serde_json::from_str(self.raw()).map_err(|error| {
            let reason = match error.classify() {
                serde_json::error::Category::Io => "the arguments could not be read",
                serde_json::error::Category::Syntax => "the arguments are not valid JSON",
                serde_json::error::Category::Data => {
                    "the arguments do not match the expected shape"
                }
                serde_json::error::Category::Eof => {
                    "the arguments ended before the value was complete"
                }
            };
            // `serde_json::Error`'s display includes the unexpected value verbatim, which can be a
            // secret from a failed model call; the category and coordinate are enough to locate it.
            Error::invalid(format!(
                "tool arguments do not decode: {reason} at line {} column {}",
                error.line(),
                error.column()
            ))
            .at("arguments")
        })
    }

    /// Parse text into the raw form, propagating the parser's refusal.
    fn keep(json: String) -> Result<Box<serde_json::value::RawValue>> {
        serde_json::value::RawValue::from_string(json).map_err(|error| {
            Error::invalid(format!("tool arguments are not valid JSON: {error}")).at("arguments")
        })
    }
}

/// One call the model asked for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// The provider-assigned id. Results echo it, and a batch folds back in this
    /// order.
    pub id: String,
    /// Which tool.
    pub name: ToolName,
    /// What to pass. Opaque here: decoding it is the tool's business.
    #[serde(default)]
    pub arguments: ToolArguments,
}

/// What one call produced.
///
/// Three fields, and no more. A tool does not report cost here and does not ask
/// for visibility here: the first is accounting's vocabulary and the second is a
/// projection's, and both would make a result carry an opinion it cannot be
/// held to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    /// Which call this answers.
    pub call_id: String,
    /// What to hand the model. Content, not a string: a tool that returns an
    /// image and one that returns prose travel the same path.
    pub content: Content,
    /// Whether the model should read this as a failure.
    ///
    /// The error text is the recovery information, so a failure is content with
    /// this flag rather than an absent result.
    #[serde(default)]
    pub is_error: bool,
}

impl ToolResult {
    /// A successful result.
    #[must_use]
    pub fn ok(call_id: impl Into<String>, content: Content) -> Self {
        Self {
            call_id: call_id.into(),
            content,
            is_error: false,
        }
    }

    /// A failure the model must read.
    #[must_use]
    pub fn failed(call_id: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            call_id: call_id.into(),
            content: Content::text(message),
            is_error: true,
        }
    }
}
