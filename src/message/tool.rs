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
    /// The bytes do not decode into that type. The error names the field, not the tool, and keeps
    /// safe diagnostic detail such as a missing field name or a type category without echoing the
    /// argument values.
    pub fn decode<T: for<'de> Deserialize<'de>>(&self) -> Result<T> {
        serde_json::from_str(self.raw()).map_err(|error| {
            let reason = match error.classify() {
                serde_json::error::Category::Io => "the arguments could not be read".to_owned(),
                serde_json::error::Category::Syntax => {
                    "the arguments are not valid JSON".to_owned()
                }
                serde_json::error::Category::Eof => {
                    "the arguments ended before the value was complete".to_owned()
                }
                serde_json::error::Category::Data => {
                    let detail = decode_detail(&error, self.raw());
                    format!("the arguments do not match the expected shape{detail}")
                }
            };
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

/// Safe diagnostic detail for a data-decoding failure, or nothing when the message is only about
/// the value itself.
///
/// `serde_json::Error` carries one string, and its standard messages include the unexpected value
/// verbatim (`invalid type: string "secret", expected u64`). The value may be a secret from a model
/// call, so standard prefixes are parsed down to their safe parts and anything custom is scrubbed
/// of the raw argument values. A missing field name, a type category, an expected type or a
/// validation sentence stays readable for the model to recover from.
fn decode_detail(error: &serde_json::Error, raw: &str) -> String {
    let message = message_without_coordinate(error);
    let values = argument_values(raw);
    match safe_detail(&message, &values) {
        Some(detail) if !detail.is_empty() => format!(": {detail}"),
        _ => String::new(),
    }
}

/// The error text before serde_json's coordinate suffix, which the caller renders separately.
fn message_without_coordinate(error: &serde_json::Error) -> String {
    let full = error.to_string();
    if error.line() != 0 {
        let suffix = format!(" at line {} column {}", error.line(), error.column());
        if let Some(message) = full.strip_suffix(&suffix) {
            return message.to_owned();
        }
    }
    full
}

/// Keep the safe shape of a serde-generated message, or scrub a custom validation message.
fn safe_detail(message: &str, values: &[String]) -> Option<String> {
    // A missing or duplicate field names a schema coordinate that came from a `'static` identifier.
    if let Some(rest) = message.strip_prefix("missing field `")
        && let Some(field) = rest.strip_suffix('`')
        && !field.contains('`')
    {
        return Some(format!("missing field `{field}`"));
    }
    if let Some(rest) = message.strip_prefix("duplicate field `")
        && let Some(field) = rest.strip_suffix('`')
        && !field.contains('`')
    {
        return Some(format!("duplicate field `{field}`"));
    }
    if let Some(rest) = message.strip_prefix("unknown field `")
        && let Some((field, tail)) = rest.split_once('`')
    {
        let tail = if tail == ", there are no fields" {
            ", there are no fields".to_owned()
        } else if let Some(expected) = tail.strip_prefix(", expected ") {
            format!(", expected {}", scrub(expected, values))
        } else {
            String::new()
        };
        return Some(format!("unknown field `{field}`{tail}"));
    }
    if let Some(rest) = message.strip_prefix("unknown variant `") {
        let tail = rest
            .split_once('`')
            .map(|(_, tail)| tail)
            .unwrap_or_default();
        let tail = if let Some(expected) = tail.strip_prefix(", expected ") {
            format!(", expected {}", scrub(expected, values))
        } else if tail == ", there are no variants" {
            ", there are no variants".to_owned()
        } else {
            String::new()
        };
        return Some(format!("unknown variant{tail}"));
    }
    if let Some(rest) = message.strip_prefix("invalid type: ") {
        return Some(match rest.rsplit_once(", expected ") {
            Some((unexpected, expected)) => format!(
                "invalid type: {}, expected {}",
                unexpected_category(unexpected),
                scrub(expected, values)
            ),
            None => "invalid type".to_owned(),
        });
    }
    if let Some(rest) = message.strip_prefix("invalid value: ") {
        return Some(match rest.rsplit_once(", expected ") {
            Some((unexpected, expected)) => format!(
                "invalid value: {}, expected {}",
                unexpected_category(unexpected),
                scrub(expected, values)
            ),
            None => "invalid value".to_owned(),
        });
    }
    if let Some(rest) = message.strip_prefix("invalid length ") {
        return Some(match rest.split_once(", expected ") {
            Some((length, expected))
                if !length.is_empty() && length.bytes().all(|byte| byte.is_ascii_digit()) =>
            {
                format!(
                    "invalid length {length}, expected {}",
                    scrub(expected, values)
                )
            }
            _ => "invalid length".to_owned(),
        });
    }
    let scrubbed = scrub(message, values);
    (!scrubbed.trim().is_empty()).then_some(scrubbed)
}

/// The safe category of serde's unexpected-value rendering, never its value.
fn unexpected_category(unexpected: &str) -> &'static str {
    let unexpected = unexpected.trim();
    if unexpected == "null" || unexpected == "unit value" {
        "null"
    } else if unexpected.starts_with("string ") || unexpected == "string" {
        "string"
    } else if unexpected.starts_with("integer ") || unexpected == "integer" {
        "integer"
    } else if unexpected.starts_with("floating point ") {
        "floating point"
    } else if unexpected.starts_with("boolean ") {
        "boolean"
    } else if unexpected.starts_with("character ") {
        "character"
    } else if unexpected == "byte array" {
        "byte array"
    } else if unexpected == "Option value" {
        "option"
    } else if unexpected == "newtype struct" {
        "newtype struct"
    } else if unexpected == "sequence" {
        "sequence"
    } else if unexpected == "map" {
        "map"
    } else if unexpected == "enum" {
        "enum"
    } else if unexpected.ends_with(" variant") {
        "variant"
    } else {
        "unexpected value"
    }
}

/// Every string and number the raw arguments contain, longest first for a full replacement.
fn argument_values(raw: &str) -> Vec<String> {
    fn collect(value: &serde_json::Value, out: &mut Vec<String>) {
        match value {
            serde_json::Value::String(text) => out.push(text.clone()),
            serde_json::Value::Number(number) => out.push(number.to_string()),
            serde_json::Value::Array(items) => {
                for item in items {
                    collect(item, out);
                }
            }
            serde_json::Value::Object(map) => {
                for item in map.values() {
                    collect(item, out);
                }
            }
            serde_json::Value::Null | serde_json::Value::Bool(_) => {}
        }
    }

    let mut values = Vec::new();
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(raw) {
        collect(&value, &mut values);
    }
    values.retain(|value| !value.is_empty());
    values.sort_by_key(|value| std::cmp::Reverse(value.len()));
    values.dedup();
    values
}

/// Replace any raw argument value that a custom message interpolated.
fn scrub(message: &str, values: &[String]) -> String {
    let mut scrubbed = message.to_owned();
    for value in values {
        if value.len() < 3 {
            scrubbed = replace_bounded(&scrubbed, value, "<redacted>");
        } else {
            scrubbed = scrubbed.replace(value.as_str(), "<redacted>");
        }
    }
    scrubbed
}

/// Replace short values only at word boundaries, so a one- or two-character secret does not rewrite
/// ordinary prose inside a validation sentence.
fn replace_bounded(message: &str, needle: &str, replacement: &str) -> String {
    let mut output = String::with_capacity(message.len());
    let mut rest = message;
    while let Some(index) = rest.find(needle) {
        let before = rest[..index].chars().next_back();
        let after = rest[index + needle.len()..].chars().next();
        let bounded = |character: Option<char>| {
            !character.is_some_and(|character| character.is_alphanumeric() || character == '_')
        };
        output.push_str(&rest[..index]);
        if bounded(before) && bounded(after) {
            output.push_str(replacement);
        } else {
            output.push_str(needle);
        }
        rest = &rest[index + needle.len()..];
    }
    output.push_str(rest);
    output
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
