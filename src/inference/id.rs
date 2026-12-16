//! What names a model, and nothing else.
//!
//! A model reference is `vendor/name` — one string, because a request must be answerable by
//! exactly one provider. A bare name would need a registry lookup whose answer could differ
//! between two deployments that both serve `gpt-5`.
//!
//! There is nothing else here: a session has no identity in this crate, because a session is the
//! application's. A `ModelRef` is the only name a call carries.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// A model's own name, without the vendor.
///
/// "Without the vendor" is the only rule. Vendors publish names with separators inside them —
/// `meta-llama/Llama-3.3-70B-Instruct`, `anthropic.claude-3-5-sonnet-20240620-v1:0`,
/// `us.anthropic.claude-3-5-sonnet-20241022-v2:0` — and a crate that policed the alphabet would be
/// unable to describe the models it exists to describe. A slash here is part of the name; the vendor
/// is a separate field, and [`ModelRef`] is where the two are joined.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct ModelId(String);

impl ModelId {
    /// Wrap a name.
    ///
    /// # Errors
    ///
    /// The name is empty. Nothing else is refused: see the type's documentation for why a slash is
    /// not a mistake.
    pub fn new(value: impl Into<String>) -> Result<Self> {
        let value = value.into();
        if value.is_empty() {
            return Err(Error::invalid("a model id cannot be empty"));
        }
        Ok(Self(value))
    }

    /// The name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ModelId {
    type Error = Error;

    fn try_from(value: String) -> Result<Self> {
        Self::new(value)
    }
}

/// A model as a request names it: `vendor/name`.
///
/// One string because a request must be answerable by exactly one provider: a
/// bare name would need a registry lookup whose answer could differ between two
/// deployments that both serve `gpt-5`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct ModelRef(String);

impl ModelRef {
    /// Parse `vendor/name`.
    pub fn new(value: impl Into<String>) -> Result<Self> {
        let value = value.into();
        match value.split_once('/') {
            Some((vendor, name)) if !vendor.is_empty() && !name.is_empty() => Ok(Self(value)),
            _ => Err(Error::invalid(format!(
                "a model reference is `vendor/name`, got {value:?}"
            ))),
        }
    }

    /// The vendor half.
    #[must_use]
    pub fn vendor(&self) -> &str {
        self.0.split_once('/').map_or("", |(vendor, _)| vendor)
    }

    /// The model half.
    #[must_use]
    pub fn name(&self) -> &str {
        self.0.split_once('/').map_or(&self.0, |(_, name)| name)
    }

    /// The whole reference.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ModelRef {
    type Error = Error;

    fn try_from(value: String) -> Result<Self> {
        Self::new(value)
    }
}

impl std::fmt::Display for ModelRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]
mod tests {
    use super::*;

    #[test]
    fn a_model_ref_needs_both_halves() {
        assert!(ModelRef::new("openai/gpt-5").is_ok());
        assert!(ModelRef::new("gpt-5").is_err());
        assert!(ModelRef::new("/gpt-5").is_err());
        assert!(ModelRef::new("openai/").is_err());
    }

    #[test]
    fn a_model_id_keeps_the_separators_a_vendor_publishes() {
        // These are real ids, and every one of them is unreachable if the crate rejects a slash.
        for published in [
            "gpt-5",
            "meta-llama/Llama-3.3-70B-Instruct",
            "anthropic.claude-3-5-sonnet-20240620-v1:0",
            "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
        ] {
            let id = ModelId::new(published).unwrap();
            assert_eq!(id.as_str(), published, "the name is kept verbatim");
        }

        assert!(ModelId::new("").is_err(), "a name has to be something");
    }

    #[test]
    fn an_id_with_a_slash_joins_back_into_a_reference() {
        // The reason the slash is allowed: a reference is `vendor/name`, and the split takes the
        // *first* separator. An id that already contains one must still round trip, or a deployment
        // could name a model it cannot then call.
        let id = ModelId::new("meta-llama/Llama-3.3-70B-Instruct").unwrap();
        let reference = ModelRef::new(format!("together/{}", id.as_str())).unwrap();
        assert_eq!(reference.vendor(), "together");
        assert_eq!(reference.name(), id.as_str());
    }

    #[test]
    fn deserializing_a_model_name_runs_the_same_validation_as_the_constructor() {
        let id: ModelId = serde_json::from_str(r#""gpt-5""#).unwrap();
        assert_eq!(id.as_str(), "gpt-5");
        assert_eq!(serde_json::to_string(&id).unwrap(), r#""gpt-5""#);
        assert!(serde_json::from_str::<ModelId>("\"\"").is_err());

        let reference: ModelRef = serde_json::from_str(r#""openai/gpt-5""#).unwrap();
        assert_eq!(reference.vendor(), "openai");
        assert_eq!(reference.name(), "gpt-5");
        assert_eq!(
            serde_json::to_string(&reference).unwrap(),
            r#""openai/gpt-5""#
        );
        for refused in [r#""gpt-5""#, r#""/gpt-5""#, r#""openai/""#] {
            assert!(
                serde_json::from_str::<ModelRef>(refused).is_err(),
                "{refused} decoded"
            );
        }
    }
}
