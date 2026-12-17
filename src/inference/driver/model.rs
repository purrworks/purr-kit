//! The model-reference rules every vendor driver shares.
//!
//! A vendor label and a model name are all these helpers know: model lists, capabilities and wire
//! fields belong to the vendor that publishes them.

use crate::error::{Error, Result};
use crate::inference::{ModelId, ModelRef};

/// Refuse a call naming a vendor this driver does not answer to.
///
/// The vendor half of a `ModelRef` is what says this driver was meant at all, so a call naming
/// another vendor is refused at `model` rather than left to the 404 the server would give.
pub(crate) fn check_model(model: &ModelRef, vendor: &str) -> Result<()> {
    if model.vendor() != vendor {
        return Err(Error::invalid(format!(
            "this driver answers to {vendor:?}, and the call names {model}"
        ))
        .at("model"));
    }
    Ok(())
}

/// The reference a provider's own model name becomes, without losing a slash inside it.
///
/// A model id may contain a separator — `meta-llama/Llama-3.3-70B-Instruct` is a real one — so
/// re-parsing that name as a formatted reference would read its first half as the vendor. This
/// builds the two halves separately, which is why a response model is never round-tripped through a
/// formatted reference. The vendor label is checked to be one vendor: empty or containing a slash
/// would silently move the boundary between vendor and name.
pub(crate) fn answering_model(vendor: &str, name: &str) -> Result<ModelRef> {
    if vendor.is_empty() || vendor.contains('/') {
        return Err(
            Error::invalid(format!("{vendor:?} is not a single vendor label")).at("vendor"),
        );
    }
    let id = ModelId::new(name)?;
    ModelRef::new(format!("{vendor}/{}", id.as_str()))
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[test]
    fn an_answering_model_name_with_a_slash_is_not_a_vendor_change() {
        // Providers publish ids with separators in them. Joining `vendor/name` and parsing it back
        // would take the first half as the vendor, and a wrong vendor is a wrong bill.
        let model = answering_model("openai", "meta-llama/Llama-3.3-70B-Instruct").unwrap();
        assert_eq!(model.vendor(), "openai");
        assert_eq!(model.name(), "meta-llama/Llama-3.3-70B-Instruct");
        assert_eq!(model.as_str(), "openai/meta-llama/Llama-3.3-70B-Instruct");
    }

    #[test]
    fn a_model_from_another_vendor_is_refused_at_the_model() {
        let requested = ModelRef::new("anthropic/claude-sonnet-4-5").unwrap();
        let error = check_model(&requested, "openai").unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("model"));
        assert!(error.message.contains("\"openai\""), "{error:?}");
    }

    #[test]
    fn a_model_from_this_vendor_is_admitted_unchanged() {
        let requested = ModelRef::new("openai/gpt-5").unwrap();
        check_model(&requested, "openai").unwrap();
    }

    #[test]
    fn an_answering_model_refuses_a_vendor_label_that_is_not_one_vendor() {
        for vendor in ["", "team/openai"] {
            let error = answering_model(vendor, "gpt-5").unwrap_err();
            assert_eq!(error.kind, crate::ErrorKind::Invalid);
            assert_eq!(error.field.as_deref(), Some("vendor"));
        }
    }
}
