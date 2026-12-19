//! The route vocabulary: what can be selected, what a policy sees, and what it chooses.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::inference::{Capabilities, Lifecycle, Limits, ModelDescriptor, ModelRef, Operation};

/// One model the router may dispatch to.
///
/// The target is the router's unit of registration: a provider name, the model reference passed to
/// that provider, the text BM25 ranks, and the model facts the deployment declares — capabilities,
/// limits and lifecycle. Capabilities are the deployment's declaration rather than a probe, for the
/// same reason [`Capabilities`] is configuration everywhere else.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteTarget {
    /// The registered provider name that serves this target.
    pub provider: String,
    /// The model reference handed to the provider when this target is selected.
    ///
    /// It must be the canonical reference the provider returns in its response, not an alias: a
    /// routed response naming another model is refused as unusable. Register the canonical model
    /// reference the provider returns when a provider aliases a model.
    pub model: ModelRef,
    /// The short name BM25 indexes at name weight and an exact hint may match.
    pub name: String,
    /// One line BM25 indexes for a fuzzy hint.
    pub description: String,
    /// What the model declares it can do.
    pub capabilities: Capabilities,
    /// How much the model can take.
    #[serde(default)]
    pub limits: Limits,
    /// When the model stops being callable.
    #[serde(default)]
    pub lifecycle: Lifecycle,
}

impl RouteTarget {
    /// Build a target from the descriptor that declares its model facts.
    ///
    /// # Errors
    ///
    /// The descriptor's id does not match the model name in `model`.
    pub fn from_descriptor(
        provider: impl Into<String>,
        model: ModelRef,
        name: impl Into<String>,
        description: impl Into<String>,
        descriptor: ModelDescriptor,
    ) -> Result<Self> {
        if descriptor.id.as_str() != model.name() {
            return Err(Error::invalid(format!(
                "descriptor id {:?} does not match model reference {model}",
                descriptor.id.as_str()
            ))
            .at("model"));
        }
        Ok(Self {
            provider: provider.into(),
            model,
            name: name.into(),
            description: description.into(),
            capabilities: descriptor.capabilities,
            limits: descriptor.limits,
            lifecycle: descriptor.lifecycle,
        })
    }
}

/// The exact-hint keys of one target, normalised once when it is registered.
///
/// A target is named by its alias, its full `vendor/name` reference and its model id half. All three
/// are trimmed and case-folded here rather than on every dispatch, so matching a hint over the table
/// allocates nothing per target.
#[derive(Debug)]
pub(super) struct HintKeys {
    name: String,
    reference: String,
    model: String,
}

impl HintKeys {
    /// Normalise a target's three exact-hint keys.
    pub(super) fn new(target: &RouteTarget) -> Self {
        Self {
            name: normalise(&target.name),
            reference: normalise(target.model.as_str()),
            model: normalise(target.model.name()),
        }
    }

    /// The normalised name key, for checking that no two targets claim one alias.
    pub(super) fn name_key(&self) -> &str {
        &self.name
    }

    /// Whether an exact hint names this target.
    ///
    /// The comparison is trimmed and case-folded so an alias, a full `vendor/name` reference and the
    /// model id half reach the same target regardless of how the caller spelled them.
    pub(super) fn matches(&self, hint: &Hint<'_>) -> bool {
        hint.matches(&self.name) || hint.matches(&self.reference) || hint.matches(&self.model)
    }
}

/// One exact hint prepared for comparison against the whole table.
///
/// ASCII is folded without allocating, which covers every model reference and alias in normal use;
/// non-ASCII text folds once here, not once per target field, and follows the same `to_lowercase`
/// rule registration used.
pub(super) struct Hint<'a> {
    trimmed: &'a str,
    folded: Option<String>,
}

impl<'a> Hint<'a> {
    /// Prepare a raw model hint.
    pub(super) fn new(hint: &'a str) -> Self {
        let trimmed = hint.trim();
        Self {
            trimmed,
            folded: (!trimmed.is_ascii()).then(|| trimmed.to_lowercase()),
        }
    }

    /// Whether one normalised key equals this hint.
    fn matches(&self, key: &str) -> bool {
        match &self.folded {
            Some(folded) => folded == key,
            None => {
                !self.trimmed.is_empty() && key.is_ascii() && self.trimmed.eq_ignore_ascii_case(key)
            }
        }
    }
}

/// One eligible target as a policy or classifier sees it.
///
/// Only targets that can serve the call are present; lifecycle, input and output kinds, limits,
/// operations, options and hosted web search have already filtered the registered table. The list is
/// sorted by BM25 score, best first, with ties in registration order; a target the hint matched no
/// term of carries a score of `0.0` and follows the matched ones in registration order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteCandidate {
    /// The registered provider name that serves this target.
    pub provider: String,
    /// The model reference handed to the provider when this target is selected.
    pub model: ModelRef,
    /// The target's short name.
    pub name: String,
    /// The target's description.
    pub description: String,
    /// The BM25 score for the hint, or `0.0` when no indexed term matched.
    pub score: f64,
    /// What the model declares it can do.
    pub capabilities: Capabilities,
    /// How much the model can take.
    #[serde(default)]
    pub limits: Limits,
    /// When the model stops being callable.
    #[serde(default)]
    pub lifecycle: Lifecycle,
}

impl RouteCandidate {
    /// Project a registered target with the score the index gave it.
    pub(super) fn from_target(target: &RouteTarget, score: f64) -> Self {
        Self {
            provider: target.provider.clone(),
            model: target.model.clone(),
            name: target.name.clone(),
            description: target.description.clone(),
            score,
            capabilities: target.capabilities.clone(),
            limits: target.limits,
            lifecycle: target.lifecycle,
        }
    }
}

/// A policy's direct selection: one provider, one model and the operation to serve.
///
/// The router revalidates the selection against its registered targets, eligibility constraints and
/// operation/output compatibility, so a policy that names something it never registered or that was
/// filtered out is refused rather than dispatched.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteDecision {
    /// The registered provider to dispatch through.
    pub provider: String,
    /// The registered target's model reference.
    pub model: ModelRef,
    /// The operation the target must serve for this dispatch.
    pub operation: Operation,
}

/// Fold text to the form exact hints compare in.
fn normalise(text: &str) -> String {
    text.trim().to_lowercase()
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use crate::inference::ModelId;

    use super::*;

    #[test]
    fn a_stored_target_without_limits_or_lifecycle_still_decodes() {
        let json = r#"{"provider":"primary","model":"vendor/model","name":"m","description":"a model","capabilities":{}}"#;
        let target: RouteTarget = serde_json::from_str(json).unwrap();
        assert_eq!(target.limits, Limits::default());
        assert_eq!(target.lifecycle, Lifecycle::default());

        let candidate_json = r#"{"provider":"primary","model":"vendor/model","name":"m","description":"a model","score":0.0,"capabilities":{}}"#;
        let candidate: RouteCandidate = serde_json::from_str(candidate_json).unwrap();
        assert_eq!(candidate.limits, Limits::default());
        assert_eq!(candidate.lifecycle, Lifecycle::default());
    }

    #[test]
    fn a_target_carries_the_descriptor_facts_when_the_id_matches() {
        let descriptor = ModelDescriptor {
            id: ModelId::new("model").unwrap(),
            label: Some("a label".to_owned()),
            capabilities: Capabilities {
                operations: vec![Operation::Embed],
                ..Capabilities::default()
            },
            limits: Limits {
                max_input_tokens: Some(128_000),
                max_input_bytes: Some(20_000_000),
                ..Limits::default()
            },
            lifecycle: Lifecycle {
                retires_at: Some(1_700_000_000_000),
            },
        };
        let target = RouteTarget::from_descriptor(
            "primary",
            ModelRef::new("vendor/model").unwrap(),
            "m",
            "a model",
            descriptor.clone(),
        )
        .unwrap();
        assert_eq!(target.capabilities, descriptor.capabilities);
        assert_eq!(target.limits, descriptor.limits);
        assert_eq!(target.lifecycle, descriptor.lifecycle);

        let mismatched = ModelDescriptor {
            id: ModelId::new("another").unwrap(),
            ..descriptor
        };
        let error = RouteTarget::from_descriptor(
            "primary",
            ModelRef::new("vendor/model").unwrap(),
            "m",
            "a model",
            mismatched,
        )
        .unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("model"));
    }

    #[test]
    fn a_route_decision_round_trips_its_operation() {
        let decision = RouteDecision {
            provider: "primary".to_owned(),
            model: ModelRef::new("vendor/model").unwrap(),
            operation: Operation::Video,
        };
        let json = serde_json::to_string(&decision).unwrap();
        assert!(json.contains(r#""operation":"video""#), "{json}");
        let decoded: RouteDecision = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, decision);
    }
}
