//! The route vocabulary: what can be selected, what a policy sees, and what it chooses.

use serde::{Deserialize, Serialize};

use crate::inference::{Capabilities, ModelRef};

/// One model the router may dispatch to.
///
/// The target is the router's unit of registration: a provider name, the model reference passed to
/// that provider, the text BM25 ranks, and the capabilities the router checks before an embedding or
/// decision call. Capabilities are the deployment's declaration rather than a probe, for the same
/// reason [`Capabilities`] is configuration everywhere else.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteTarget {
    /// The registered provider name that serves this target.
    pub provider: String,
    /// The model reference handed to the provider when this target is selected.
    pub model: ModelRef,
    /// The short name BM25 indexes at name weight and an exact hint may match.
    pub name: String,
    /// One line BM25 indexes for a fuzzy hint.
    pub description: String,
    /// What the model declares it can do.
    pub capabilities: Capabilities,
}

impl RouteTarget {
    /// Whether an exact hint names this target.
    ///
    /// The comparison is trimmed and case-folded so an alias, a full `vendor/name` reference and the
    /// model id half reach the same target regardless of how the caller spelled them.
    pub(super) fn matches_hint(&self, hint: &str) -> bool {
        let hint = normalise(hint);
        if hint.is_empty() {
            return false;
        }
        normalise(&self.name) == hint
            || normalise(self.model.as_str()) == hint
            || normalise(self.model.name()) == hint
    }
}

/// One registered target as a policy or classifier sees it.
///
/// Every registered target is present. The list is sorted by BM25 score, best first, with ties in
/// registration order; a target the hint matched no term of carries a score of `0.0` and follows the
/// matched ones in registration order. Keeping every target lets a policy filter or reweigh the whole
/// table instead of only the lexical page.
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
        }
    }
}

/// A policy's direct selection: one provider and one model.
///
/// The router still checks the pair against its registered targets, so a policy that names something
/// it never registered is refused rather than dispatched.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteDecision {
    /// The registered provider to dispatch through.
    pub provider: String,
    /// The registered target's model reference.
    pub model: ModelRef,
}

/// Fold text to the form exact hints compare in.
pub(super) fn normalise(text: &str) -> String {
    text.trim().to_lowercase()
}
