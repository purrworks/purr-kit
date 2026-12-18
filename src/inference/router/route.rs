//! The route vocabulary: what can be selected, what a policy sees, and what it chooses.

use serde::{Deserialize, Serialize};

use crate::inference::{Capabilities, ModelRef, Operation};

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
    /// Whether this target can be selected for a call with this operation.
    ///
    /// Generation has no operation argument, so every target is a candidate; embeddings and
    /// decisions only ever select a target that declares the operation.
    pub(super) fn serves(&self, operation: Option<Operation>) -> bool {
        operation.is_none_or(|operation| self.capabilities.supports(operation))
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
fn normalise(text: &str) -> String {
    text.trim().to_lowercase()
}
