//! The registered route table and the BM25 index over its target names and descriptions.

use super::route::{RouteCandidate, RouteDecision, RouteTarget, normalise};
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{ModelRef, Operation};
use crate::search::{Bm25, Document};

/// Registered targets plus the ranker rebuilt when the table changes.
///
/// Registration is a setup-time operation, so rebuilding the index after each inserted target keeps
/// dispatch a read-only lookup with no lock or lazy initialisation. A target's position in `targets`
/// is the deterministic tie order every ranking and exact lookup falls back to.
pub(super) struct ModelTable {
    targets: Vec<RouteTarget>,
    index: Bm25,
}

/// The refusal for a hint that matched targets, none of which serve the call's operation.
fn operation_refusal(model_hint: &str, operation: Option<Operation>) -> Error {
    match operation {
        Some(operation) => Error::unsupported(format!(
            "no route candidate for model hint {model_hint:?} serves operation {operation:?}"
        ))
        .at("capabilities"),
        None => Error::new(
            ErrorKind::UnknownModel,
            format!("no registered route matches model hint {model_hint:?}"),
        )
        .at("model_hint"),
    }
}

impl ModelTable {
    /// An empty table with an empty index.
    pub(super) fn new() -> Self {
        Self {
            targets: Vec::new(),
            index: Bm25::new(Vec::<Document<'_>>::new()),
        }
    }

    /// How many targets are registered, for the router's `Debug` form.
    pub(super) fn len(&self) -> usize {
        self.targets.len()
    }

    /// Validate one target's own invariants, append it, and rebuild the index.
    ///
    /// The provider's existence is the router's check because providers live in its table; everything
    /// a target claims on its own is checked here.
    pub(super) fn insert(&mut self, target: RouteTarget) -> Result<()> {
        if target.name.trim().is_empty() {
            return Err(Error::invalid("a route target needs a name").at("name"));
        }
        if self
            .targets
            .iter()
            .any(|existing| existing.provider == target.provider && existing.model == target.model)
        {
            return Err(Error::new(
                ErrorKind::Conflict,
                format!(
                    "a route target for {} on provider {:?} is already registered",
                    target.model, target.provider
                ),
            )
            .at("model"));
        }
        let name = normalise(&target.name);
        if self
            .targets
            .iter()
            .any(|existing| normalise(&existing.name) == name)
        {
            return Err(Error::new(
                ErrorKind::Conflict,
                format!(
                    "a route target named {:?} is already registered",
                    target.name
                ),
            )
            .at("name"));
        }
        self.targets.push(target);
        self.index = Bm25::new(self.targets.iter().map(|target| Document {
            name: &target.name,
            description: &target.description,
        }));
        Ok(())
    }

    /// Every target ranked by BM25 score, with ties and unmatched targets in registration order.
    pub(super) fn candidates(&self, model_hint: &str) -> Vec<RouteCandidate> {
        let ranked = self.index.rank_with_scores(model_hint);
        let mut matched = vec![false; self.targets.len()];
        let mut candidates = Vec::with_capacity(self.targets.len());
        for (index, score) in ranked {
            if let Some(target) = self.targets.get(index) {
                matched[index] = true;
                candidates.push(RouteCandidate::from_target(target, score));
            }
        }
        for (index, target) in self.targets.iter().enumerate() {
            if !matched[index] {
                candidates.push(RouteCandidate::from_target(target, 0.0));
            }
        }
        candidates
    }

    /// The first target whose name, model reference or model id equals the hint and serves the
    /// operation when one is fixed, otherwise the best-scoring BM25 candidate that serves it.
    ///
    /// A matched hint whose targets all lack the operation is `Unsupported` at `capabilities`, not a
    /// hint that matched nothing: the failure is the target's capability rather than an unknown name.
    pub(super) fn default_decision(
        &self,
        model_hint: &str,
        candidates: &[RouteCandidate],
        operation: Option<Operation>,
    ) -> Result<RouteDecision> {
        let exact = self
            .targets
            .iter()
            .filter(|target| target.matches_hint(model_hint));
        let mut matched_exact = false;
        for target in exact {
            matched_exact = true;
            if operation.is_none_or(|operation| target.capabilities.supports(operation)) {
                return Ok(RouteDecision {
                    provider: target.provider.clone(),
                    model: target.model.clone(),
                });
            }
        }
        if matched_exact {
            return Err(operation_refusal(model_hint, operation));
        }

        let mut matched = false;
        for candidate in candidates.iter().filter(|candidate| candidate.score > 0.0) {
            matched = true;
            if operation.is_none_or(|operation| candidate.capabilities.supports(operation)) {
                return Ok(RouteDecision {
                    provider: candidate.provider.clone(),
                    model: candidate.model.clone(),
                });
            }
        }
        if matched {
            return Err(operation_refusal(model_hint, operation));
        }
        Err(Error::new(
            ErrorKind::UnknownModel,
            format!("no registered route matches model hint {model_hint:?}"),
        )
        .at("model_hint"))
    }

    /// The registered target for one provider and model pair.
    pub(super) fn target(&self, provider: &str, model: &ModelRef) -> Option<&RouteTarget> {
        self.targets
            .iter()
            .find(|target| target.provider == provider && &target.model == model)
    }
}
