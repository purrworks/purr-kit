//! The registered route table and the BM25 index over its target names and descriptions.

use std::sync::OnceLock;

use super::route::{Hint, HintKeys, RouteCandidate, RouteDecision, RouteTarget};
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{ModelRef, Operation};
use crate::search::{Bm25, Document};

/// Registered targets plus the ranker built lazily on the first query.
///
/// Registration is a setup-time operation, so rebuilding the index after every insert would make
/// registering N targets quadratic. The index is built on the first query instead and discarded when
/// another target is registered, so a batch of registrations builds it once and dispatch stays a
/// read-only lookup once warm. A target's position in `targets` is the deterministic tie order every
/// ranking and exact lookup falls back to.
pub(super) struct ModelTable {
    targets: Vec<Registered>,
    index: OnceLock<Bm25>,
}

/// One registered target with its precomputed exact-hint keys.
struct Registered {
    target: RouteTarget,
    keys: HintKeys,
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
    /// An empty table whose index is built on the first query.
    pub(super) fn new() -> Self {
        Self {
            targets: Vec::new(),
            index: OnceLock::new(),
        }
    }

    /// How many targets are registered, for the router's `Debug` form.
    pub(super) fn len(&self) -> usize {
        self.targets.len()
    }

    /// Validate one target's own invariants, append it, and discard any built index.
    ///
    /// The provider's existence is the router's check because providers live in its table; everything
    /// a target claims on its own is checked here.
    pub(super) fn insert(&mut self, target: RouteTarget) -> Result<()> {
        if target.name.trim().is_empty() {
            return Err(Error::invalid("a route target needs a name").at("name"));
        }
        if self.targets.iter().any(|existing| {
            existing.target.provider == target.provider && existing.target.model == target.model
        }) {
            return Err(Error::new(
                ErrorKind::Conflict,
                format!(
                    "a route target for {} on provider {:?} is already registered",
                    target.model, target.provider
                ),
            )
            .at("model"));
        }
        let keys = HintKeys::new(&target);
        if self
            .targets
            .iter()
            .any(|existing| existing.keys.name_key() == keys.name_key())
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
        self.targets.push(Registered { target, keys });
        self.index = OnceLock::new();
        Ok(())
    }

    /// The matching targets as `(index, score)` pairs, best score first with ties in registration
    /// order.
    pub(super) fn ranked(&self, model_hint: &str) -> Vec<(usize, f64)> {
        if self.targets.is_empty() {
            return Vec::new();
        }
        self.index
            .get_or_init(|| {
                Bm25::new(self.targets.iter().map(|entry| Document {
                    name: &entry.target.name,
                    description: &entry.target.description,
                }))
            })
            .rank_with_scores(model_hint)
    }

    /// Every target ranked by BM25 score, with ties and unmatched targets in registration order.
    pub(super) fn candidates(&self, ranked: &[(usize, f64)]) -> Vec<RouteCandidate> {
        let mut matched = vec![false; self.targets.len()];
        let mut candidates = Vec::with_capacity(self.targets.len());
        for &(index, score) in ranked {
            if let Some(entry) = self.targets.get(index) {
                matched[index] = true;
                candidates.push(RouteCandidate::from_target(&entry.target, score));
            }
        }
        for (index, entry) in self.targets.iter().enumerate() {
            if !matched[index] {
                candidates.push(RouteCandidate::from_target(&entry.target, 0.0));
            }
        }
        candidates
    }

    /// The registered targets that can serve one call kind, or every target when none is fixed.
    pub(super) fn targets_for(
        &self,
        operation: Option<Operation>,
    ) -> impl Iterator<Item = &RouteTarget> + '_ {
        self.targets
            .iter()
            .map(|entry| &entry.target)
            .filter(move |target| target.serves(operation))
    }

    /// The first target whose name, model reference or model id equals the hint and serves the
    /// operation when one is fixed, otherwise the best-scoring ranked target that serves it.
    ///
    /// `ranked` is supplied by the caller when it already asked [`ModelTable::ranked`] for a policy;
    /// the default path passes `None`, so an exact match allocates no candidates and never builds the
    /// BM25 index at all.
    ///
    /// A matched hint whose targets all lack the operation is `Unsupported` at `capabilities`, not a
    /// hint that matched nothing: the failure is the target's capability rather than an unknown name.
    pub(super) fn default_decision(
        &self,
        model_hint: &str,
        ranked: Option<&[(usize, f64)]>,
        operation: Option<Operation>,
    ) -> Result<RouteDecision> {
        let hint = Hint::new(model_hint);
        let mut matched_exact = false;
        for entry in &self.targets {
            if !entry.keys.matches(&hint) {
                continue;
            }
            matched_exact = true;
            if entry.target.serves(operation) {
                return Ok(RouteDecision {
                    provider: entry.target.provider.clone(),
                    model: entry.target.model.clone(),
                });
            }
        }
        if matched_exact {
            return Err(operation_refusal(model_hint, operation));
        }

        let computed;
        let ranked = match ranked {
            Some(ranked) => ranked,
            None => {
                computed = self.ranked(model_hint);
                &computed
            }
        };
        let mut matched = false;
        for &(index, _) in ranked {
            let Some(entry) = self.targets.get(index) else {
                continue;
            };
            matched = true;
            if entry.target.serves(operation) {
                return Ok(RouteDecision {
                    provider: entry.target.provider.clone(),
                    model: entry.target.model.clone(),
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
            .map(|entry| &entry.target)
            .find(|target| target.provider == provider && &target.model == model)
    }
}
