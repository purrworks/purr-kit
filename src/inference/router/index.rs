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

/// Pick the refusal a caller can act on most directly: an `Invalid` measurement before a capability
/// refusal, then the first in the given order.
fn most_actionable(
    indices: impl Iterator<Item = usize>,
    errors: &[Option<Error>],
) -> Option<Error> {
    let mut fallback = None;
    for index in indices {
        if let Some(error) = errors.get(index).and_then(Option::as_ref) {
            if error.kind == ErrorKind::Invalid {
                return Some(error.clone());
            }
            if fallback.is_none() {
                fallback = Some(error.clone());
            }
        }
    }
    fallback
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

    /// Every target in registration order, for filtering and validation.
    pub(super) fn targets(&self) -> impl Iterator<Item = &RouteTarget> + '_ {
        self.targets.iter().map(|entry| &entry.target)
    }

    /// The target at one registered index.
    pub(super) fn target_at(&self, index: usize) -> Option<&RouteTarget> {
        self.targets.get(index).map(|entry| &entry.target)
    }

    /// Indices of targets whose alias, reference or model id exactly matches the hint.
    pub(super) fn exact_matches(&self, model_hint: &str) -> Vec<usize> {
        let hint = Hint::new(model_hint);
        self.targets
            .iter()
            .enumerate()
            .filter_map(|(index, entry)| entry.keys.matches(&hint).then_some(index))
            .collect()
    }

    /// Every eligible target ranked by BM25 score, with ties and unmatched targets in registration
    /// order. Ineligible targets are omitted.
    pub(super) fn candidates(
        &self,
        ranked: &[(usize, f64)],
        eligible: &[bool],
    ) -> Vec<RouteCandidate> {
        let mut matched = vec![false; self.targets.len()];
        let mut candidates = Vec::with_capacity(self.targets.len());
        for &(index, score) in ranked {
            if let Some(entry) = self.targets.get(index) {
                matched[index] = true;
                if eligible.get(index).copied().unwrap_or(false) {
                    candidates.push(RouteCandidate::from_target(&entry.target, score));
                }
            }
        }
        for (index, entry) in self.targets.iter().enumerate() {
            if !matched[index] && eligible.get(index).copied().unwrap_or(false) {
                candidates.push(RouteCandidate::from_target(&entry.target, 0.0));
            }
        }
        candidates
    }

    /// The error when a hint has no eligible target: a matched constraint refusal when one exists,
    /// otherwise `UnknownModel` at `model_hint`.
    pub(super) fn unavailable_error(
        &self,
        model_hint: &str,
        ranked: Option<&[(usize, f64)]>,
        errors: &[Option<Error>],
    ) -> Error {
        let exact = self.exact_matches(model_hint);
        if !exact.is_empty() {
            if let Some(error) = most_actionable(exact.into_iter(), errors) {
                return error;
            }
            return Error::unsupported(format!(
                "no route target for model hint {model_hint:?} is available"
            ))
            .at("capabilities");
        }

        let computed;
        let ranked = match ranked {
            Some(ranked) => ranked,
            None => {
                computed = self.ranked(model_hint);
                &computed
            }
        };
        if let Some(error) = most_actionable(ranked.iter().map(|(index, _)| *index), errors) {
            return error;
        }
        Error::new(
            ErrorKind::UnknownModel,
            format!("no registered route matches model hint {model_hint:?}"),
        )
        .at("model_hint")
    }

    /// The first eligible target whose name, model reference or model id equals the hint, otherwise
    /// the best-scoring eligible ranked target.
    ///
    /// `ranked` is supplied by the caller when it already asked [`ModelTable::ranked`] for a policy;
    /// the default path passes `None`, so an exact match allocates no candidates and never builds the
    /// BM25 index at all.
    ///
    /// A hint whose matching targets were all removed by constraints returns the most actionable
    /// constraint error rather than an unknown model.
    pub(super) fn default_decision(
        &self,
        model_hint: &str,
        ranked: Option<&[(usize, f64)]>,
        operation: Operation,
        eligible: &[bool],
        errors: &[Option<Error>],
    ) -> Result<RouteDecision> {
        let exact = self.exact_matches(model_hint);
        if !exact.is_empty() {
            for &index in &exact {
                if eligible.get(index).copied().unwrap_or(false)
                    && let Some(target) = self.target_at(index)
                {
                    return Ok(RouteDecision {
                        provider: target.provider.clone(),
                        model: target.model.clone(),
                        operation,
                    });
                }
            }
            return Err(self.unavailable_error(model_hint, ranked, errors));
        }

        let computed;
        let ranked = match ranked {
            Some(ranked) => ranked,
            None => {
                computed = self.ranked(model_hint);
                &computed
            }
        };
        for &(index, _) in ranked {
            if eligible.get(index).copied().unwrap_or(false)
                && let Some(target) = self.target_at(index)
            {
                return Ok(RouteDecision {
                    provider: target.provider.clone(),
                    model: target.model.clone(),
                    operation,
                });
            }
        }
        Err(self.unavailable_error(model_hint, Some(ranked), errors))
    }

    /// The registered target for one provider and model pair.
    pub(super) fn target(&self, provider: &str, model: &ModelRef) -> Option<&RouteTarget> {
        self.targets
            .iter()
            .map(|entry| &entry.target)
            .find(|target| target.provider == provider && &target.model == model)
    }
}
