//! The routing policy seam: a synchronous choice over the ranked candidates.

use std::sync::Arc;

use super::classifier::{RoutingClassification, RoutingRequest};
use super::route::{RouteCandidate, RouteDecision};
use crate::error::Result;
use crate::inference::Operation;

/// What a policy sees when it chooses a route.
///
/// `classification` is `None` when no classifier is configured; when one is, it is the value that
/// classifier returned. Candidates are the eligible ranked table, best BM25 score first.
#[derive(Debug)]
pub struct RouteContext<'a> {
    /// The caller's model hint, as written.
    pub model_hint: &'a str,
    /// The operation this call serves, when the router method fixes one (`Embed` or `Decide`).
    /// Generation has no fixed operation; the decision names it.
    pub operation: Option<Operation>,
    /// The request this call is routing, so a policy can choose a generation operation from it.
    pub request: RoutingRequest<'a>,
    /// Every eligible target, ranked by BM25 score and then registration order.
    pub candidates: &'a [RouteCandidate],
    /// The classifier's output, when a classifier ran.
    pub classification: Option<&'a RoutingClassification>,
}

/// Choosing which target answers a call.
///
/// Synchronous on purpose: routing is a decision over already-filtered candidates, and a policy that
/// needs to ask a model should do it in a [`Classifier`](super::Classifier) before this runs.
/// Returning `Ok(None)` uses the default selection for an embedding or decision call — an exact match
/// if the hint names one, otherwise the best BM25 candidate — while a generation call needs a
/// decision with an operation and refuses `None` at `operation`.
pub trait RoutingPolicy: Send + Sync {
    /// Choose a target, or return `None` to use the default selection.
    ///
    /// A generation decision must name an operation compatible with the requested output; the router
    /// revalidates every decision against the same constraints that filtered the candidates.
    ///
    /// # Errors
    ///
    /// The policy could not choose. A failure is returned to the caller and nothing is dispatched.
    fn choose(&self, context: &RouteContext<'_>) -> Result<Option<RouteDecision>>;
}

impl<T: RoutingPolicy + ?Sized> RoutingPolicy for Arc<T> {
    fn choose(&self, context: &RouteContext<'_>) -> Result<Option<RouteDecision>> {
        (**self).choose(context)
    }
}
