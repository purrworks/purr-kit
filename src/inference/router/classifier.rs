//! The optional classification stage that runs before a routing policy.

use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use super::route::RouteCandidate;
use crate::error::Result;
use crate::inference::{DecisionRequest, EmbedRequest, ModelRequest};

/// What a classifier concluded, kept as plain JSON data.
///
/// The wrapper keeps a name for the concept without fixing a schema the crate does not interpret: a
/// Rust policy reads [`RoutingClassification::value`], and a Lua policy receives the same data as a
/// Lua table. It is serializable so a classifier backed by an application store can persist it
/// without a second representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RoutingClassification(serde_json::Value);

impl RoutingClassification {
    /// Wrap any JSON value a classifier wants to hand to a policy.
    #[must_use]
    pub fn new(value: impl Into<serde_json::Value>) -> Self {
        Self(value.into())
    }

    /// The classification as JSON.
    #[must_use]
    pub fn value(&self) -> &serde_json::Value {
        &self.0
    }

    /// Consume the wrapper and return the JSON value.
    #[must_use]
    pub fn into_value(self) -> serde_json::Value {
        self.0
    }
}

impl From<serde_json::Value> for RoutingClassification {
    fn from(value: serde_json::Value) -> Self {
        Self(value)
    }
}

impl From<RoutingClassification> for serde_json::Value {
    fn from(classification: RoutingClassification) -> Self {
        classification.0
    }
}

/// The request being routed, as the classifier sees it.
///
/// A classifier may call a small model or apply any async logic; giving it the request lets it
/// classify by conversation content or options instead of only by the hint. The policy receives the
/// same request through [`RouteContext::request`](super::RouteContext::request) beside the resulting
/// [`RoutingClassification`].
#[derive(Debug, Clone, Copy)]
pub enum RoutingRequest<'a> {
    /// A generation call, whole or streamed.
    Generate(&'a ModelRequest),
    /// An embedding call.
    Embed(&'a EmbedRequest),
    /// A decision call.
    Decide(&'a DecisionRequest),
}

/// What a classifier sees before the policy chooses.
///
/// The ranked candidates are the same eligible table the policy receives, so a classifier can base
/// its conclusion on what the hint matched and what it did not, and it can inspect the request being
/// routed.
#[derive(Debug)]
pub struct ClassificationContext<'a> {
    /// The caller's model hint, as written.
    pub model_hint: &'a str,
    /// Every registered target, ranked by BM25 score and then registration order.
    pub candidates: &'a [RouteCandidate],
    /// The request this call is routing.
    pub request: RoutingRequest<'a>,
}

/// An optional stage that turns a hint, its candidates and the request into routing data.
///
/// This is a seam the application implements; the crate ships no vendor-backed classifier. The
/// classification is passed to the policy in [`RouteContext::classification`](super::RouteContext),
/// and a failure here fails the call before the policy runs, so a policy can never run on a partial
/// or guessed classification.
#[async_trait]
pub trait Classifier: Send + Sync {
    /// Classify one call's routing context.
    ///
    /// # Errors
    ///
    /// The classifier failed. The error is returned to the caller and no policy or provider runs.
    async fn classify(&self, context: &ClassificationContext<'_>) -> Result<RoutingClassification>;
}

#[async_trait]
impl<T: Classifier + ?Sized> Classifier for Arc<T> {
    async fn classify(&self, context: &ClassificationContext<'_>) -> Result<RoutingClassification> {
        (**self).classify(context).await
    }
}
