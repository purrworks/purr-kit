//! Choosing which registered model answers one call.
//!
//! A router is a per-call selector and dispatcher, not an agent loop: one call resolves one target,
//! dispatches once through the chosen [`Provider`], and does not retry. The caller owns conversations,
//! fallbacks and every decision about whether to call again.
//!
//! Registration builds a table of [`RouteTarget`]s, each naming a registered provider, a [`ModelRef`],
//! a short name and a description, and declaring its
//! [`Capabilities`](crate::inference::Capabilities). A call supplies only a `model_hint` beside its
//! request; `Operation` stays capability metadata rather than an argument the caller has to repeat.
//!
//! The path from hint to dispatch is:
//!
//! 1. every registered target becomes a [`RouteCandidate`], scored by the shared
//!    [`Bm25`](crate::search::Bm25) index over the target's name and description, best first, with
//!    equal scores in registration order and an unmatched target keeping its place with score `0.0`;
//! 2. the optional [`Classifier`] sees the hint, the ranked candidates and the request being routed
//!    and returns plain data;
//! 3. the optional [`RoutingPolicy`] sees the same candidates and that classification, and returns a
//!    [`RouteDecision`] or `None`;
//! 4. `None` — or no policy — uses the default selection: the first registered target whose name,
//!    model reference or model id equals the hint (trimmed, case-insensitively) and serves the call's
//!    operation when one is fixed, otherwise the best BM25 candidate that serves it; a hint whose
//!    matches are all filtered out by operation is `Unsupported` at `capabilities`;
//! 5. the selected pair is checked against the registered providers and targets, an embedding or
//!    decision call checks the target's declared operation, and the provider's own public call runs
//!    all of its checks before reaching the driver.
//!
//! An embedding call requires the chosen target to declare [`Operation::Embed`], and a decision call
//! requires [`Operation::Decide`]; a generation call has no operation argument to check. A policy
//! failure, classifier failure, invalid selection or unregistered provider or model is returned as an
//! error and nothing is dispatched.
//!
//! Behind `router-lua`, `LuaPolicy` implements the policy seam with a sandboxed Lua 5.4 VM: pure
//! libraries only, no `os`, `io`, `package`, `debug`, file loading, network, protected calls or
//! native pattern matching, and strict validation of the table a script returns.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    DecisionRequest, DecisionResponse, EmbedRequest, EmbedResponse, GenerateResponse, ModelRef,
    ModelRequest, Operation, Provider, Stream,
};

mod classifier;
mod index;
#[cfg(feature = "router-lua")]
mod lua;
mod policy;
mod route;
#[cfg(test)]
mod tests;

pub use classifier::{ClassificationContext, Classifier, RoutingClassification, RoutingRequest};
#[cfg(feature = "router-lua")]
pub use lua::{LuaLimits, LuaPolicy};
pub use policy::{RouteContext, RoutingPolicy};
pub use route::{RouteCandidate, RouteDecision, RouteTarget};

/// A table of registered providers and route targets, plus the optional classifier and policy.
///
/// The router is immutable once assembled: [`Router::generate`], [`Router::generate_stream`],
/// [`Router::embed`] and [`Router::decide`] all take `&self`, and the model table builds its BM25
/// index lazily on the first query and discards it when another target is registered.
pub struct Router {
    providers: HashMap<String, Arc<Provider>>,
    routes: index::ModelTable,
    policy: Option<Arc<dyn RoutingPolicy>>,
    classifier: Option<Arc<dyn Classifier>>,
}

impl Router {
    /// An empty router with no provider, target, classifier or policy.
    #[must_use]
    pub fn new() -> Self {
        Self {
            providers: HashMap::new(),
            routes: index::ModelTable::new(),
            policy: None,
            classifier: None,
        }
    }

    /// Attach a policy that chooses a target after classification.
    ///
    /// Without one, every call uses the default selection. Attaching a policy replaces any previous
    /// one, which is what a builder-shaped constructor is for.
    #[must_use]
    pub fn with_policy(mut self, policy: impl RoutingPolicy + 'static) -> Self {
        self.policy = Some(Arc::new(policy));
        self
    }

    /// Attach a classifier that runs before the policy.
    ///
    /// The classifier runs only when a policy is attached, because its classification is consumed
    /// only by [`RouteContext::classification`]; without a policy it would be computed and
    /// discarded. Without a classifier, [`RouteContext::classification`] is `None`.
    #[must_use]
    pub fn with_classifier(mut self, classifier: impl Classifier + 'static) -> Self {
        self.classifier = Some(Arc::new(classifier));
        self
    }

    /// Register a provider under a name route targets and decisions can refer to.
    ///
    /// # Errors
    ///
    /// The name is empty, or a provider is already registered under it.
    pub fn register_provider(
        &mut self,
        name: impl Into<String>,
        provider: Arc<Provider>,
    ) -> Result<()> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(Error::invalid("a provider name cannot be empty").at("provider"));
        }
        if self.providers.contains_key(&name) {
            return Err(Error::new(
                ErrorKind::Conflict,
                format!("provider {name:?} is already registered"),
            )
            .at("provider"));
        }
        self.providers.insert(name, provider);
        Ok(())
    }

    /// Register a route target and invalidate the model table's BM25 index.
    ///
    /// The provider named by the target must already be registered. Two targets cannot share a
    /// `(provider, model)` pair or a name compared case-insensitively, so an exact hint that names a
    /// target never has two identical aliases to choose between; a model id or model reference shared
    /// across different providers is allowed and an exact hint picks the first registered target that
    /// serves the call's operation.
    ///
    /// # Errors
    ///
    /// The provider is empty or not registered, the name is empty, a target for the same provider and
    /// model already exists, or another target already claims the name.
    pub fn register_target(&mut self, target: RouteTarget) -> Result<()> {
        if target.provider.trim().is_empty() {
            return Err(Error::invalid("a route target needs a provider name").at("provider"));
        }
        if !self.providers.contains_key(&target.provider) {
            return Err(Error::new(
                ErrorKind::NotFound,
                format!("no provider named {:?} is registered", target.provider),
            )
            .at("provider"));
        }
        self.routes.insert(target)
    }

    /// One generation call, answered whole.
    ///
    /// The target is selected once from `model_hint`, validated, and handed to the chosen provider's
    /// [`Provider::generate`], whose conversation, shape, option and accounting checks still run.
    ///
    /// # Errors
    ///
    /// No target matches, the classifier or policy failed, the selection names an unregistered
    /// provider or target, or the provider failed.
    pub async fn generate(
        &self,
        model_hint: &str,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        let (provider, model) = self
            .select(model_hint, None, RoutingRequest::Generate(&request))
            .await?;
        provider.generate(&model, request).await
    }

    /// One generation call, answered incrementally.
    ///
    /// The target is selected once before the stream is opened; a stream that runs for many events
    /// never re-runs classification or policy. The provider's [`Provider::generate_stream`] checks
    /// still run and its stream validates the assembled answer at the end.
    ///
    /// # Errors
    ///
    /// The same selection failures as [`Router::generate`], or the provider refused to open the
    /// stream.
    pub async fn generate_stream(
        &self,
        model_hint: &str,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        let (provider, model) = self
            .select(model_hint, None, RoutingRequest::Generate(&request))
            .await?;
        provider.generate_stream(&model, request).await
    }

    /// One embedding call, with the target's declared [`Operation::Embed`] checked first.
    ///
    /// # Errors
    ///
    /// The same selection failures as [`Router::generate`], the chosen target does not declare
    /// [`Operation::Embed`], or the provider failed.
    pub async fn embed(&self, model_hint: &str, request: EmbedRequest) -> Result<EmbedResponse> {
        let (provider, model) = self
            .select(
                model_hint,
                Some(Operation::Embed),
                RoutingRequest::Embed(&request),
            )
            .await?;
        provider.embed(&model, request).await
    }

    /// One decision call, with the target's declared [`Operation::Decide`] checked first.
    ///
    /// # Errors
    ///
    /// The same selection failures as [`Router::generate`], the chosen target does not declare
    /// [`Operation::Decide`], or the provider failed.
    pub async fn decide(
        &self,
        model_hint: &str,
        request: DecisionRequest,
    ) -> Result<DecisionResponse> {
        let (provider, model) = self
            .select(
                model_hint,
                Some(Operation::Decide),
                RoutingRequest::Decide(&request),
            )
            .await?;
        provider.decide(&model, request).await
    }

    /// Resolve and validate one call's target.
    async fn select(
        &self,
        model_hint: &str,
        operation: Option<Operation>,
        request: RoutingRequest<'_>,
    ) -> Result<(Arc<Provider>, ModelRef)> {
        // Only a policy (or the classifier feeding it) reads the candidate table. Without one the
        // default path works from ranked indices and target references directly, so an unconfigured
        // router does not clone every target into a candidate on each call.
        let ranked = self.policy.as_ref().map(|_| self.routes.ranked(model_hint));
        let candidates = ranked.as_ref().map(|ranked| self.routes.candidates(ranked));

        let classification = match (&self.classifier, &self.policy, &candidates) {
            (Some(classifier), Some(_), Some(candidates)) => {
                let context = ClassificationContext {
                    model_hint,
                    candidates,
                    request,
                };
                Some(classifier.classify(&context).await?)
            }
            _ => None,
        };

        let chosen = match (&self.policy, &candidates) {
            (Some(policy), Some(candidates)) => {
                let context = RouteContext {
                    model_hint,
                    operation,
                    candidates,
                    classification: classification.as_ref(),
                };
                policy.choose(&context)?
            }
            _ => None,
        };

        let decision = match chosen {
            Some(decision) => decision,
            None => self
                .routes
                .default_decision(model_hint, ranked.as_deref(), operation)?,
        };
        self.validate_decision(decision, operation)
    }

    /// Check that a selection names a registered provider, a registered target and a served operation.
    fn validate_decision(
        &self,
        decision: RouteDecision,
        operation: Option<Operation>,
    ) -> Result<(Arc<Provider>, ModelRef)> {
        let provider = self.providers.get(&decision.provider).ok_or_else(|| {
            Error::new(
                ErrorKind::NotFound,
                format!("no provider named {:?} is registered", decision.provider),
            )
            .at("provider")
        })?;
        let target = self
            .routes
            .target(&decision.provider, &decision.model)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::UnknownModel,
                    format!(
                        "no route target for model {} on provider {:?} is registered",
                        decision.model, decision.provider
                    ),
                )
                .at("model")
            })?;
        if let Some(operation) = operation
            && !target.capabilities.supports(operation)
        {
            return Err(Error::unsupported(format!(
                "route target {} on provider {:?} does not serve operation {operation:?}",
                target.model, decision.provider
            ))
            .at("capabilities"));
        }
        Ok((Arc::clone(provider), decision.model))
    }
}

impl Default for Router {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Router {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Router")
            .field("providers", &self.providers.len())
            .field("targets", &self.routes.len())
            .field("policy", &self.policy.is_some())
            .field("classifier", &self.classifier.is_some())
            .finish()
    }
}
