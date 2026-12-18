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
//! # Options across candidates
//!
//! One request's [`Options`] may carry entries for several candidate providers at once, each keyed by
//! its own [`ProviderOptions::ID`](crate::ProviderOptions::ID). Once a target is selected, the router
//! checks that every option name is accepted by at least one candidate target for the call — every
//! registered target for generation, and targets declaring [`Operation::Embed`] or
//! [`Operation::Decide`] for those calls — and refuses a name no candidate accepts as
//! [`ErrorKind::Invalid`] at `options.<id>` before dispatch. The options handed to the selected
//! provider are projected to the names it accepts for that call kind, while the caller's original
//! request keeps the other candidates' entries for an application-owned fallback. A provider with no
//! matching options runs with an empty set and applies its own defaults, and a driver that requires
//! an option to choose a route still refuses the call by its own contract. Direct [`Provider`] calls
//! keep their strict option check; [`Provider::project_options`] exposes the same projection to a
//! caller that tries providers without the router. Option validation runs before the selected
//! provider's own request checks, so a request carrying both an unknown option and another invalid
//! field reports the option first.
//!
//! Behind `router-lua`, `LuaPolicy` implements the policy seam with a sandboxed Lua 5.4 VM: pure
//! libraries only, no `os`, `io`, `package`, `debug`, file loading, network, protected calls or
//! native pattern matching, and strict validation of the table a script returns.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    DecisionRequest, DecisionResponse, EmbedRequest, EmbedResponse, GenerateResponse, ModelRef,
    ModelRequest, Operation, Options, Provider, Stream,
};

/// The call kind whose accepted options govern a generation dispatch.
///
/// A generation request names no operation and every generation shape reaches the provider's
/// generator, so [`Operation::Chat`] stands for the generation half of [`Provider::accepted_options`]
/// and [`Provider::project_options`].
const GENERATION_CALL: Operation = Operation::Chat;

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
    /// Every option name is first checked against the candidate targets and the request's options
    /// are projected to what the selected provider accepts before it sees them.
    ///
    /// # Errors
    ///
    /// The request carries an option no candidate target accepts, no target matches, the classifier
    /// or policy failed, the selection names an unregistered provider or target, or the provider
    /// failed.
    pub async fn generate(
        &self,
        model_hint: &str,
        mut request: ModelRequest,
    ) -> Result<GenerateResponse> {
        let (provider, model) = self
            .select(model_hint, None, RoutingRequest::Generate(&request))
            .await?;
        self.validate_options(None, &request.options)?;
        request.options = provider.project_options(GENERATION_CALL, &request.options);
        provider.generate(&model, request).await
    }

    /// One generation call, answered incrementally.
    ///
    /// The target is selected once before the stream is opened; a stream that runs for many events
    /// never re-runs classification or policy. Every option name is checked against the candidate
    /// targets and the request's options are projected to the selected provider's accepted set
    /// before the provider is called. The provider's [`Provider::generate_stream`] checks still run
    /// and its stream validates the assembled answer at the end.
    ///
    /// # Errors
    ///
    /// The same selection and option failures as [`Router::generate`], or the provider refused to
    /// open the stream.
    pub async fn generate_stream(
        &self,
        model_hint: &str,
        mut request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        let (provider, model) = self
            .select(model_hint, None, RoutingRequest::Generate(&request))
            .await?;
        self.validate_options(None, &request.options)?;
        request.options = provider.project_options(GENERATION_CALL, &request.options);
        provider.generate_stream(&model, request).await
    }

    /// One embedding call, with the target's declared [`Operation::Embed`] checked first.
    ///
    /// Option names are checked against the targets that declare [`Operation::Embed`] and the
    /// request's options are projected to what the selected provider's embedder accepts.
    ///
    /// # Errors
    ///
    /// The same selection failures as [`Router::generate`], the request carries an option no
    /// embedding candidate accepts, the chosen target does not declare [`Operation::Embed`], or the
    /// provider failed.
    pub async fn embed(
        &self,
        model_hint: &str,
        mut request: EmbedRequest,
    ) -> Result<EmbedResponse> {
        let (provider, model) = self
            .select(
                model_hint,
                Some(Operation::Embed),
                RoutingRequest::Embed(&request),
            )
            .await?;
        if provider.accepted_options(Operation::Embed).is_some() {
            self.validate_options(Some(Operation::Embed), &request.options)?;
            request.options = provider.project_options(Operation::Embed, &request.options);
        }
        provider.embed(&model, request).await
    }

    /// One decision call, with the target's declared [`Operation::Decide`] checked first.
    ///
    /// Option names are checked against the targets that declare [`Operation::Decide`] and the
    /// request's options are projected to what the selected provider's decider accepts.
    ///
    /// # Errors
    ///
    /// The same selection failures as [`Router::generate`], the request carries an option no
    /// decision candidate accepts, the chosen target does not declare [`Operation::Decide`], or the
    /// provider failed.
    pub async fn decide(
        &self,
        model_hint: &str,
        mut request: DecisionRequest,
    ) -> Result<DecisionResponse> {
        let (provider, model) = self
            .select(
                model_hint,
                Some(Operation::Decide),
                RoutingRequest::Decide(&request),
            )
            .await?;
        if provider.accepted_options(Operation::Decide).is_some() {
            self.validate_options(Some(Operation::Decide), &request.options)?;
            request.options = provider.project_options(Operation::Decide, &request.options);
        }
        provider.decide(&model, request).await
    }

    /// Refuse an option name no applicable candidate target's provider accepts for this call kind.
    ///
    /// An option name no candidate the router could choose for this call accepts is a typo or a
    /// stale setting, and dropping it silently is what the strict provider door exists to prevent.
    /// Generation has no operation filter; embeddings and decisions only count targets declaring
    /// their operation, because no other target can be selected for them.
    fn validate_options(&self, operation: Option<Operation>, options: &Options) -> Result<()> {
        if options.is_empty() {
            return Ok(());
        }
        let call_kind = operation.unwrap_or(GENERATION_CALL);
        for id in options.ids() {
            let accepted = self.routes.targets_for(operation).any(|target| {
                self.providers
                    .get(&target.provider)
                    .and_then(|provider| provider.accepted_options(call_kind))
                    .is_some_and(|accepted| accepted.contains(&id))
            });
            if !accepted {
                return Err(Error::invalid(format!(
                    "no route candidate understands the option {id}"
                ))
                .at(format!("options.{id}")));
            }
        }
        Ok(())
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
