//! Choosing which registered model answers one call.
//!
//! A router is a per-call selector and dispatcher, not an agent loop: one call resolves one target,
//! dispatches once through the chosen [`Provider`], and does not retry. The caller owns conversations,
//! fallbacks and every decision about whether to call again.
//!
//! Registration builds a table of [`RouteTarget`]s, each naming a registered provider, a
//! [`ModelRef`](crate::inference::ModelRef), a short name and a description, and declaring its
//! [`Capabilities`](crate::inference::Capabilities), [`Limits`](crate::inference::Limits) and
//! [`Lifecycle`](crate::inference::Lifecycle). A registered provider may serve only embeddings or
//! only decisions; a target whose call kind its provider does not serve is ineligible, including a
//! generation target backed by a provider with no generator. A call supplies only a `model_hint` beside its
//! request; an embedding or decision call fixes its operation, while a generation call's policy
//! chooses the operation in [`RouteDecision`].
//!
//! A generation request's output shape is validated first: a non-generation part kind is
//! [`ErrorKind::Invalid`] at `output`, matching [`Provider`]. Every call then filters the registered
//! targets into one set of eligible candidates. A target is eligible when its provider is
//! registered, its lifecycle is active at dispatch time, its declared inputs accept every input part
//! kind (instructions, messages, nested tool-result content, embedding documents and decision
//! input), a generation request's output kind (text when none is named) is declared and has at least
//! one compatible operation on a target and provider, every limit the target declares can be met by
//! the request and its measurement, a fixed embedding or decision operation is declared by the
//! target and served by its provider, and every option is understood by at least one eligible
//! candidate. A candidate whose options, projected to its provider for the call kind, include a
//! hosted web search requirement must declare it; another provider's hosted-search option is removed
//! by that projection and does not filter the candidate. Ineligible targets never reach the
//! classifier, the policy or the default selector.
//!
//! The path from hint to dispatch is:
//!
//! 1. every registered target is checked against those constraints; the eligible ones become
//!    [`RouteCandidate`]s scored by the shared [`Bm25`](crate::search::Bm25) index over the target's
//!    name and description, best first, with equal scores in registration order and an unmatched
//!    target keeping its place with score `0.0`;
//! 2. option names are validated against the eligible candidates only — for a fixed operation, for
//!    that operation, and for generation, for a compatible operation the target declares — and
//!    refused as [`ErrorKind::Invalid`] at `options.<id>` when no eligible candidate accepts one;
//! 3. the optional [`Classifier`] sees the hint, the eligible ranked candidates and the request
//!    being routed and returns plain data;
//! 4. the optional [`RoutingPolicy`] sees the same eligible candidates and that classification, and
//!    returns a [`RouteDecision`] or `None`;
//! 5. an embedding or decision call fixes [`Operation::Embed`] or [`Operation::Decide`]; `None` uses
//!    the default selection over eligible targets: the first whose name, model reference or model id
//!    equals the hint (trimmed, case-insensitively), otherwise the best BM25 candidate. A generation
//!    call requires its policy to return a decision; without a policy or with `None` it fails as
//!    [`ErrorKind::Unsupported`] at `operation`, as does a decision whose operation cannot serve the
//!    requested output;
//! 6. the explicit decision is checked again against the same eligibility constraints, the target's
//!    declared and the provider's available operation, and operation/output compatibility; the
//!    lifecycle check reads the dispatch clock again immediately before this revalidation, so a
//!    target retiring while a classifier or policy runs is refused. For a generation decision, an
//!    option belonging to the selected provider for a different operation is refused as
//!    [`ErrorKind::Invalid`] rather than silently dropped by projection. A target's
//!    `max_output_tokens` ceiling is installed only on a
//!    selected `Chat` request when the caller left it unset — image, speech and transcription
//!    request shapes carry no such field — and the options are projected to the selected provider's
//!    accepted set for the selected operation. Dispatch calls the operation-aware
//!    [`Provider::generate_for`] or [`Provider::generate_stream_for`], which runs all provider and
//!    driver checks before reaching the network.
//!
//! A hint whose matching targets were all removed by constraints returns the most actionable
//! constraint error; an unknown lexical hint remains [`ErrorKind::UnknownModel`] at `model_hint`.
//! A policy failure, classifier failure, invalid selection or unregistered provider or model is
//! returned as an error and nothing is dispatched.
//!
//! # Response checks
//!
//! After a routed call, the response must still describe the target whose constraints were checked:
//! [`GenerateResponse`], [`EmbedResponse`] and [`DecisionResponse`] must name the exact selected
//! [`ModelRef`](crate::inference::ModelRef), so a caller whose provider aliases a model must register
//! the canonical reference the
//! provider returns rather than the alias. A generation response must carry an assistant message
//! whose every [`PartKind`] is declared by the selected target's
//! `Capabilities.outputs`, and reported usage must not exceed the target's declared
//! `Limits.max_input_tokens` or `Limits.max_output_tokens`. Output-side accounting counts reported
//! reasoning tokens beside `output_tokens` when the accounting is `Additional` — and conservatively
//! when it is `Unknown` — and treats overflow as `Unusable`. A response-side violation is
//! [`ErrorKind::Unusable`] at the response coordinate. A routed generation stream delegates `next`
//! and `close` to the provider stream unchanged and applies the same checks in `result` after the
//! provider has assembled its answer. Direct [`Provider`] calls keep their own response boundary and
//! do not gain the router's eligibility or model-catalog checks. Request measurements are caller
//! assertions: the router compares them with declared limits but neither counts tokens nor resolves
//! URLs.
//!
//! # Options across candidates
//!
//! One request's [`Options`] may carry entries for several candidate providers at once, each keyed by
//! its own [`ProviderOptions::ID`](crate::ProviderOptions::ID). The router checks that every option
//! name is accepted by at least one eligible candidate target for the call, for a fixed operation or
//! a compatible generation operation, and refuses a name no eligible target accepts as
//! [`ErrorKind::Invalid`] at `options.<id>` before dispatch. The options handed to the selected
//! provider are projected to the names it accepts for the selected operation, while the caller's
//! original request keeps the other providers' entries for an application-owned fallback. A provider
//! with no matching options runs with an empty set and applies its own defaults, and a driver that
//! requires an option to choose a route still refuses the call by its own contract. Direct
//! [`Provider`] calls keep their strict option check; [`Provider::project_options`] exposes the same
//! projection to a caller that tries providers without the router. After the output-shape check,
//! option validation runs before the selected provider's own conversation checks, so a request
//! carrying both an unknown option and another invalid provider field reports the option first.
//!
//! Behind `router-lua`, `LuaPolicy` implements the policy seam with a sandboxed Lua 5.4 VM: pure
//! libraries only, no `os`, `io`, `package`, `debug`, file loading, network, protected calls or
//! native pattern matching, and strict validation of the table a script returns.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    DecisionRequest, DecisionResponse, EmbedRequest, EmbedResponse, GenerateResponse, ModelRequest,
    Operation, Options, Provider, Stream,
};
use crate::message::PartKind;

mod classifier;
mod eligibility;
mod index;
#[cfg(feature = "router-lua")]
mod lua;
mod policy;
mod response;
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
    #[cfg(test)]
    clock: Option<Arc<std::sync::atomic::AtomicU64>>,
}

/// One validated selection ready for dispatch.
struct Selection {
    provider: Arc<Provider>,
    operation: Operation,
    max_output_tokens: Option<u32>,
    response: response::ResponseCheck,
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
            #[cfg(test)]
            clock: None,
        }
    }

    /// The dispatch time in Unix milliseconds.
    fn now_millis(&self) -> u64 {
        #[cfg(test)]
        if let Some(clock) = &self.clock {
            return clock.load(std::sync::atomic::Ordering::SeqCst);
        }
        current_time_millis()
    }

    /// Fix the test clock, for deterministic lifecycle tests.
    #[cfg(test)]
    fn set_time(&mut self, now_millis: u64) {
        self.clock = Some(Arc::new(std::sync::atomic::AtomicU64::new(now_millis)));
    }

    /// Attach a policy that chooses a target after classification.
    ///
    /// Without one, embedding and decision calls use the default selection, while a generation call
    /// needs a policy to choose its operation. Attaching a policy replaces any previous one, which is
    /// what a builder-shaped constructor is for.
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
    /// Eligible targets are filtered first, a policy must return a decision naming the operation, and
    /// the selected target is revalidated before it is handed to the chosen provider's
    /// [`Provider::generate_for`], whose conversation, shape, option and accounting checks still run.
    /// Every option name is first checked against the eligible targets and the request's options are
    /// projected to what the selected provider accepts before it sees them; for a selected `Chat`
    /// operation, a target's output-token ceiling is installed when the caller left
    /// `max_output_tokens` unset.
    ///
    /// # Errors
    ///
    /// The request carries an option no eligible target accepts, no eligible target matches, no
    /// policy or a policy returning `None` leaves the generation operation unset, the selected
    /// operation does not serve the requested output, a constraint rejects the targets, the
    /// classifier or policy failed, the selection names an unregistered or ineligible target, or the
    /// provider failed.
    pub async fn generate(
        &self,
        model_hint: &str,
        mut request: ModelRequest,
    ) -> Result<GenerateResponse> {
        let selection = self
            .select(model_hint, None, RoutingRequest::Generate(&request))
            .await?;
        if request.max_output_tokens.is_none() && selection.operation == Operation::Chat {
            request.max_output_tokens = selection.max_output_tokens;
        }
        request.options = selection
            .provider
            .project_options(selection.operation, &request.options);
        let response = selection
            .provider
            .generate_for(selection.operation, selection.response.model(), request)
            .await?;
        selection.response.generation(&response)?;
        Ok(response)
    }

    /// One generation call, answered incrementally.
    ///
    /// The target is selected once before the stream is opened; a stream that runs for many events
    /// never re-runs classification or policy. Every option name is checked against the eligible
    /// targets and the request's options are projected to the selected provider's accepted set before
    /// the provider is called. The provider's [`Provider::generate_stream_for`] checks still run and
    /// its stream validates the assembled answer at the end. A target's output-token ceiling is
    /// installed only for a selected `Chat` operation when the caller left it unset.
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
        let selection = self
            .select(model_hint, None, RoutingRequest::Generate(&request))
            .await?;
        if request.max_output_tokens.is_none() && selection.operation == Operation::Chat {
            request.max_output_tokens = selection.max_output_tokens;
        }
        request.options = selection
            .provider
            .project_options(selection.operation, &request.options);
        let stream = selection
            .provider
            .generate_stream_for(selection.operation, selection.response.model(), request)
            .await?;
        Ok(Box::new(response::RoutedStream::new(
            stream,
            selection.response,
        )))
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
        let selection = self
            .select(
                model_hint,
                Some(Operation::Embed),
                RoutingRequest::Embed(&request),
            )
            .await?;
        request.options = selection
            .provider
            .project_options(Operation::Embed, &request.options);
        let response = selection
            .provider
            .embed(selection.response.model(), request)
            .await?;
        selection.response.embedding(&response)?;
        Ok(response)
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
        let selection = self
            .select(
                model_hint,
                Some(Operation::Decide),
                RoutingRequest::Decide(&request),
            )
            .await?;
        request.options = selection
            .provider
            .project_options(Operation::Decide, &request.options);
        let response = selection
            .provider
            .decide(selection.response.model(), request)
            .await?;
        selection.response.decision(&response)?;
        Ok(response)
    }

    /// Refuse an option name no eligible candidate target's provider accepts for this call kind.
    ///
    /// Ineligible targets do not count: an option accepted only by a target the filters removed must
    /// fail rather than appear understood. Direct [`Provider`] calls keep their own strict check.
    fn validate_options(
        &self,
        operation: Option<Operation>,
        request: RoutingRequest<'_>,
        options: &Options,
        eligible: &[bool],
    ) -> Result<()> {
        if options.is_empty() {
            return Ok(());
        }
        let requested_output = match request {
            RoutingRequest::Generate(request) => Some(request.output.unwrap_or(PartKind::Text)),
            RoutingRequest::Embed(_) | RoutingRequest::Decide(_) => None,
        };
        for id in options.ids() {
            let accepted = self.routes.targets().enumerate().any(|(index, target)| {
                if !eligible.get(index).copied().unwrap_or(false) {
                    return false;
                }
                let Some(provider) = self.providers.get(&target.provider) else {
                    return false;
                };
                match operation {
                    Some(fixed) => provider
                        .accepted_options(fixed)
                        .is_some_and(|accepted| accepted.contains(&id)),
                    None => {
                        let Some(requested) = requested_output else {
                            return false;
                        };
                        Operation::all().iter().any(|&candidate_operation| {
                            candidate_operation.output_kind() == Some(requested)
                                && target.capabilities.supports(candidate_operation)
                                && provider
                                    .accepted_options(candidate_operation)
                                    .is_some_and(|accepted| accepted.contains(&id))
                        })
                    }
                }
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
    ) -> Result<Selection> {
        if let RoutingRequest::Generate(generate) = request {
            crate::inference::provider::generation_output(generate)?;
        }
        if operation.is_none() && self.policy.is_none() {
            return Err(missing_generation_operation());
        }

        let mut call = eligibility::Call::new(request, operation, self.now_millis());
        let mut eligible = vec![false; self.routes.len()];
        let mut errors = Vec::with_capacity(self.routes.len());
        for (index, target) in self.routes.targets().enumerate() {
            let outcome = match self.providers.get(&target.provider) {
                Some(provider) => call.check(target, provider),
                None => Err(Error::new(
                    ErrorKind::NotFound,
                    format!("no provider named {:?} is registered", target.provider),
                )
                .at("provider")),
            };
            match outcome {
                Ok(()) => {
                    eligible[index] = true;
                    errors.push(None);
                }
                Err(error) => errors.push(Some(error)),
            }
        }

        let ranked = self.policy.as_ref().map(|_| self.routes.ranked(model_hint));

        if !eligible.iter().any(|is_eligible| *is_eligible) {
            return Err(self
                .routes
                .unavailable_error(model_hint, ranked.as_deref(), &errors));
        }

        self.validate_options(operation, request, call.options(), &eligible)?;

        let candidates = ranked
            .as_ref()
            .map(|ranked| self.routes.candidates(ranked, &eligible));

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
                    request,
                    candidates,
                    classification: classification.as_ref(),
                };
                policy.choose(&context)?
            }
            _ => None,
        };

        let decision = match chosen {
            Some(decision) => decision,
            None => {
                let Some(fixed) = operation else {
                    return Err(missing_generation_operation());
                };
                self.routes.default_decision(
                    model_hint,
                    ranked.as_deref(),
                    fixed,
                    &eligible,
                    &errors,
                )?
            }
        };
        call.refresh_dispatch_time(self.now_millis());
        self.revalidate(decision, &call)
    }

    /// Check an explicit selection again, so a policy cannot bypass eligibility or name an operation
    /// that the target, the provider or the requested output cannot serve.
    fn revalidate(
        &self,
        decision: RouteDecision,
        call: &eligibility::Call<'_>,
    ) -> Result<Selection> {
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
        call.check_decision(target, provider, decision.operation)?;
        Self::validate_selected_options(provider, decision.operation, call.options())?;
        Ok(Selection {
            provider: Arc::clone(provider),
            operation: decision.operation,
            max_output_tokens: target.limits.max_output_tokens,
            response: response::ResponseCheck::new(
                decision.model,
                target.limits,
                target.capabilities.outputs.clone(),
            ),
        })
    }

    /// Refuse a generation option that belongs to the selected provider for another operation.
    ///
    /// Another provider's options remain fallback material and are stripped by projection; for a
    /// generation call, an option this provider itself accepts for a different operation is a
    /// contradiction with the selected operation and must fail rather than disappear silently.
    fn validate_selected_options(
        provider: &Provider,
        operation: Operation,
        options: &Options,
    ) -> Result<()> {
        if operation.output_kind().is_none() {
            return Ok(());
        }
        let accepted = provider.accepted_options(operation).ok_or_else(|| {
            Error::unsupported(format!(
                "this provider does not serve generation operation {operation:?}"
            ))
            .at("operation")
        })?;
        for id in options.ids() {
            if accepted.contains(&id) {
                continue;
            }
            let belongs_to_other = Operation::all().iter().any(|&other| {
                other != operation
                    && provider
                        .accepted_options(other)
                        .is_some_and(|names| names.contains(&id))
            });
            if belongs_to_other {
                return Err(Error::invalid(format!(
                    "the selected operation {operation:?} does not accept option {id}; it belongs to another operation of this provider"
                ))
                .at(format!("options.{id}")));
            }
        }
        Ok(())
    }
}

impl Default for Router {
    fn default() -> Self {
        Self::new()
    }
}

/// The error for a generation call that reached selection without an operation.
fn missing_generation_operation() -> Error {
    Error::unsupported("a generation call needs a policy decision with an operation")
        .at("operation")
}

/// The wall clock in Unix milliseconds, used for lifecycle filtering.
fn current_time_millis() -> u64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(duration) => u64::try_from(duration.as_millis()).unwrap_or(u64::MAX),
        Err(_) => 0,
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
