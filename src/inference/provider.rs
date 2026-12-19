//! The three model traits, and the struct that carries them.
//!
//! One vendor is one [`Provider`]: optional generator, embedder and decider capabilities, with at
//! least one named by a constructor. An operation a vendor does not serve is `None`, not a stub that
//! always answers "unsupported", because a stub makes every driver carry code for what it cannot do.
//!
//! # Two doors
//!
//! The traits are the door a driver implements. [`Provider`] is the door an application calls, and it
//! exists because three checks have to happen somewhere and none belongs in every driver:
//!
//! - a generation request naming a part kind that is not an output shape — a file, structured data,
//!   a tool call, a tool result or reasoning — is refused before dispatch, because no driver can
//!   honour it;
//! - a request carrying options the driver does not declare is refused before dispatch;
//! - an answer whose accounting contradicts itself is refused after it, rather than being recorded
//!   and added up later.
//!
//! The operation-less [`Provider::generate`] and [`Provider::generate_stream`] methods remain
//! compatibility wrappers for direct callers and existing drivers; [`Provider::generate_for`] and
//! [`Provider::generate_stream_for`] are the operation-aware doors the router uses. A driver's
//! operation-aware declarations default conservatively to [`Operation::Chat`] only.
//!
//! A driver that wants to test itself calls its own trait methods directly.

use std::sync::Arc;

use async_trait::async_trait;

use super::{
    DecisionRequest, DecisionResponse, EmbedRequest, EmbedResponse, GenerateResponse, ModelRef,
    ModelRequest, Operation, Options, StreamEvent, accept,
};
use crate::error::{Error, ErrorKind, Result};
use crate::message::PartKind;

/// One generation call, answered incrementally.
///
/// `next` returns `None` at the end, after which `result` yields the same value a non-streaming call
/// would have returned. That is what lets a caller who does not care about increments treat both
/// paths alike.
#[async_trait]
pub trait Stream: Send {
    /// The next event, or `None` when the stream is finished.
    async fn next(&mut self) -> Option<Result<StreamEvent>>;

    /// The assembled answer. Meaningful only after [`Stream::next`] returned `None`.
    ///
    /// Consuming, because asking for the answer ends the stream: a caller who abandons it calls
    /// [`Stream::close`] instead.
    fn result(self: Box<Self>) -> Result<GenerateResponse>;

    /// Release whatever the stream holds, without waiting for an answer.
    async fn close(self: Box<Self>);
}

/// Turning a request into an answer.
#[async_trait]
pub trait Generator: Send + Sync {
    /// The option names this driver understands, as [`super::ProviderOptions::ID`].
    ///
    /// Declared rather than discovered: a driver that had to report "I ignored that" would be
    /// answering after the money was spent.
    fn accepts(&self) -> &'static [&'static str] {
        &[]
    }

    /// The option names this driver understands for one generation operation, or `None` when it
    /// does not serve that operation.
    ///
    /// The default serves only [`Operation::Chat`] with [`Generator::accepts`]; a driver that
    /// serves another generation operation overrides this declaration and its operation-aware
    /// methods below. No default claims every generation operation, and no default infers an
    /// operation from options. A legacy multi-route generator whose combined `accepts` list and
    /// `generate` body route by options must override all three operation-aware methods before
    /// routing it: source compatibility alone does not make its old option-inferred dispatch agree
    /// with a policy-selected `Chat` operation.
    fn accepts_for(&self, operation: Operation) -> Option<&'static [&'static str]> {
        (operation == Operation::Chat).then(|| self.accepts())
    }

    /// One call for one selected generation operation, answered whole.
    ///
    /// The default routes [`Operation::Chat`] to [`Generator::generate`] and refuses every other
    /// operation as unsupported. Existing single-operation drivers keep their operation-less
    /// `generate` method as the compatibility surface that method serves. A legacy multi-route
    /// driver must override this method rather than letting a selected `Chat` operation reach an
    /// implementation that still chooses its route from options.
    ///
    /// # Errors
    ///
    /// The operation is not served, or the provider could not answer the request.
    async fn generate_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        if operation == Operation::Chat {
            self.generate(model, request).await
        } else {
            Err(Error::unsupported(format!(
                "this generator does not serve generation operation {operation:?}"
            ))
            .at("operation"))
        }
    }

    /// One call for one selected generation operation, answered incrementally.
    ///
    /// The default routes [`Operation::Chat`] to [`Generator::generate_stream`] and refuses every
    /// other operation as unsupported.
    ///
    /// # Errors
    ///
    /// The operation is not served, the provider refused to start, or does not stream.
    async fn generate_stream_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        if operation == Operation::Chat {
            self.generate_stream(model, request).await
        } else {
            Err(Error::unsupported(format!(
                "this generator does not serve generation operation {operation:?}"
            ))
            .at("operation"))
        }
    }

    /// One call, answered whole.
    ///
    /// # Errors
    ///
    /// The provider failed, or could not serve the request.
    async fn generate(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse>;

    /// One call, answered incrementally.
    ///
    /// # Errors
    ///
    /// The provider refused to start, or does not stream.
    async fn generate_stream(
        &self,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>>;
}

/// Turning documents into vectors.
///
/// Not generation with a different output: vectors are not a message, have no role and no finish
/// reason, and a batch of documents is not a conversation.
#[async_trait]
pub trait Embedder: Send + Sync {
    /// The option names this driver understands.
    fn accepts(&self) -> &'static [&'static str] {
        &[]
    }

    /// Embed every document in the request.
    ///
    /// # Errors
    ///
    /// The provider failed, or answered a different number of documents than it was given.
    async fn embed(&self, model: &ModelRef, request: EmbedRequest) -> Result<EmbedResponse>;
}

/// Answering a batch of typed questions.
///
/// Not generation with a schema: a decision carries several questions in one call, typed answers with
/// confidence, and per-question refusals. None of that is a message.
#[async_trait]
pub trait Decider: Send + Sync {
    /// The option names this driver understands.
    fn accepts(&self) -> &'static [&'static str] {
        &[]
    }

    /// Answer every question, in order.
    ///
    /// # Errors
    ///
    /// The provider failed, or answered a different number of questions than it was asked.
    async fn decide(&self, model: &ModelRef, request: DecisionRequest) -> Result<DecisionResponse>;
}

/// One vendor: the operations it serves.
///
/// At least one capability is named by a constructor: [`Provider::new`] takes a generator,
/// [`Provider::from_embedder`] and [`Provider::from_decider`] build providers that serve only
/// embeddings or decisions. A valid generation request on a provider with no generator fails as
/// `Unsupported` at `operation` after the existing conversation and output-shape validation, which
/// still fails as `Invalid` first; embedding and decision calls need no placeholder generator.
#[derive(Clone)]
pub struct Provider {
    generator: Option<Arc<dyn Generator>>,
    embedder: Option<Arc<dyn Embedder>>,
    decider: Option<Arc<dyn Decider>>,
}

impl Provider {
    /// A provider whose generation operations are served by `generator`.
    ///
    /// Embeddings and decisions remain opt-in through [`Provider::with_embedder`] and
    /// [`Provider::with_decider`]. Use [`Provider::from_embedder`] or [`Provider::from_decider`]
    /// for a provider that serves only those operations.
    #[must_use]
    pub fn new(generator: Arc<dyn Generator>) -> Self {
        Self {
            generator: Some(generator),
            embedder: None,
            decider: None,
        }
    }

    /// A provider that serves embeddings and no generation operation.
    #[must_use]
    pub fn from_embedder(embedder: Arc<dyn Embedder>) -> Self {
        Self {
            generator: None,
            embedder: Some(embedder),
            decider: None,
        }
    }

    /// A provider that serves decisions and no generation operation.
    #[must_use]
    pub fn from_decider(decider: Arc<dyn Decider>) -> Self {
        Self {
            generator: None,
            embedder: None,
            decider: Some(decider),
        }
    }

    /// Serve embeddings.
    #[must_use]
    pub fn with_embedder(mut self, embedder: Arc<dyn Embedder>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// Serve judgments.
    #[must_use]
    pub fn with_decider(mut self, decider: Arc<dyn Decider>) -> Self {
        self.decider = Some(decider);
        self
    }

    /// The option names this provider accepts for one call kind, or `None` when it does not serve it.
    ///
    /// An embedding call reads the embedder's declarations and is `None` without an embedder; a
    /// decision call reads the decider's and is `None` without a decider. Each generation operation
    /// reads the generator's declaration for that operation, so an operation the driver does not
    /// serve is `None` rather than every generation operation sharing one list.
    #[must_use]
    pub fn accepted_options(&self, operation: Operation) -> Option<&'static [&'static str]> {
        match operation {
            Operation::Embed => self.embedder.as_ref().map(|embedder| embedder.accepts()),
            Operation::Decide => self.decider.as_ref().map(|decider| decider.accepts()),
            Operation::Chat
            | Operation::Transcribe
            | Operation::Speech
            | Operation::Image
            | Operation::Video => self
                .generator
                .as_ref()
                .and_then(|generator| generator.accepts_for(operation)),
        }
    }

    /// The request's options projected to the names this provider accepts for one call kind.
    ///
    /// This is the helper for a caller that keeps one multi-provider request and tries providers
    /// itself: each attempt projects the same request's options for the provider and operation it
    /// calls, and the original request keeps the other candidates' options for the next attempt. An
    /// operation this provider does not serve projects to an empty set, because no options can reach
    /// a driver that is not there; the provider's own call still refuses the operation.
    ///
    /// Projection does not relax [`Provider::generate`], [`Provider::generate_stream`],
    /// [`Provider::generate_for`], [`Provider::generate_stream_for`], [`Provider::embed`] or
    /// [`Provider::decide`]: those still refuse an option they do not declare, so a direct call
    /// without this projection keeps its strict check.
    #[must_use]
    pub fn project_options(&self, operation: Operation, options: &Options) -> Options {
        self.accepted_options(operation)
            .map_or_else(Options::new, |accepted| options.retain_accepted(accepted))
    }

    /// The generator, unchecked, or `None` when this provider serves no generation operation.
    ///
    /// For a driver's own tests. An application calls [`Provider::generate`], which refuses a
    /// non-shape part kind in place of an output shape, refuses options the driver does not declare,
    /// and checks the accounting before returning it.
    #[must_use]
    pub fn generator(&self) -> Option<&dyn Generator> {
        self.generator.as_deref()
    }

    /// One call, answered whole, with the conversation, shape, options and accounting checked.
    ///
    /// This is the operation-less compatibility wrapper: it keeps the driver's combined accepted
    /// option list and lets the driver infer its route from options. The operation-aware door is
    /// [`Provider::generate_for`].
    ///
    /// The order is the order a caller can act on: the conversation's own structure first, because it
    /// is wrong whatever driver answers; then the shape this operation cannot honour; then the options
    /// only this driver can judge; then the answer.
    ///
    /// # Errors
    ///
    /// The conversation is not well formed (an unanswered tool call, a part under a role that cannot
    /// say it) or the request names a part kind other than [`PartKind::Text`], [`PartKind::Image`],
    /// [`PartKind::Audio`] or [`PartKind::Video`] ([`ErrorKind::Invalid`] at the offending field,
    /// checked before the generator is consulted); this provider serves no generation operation
    /// ([`ErrorKind::Unsupported`] at `operation`); the request carries an option the driver does
    /// not declare; the provider failed; or the answer contradicts its own totals.
    pub async fn generate(
        &self,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        crate::message::validate_well_formed(&request.messages)?;
        generation_output(&request)?;
        let generator = self.generator.as_ref().ok_or_else(missing_generator)?;
        accept(&request.options, generator.accepts())?;
        let response = generator.generate(model, request).await?;
        response.validate()?;
        Ok(response)
    }

    /// One call, answered incrementally, with the conversation, shape, options and assembled answer
    /// checked.
    ///
    /// # Errors
    ///
    /// The conversation is not well formed or the request names a part kind other than the four
    /// generation shapes ([`ErrorKind::Invalid`] at the offending field, checked before the
    /// generator is consulted); this provider serves no generation operation
    /// ([`ErrorKind::Unsupported`] at `operation`); the request carries an unknown option; or the
    /// provider refused to start. The returned stream validates every usage event and its assembled
    /// answer when [`Stream::result`] is called, so a contradictory interim account or final answer
    /// is refused there.
    pub async fn generate_stream(
        &self,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        crate::message::validate_well_formed(&request.messages)?;
        generation_output(&request)?;
        let generator = self.generator.as_ref().ok_or_else(missing_generator)?;
        accept(&request.options, generator.accepts())?;
        let stream = generator.generate_stream(model, request).await?;
        Ok(Box::new(CheckedStream {
            inner: stream,
            failure: None,
        }))
    }

    /// One call for one selected generation operation, answered whole.
    ///
    /// The operation-aware door [`Router`](crate::inference::router::Router) uses. It applies the
    /// same conversation, output-shape, option and accounting checks as [`Provider::generate`], and
    /// additionally refuses an operation the generator does not serve or one whose output shape
    /// disagrees with the request. Direct [`Provider::generate`] keeps its operation-less
    /// compatibility behavior.
    ///
    /// # Errors
    ///
    /// The conversation is not well formed or the request names a part kind other than a generation
    /// shape ([`ErrorKind::Invalid`] at the offending field, checked before the generator is
    /// consulted); this provider serves no generation operation ([`ErrorKind::Unsupported`] at
    /// `operation`); the operation is not a served generation operation or disagrees with `output`;
    /// an option is not declared for that operation; the provider failed; or the answer contradicts
    /// its own totals.
    pub async fn generate_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        let generator = self.check_generation_request(operation, &request)?;
        let response = generator.generate_for(operation, model, request).await?;
        response.validate()?;
        Ok(response)
    }

    /// One call for one selected generation operation, answered incrementally.
    ///
    /// The stream is wrapped in the same `CheckedStream` as [`Provider::generate_stream`], so
    /// interim usage and the assembled answer are validated at the same door.
    ///
    /// # Errors
    ///
    /// The same request, missing-generator and operation refusals as [`Provider::generate_for`], or
    /// the provider refused to start.
    pub async fn generate_stream_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        let generator = self.check_generation_request(operation, &request)?;
        let stream = generator
            .generate_stream_for(operation, model, request)
            .await?;
        Ok(Box::new(CheckedStream {
            inner: stream,
            failure: None,
        }))
    }

    /// The shared conversation, output, operation and option checks for operation-aware generation.
    fn check_generation_request(
        &self,
        operation: Operation,
        request: &ModelRequest,
    ) -> Result<&Arc<dyn Generator>> {
        crate::message::validate_well_formed(&request.messages)?;
        operation_output(operation, request)?;
        let generator = self.generator.as_ref().ok_or_else(missing_generator)?;
        let accepted = generator.accepts_for(operation).ok_or_else(|| {
            Error::unsupported(format!(
                "this provider does not serve generation operation {operation:?}"
            ))
            .at("operation")
        })?;
        accept(&request.options, accepted)?;
        Ok(generator)
    }

    /// Embed, with the options, the vector count and the requested width checked.
    ///
    /// # Errors
    ///
    /// This vendor serves no embeddings, the request asks for zero dimensions
    /// ([`ErrorKind::Invalid`](crate::ErrorKind::Invalid) at `dimensions`), carries an unknown
    /// option, the provider failed, or it answered a different number of documents than it was given
    /// ([`ErrorKind::Unusable`](crate::ErrorKind::Unusable) at `vectors`), or a vector is not the
    /// width the request asked for ([`ErrorKind::Unusable`](crate::ErrorKind::Unusable) at
    /// `vectors`).
    pub async fn embed(&self, model: &ModelRef, request: EmbedRequest) -> Result<EmbedResponse> {
        let embedder = self.embedder.as_ref().ok_or_else(|| {
            Error::new(ErrorKind::Unsupported, "this vendor serves no embeddings")
        })?;
        if request.dimensions == Some(0) {
            return Err(
                Error::invalid("an embedding dimension must be at least 1").at("dimensions")
            );
        }
        accept(&request.options, embedder.accepts())?;
        let expected = request.input.len();
        let width = request.dimensions;
        let response = embedder.embed(model, request).await?;
        response.validate(expected)?;
        if let Some(width) = width {
            let wrong = response
                .vectors
                .iter()
                .find(|vector| vector.len() != width as usize);
            if wrong.is_some() {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("a vector is not the {width} dimensions that were requested"),
                )
                .at("vectors"));
            }
        }
        Ok(response)
    }

    /// Decide, with the questions, options and answer checked.
    ///
    /// A choice question with no choices is refused locally, before the driver is asked. The answer
    /// is then checked against every question: the verdict count, each verdict's shape, and any
    /// label or candidate the question did not offer.
    ///
    /// # Errors
    ///
    /// The questions contain a choice question with no choices
    /// ([`ErrorKind::Invalid`](crate::ErrorKind::Invalid)), this vendor serves no judgments, the
    /// request carries an unknown option, the provider failed, or it answered a different number of
    /// questions than it was asked or a verdict invalid for its question
    /// ([`ErrorKind::Unusable`](crate::ErrorKind::Unusable)).
    pub async fn decide(
        &self,
        model: &ModelRef,
        request: DecisionRequest,
    ) -> Result<DecisionResponse> {
        let decider = self
            .decider
            .as_ref()
            .ok_or_else(|| Error::new(ErrorKind::Unsupported, "this vendor serves no judgments"))?;
        super::decision::validate_questions(&request.questions)?;
        accept(&request.options, decider.accepts())?;
        // The questions are kept so the answers can be checked against them: a driver that answers a
        // choice question with an undeclared label, or with the wrong shape, has not answered it.
        let questions = request.questions.clone();
        let response = decider.decide(model, request).await?;
        response.validate(&questions)?;
        Ok(response)
    }
}

impl std::fmt::Debug for Provider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Provider")
            .field("generator", &self.generator.is_some())
            .field("embedder", &self.embedder.is_some())
            .field("decider", &self.decider.is_some())
            .finish_non_exhaustive()
    }
}

/// The failure when a provider without a generator is asked to generate.
fn missing_generator() -> Error {
    Error::unsupported("this provider serves no generation operations").at("operation")
}

/// Refuse a generation request whose `output` names a part kind a request cannot ask for.
///
/// `ModelRequest::output` is a [`PartKind`], so a caller can write a file, structured data, a tool
/// call, a tool result or reasoning into it. Those are message content kinds, not output shapes a
/// generation request can ask for: tool calls ride on an assistant turn, and the others are parts a
/// response may carry rather than shapes to request. The check is here, once, at the door rather
/// than in each driver.
pub(crate) fn generation_output(request: &ModelRequest) -> Result<()> {
    match request.output {
        None | Some(PartKind::Text | PartKind::Image | PartKind::Audio | PartKind::Video) => Ok(()),
        Some(kind) => Err(Error::invalid(format!(
            "{kind:?} is not an output shape a generation request can ask for"
        ))
        .at("output")),
    }
}

/// Refuse a generation request whose output shape disagrees with the selected operation.
///
/// The output shape is checked first, so an invalid content kind is still `Invalid` at `output`;
/// then the selected operation must be a generation operation and must produce the requested shape
/// (`None` means text). Drivers call this in their operation-aware seams as well, so a direct
/// generator call cannot silently fall back to another route.
pub(crate) fn operation_output(operation: Operation, request: &ModelRequest) -> Result<()> {
    generation_output(request)?;
    let Some(expected) = operation.output_kind() else {
        return Err(Error::unsupported(format!(
            "operation {operation:?} is not a generation operation"
        ))
        .at("operation"));
    };
    let requested = request.output.unwrap_or(PartKind::Text);
    if requested != expected {
        return Err(Error::unsupported(format!(
            "operation {operation:?} produces {expected:?}, but this request asks for {requested:?}"
        ))
        .at("operation"));
    }
    Ok(())
}

/// A stream whose assembled answer is checked before it is handed over.
///
/// The accounting ceiling is only worth having at the door a caller passes through, and a streaming
/// call has no such door until the stream ends, so the check happens in [`Stream::result`].
struct CheckedStream {
    inner: Box<dyn Stream>,
    /// The first failure, so a later event or answer cannot make a refused stream pass.
    failure: Option<Error>,
}

#[async_trait]
impl Stream for CheckedStream {
    async fn next(&mut self) -> Option<Result<StreamEvent>> {
        if self.failure.is_some() {
            return None;
        }
        match self.inner.next().await {
            Some(Ok(event)) => {
                if let StreamEvent::Usage { usage } = &event
                    && let Err(error) = usage.validate()
                {
                    self.failure = Some(error.clone());
                    return Some(Err(error));
                }
                Some(Ok(event))
            }
            Some(Err(error)) => {
                self.failure = Some(error.clone());
                Some(Err(error))
            }
            None => None,
        }
    }

    fn result(self: Box<Self>) -> Result<GenerateResponse> {
        let CheckedStream { inner, failure } = *self;
        if let Some(error) = failure {
            return Err(error);
        }
        let response = inner.result()?;
        response.validate()?;
        Ok(response)
    }

    async fn close(self: Box<Self>) {
        self.inner.close().await;
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::inference::{
        FinishReason, ModelRef, Options, Outcome, Probability, ProviderOptions, Question,
        QuestionKind, Usage, Verdict,
    };
    use crate::{Message, message::PartKind};

    #[derive(Debug, Clone, PartialEq)]
    struct Temperature(f32);

    impl ProviderOptions for Temperature {
        const ID: &'static str = "test/text";
    }

    #[derive(Debug, Clone, PartialEq)]
    struct Size(u32);

    impl ProviderOptions for Size {
        const ID: &'static str = "test/image";
    }

    fn answer() -> GenerateResponse {
        GenerateResponse {
            model: ModelRef::new("test/text-model").unwrap(),
            message: Message::assistant("hello"),
            finish: FinishReason::Stop,
            outcome: Outcome {
                usage: Usage {
                    input_tokens: 3,
                    ..Usage::default()
                },
                ..Outcome::default()
            },
            warnings: Vec::new(),
        }
    }

    struct Quiet;

    #[async_trait]
    impl Generator for Quiet {
        fn accepts(&self) -> &'static [&'static str] {
            &["test/text"]
        }

        async fn generate(
            &self,
            _model: &ModelRef,
            request: ModelRequest,
        ) -> Result<GenerateResponse> {
            // The test that options reach a driver asserts through this: a driver that silently lost
            // them would fail here rather than pass a test that only checked for `Ok`.
            if let Some(temperature) = request.options.get::<Temperature>() {
                assert_eq!(*temperature, Temperature(0.2));
            }
            Ok(answer())
        }

        async fn generate_stream(
            &self,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<Box<dyn Stream>> {
            Err(Error::internal("no stream"))
        }
    }

    struct Contradictory;

    #[async_trait]
    impl Generator for Contradictory {
        async fn generate(
            &self,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<GenerateResponse> {
            let mut response = answer();
            response.outcome.usage.input_tokens = 1;
            response.outcome.usage.input.cache_read_tokens = Some(99);
            Ok(response)
        }

        async fn generate_stream(
            &self,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<Box<dyn Stream>> {
            Err(Error::internal("no stream"))
        }
    }

    struct WideEmbedder;
    #[async_trait]
    impl Embedder for WideEmbedder {
        async fn embed(&self, _model: &ModelRef, _request: EmbedRequest) -> Result<EmbedResponse> {
            // Two vectors for one document: the count check exists for exactly this.
            Ok(EmbedResponse {
                model: ModelRef::new("test/embed").unwrap(),
                vectors: vec![vec![0.0], vec![1.0]],
                outcome: Outcome::default(),
            })
        }
    }

    fn model() -> ModelRef {
        ModelRef::new("test/text-model").unwrap()
    }

    fn request() -> ModelRequest {
        ModelRequest {
            messages: vec![Message::user("hi")].into(),
            ..ModelRequest::default()
        }
    }

    /// A driver that records whether it was reached at all.
    struct Counting(Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl Generator for Counting {
        async fn generate(
            &self,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<GenerateResponse> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(answer())
        }

        async fn generate_stream(
            &self,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<Box<dyn Stream>> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(Error::internal("no stream"))
        }
    }

    /// An assistant turn that asks for a tool, with nothing answering it.
    fn unanswered_call() -> Arc<[Message]> {
        let call = crate::message::ToolCall {
            id: "call_1".to_owned(),
            name: crate::message::ToolName::new("read").unwrap(),
            arguments: crate::message::ToolArguments::empty(),
        };
        vec![
            Message::user("read the file"),
            Message {
                role: crate::message::Role::Assistant,
                content: crate::message::Content::new([crate::message::Part::ToolCall { call }]),
                metadata: None,
            },
        ]
        .into()
    }

    #[tokio::test]
    async fn a_conversation_with_an_unanswered_call_is_refused_before_dispatch() {
        // The provider answers this with a 400 that says "invalid request", naming nothing. The check
        // exists so the caller is told which message and which call, and so nothing is spent asking.
        let reached = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let provider = Provider::new(Arc::new(Counting(Arc::clone(&reached))));
        let mut request = request();
        request.messages = unanswered_call();

        let error = provider.generate(&model(), request).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("messages[1]"));
        assert!(error.message.contains("call_1"), "{error:?}");
        assert_eq!(
            reached.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "the driver must not see a conversation this malformed"
        );
    }

    #[tokio::test]
    async fn a_stream_also_refuses_an_unanswered_call_before_it_opens() {
        let reached = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let provider = Provider::new(Arc::new(Counting(Arc::clone(&reached))));
        let mut request = request();
        request.messages = unanswered_call();

        assert!(provider.generate_stream(&model(), request).await.is_err());
        assert_eq!(reached.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_request_with_an_unknown_option_is_refused_before_dispatch() {
        let provider = Provider::new(Arc::new(Quiet));
        let mut request = request();
        request.options.insert(Size(512));

        let error = provider.generate(&model(), request).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("options.test/image"));
    }

    #[tokio::test]
    async fn an_option_the_driver_declares_reaches_it() {
        let provider = Provider::new(Arc::new(Quiet));
        let mut request = request();
        request.options.insert(Temperature(0.2));
        provider.generate(&model(), request).await.unwrap();
    }

    #[tokio::test]
    async fn an_answer_that_contradicts_its_own_totals_is_refused() {
        let provider = Provider::new(Arc::new(Contradictory));
        let error = provider.generate(&model(), request()).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.message.contains("cache"), "{error:?}");
    }

    #[tokio::test]
    async fn a_vendor_without_an_embedder_says_so_instead_of_pretending() {
        let provider = Provider::new(Arc::new(Quiet));
        let error = provider
            .embed(&model(), EmbedRequest::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
    }

    #[tokio::test]
    async fn an_embedding_answer_with_the_wrong_number_of_vectors_is_refused() {
        let provider = Provider::new(Arc::new(Quiet)).with_embedder(Arc::new(WideEmbedder));
        let error = provider
            .embed(&model(), EmbedRequest::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("vectors"));
    }

    #[tokio::test]
    async fn a_decision_request_with_a_choiceless_choice_question_is_refused_before_dispatch() {
        let provider = Provider::new(Arc::new(Quiet)).with_decider(Arc::new(Judge {
            verdicts: vec![Verdict::Refused { reason: None }],
        }));
        let mut request = one_question();
        request.questions[0].choices.clear();
        let error = provider.decide(&model(), request).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("questions[0].choices"));
    }

    #[tokio::test]
    async fn validation_precedence_is_conversation_then_output_then_options() {
        let reached = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let provider = Provider::new(Arc::new(Counting(Arc::clone(&reached))));

        // A malformed conversation is refused before the shape or options are looked at.
        let mut malformed = request();
        malformed.messages = unanswered_call();
        malformed.output = Some(PartKind::ToolCall);
        malformed.options.insert(Size(1));
        let error = provider.generate(&model(), malformed).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("messages[1]"));

        // A valid conversation but a non-shape output is refused before unknown options.
        let mut bad_output = request();
        bad_output.output = Some(PartKind::ToolCall);
        bad_output.options.insert(Size(1));
        let error = provider.generate(&model(), bad_output).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("output"));

        // Only then does an unknown option reach the options check.
        let mut bad_option = request();
        bad_option.options.insert(Size(1));
        let error = provider.generate(&model(), bad_option).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("options.test/image"));
        assert_eq!(reached.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[test]
    fn a_generation_provider_starts_without_embedder_or_decider() {
        let provider = Provider::new(Arc::new(Quiet));
        assert!(provider.generator.is_some());
        assert!(provider.embedder.is_none());
        assert!(provider.decider.is_none());
    }

    #[tokio::test]
    async fn a_provider_without_a_generator_refuses_every_generation_door() {
        let provider = Provider::from_embedder(Arc::new(WideEmbedder));
        assert!(provider.generator().is_none());
        for &operation in Operation::all() {
            if operation.output_kind().is_some() {
                assert_eq!(provider.accepted_options(operation), None);
            }
        }
        assert!(
            provider
                .project_options(Operation::Chat, &Options::new())
                .is_empty()
        );

        let whole = provider.generate(&model(), request()).await.unwrap_err();
        assert_eq!(whole.kind, ErrorKind::Unsupported);
        assert_eq!(whole.field.as_deref(), Some("operation"));
        let streamed = provider
            .generate_stream(&model(), request())
            .await
            .err()
            .unwrap();
        assert_eq!(streamed.kind, ErrorKind::Unsupported);
        assert_eq!(streamed.field.as_deref(), Some("operation"));
        let whole_for = provider
            .generate_for(Operation::Chat, &model(), request())
            .await
            .unwrap_err();
        assert_eq!(whole_for.kind, ErrorKind::Unsupported);
        assert_eq!(whole_for.field.as_deref(), Some("operation"));
        let streamed_for = provider
            .generate_stream_for(Operation::Chat, &model(), request())
            .await
            .err()
            .unwrap();
        assert_eq!(streamed_for.kind, ErrorKind::Unsupported);
        assert_eq!(streamed_for.field.as_deref(), Some("operation"));
    }

    #[tokio::test]
    async fn an_embedder_only_provider_needs_no_placeholder_generator() {
        let provider = Provider::from_embedder(Arc::new(WideEmbedder));
        let response = provider
            .embed(
                &model(),
                EmbedRequest {
                    input: vec![
                        crate::message::Content::text("first"),
                        crate::message::Content::text("second"),
                    ],
                    ..EmbedRequest::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(response.vectors.len(), 2);
    }

    #[tokio::test]
    async fn a_decider_only_provider_needs_no_placeholder_generator() {
        let provider = Provider::from_decider(Arc::new(Judge {
            verdicts: vec![Verdict::Choice {
                choice: "yes".to_owned(),
                confidence: None,
                candidates: Vec::new(),
            }],
        }));
        let response = provider.decide(&model(), one_question()).await.unwrap();
        assert_eq!(response.verdicts.len(), 1);
        assert_eq!(provider.accepted_options(Operation::Chat), None);
    }

    /// A stream that replays fixed events, then yields a fixed answer.
    struct Scripted {
        events: Vec<Result<StreamEvent>>,
        answer: Option<Result<GenerateResponse>>,
    }

    #[async_trait]
    impl Stream for Scripted {
        async fn next(&mut self) -> Option<Result<StreamEvent>> {
            if self.events.is_empty() {
                return None;
            }
            Some(self.events.remove(0))
        }

        fn result(self: Box<Self>) -> Result<GenerateResponse> {
            self.answer
                .unwrap_or_else(|| Err(Error::internal("no assembled answer")))
        }

        async fn close(self: Box<Self>) {}
    }

    /// A driver whose streams replay fixed events.
    struct Streaming {
        events: Vec<Result<StreamEvent>>,
        answer: Option<Result<GenerateResponse>>,
    }

    #[async_trait]
    impl Generator for Streaming {
        async fn generate(
            &self,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<GenerateResponse> {
            Err(Error::internal("use the stream"))
        }

        async fn generate_stream(
            &self,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<Box<dyn Stream>> {
            Ok(Box::new(Scripted {
                events: self.events.clone(),
                answer: self.answer.clone(),
            }))
        }
    }

    fn contradictory() -> GenerateResponse {
        let mut response = answer();
        response.outcome.usage.input_tokens = 1;
        response.outcome.usage.input.cache_read_tokens = Some(99);
        response
    }

    #[tokio::test]
    async fn an_event_reaches_the_caller_and_the_assembled_answer_is_checked() {
        let provider = Provider::new(Arc::new(Streaming {
            events: vec![Ok(StreamEvent::Text {
                index: 0,
                text: "hel".to_owned(),
            })],
            answer: Some(Ok(answer())),
        }));

        let mut stream = provider.generate_stream(&model(), request()).await.unwrap();
        let first = stream.next().await.unwrap().unwrap();
        assert!(matches!(first, StreamEvent::Text { .. }));
        assert!(stream.next().await.is_none());
        let response = stream.result().unwrap();
        assert_eq!(response.model.as_str(), "test/text-model");
    }

    #[tokio::test]
    async fn a_part_end_event_reaches_the_caller_unchanged() {
        let provider = Provider::new(Arc::new(Streaming {
            events: vec![Ok(StreamEvent::PartEnd { index: 2 })],
            answer: Some(Ok(answer())),
        }));

        let mut stream = provider.generate_stream(&model(), request()).await.unwrap();
        let event = stream.next().await.unwrap().unwrap();
        assert_eq!(event, StreamEvent::PartEnd { index: 2 });
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn a_streamed_answer_that_contradicts_its_totals_is_refused_at_the_end() {
        // The only place a stream can be checked: until it ends there is no complete answer.
        let provider = Provider::new(Arc::new(Streaming {
            events: Vec::new(),
            answer: Some(Ok(contradictory())),
        }));

        let stream = provider.generate_stream(&model(), request()).await.unwrap();
        let error = stream.result().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.message.contains("cache"), "{error:?}");
    }

    #[tokio::test]
    async fn a_stream_that_carries_an_unknown_option_is_refused_before_it_starts() {
        let provider = Provider::new(Arc::new(Streaming {
            events: Vec::new(),
            answer: Some(Ok(answer())),
        }));
        let mut request = request();
        request.options.insert(Size(1));
        assert!(provider.generate_stream(&model(), request).await.is_err());
    }

    struct Judge {
        verdicts: Vec<Verdict>,
    }

    #[async_trait]
    impl Decider for Judge {
        fn accepts(&self) -> &'static [&'static str] {
            &["test/text"]
        }

        async fn decide(
            &self,
            _model: &ModelRef,
            _request: DecisionRequest,
        ) -> Result<DecisionResponse> {
            Ok(DecisionResponse {
                model: ModelRef::new("test/text-model").unwrap(),
                verdicts: self.verdicts.clone(),
                outcome: Outcome::default(),
            })
        }
    }

    fn one_question() -> DecisionRequest {
        DecisionRequest {
            input: crate::message::Content::text("is this a question?"),
            questions: vec![Question {
                name: "kind".to_owned(),
                kind: QuestionKind::Choice,
                text: "which kind is it?".to_owned(),
                choices: vec!["yes".to_owned(), "no".to_owned()],
                levels: Vec::new(),
            }],
            options: Options::new(),
            measurement: Default::default(),
        }
    }

    #[tokio::test]
    async fn a_vendor_without_a_decider_says_so_instead_of_pretending() {
        let provider = Provider::new(Arc::new(Quiet));
        let error = provider.decide(&model(), one_question()).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
    }

    #[tokio::test]
    async fn a_decision_answer_with_the_wrong_number_of_verdicts_is_refused() {
        let provider = Provider::new(Arc::new(Quiet)).with_decider(Arc::new(Judge {
            verdicts: Vec::new(),
        }));
        let error = provider.decide(&model(), one_question()).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("verdicts"));
    }

    #[tokio::test]
    async fn a_decision_answer_with_one_verdict_per_question_passes() {
        let provider = Provider::new(Arc::new(Quiet)).with_decider(Arc::new(Judge {
            verdicts: vec![Verdict::Choice {
                choice: "yes".to_owned(),
                confidence: None,
                candidates: Vec::new(),
            }],
        }));
        let response = provider.decide(&model(), one_question()).await.unwrap();
        assert_eq!(response.verdicts.len(), 1);
    }

    #[tokio::test]
    async fn a_decision_request_with_an_unknown_option_is_refused_before_dispatch() {
        let provider = Provider::new(Arc::new(Quiet)).with_decider(Arc::new(Judge {
            verdicts: vec![Verdict::Refused {
                reason: Some("no".to_owned()),
            }],
        }));
        let mut request = one_question();
        request.options.insert(Size(9));
        let error = provider.decide(&model(), request).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
    }

    #[tokio::test]
    async fn the_unchecked_door_really_is_unchecked() {
        // `Provider::generator` exists for a driver's own tests, so it must not perform the checks
        // `Provider::generate` does. This test states the trade: bypassing the door bypasses both.
        let provider = Provider::new(Arc::new(Contradictory));
        let response = provider
            .generator()
            .unwrap()
            .generate(&model(), request())
            .await
            .unwrap();
        assert_eq!(
            response.outcome.usage.input.cache_read_tokens,
            Some(99),
            "the raw trait returns what the driver produced, contradictions included"
        );

        let mut request = request();
        request.options.insert(Size(512));
        assert!(
            provider
                .generator()
                .unwrap()
                .generate(&model(), request)
                .await
                .is_ok(),
            "and it does not check options either"
        );
    }

    #[tokio::test]
    async fn a_verdict_of_the_wrong_shape_is_refused() {
        let provider = Provider::new(Arc::new(Quiet)).with_decider(Arc::new(Judge {
            // The question asks for a choice; a score is an answer to something else.
            verdicts: vec![Verdict::Score {
                value: Probability::from_parts(500_000).unwrap(),
                confidence: None,
                candidates: Vec::new(),
            }],
        }));
        let error = provider.decide(&model(), one_question()).await.unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("verdicts[0]"));
    }

    #[tokio::test]
    async fn a_choice_the_question_never_offered_is_refused() {
        let provider = Provider::new(Arc::new(Quiet)).with_decider(Arc::new(Judge {
            verdicts: vec![Verdict::Choice {
                choice: "maybe".to_owned(),
                confidence: None,
                candidates: Vec::new(),
            }],
        }));
        let error = provider.decide(&model(), one_question()).await.unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Unusable);
        assert!(error.message.contains("maybe"), "{error:?}");
    }

    #[tokio::test]
    async fn a_refusal_answers_any_kind_of_question() {
        let provider = Provider::new(Arc::new(Quiet)).with_decider(Arc::new(Judge {
            verdicts: vec![Verdict::Refused {
                reason: Some("not enough evidence".to_owned()),
            }],
        }));
        provider.decide(&model(), one_question()).await.unwrap();
    }

    #[tokio::test]
    async fn a_vector_that_ignores_the_requested_width_is_refused() {
        struct Narrow;

        #[async_trait]
        impl Embedder for Narrow {
            async fn embed(
                &self,
                _model: &ModelRef,
                _request: EmbedRequest,
            ) -> Result<EmbedResponse> {
                Ok(EmbedResponse {
                    model: ModelRef::new("test/embed").unwrap(),
                    vectors: vec![vec![0.0; 4]],
                    outcome: Outcome::default(),
                })
            }
        }

        let provider = Provider::new(Arc::new(Quiet)).with_embedder(Arc::new(Narrow));
        let request = EmbedRequest {
            input: vec![crate::message::Content::text("a document")],
            dimensions: Some(8),
            ..EmbedRequest::default()
        };
        let error = provider.embed(&model(), request).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("vectors"));
    }

    #[tokio::test]
    async fn an_interim_usage_that_contradicts_itself_stops_the_stream() {
        let provider = Provider::new(Arc::new(Streaming {
            events: vec![Ok(StreamEvent::Usage {
                usage: Usage {
                    input_tokens: 1,
                    input: crate::inference::InputTokenUsage {
                        cache_read_tokens: Some(50),
                        ..Default::default()
                    },
                    ..Usage::default()
                },
            })],
            answer: Some(Ok(answer())),
        }));

        let mut stream = provider.generate_stream(&model(), request()).await.unwrap();
        let error = stream.next().await.unwrap().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(stream.next().await.is_none());
        assert_eq!(stream.result().unwrap_err(), error);
    }

    #[tokio::test]
    async fn a_latched_usage_failure_ends_the_stream_and_wins_over_a_later_answer() {
        let provider = Provider::new(Arc::new(Streaming {
            events: vec![
                Ok(StreamEvent::Usage {
                    usage: Usage {
                        input_tokens: 1,
                        input: crate::inference::InputTokenUsage {
                            cache_read_tokens: Some(50),
                            ..Default::default()
                        },
                        ..Usage::default()
                    },
                }),
                Ok(StreamEvent::Text {
                    index: 0,
                    text: "never delivered".to_owned(),
                }),
            ],
            answer: Some(Ok(answer())),
        }));

        let mut stream = provider.generate_stream(&model(), request()).await.unwrap();
        let error = stream.next().await.unwrap().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(
            stream.next().await.is_none(),
            "a stream whose interim usage failed does not resume"
        );
        assert_eq!(stream.result().unwrap_err(), error);
    }

    struct CountingEmbedder(Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl Embedder for CountingEmbedder {
        async fn embed(&self, _model: &ModelRef, _request: EmbedRequest) -> Result<EmbedResponse> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(EmbedResponse {
                model: ModelRef::new("test/embed").unwrap(),
                vectors: vec![vec![0.0]],
                outcome: Outcome::default(),
            })
        }
    }

    #[tokio::test]
    async fn zero_embedding_dimensions_are_refused_before_the_driver_is_called() {
        let reached = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let provider = Provider::new(Arc::new(Quiet))
            .with_embedder(Arc::new(CountingEmbedder(Arc::clone(&reached))));
        let request = EmbedRequest {
            input: vec![crate::message::Content::text("a document")],
            dimensions: Some(0),
            ..EmbedRequest::default()
        };
        let error = provider.embed(&model(), request).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("dimensions"));
        assert_eq!(
            reached.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "the driver must not see a request with zero dimensions"
        );
    }

    #[tokio::test]
    async fn a_generation_call_cannot_ask_for_a_non_shape_part_kind() {
        // `PartKind` names every content kind a message can carry, so a request can name a file or a
        // tool call as its output. None of them is a generation shape; the door refuses them rather
        // than leaving a driver to guess.
        const SHAPES: [PartKind; 4] = [
            PartKind::Text,
            PartKind::Image,
            PartKind::Audio,
            PartKind::Video,
        ];
        const REFUSED: [PartKind; 5] = [
            PartKind::File,
            PartKind::Data,
            PartKind::ToolCall,
            PartKind::ToolResult,
            PartKind::Reasoning,
        ];
        for kind in PartKind::all() {
            assert!(
                SHAPES.contains(kind) ^ REFUSED.contains(kind),
                "{kind:?} must be classified as either a generation shape or a refused kind"
            );
        }

        let provider = Provider::new(Arc::new(Quiet));
        for kind in REFUSED {
            let mut generate_request = request();
            generate_request.output = Some(kind);
            let error = provider
                .generate(&model(), generate_request)
                .await
                .unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid, "{kind:?}");
            assert_eq!(error.field.as_deref(), Some("output"), "{kind:?}");

            let mut stream_request = request();
            stream_request.output = Some(kind);
            let error = provider
                .generate_stream(&model(), stream_request)
                .await
                .err()
                .unwrap();
            assert_eq!(error.kind, ErrorKind::Invalid, "{kind:?} stream");
            assert_eq!(error.field.as_deref(), Some("output"), "{kind:?} stream");
        }
    }

    #[tokio::test]
    async fn a_generation_call_may_ask_for_any_output_shape() {
        let provider = Provider::new(Arc::new(Quiet));
        for shape in [
            PartKind::Text,
            PartKind::Image,
            PartKind::Audio,
            PartKind::Video,
        ] {
            let mut request = request();
            request.output = Some(shape);
            provider.generate(&model(), request).await.unwrap();
        }
    }

    #[derive(Debug, Clone, PartialEq)]
    struct EmbedChoice(u32);

    impl ProviderOptions for EmbedChoice {
        const ID: &'static str = "test/embed-choice";
    }

    #[derive(Debug, Clone, PartialEq)]
    struct DecideChoice(u32);

    impl ProviderOptions for DecideChoice {
        const ID: &'static str = "test/decide-choice";
    }

    struct TaggingEmbedder;

    #[async_trait]
    impl Embedder for TaggingEmbedder {
        fn accepts(&self) -> &'static [&'static str] {
            &[EmbedChoice::ID]
        }

        async fn embed(&self, _model: &ModelRef, _request: EmbedRequest) -> Result<EmbedResponse> {
            Ok(EmbedResponse {
                model: ModelRef::new("test/embed").unwrap(),
                vectors: vec![vec![0.0]],
                outcome: Outcome::default(),
            })
        }
    }

    struct TaggingDecider;

    #[async_trait]
    impl Decider for TaggingDecider {
        fn accepts(&self) -> &'static [&'static str] {
            &[DecideChoice::ID]
        }

        async fn decide(
            &self,
            _model: &ModelRef,
            _request: DecisionRequest,
        ) -> Result<DecisionResponse> {
            Ok(DecisionResponse {
                model: ModelRef::new("test/text-model").unwrap(),
                verdicts: vec![Verdict::Refused { reason: None }],
                outcome: Outcome::default(),
            })
        }
    }

    #[test]
    fn accepted_options_read_the_operation_that_serves_the_call() {
        let provider = Provider::new(Arc::new(Quiet))
            .with_embedder(Arc::new(TaggingEmbedder))
            .with_decider(Arc::new(TaggingDecider));

        assert_eq!(
            provider.accepted_options(Operation::Chat),
            Some(&["test/text"][..])
        );
        for operation in [
            Operation::Transcribe,
            Operation::Speech,
            Operation::Image,
            Operation::Video,
        ] {
            assert_eq!(
                provider.accepted_options(operation),
                None,
                "the default generator serves only chat, not {operation:?}"
            );
        }
        assert_eq!(
            provider.accepted_options(Operation::Embed),
            Some(&[EmbedChoice::ID][..])
        );
        assert_eq!(
            provider.accepted_options(Operation::Decide),
            Some(&[DecideChoice::ID][..])
        );

        let generator_only = Provider::new(Arc::new(Quiet));
        assert_eq!(generator_only.accepted_options(Operation::Embed), None);
        assert_eq!(generator_only.accepted_options(Operation::Decide), None);
        assert_eq!(
            generator_only.accepted_options(Operation::Chat),
            Some(&["test/text"][..])
        );
    }

    struct OperationAware {
        seen: Arc<Mutex<Vec<Operation>>>,
    }

    #[async_trait]
    impl Generator for OperationAware {
        fn accepts(&self) -> &'static [&'static str] {
            &[Temperature::ID, Size::ID]
        }

        fn accepts_for(&self, operation: Operation) -> Option<&'static [&'static str]> {
            match operation {
                Operation::Chat => Some(&[Temperature::ID]),
                Operation::Transcribe => Some(&[Size::ID]),
                _ => None,
            }
        }

        async fn generate(
            &self,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<GenerateResponse> {
            Err(Error::internal("use the operation-aware door"))
        }

        async fn generate_stream(
            &self,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<Box<dyn Stream>> {
            Err(Error::internal("use the operation-aware door"))
        }

        async fn generate_for(
            &self,
            operation: Operation,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<GenerateResponse> {
            self.seen.lock().unwrap().push(operation);
            Ok(answer())
        }
    }

    #[tokio::test]
    async fn operation_aware_generation_uses_per_operation_options_and_dispatch() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let provider = Provider::new(Arc::new(OperationAware {
            seen: Arc::clone(&seen),
        }));

        let mut options = Options::new();
        options.insert(Temperature(0.2));
        options.insert(Size(512));
        let chat = provider.project_options(Operation::Chat, &options);
        assert_eq!(chat.ids().collect::<Vec<_>>(), vec![Temperature::ID]);
        let transcribe = provider.project_options(Operation::Transcribe, &options);
        assert_eq!(transcribe.ids().collect::<Vec<_>>(), vec![Size::ID]);
        assert!(
            provider
                .project_options(Operation::Video, &options)
                .is_empty()
        );

        let mut chat_request = request();
        chat_request.options.insert(Temperature(0.2));
        provider
            .generate_for(Operation::Chat, &model(), chat_request)
            .await
            .unwrap();
        let mut transcribe_request = request();
        transcribe_request.options.insert(Size(512));
        provider
            .generate_for(Operation::Transcribe, &model(), transcribe_request)
            .await
            .unwrap();
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            [Operation::Chat, Operation::Transcribe]
        );

        let mut contradictory = request();
        contradictory.options.insert(Size(512));
        let error = provider
            .generate_for(Operation::Chat, &model(), contradictory)
            .await
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("options.test/image"));

        let error = provider
            .generate_for(Operation::Video, &model(), request())
            .await
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert_eq!(error.field.as_deref(), Some("operation"));
    }

    #[tokio::test]
    async fn the_default_generator_operation_aware_door_serves_only_chat() {
        let provider = Provider::new(Arc::new(Quiet));
        provider
            .generate_for(Operation::Chat, &model(), request())
            .await
            .unwrap();
        let error = provider
            .generate_for(Operation::Transcribe, &model(), request())
            .await
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert_eq!(error.field.as_deref(), Some("operation"));
    }

    #[test]
    fn projecting_options_keeps_only_what_the_operation_accepts() {
        let provider = Provider::new(Arc::new(Quiet))
            .with_embedder(Arc::new(TaggingEmbedder))
            .with_decider(Arc::new(TaggingDecider));

        let mut options = Options::new();
        options.insert(Temperature(0.2));
        options.insert(Size(512));
        options.insert(EmbedChoice(4));
        options.insert(DecideChoice(9));

        let generated = provider.project_options(Operation::Chat, &options);
        assert_eq!(generated.ids().collect::<Vec<_>>(), vec!["test/text"]);
        assert_eq!(generated.get::<Temperature>(), Some(&Temperature(0.2)));

        let embedded = provider.project_options(Operation::Embed, &options);
        assert_eq!(
            embedded.ids().collect::<Vec<_>>(),
            vec!["test/embed-choice"]
        );
        assert_eq!(embedded.get::<EmbedChoice>(), Some(&EmbedChoice(4)));

        let decided = provider.project_options(Operation::Decide, &options);
        assert_eq!(
            decided.ids().collect::<Vec<_>>(),
            vec!["test/decide-choice"]
        );
        assert_eq!(decided.get::<DecideChoice>(), Some(&DecideChoice(9)));

        assert_eq!(options.len(), 4, "the original options are unchanged");
    }

    #[test]
    fn projecting_for_an_unserved_operation_is_empty() {
        let provider = Provider::new(Arc::new(Quiet));
        let mut options = Options::new();
        options.insert(Temperature(0.2));

        assert!(
            provider
                .project_options(Operation::Embed, &options)
                .is_empty()
        );
        assert!(
            provider
                .project_options(Operation::Decide, &options)
                .is_empty()
        );
        assert!(
            provider
                .project_options(Operation::Chat, &options)
                .contains("test/text")
        );
    }

    #[derive(Debug, Clone, PartialEq)]
    struct FirstOnly(u32);

    impl ProviderOptions for FirstOnly {
        const ID: &'static str = "test/first-only";
    }

    #[derive(Debug, Clone, PartialEq)]
    struct SecondOnly(&'static str);

    impl ProviderOptions for SecondOnly {
        const ID: &'static str = "test/second-only";
    }

    /// A generator whose option declarations and failure are configured, recording what it saw.
    struct Recording {
        accepts: &'static [&'static str],
        seen: Arc<Mutex<Vec<Options>>>,
        failure: Option<Error>,
    }

    #[async_trait]
    impl Generator for Recording {
        fn accepts(&self) -> &'static [&'static str] {
            self.accepts
        }

        async fn generate(
            &self,
            _model: &ModelRef,
            request: ModelRequest,
        ) -> Result<GenerateResponse> {
            self.seen.lock().unwrap().push(request.options);
            match &self.failure {
                Some(error) => Err(error.clone()),
                None => Ok(answer()),
            }
        }

        async fn generate_stream(
            &self,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<Box<dyn Stream>> {
            Err(Error::internal("no stream"))
        }
    }

    #[tokio::test]
    async fn a_fallback_projects_one_request_per_provider_without_relaxing_direct_calls() {
        let first_seen = Arc::new(Mutex::new(Vec::new()));
        let second_seen = Arc::new(Mutex::new(Vec::new()));
        let first = Provider::new(Arc::new(Recording {
            accepts: &[FirstOnly::ID],
            seen: Arc::clone(&first_seen),
            failure: Some(Error::new(ErrorKind::Unavailable, "first down").at("upstream")),
        }));
        let second = Provider::new(Arc::new(Recording {
            accepts: &[SecondOnly::ID],
            seen: Arc::clone(&second_seen),
            failure: None,
        }));

        let mut original = request();
        original.options.insert(FirstOnly(7));
        original.options.insert(SecondOnly("fallback"));

        // Without projection the direct call stays strict: the other provider's option is refused.
        let error = first
            .generate(&model(), original.clone())
            .await
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("options.test/second-only"));
        assert!(first_seen.lock().unwrap().is_empty());

        let mut first_attempt = original.clone();
        first_attempt.options = first.project_options(Operation::Chat, &original.options);
        assert_eq!(
            first
                .generate(&model(), first_attempt)
                .await
                .unwrap_err()
                .kind,
            ErrorKind::Unavailable
        );
        {
            let seen = first_seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].ids().collect::<Vec<_>>(), vec!["test/first-only"]);
            assert_eq!(seen[0].get::<FirstOnly>(), Some(&FirstOnly(7)));
        }

        let mut second_attempt = original.clone();
        second_attempt.options = second.project_options(Operation::Chat, &original.options);
        second.generate(&model(), second_attempt).await.unwrap();
        {
            let seen = second_seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].ids().collect::<Vec<_>>(), vec!["test/second-only"]);
            assert_eq!(seen[0].get::<SecondOnly>(), Some(&SecondOnly("fallback")));
        }

        assert_eq!(
            original.options.len(),
            2,
            "the original request stays reusable"
        );
    }
}
