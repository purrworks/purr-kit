#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use super::response::ResponseCheck;
use super::*;
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    Capabilities, Decider, DecisionRequest, DecisionResponse, Details, EmbedRequest, EmbedResponse,
    Embedder, FinishReason, GenerateResponse, Generator, Lifecycle, Limits, ModelRef, ModelRequest,
    Operation, Options, Outcome, OutputTokenUsage, Provider, ProviderOptions, Question,
    QuestionKind, ReasoningAccounting, RequestMeasurement, RoutingRequest, Stream, StreamEvent,
    Usage, Verdict,
};
use crate::message::{
    Content, MediaSource, Message, Part, PartKind, Role, TimedSpan, ToolArguments, ToolCall,
    ToolDefinition, ToolName, ToolResult, TranscriptMeta,
};

/// One provider call the fake observed.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Generate(ModelRef),
    Stream(ModelRef),
    Embed(ModelRef),
    Decide(ModelRef),
}

type Calls = Arc<Mutex<Vec<Call>>>;

/// A provider that records every method call and returns a valid answer naming the requested model.
struct Fake {
    calls: Calls,
    failure: Option<Error>,
}

impl Fake {
    fn new(calls: &Calls) -> Self {
        Self {
            calls: Arc::clone(calls),
            failure: None,
        }
    }

    fn failing(calls: &Calls, failure: Error) -> Self {
        Self {
            calls: Arc::clone(calls),
            failure: Some(failure),
        }
    }

    fn record(&self, call: Call) -> Result<()> {
        self.calls.lock().unwrap().push(call);
        match &self.failure {
            Some(failure) => Err(failure.clone()),
            None => Ok(()),
        }
    }

    fn answer(&self, model: &ModelRef) -> GenerateResponse {
        GenerateResponse {
            model: model.clone(),
            message: Message::assistant("ok"),
            finish: FinishReason::Stop,
            outcome: Outcome::default(),
            warnings: Vec::new(),
        }
    }
}

#[async_trait]
impl Generator for Fake {
    fn accepts_for(&self, operation: Operation) -> Option<&'static [&'static str]> {
        operation.output_kind().is_some().then_some(&[])
    }

    async fn generate(&self, model: &ModelRef, _request: ModelRequest) -> Result<GenerateResponse> {
        self.record(Call::Generate(model.clone()))?;
        Ok(self.answer(model))
    }

    async fn generate_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        if operation.output_kind().is_none() {
            return Err(Error::unsupported(format!(
                "this test generator does not serve generation operation {operation:?}"
            ))
            .at("operation"));
        }
        self.generate(model, request).await
    }

    async fn generate_stream(
        &self,
        model: &ModelRef,
        _request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        self.record(Call::Stream(model.clone()))?;
        Ok(Box::new(FakeStream {
            answer: self.answer(model),
            sent: false,
        }))
    }

    async fn generate_stream_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        if operation.output_kind().is_none() {
            return Err(Error::unsupported(format!(
                "this test generator does not serve generation operation {operation:?}"
            ))
            .at("operation"));
        }
        self.generate_stream(model, request).await
    }
}

#[async_trait]
impl Embedder for Fake {
    async fn embed(&self, model: &ModelRef, request: EmbedRequest) -> Result<EmbedResponse> {
        self.record(Call::Embed(model.clone()))?;
        Ok(EmbedResponse {
            model: model.clone(),
            vectors: vec![vec![0.0_f32]; request.input.len()],
            outcome: Outcome::default(),
        })
    }
}

#[async_trait]
impl Decider for Fake {
    async fn decide(&self, model: &ModelRef, request: DecisionRequest) -> Result<DecisionResponse> {
        self.record(Call::Decide(model.clone()))?;
        Ok(DecisionResponse {
            model: model.clone(),
            verdicts: request
                .questions
                .iter()
                .map(|_| Verdict::Refused { reason: None })
                .collect(),
            outcome: Outcome::default(),
        })
    }
}

struct FakeStream {
    answer: GenerateResponse,
    sent: bool,
}

#[async_trait]
impl Stream for FakeStream {
    async fn next(&mut self) -> Option<Result<StreamEvent>> {
        if self.sent {
            return None;
        }
        self.sent = true;
        Some(Ok(StreamEvent::PartEnd { index: 0 }))
    }

    fn result(self: Box<Self>) -> Result<GenerateResponse> {
        Ok(self.answer)
    }

    async fn close(self: Box<Self>) {}
}

fn provider(calls: &Calls) -> Arc<Provider> {
    let fake = Arc::new(Fake::new(calls));
    Arc::new(
        Provider::new(fake.clone())
            .with_embedder(fake.clone())
            .with_decider(fake),
    )
}

fn failing_provider(calls: &Calls, failure: Error) -> Arc<Provider> {
    let fake = Arc::new(Fake::failing(calls, failure));
    Arc::new(
        Provider::new(fake.clone())
            .with_embedder(fake.clone())
            .with_decider(fake),
    )
}

/// Capabilities of a model that answers text chat turns, the baseline for a generation fixture.
fn chat_capabilities() -> Capabilities {
    Capabilities {
        outputs: vec![PartKind::Text],
        operations: vec![Operation::Chat],
        ..Capabilities::default()
    }
}

fn target(provider: &str, model: &str, name: &str, description: &str) -> RouteTarget {
    RouteTarget {
        provider: provider.to_owned(),
        model: ModelRef::new(model).unwrap(),
        name: name.to_owned(),
        description: description.to_owned(),
        capabilities: chat_capabilities(),
        limits: Limits::default(),
        lifecycle: Lifecycle::default(),
    }
}

fn target_with(
    provider: &str,
    model: &str,
    name: &str,
    description: &str,
    capabilities: Capabilities,
) -> RouteTarget {
    RouteTarget {
        capabilities,
        ..target(provider, model, name, description)
    }
}

fn request() -> ModelRequest {
    ModelRequest {
        messages: vec![Message::user("hi")].into(),
        ..ModelRequest::default()
    }
}

fn embed_request() -> EmbedRequest {
    EmbedRequest {
        input: vec![Content::text("a document")],
        ..EmbedRequest::default()
    }
}

fn decision_request() -> DecisionRequest {
    DecisionRequest {
        input: Content::text("is this a question?"),
        questions: vec![Question {
            name: "kind".to_owned(),
            kind: QuestionKind::Choice,
            text: "which kind is it?".to_owned(),
            choices: vec!["yes".to_owned(), "no".to_owned()],
            levels: Vec::new(),
        }],
        ..DecisionRequest::default()
    }
}

fn calls_of(calls: &Calls) -> Vec<Call> {
    calls.lock().unwrap().clone()
}

/// A router with two providers and one target each, for selection-failure tests.
fn router_with_two_providers() -> (Router, Calls) {
    let calls: Calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_provider("secondary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/a", "a", "a model"))
        .unwrap();
    router
        .register_target(target("secondary", "vendor/b", "b", "b model"))
        .unwrap();
    (router, calls)
}

#[derive(Clone)]
struct SeenContext {
    hint: String,
    operation: Option<Operation>,
    candidates: Vec<RouteCandidate>,
    classification: Option<RoutingClassification>,
}

struct TestPolicy {
    decision: Option<RouteDecision>,
    failure: Option<Error>,
    order: Arc<Mutex<Vec<&'static str>>>,
    seen: Arc<Mutex<Vec<SeenContext>>>,
}

impl TestPolicy {
    fn new(decision: Option<RouteDecision>) -> Self {
        Self {
            decision,
            failure: None,
            order: Arc::new(Mutex::new(Vec::new())),
            seen: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn failing(error: Error) -> Self {
        Self {
            decision: None,
            failure: Some(error),
            order: Arc::new(Mutex::new(Vec::new())),
            seen: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl RoutingPolicy for TestPolicy {
    fn choose(&self, context: &RouteContext<'_>) -> Result<Option<RouteDecision>> {
        self.order.lock().unwrap().push("policy");
        self.seen.lock().unwrap().push(SeenContext {
            hint: context.model_hint.to_owned(),
            operation: context.operation,
            candidates: context.candidates.to_vec(),
            classification: context.classification.cloned(),
        });
        match &self.failure {
            Some(error) => Err(error.clone()),
            None => Ok(self.decision.clone()),
        }
    }
}

#[derive(Clone)]
struct ClassifierSeen {
    hint: String,
    candidates: Vec<RouteCandidate>,
}

struct TestClassifier {
    answer: Option<RoutingClassification>,
    failure: Option<Error>,
    order: Arc<Mutex<Vec<&'static str>>>,
    seen: Arc<Mutex<Vec<ClassifierSeen>>>,
}

impl TestClassifier {
    fn answering(answer: RoutingClassification, order: Arc<Mutex<Vec<&'static str>>>) -> Self {
        Self {
            answer: Some(answer),
            failure: None,
            order,
            seen: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn failing(error: Error, order: Arc<Mutex<Vec<&'static str>>>) -> Self {
        Self {
            answer: None,
            failure: Some(error),
            order,
            seen: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[async_trait]
impl Classifier for TestClassifier {
    async fn classify(&self, context: &ClassificationContext<'_>) -> Result<RoutingClassification> {
        self.order.lock().unwrap().push("classify");
        self.seen.lock().unwrap().push(ClassifierSeen {
            hint: context.model_hint.to_owned(),
            candidates: context.candidates.to_vec(),
        });
        match (&self.answer, &self.failure) {
            (_, Some(error)) => Err(error.clone()),
            (Some(answer), None) => Ok(answer.clone()),
            (None, None) => Ok(RoutingClassification::new(serde_json::json!({}))),
        }
    }
}

/// A policy that picks an eligible generation target and leaves fixed operations to the default
/// selector; option and dispatch tests use it to name a target by exact alias or BM25 order.
struct ChatChoicePolicy;

impl RoutingPolicy for ChatChoicePolicy {
    fn choose(&self, context: &RouteContext<'_>) -> Result<Option<RouteDecision>> {
        if context.operation.is_some() {
            return Ok(None);
        }
        let hint = context.model_hint.trim();
        let candidate = context
            .candidates
            .iter()
            .find(|candidate| candidate.name.eq_ignore_ascii_case(hint))
            .or_else(|| {
                context
                    .candidates
                    .iter()
                    .find(|candidate| candidate.capabilities.supports(Operation::Chat))
            })
            .ok_or_else(|| Error::unsupported("no chat target is eligible").at("operation"))?;
        Ok(Some(RouteDecision {
            provider: candidate.provider.clone(),
            model: candidate.model.clone(),
            operation: Operation::Chat,
        }))
    }
}

struct CountingPolicy {
    calls: Arc<AtomicUsize>,
}

impl RoutingPolicy for CountingPolicy {
    fn choose(&self, context: &RouteContext<'_>) -> Result<Option<RouteDecision>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        context
            .candidates
            .first()
            .map(|candidate| {
                Some(RouteDecision {
                    provider: candidate.provider.clone(),
                    model: candidate.model.clone(),
                    operation: Operation::Chat,
                })
            })
            .ok_or_else(|| Error::unsupported("no candidate").at("operation"))
    }
}

#[test]
fn the_router_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Router>();
    assert_send_sync::<RouteTarget>();
    assert_send_sync::<RouteCandidate>();
    assert_send_sync::<RouteDecision>();
    assert_send_sync::<RoutingClassification>();
}

#[test]
fn a_classification_is_plain_serializable_data() {
    let value = serde_json::json!({"intent": "code", "score": 0.5});
    let classification = RoutingClassification::from(value.clone());
    assert_eq!(classification.value(), &value);

    let json = serde_json::to_string(&classification).unwrap();
    assert_eq!(json, serde_json::to_string(&value).unwrap());
    let decoded: RoutingClassification = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, classification);

    let back: serde_json::Value = classification.clone().into();
    assert_eq!(back, value);
    assert_eq!(classification.into_value(), value);
}

#[tokio::test]
async fn an_exact_hint_matches_the_model_ref_model_id_or_name_case_insensitively() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/model-a",
            "alias-a",
            "a description",
            embedding_capabilities(),
        ))
        .unwrap();

    for hint in ["vendor/model-a", "MODEL-A", " alias-a ", "VENDOR/MODEL-A"] {
        let response = router.embed(hint, embed_request()).await.unwrap();
        assert_eq!(
            response.model,
            ModelRef::new("vendor/model-a").unwrap(),
            "hint {hint:?}"
        );
    }
    assert_eq!(
        calls_of(&calls).len(),
        4,
        "each exact spelling dispatched exactly once"
    );
}

#[tokio::test]
async fn a_fuzzy_hint_ranks_targets_by_bm25_over_name_and_description() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/summarizer",
            "summarize",
            "condense a long document into a short brief",
            embedding_capabilities(),
        ))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/translator",
            "translate",
            "convert text between languages",
            embedding_capabilities(),
        ))
        .unwrap();

    let response = router
        .embed("condense document", embed_request())
        .await
        .unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/summarizer").unwrap(),
        "a term in the description must reach the target"
    );

    let response = router.embed("transl", embed_request()).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/translator").unwrap(),
        "a name prefix must reach the target"
    );
}

#[tokio::test]
async fn a_cjk_hint_matches_without_a_segmentation_dictionary() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/translator",
            "翻译",
            "把文本翻译成另一种语言",
            embedding_capabilities(),
        ))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/coder",
            "写代码",
            "生成程序代码",
            embedding_capabilities(),
        ))
        .unwrap();

    let response = router.embed("翻译成", embed_request()).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/translator").unwrap(),
        "the Chinese fragment matches the translated target"
    );
}

#[tokio::test]
async fn candidates_are_ranked_every_target_is_present_and_unmatched_scores_zero() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    let capabilities = Capabilities {
        inputs: vec![crate::message::PartKind::Text],
        outputs: vec![crate::message::PartKind::Text],
        operations: vec![Operation::Chat, Operation::Embed],
        embedding_dimensions: Some(8),
        hosted_web_search: true,
    };
    router
        .register_target(target_with(
            "primary",
            "vendor/chat",
            "chat",
            "answer a question",
            capabilities.clone(),
        ))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/other",
            "other",
            "does something unrelated",
        ))
        .unwrap();

    let chosen = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/chat").unwrap(),
        operation: Operation::Chat,
    };
    let policy = TestPolicy::new(Some(chosen));
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);
    router.generate("chat", request()).await.unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    let context = &seen[0];
    assert_eq!(context.hint, "chat");
    assert_eq!(
        context.candidates.len(),
        2,
        "all registered targets are offered"
    );
    assert_eq!(context.candidates[0].model.as_str(), "vendor/chat");
    assert_eq!(
        context.candidates[0].capabilities, capabilities,
        "capabilities travel with the candidate"
    );
    assert!(context.candidates[0].score > 0.0);
    assert_eq!(context.candidates[1].model.as_str(), "vendor/other");
    assert_eq!(
        context.candidates[1].score, 0.0,
        "an unmatched target scores zero"
    );
}

#[tokio::test]
async fn equal_bm25_scores_keep_registration_order_and_repeat() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/alpha",
            "alpha",
            "same words",
            embedding_capabilities(),
        ))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/beta",
            "beta",
            "same words",
            embedding_capabilities(),
        ))
        .unwrap();
    let policy = TestPolicy::new(None);
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);

    for _ in 0..3 {
        router.embed("same", embed_request()).await.unwrap();
    }
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 3);
    for context in seen.iter() {
        let models: Vec<&str> = context
            .candidates
            .iter()
            .map(|candidate| candidate.model.as_str())
            .collect();
        assert_eq!(models, ["vendor/alpha", "vendor/beta"]);
        assert_eq!(
            context.candidates[0].score, context.candidates[1].score,
            "the fixture is a tie"
        );
    }
    assert_eq!(
        calls_of(&calls),
        vec![
            Call::Embed(ModelRef::new("vendor/alpha").unwrap()),
            Call::Embed(ModelRef::new("vendor/alpha").unwrap()),
            Call::Embed(ModelRef::new("vendor/alpha").unwrap()),
        ],
        "the first registered target wins the tie every time"
    );
}

#[tokio::test]
async fn an_unmatched_hint_is_refused_at_model_hint_without_dispatching() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/chat",
            "chat",
            "answer a question",
        ))
        .unwrap();

    let error = router
        .embed("kubernetes", embed_request())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::UnknownModel);
    assert_eq!(error.field.as_deref(), Some("model_hint"));
    assert!(error.message.contains("kubernetes"), "{error:?}");
    assert!(calls_of(&calls).is_empty(), "nothing may be dispatched");
}

#[tokio::test]
async fn an_exact_hint_shared_across_providers_picks_the_first_target_serving_the_operation() {
    let first_calls = Arc::new(Mutex::new(Vec::new()));
    let second_calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("first", provider(&first_calls))
        .unwrap();
    router
        .register_provider("second", provider(&second_calls))
        .unwrap();
    router
        .register_target(target("first", "vendor/shared", "one", "first copy"))
        .unwrap();
    router
        .register_target(target_with(
            "second",
            "vendor/shared",
            "two",
            "second copy",
            Capabilities {
                operations: vec![Operation::Embed],
                embedding_dimensions: Some(4),
                ..Capabilities::default()
            },
        ))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let response = router.embed("shared", embed_request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/shared").unwrap());
    assert!(
        calls_of(&first_calls).is_empty(),
        "the first registered target does not embed, so it must be skipped"
    );
    assert_eq!(
        calls_of(&second_calls),
        vec![Call::Embed(ModelRef::new("vendor/shared").unwrap())]
    );

    router.generate("shared", request()).await.unwrap();
    assert_eq!(
        calls_of(&first_calls),
        vec![Call::Generate(ModelRef::new("vendor/shared").unwrap())],
        "without an operation the first registered target still wins"
    );
}

#[tokio::test]
async fn a_fuzzy_embed_or_decide_with_no_capable_match_is_unsupported_not_unknown() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/chat",
            "model chat",
            "model answers questions",
        ))
        .unwrap();

    let error = router.embed("model", embed_request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("capabilities"), "{error:?}");

    let error = router
        .decide("model", decision_request())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("capabilities"), "{error:?}");
    assert!(calls_of(&calls).is_empty(), "nothing may be dispatched");
}

#[tokio::test]
async fn a_shared_model_reference_across_providers_resolves_to_the_first_registered_target() {
    let first_calls = Arc::new(Mutex::new(Vec::new()));
    let second_calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("first", provider(&first_calls))
        .unwrap();
    router
        .register_provider("second", provider(&second_calls))
        .unwrap();
    router
        .register_target(target_with(
            "first",
            "vendor/shared",
            "one",
            "first copy",
            embedding_capabilities(),
        ))
        .unwrap();
    router
        .register_target(target_with(
            "second",
            "vendor/shared",
            "two",
            "second copy",
            embedding_capabilities(),
        ))
        .unwrap();

    for hint in ["shared", "vendor/shared"] {
        let response = router.embed(hint, embed_request()).await.unwrap();
        assert_eq!(response.model, ModelRef::new("vendor/shared").unwrap());
    }
    assert_eq!(calls_of(&first_calls).len(), 2);
    assert_eq!(
        calls_of(&first_calls)[0],
        Call::Embed(ModelRef::new("vendor/shared").unwrap())
    );
    assert!(calls_of(&second_calls).is_empty());
}

#[tokio::test]
async fn a_policy_choice_dispatches_its_provider_and_model() {
    let first_calls = Arc::new(Mutex::new(Vec::new()));
    let second_calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("first", provider(&first_calls))
        .unwrap();
    router
        .register_provider("second", provider(&second_calls))
        .unwrap();
    router
        .register_target(target("first", "vendor/a", "a", "first model"))
        .unwrap();
    router
        .register_target(target("second", "vendor/b", "b", "second model"))
        .unwrap();
    let chosen = RouteDecision {
        provider: "second".to_owned(),
        model: ModelRef::new("vendor/b").unwrap(),
        operation: Operation::Chat,
    };
    let router = router.with_policy(TestPolicy::new(Some(chosen)));
    let response = router.generate("b", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/b").unwrap());
    assert!(calls_of(&first_calls).is_empty());
    assert_eq!(
        calls_of(&second_calls),
        vec![Call::Generate(ModelRef::new("vendor/b").unwrap())]
    );
}

#[tokio::test]
async fn a_policy_returning_none_uses_exact_then_bm25_default_for_embeddings() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/brief",
            "brief",
            "tiny note",
            embedding_capabilities(),
        ))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/summary",
            "summary",
            "brief summary text",
            embedding_capabilities(),
        ))
        .unwrap();
    let router = router.with_policy(TestPolicy::new(None));

    let response = router.embed("brief", embed_request()).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/brief").unwrap(),
        "an exact name wins even when another target scores higher on BM25"
    );

    let response = router.embed("summary text", embed_request()).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/summary").unwrap(),
        "with no exact match the best BM25 target answers"
    );
}

#[tokio::test]
async fn a_policy_failure_is_returned_and_nothing_is_dispatched() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/a", "a", "a model"))
        .unwrap();
    let failure = Error::denied("the policy refused").at("policy");
    let router = router.with_policy(TestPolicy::failing(failure.clone()));

    let error = router.generate("a", request()).await.unwrap_err();
    assert_eq!(error, failure);
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn generate_stream_selects_once_before_opening_the_stream() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/a", "a", "a model"))
        .unwrap();
    let policy_calls = Arc::new(AtomicUsize::new(0));
    let router = router.with_policy(CountingPolicy {
        calls: Arc::clone(&policy_calls),
    });

    let mut stream = router.generate_stream("a", request()).await.unwrap();
    assert_eq!(policy_calls.load(Ordering::SeqCst), 1, "selected on open");
    assert_eq!(
        stream.next().await.unwrap().unwrap(),
        StreamEvent::PartEnd { index: 0 },
        "a stream event passes through the router unchanged"
    );
    assert!(stream.next().await.is_none());
    let response = stream.result().unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/a").unwrap());
    assert_eq!(
        policy_calls.load(Ordering::SeqCst),
        1,
        "consuming the stream never re-selects"
    );
    assert_eq!(
        calls_of(&calls),
        vec![Call::Stream(ModelRef::new("vendor/a").unwrap())]
    );
}

#[tokio::test]
async fn a_provider_error_propagates_unchanged() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let failure = Error::new(ErrorKind::Unavailable, "provider down")
        .at("upstream")
        .retry_after(250);
    let mut router = Router::new();
    router
        .register_provider("primary", failing_provider(&calls, failure.clone()))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/all",
            "all",
            "a model for every operation",
            Capabilities {
                outputs: vec![PartKind::Text],
                operations: vec![Operation::Chat, Operation::Embed, Operation::Decide],
                ..Capabilities::default()
            },
        ))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    assert_eq!(
        router.generate("all", request()).await.unwrap_err(),
        failure
    );
    assert_eq!(
        router
            .generate_stream("all", request())
            .await
            .err()
            .unwrap(),
        failure
    );
    assert_eq!(
        router.embed("all", embed_request()).await.unwrap_err(),
        failure
    );
    assert_eq!(
        router.decide("all", decision_request()).await.unwrap_err(),
        failure
    );
}

#[tokio::test]
async fn embed_requires_the_target_capability_and_dispatches_the_chosen_model() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/chat",
            "chat",
            "a chat model that does not embed",
        ))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/embed",
            "embed",
            "an embedding model",
            Capabilities {
                operations: vec![Operation::Embed],
                embedding_dimensions: Some(4),
                ..Capabilities::default()
            },
        ))
        .unwrap();

    let error = router.embed("chat", embed_request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("capabilities"));
    assert!(
        calls_of(&calls).is_empty(),
        "the provider must not be asked"
    );

    let response = router.embed("embed", embed_request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/embed").unwrap());
    assert_eq!(response.vectors.len(), 1);
    assert_eq!(
        calls_of(&calls),
        vec![Call::Embed(ModelRef::new("vendor/embed").unwrap())]
    );
}

#[tokio::test]
async fn an_embedder_only_provider_can_be_a_router_target() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let embedder = Arc::new(Fake::new(&calls));
    let mut router = Router::new();
    router
        .register_provider("embeddings", Arc::new(Provider::from_embedder(embedder)))
        .unwrap();
    router
        .register_target(target_with(
            "embeddings",
            "vendor/embed",
            "embed",
            "an embedding-only provider",
            Capabilities {
                operations: vec![Operation::Embed],
                ..Capabilities::default()
            },
        ))
        .unwrap();

    let response = router.embed("embed", embed_request()).await.unwrap();
    assert_eq!(response.vectors.len(), 1);
    assert_eq!(
        calls_of(&calls),
        vec![Call::Embed(ModelRef::new("vendor/embed").unwrap())]
    );
}

#[tokio::test]
async fn a_generatorless_provider_behind_a_chat_target_is_refused_before_policy_or_dispatch() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let embedder = Arc::new(Fake::new(&calls));
    let mut router = Router::new();
    router
        .register_provider("embeddings", Arc::new(Provider::from_embedder(embedder)))
        .unwrap();
    router
        .register_target(target(
            "embeddings",
            "vendor/chat",
            "chat",
            "an embedding-only provider behind a chat target",
        ))
        .unwrap();
    let policy = TestPolicy::new(Some(RouteDecision {
        provider: "embeddings".to_owned(),
        model: ModelRef::new("vendor/chat").unwrap(),
        operation: Operation::Chat,
    }));
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);

    let error = router.generate("chat", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("operation"));
    assert!(
        calls_of(&calls).is_empty(),
        "the provider must not be called"
    );
    assert!(
        seen.lock().unwrap().is_empty(),
        "the policy must not be called"
    );
}

#[tokio::test]
async fn a_decider_only_provider_can_be_a_router_target() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let decider = Arc::new(Fake::new(&calls));
    let mut router = Router::new();
    router
        .register_provider("decisions", Arc::new(Provider::from_decider(decider)))
        .unwrap();
    router
        .register_target(target_with(
            "decisions",
            "vendor/judge",
            "judge",
            "a decision-only provider",
            Capabilities {
                operations: vec![Operation::Decide],
                ..Capabilities::default()
            },
        ))
        .unwrap();

    let response = router.decide("judge", decision_request()).await.unwrap();
    assert_eq!(response.verdicts.len(), 1);
    assert_eq!(
        calls_of(&calls),
        vec![Call::Decide(ModelRef::new("vendor/judge").unwrap())]
    );
}

#[tokio::test]
async fn decide_requires_the_target_capability_and_dispatches_the_chosen_model() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/chat",
            "chat",
            "a chat model that does not decide",
        ))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/judge",
            "judge",
            "a decision model",
            Capabilities {
                operations: vec![Operation::Decide],
                ..Capabilities::default()
            },
        ))
        .unwrap();

    let error = router.decide("chat", decision_request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("capabilities"));
    assert!(calls_of(&calls).is_empty());

    let response = router.decide("judge", decision_request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/judge").unwrap());
    assert_eq!(response.verdicts.len(), 1);
    assert_eq!(
        calls_of(&calls),
        vec![Call::Decide(ModelRef::new("vendor/judge").unwrap())]
    );
}

#[tokio::test]
async fn a_decision_naming_an_unregistered_provider_or_target_is_refused() {
    let ghost_provider = RouteDecision {
        provider: "ghost".to_owned(),
        model: ModelRef::new("vendor/a").unwrap(),
        operation: Operation::Chat,
    };
    let (router, calls) = router_with_two_providers();
    let router = router.with_policy(TestPolicy::new(Some(ghost_provider)));
    let error = router.generate("anything", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::NotFound);
    assert_eq!(error.field.as_deref(), Some("provider"));
    assert!(calls_of(&calls).is_empty());

    let unknown_model = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/missing").unwrap(),
        operation: Operation::Chat,
    };
    let (router, calls) = router_with_two_providers();
    let router = router.with_policy(TestPolicy::new(Some(unknown_model)));
    let error = router.generate("anything", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::UnknownModel);
    assert_eq!(error.field.as_deref(), Some("model"));
    assert!(calls_of(&calls).is_empty());

    let wrong_provider = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/b").unwrap(),
        operation: Operation::Chat,
    };
    let (router, calls) = router_with_two_providers();
    let router = router.with_policy(TestPolicy::new(Some(wrong_provider)));
    let error = router.generate("anything", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::UnknownModel);
    assert_eq!(error.field.as_deref(), Some("model"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn a_classifier_is_not_run_when_no_policy_will_consume_its_result() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/a",
            "a",
            "a model",
            embedding_capabilities(),
        ))
        .unwrap();
    let order = Arc::new(Mutex::new(Vec::new()));
    let classifier = TestClassifier::failing(
        Error::new(ErrorKind::Unavailable, "classifier down").at("classifier"),
        Arc::clone(&order),
    );
    let router = router.with_classifier(classifier);

    let response = router.embed("a", embed_request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/a").unwrap());
    assert!(
        order.lock().unwrap().is_empty(),
        "the classifier must not run"
    );
    assert_eq!(
        calls_of(&calls),
        vec![Call::Embed(ModelRef::new("vendor/a").unwrap())]
    );
}

#[tokio::test]
async fn a_policy_sees_the_operation_and_fuzzy_default_skips_incapable_targets() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/chat",
            "model chat",
            "model answers questions",
        ))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/embed",
            "model embed",
            "model embeddings",
            Capabilities {
                operations: vec![Operation::Embed],
                embedding_dimensions: Some(4),
                ..Capabilities::default()
            },
        ))
        .unwrap();
    let policy = TestPolicy::new(None);
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);

    let response = router.embed("model", embed_request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/embed").unwrap());
    assert_eq!(seen.lock().unwrap()[0].operation, Some(Operation::Embed));

    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/chat",
            "model chat",
            "model answers questions",
        ))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/embed",
            "model embed",
            "model embeddings",
            Capabilities {
                operations: vec![Operation::Embed],
                embedding_dimensions: Some(4),
                ..Capabilities::default()
            },
        ))
        .unwrap();
    let response = router.embed("model", embed_request()).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/embed").unwrap(),
        "the fuzzy default skips the higher-ranked chat target that cannot embed"
    );
}

#[test]
fn registration_refuses_bad_providers_targets_and_duplicates() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();

    let error = router
        .register_provider("  ", provider(&calls))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("provider"));

    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    let error = router
        .register_provider("primary", provider(&calls))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Conflict);
    assert_eq!(error.field.as_deref(), Some("provider"));

    let error = router
        .register_target(target("   ", "vendor/x", "x", "blank provider"))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("provider"));

    let error = router
        .register_target(target("missing", "vendor/x", "x", "no provider"))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::NotFound);
    assert_eq!(error.field.as_deref(), Some("provider"));

    let error = router
        .register_target(target("primary", "vendor/x", " ", "empty name"))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("name"));

    router
        .register_target(target("primary", "vendor/a", "a", "first model"))
        .unwrap();

    let error = router
        .register_target(target("primary", "vendor/a", "another", "same model"))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Conflict);
    assert_eq!(error.field.as_deref(), Some("model"));

    let error = router
        .register_target(target("primary", "vendor/b", "A", "same name"))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Conflict);
    assert_eq!(error.field.as_deref(), Some("name"));
}

#[tokio::test]
async fn many_targets_registered_before_a_query_rank_and_filter_from_the_lazy_index() {
    let calls: Calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    for index in 0..32 {
        let model = format!("vendor/model-{index:02}");
        let name = format!("alias-{index:02}");
        let description = if index % 2 == 0 {
            "even descriptor"
        } else {
            "odd descriptor"
        };
        let capabilities = if index == 31 {
            Capabilities {
                operations: vec![Operation::Embed],
                embedding_dimensions: Some(4),
                ..Capabilities::default()
            }
        } else {
            chat_capabilities()
        };
        router
            .register_target(target_with(
                "primary",
                &model,
                &name,
                description,
                capabilities,
            ))
            .unwrap();
    }
    let router = router.with_policy(ChatChoicePolicy);

    let response = router.generate("even descriptor", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/model-00").unwrap());
    let response = router.generate("odd descriptor", request()).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/model-01").unwrap(),
        "equal scores keep registration order"
    );

    let error = router.embed("alias-00", embed_request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("capabilities"));

    let response = router.embed("model-31", embed_request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/model-31").unwrap());
    assert_eq!(
        calls_of(&calls),
        vec![
            Call::Generate(ModelRef::new("vendor/model-00").unwrap()),
            Call::Generate(ModelRef::new("vendor/model-01").unwrap()),
            Call::Embed(ModelRef::new("vendor/model-31").unwrap()),
        ]
    );
}

#[tokio::test]
async fn a_target_registered_after_a_query_joins_the_rebuilt_index() {
    let calls: Calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/alpha",
            "alpha",
            "first model",
            embedding_capabilities(),
        ))
        .unwrap();
    let response = router.embed("first model", embed_request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/alpha").unwrap());

    router
        .register_target(target_with(
            "primary",
            "vendor/beta",
            "beta",
            "second model",
            embedding_capabilities(),
        ))
        .unwrap();
    let response = router.embed("second model", embed_request()).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/beta").unwrap(),
        "the target registered after the first query must be in the rebuilt index"
    );
    let response = router.embed("alpha", embed_request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/alpha").unwrap());
    assert_eq!(
        calls_of(&calls),
        vec![
            Call::Embed(ModelRef::new("vendor/alpha").unwrap()),
            Call::Embed(ModelRef::new("vendor/beta").unwrap()),
            Call::Embed(ModelRef::new("vendor/alpha").unwrap()),
        ]
    );
}

#[tokio::test]
async fn an_exact_hint_folds_non_ascii_case_and_whitespace() {
    let calls: Calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/overlay",
            "ÜberModell",
            "a model with a non-ascii alias",
            embedding_capabilities(),
        ))
        .unwrap();
    let response = router
        .embed("  übermodell  ", embed_request())
        .await
        .unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/overlay").unwrap());
    assert_eq!(
        calls_of(&calls),
        vec![Call::Embed(ModelRef::new("vendor/overlay").unwrap())]
    );
}

#[tokio::test]
async fn a_classifier_runs_before_the_policy_and_its_result_reaches_the_policy() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/chat",
            "chat",
            "answer a question",
        ))
        .unwrap();
    router
        .register_target(target("primary", "vendor/code", "code", "write a program"))
        .unwrap();

    let order = Arc::new(Mutex::new(Vec::new()));
    let classifier = TestClassifier::answering(
        RoutingClassification::new(serde_json::json!({"intent": "code"})),
        Arc::clone(&order),
    );
    let classifier_seen = Arc::clone(&classifier.seen);
    let decision = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/code").unwrap(),
        operation: Operation::Chat,
    };
    let policy = TestPolicy {
        decision: Some(decision),
        failure: None,
        order: Arc::clone(&order),
        seen: Arc::new(Mutex::new(Vec::new())),
    };
    let policy_seen = Arc::clone(&policy.seen);
    let router = router.with_classifier(classifier).with_policy(policy);

    let response = router.generate("write a program", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/code").unwrap());
    assert_eq!(
        order.lock().unwrap().as_slice(),
        ["classify", "policy"],
        "the classifier must finish before the policy chooses"
    );

    let classifier_seen = classifier_seen.lock().unwrap();
    assert_eq!(classifier_seen.len(), 1);
    assert_eq!(classifier_seen[0].hint, "write a program");
    assert_eq!(classifier_seen[0].candidates.len(), 2);
    assert_eq!(
        classifier_seen[0].candidates[0].model.as_str(),
        "vendor/code",
        "the classifier sees the same ranked candidates as the policy"
    );

    let policy_seen = policy_seen.lock().unwrap();
    assert_eq!(policy_seen.len(), 1);
    assert_eq!(policy_seen[0].hint, "write a program");
    assert_eq!(
        policy_seen[0]
            .classification
            .as_ref()
            .map(|value| value.value().clone()),
        Some(serde_json::json!({"intent": "code"}))
    );
}

#[tokio::test]
async fn a_classifier_sees_the_request_being_routed() {
    struct RequestClassifier(Arc<Mutex<Vec<String>>>);

    #[async_trait]
    impl Classifier for RequestClassifier {
        async fn classify(
            &self,
            context: &ClassificationContext<'_>,
        ) -> Result<RoutingClassification> {
            let seen = match context.request {
                RoutingRequest::Generate(request) => format!(
                    "generate:{}:{}",
                    request.messages.len(),
                    request.messages[0].content.as_text()
                ),
                RoutingRequest::Embed(request) => {
                    format!(
                        "embed:{}:{}",
                        request.input.len(),
                        request.input[0].as_text()
                    )
                }
                RoutingRequest::Decide(request) => format!(
                    "decide:{}:{}",
                    request.questions.len(),
                    request.input.as_text()
                ),
            };
            self.0.lock().unwrap().push(seen);
            Ok(RoutingClassification::new(serde_json::json!({})))
        }
    }

    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    let capabilities = Capabilities {
        outputs: vec![PartKind::Text],
        operations: vec![Operation::Chat, Operation::Embed, Operation::Decide],
        ..Capabilities::default()
    };
    router
        .register_target(target_with(
            "primary",
            "vendor/chat",
            "chat",
            "answer a question",
            capabilities,
        ))
        .unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let router = router
        .with_classifier(RequestClassifier(Arc::clone(&seen)))
        .with_policy(ChatChoicePolicy);

    router.generate("chat", request()).await.unwrap();
    router.embed("chat", embed_request()).await.unwrap();
    router.decide("chat", decision_request()).await.unwrap();

    assert_eq!(
        seen.lock().unwrap().as_slice(),
        [
            "generate:1:hi",
            "embed:1:a document",
            "decide:1:is this a question?"
        ]
    );
}

#[tokio::test]
async fn a_policy_sees_the_request_being_routed() {
    struct RequestPolicy(Arc<Mutex<Vec<String>>>);

    impl RoutingPolicy for RequestPolicy {
        fn choose(&self, context: &RouteContext<'_>) -> Result<Option<RouteDecision>> {
            let seen = match context.request {
                RoutingRequest::Generate(request) => format!(
                    "generate:{}:{}",
                    request.output == Some(crate::message::PartKind::Video),
                    request.messages.len()
                ),
                RoutingRequest::Embed(request) => format!(
                    "embed:{}:{}",
                    request.input[0].as_text(),
                    context.operation == Some(Operation::Embed)
                ),
                RoutingRequest::Decide(request) => format!(
                    "decide:{}:{}",
                    request.questions.len(),
                    context.operation == Some(Operation::Decide)
                ),
            };
            self.0.lock().unwrap().push(seen);
            if context.operation.is_none() {
                let candidate = context
                    .candidates
                    .first()
                    .ok_or_else(|| Error::unsupported("no candidate").at("operation"))?;
                Ok(Some(RouteDecision {
                    provider: candidate.provider.clone(),
                    model: candidate.model.clone(),
                    operation: Operation::Video,
                }))
            } else {
                Ok(None)
            }
        }
    }

    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/all",
            "all",
            "a model for every operation",
            Capabilities {
                outputs: vec![PartKind::Text, PartKind::Video],
                operations: vec![
                    Operation::Chat,
                    Operation::Video,
                    Operation::Embed,
                    Operation::Decide,
                ],
                ..Capabilities::default()
            },
        ))
        .unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let router = router.with_policy(RequestPolicy(Arc::clone(&seen)));

    let mut generate_request = request();
    generate_request.output = Some(crate::message::PartKind::Video);
    router.generate("all", generate_request).await.unwrap();
    router.embed("all", embed_request()).await.unwrap();
    router.decide("all", decision_request()).await.unwrap();

    assert_eq!(
        seen.lock().unwrap().as_slice(),
        ["generate:true:1", "embed:a document:true", "decide:1:true"]
    );
}

#[tokio::test]
async fn a_classifier_failure_fails_closed_before_policy_or_dispatch() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/a", "a", "a model"))
        .unwrap();

    let order = Arc::new(Mutex::new(Vec::new()));
    let failure = Error::new(ErrorKind::Unavailable, "classifier down").at("classifier");
    let classifier = TestClassifier::failing(failure.clone(), Arc::clone(&order));
    let policy = TestPolicy {
        decision: Some(RouteDecision {
            provider: "primary".to_owned(),
            model: ModelRef::new("vendor/a").unwrap(),
            operation: Operation::Chat,
        }),
        failure: None,
        order: Arc::clone(&order),
        seen: Arc::new(Mutex::new(Vec::new())),
    };
    let policy_seen = Arc::clone(&policy.seen);
    let router = router.with_classifier(classifier).with_policy(policy);

    let error = router.generate("a", request()).await.unwrap_err();
    assert_eq!(error, failure);
    assert_eq!(
        order.lock().unwrap().as_slice(),
        ["classify"],
        "a failed classifier must stop the call"
    );
    assert!(policy_seen.lock().unwrap().is_empty());
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn without_a_classifier_the_policy_sees_no_classification_and_behaves_as_before() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/chat",
            "chat",
            "answer a question",
        ))
        .unwrap();
    let decision = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/chat").unwrap(),
        operation: Operation::Chat,
    };
    let policy = TestPolicy::new(Some(decision));
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);

    let response = router.generate("answer", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/chat").unwrap());
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert!(
        seen[0].classification.is_none(),
        "no classifier means no classification value"
    );
}

#[cfg(feature = "router-lua")]
#[tokio::test]
async fn a_lua_policy_selects_a_target_and_receives_the_classification() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/chat",
            "chat",
            "answer a question",
        ))
        .unwrap();
    router
        .register_target(target("primary", "vendor/code", "code", "write a program"))
        .unwrap();
    let order = Arc::new(Mutex::new(Vec::new()));
    let classifier = TestClassifier::answering(
        RoutingClassification::new(serde_json::json!({"intent": "code"})),
        Arc::clone(&order),
    );
    let policy = LuaPolicy::new(
        r#"function route(ctx)
            if ctx.classification.intent == "code" then
                return { provider = "primary", model = "vendor/code", operation = "chat" }
            end
            return { provider = "primary", model = "vendor/chat", operation = "chat" }
        end"#,
    )
    .unwrap();
    let router = router.with_classifier(classifier).with_policy(policy);

    let response = router.generate("something", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/code").unwrap());
    assert_eq!(
        calls_of(&calls),
        vec![Call::Generate(ModelRef::new("vendor/code").unwrap())]
    );
}

#[cfg(feature = "router-lua")]
#[tokio::test]
async fn a_lua_policy_returning_nil_uses_the_default_selection_for_embeddings() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/translate",
            "translate",
            "convert text between languages",
            embedding_capabilities(),
        ))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/summarize",
            "summarize",
            "condense a long document",
            embedding_capabilities(),
        ))
        .unwrap();
    let policy = LuaPolicy::new("function route(ctx) return nil end").unwrap();
    let router = router.with_policy(policy);

    let response = router.embed("languages", embed_request()).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/translate").unwrap(),
        "nil fell through to the BM25 top candidate"
    );
    assert_eq!(
        calls_of(&calls),
        vec![Call::Embed(ModelRef::new("vendor/translate").unwrap())]
    );
}

#[cfg(feature = "router-lua")]
#[tokio::test]
async fn a_lua_selection_of_an_unknown_provider_fails_closed() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/chat",
            "chat",
            "answer a question",
        ))
        .unwrap();
    let policy = LuaPolicy::new(
        r#"function route(ctx)
            return { provider = "missing", model = "vendor/chat", operation = "chat" }
        end"#,
    )
    .unwrap();
    let router = router.with_policy(policy);

    let error = router.generate("chat", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::NotFound);
    assert_eq!(error.field.as_deref(), Some("provider"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn attaching_a_policy_or_classifier_again_replaces_the_previous_one() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/a", "a", "first model"))
        .unwrap();
    router
        .register_target(target("primary", "vendor/b", "b", "second model"))
        .unwrap();
    let first = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/a").unwrap(),
        operation: Operation::Chat,
    };
    let second = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/b").unwrap(),
        operation: Operation::Chat,
    };
    let router = router
        .with_policy(TestPolicy::new(Some(first)))
        .with_policy(TestPolicy::new(Some(second)));
    let response = router.generate("anything", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/b").unwrap());

    let order_first = Arc::new(Mutex::new(Vec::new()));
    let order_second = Arc::new(Mutex::new(Vec::new()));
    let first_classifier = TestClassifier::answering(
        RoutingClassification::new(serde_json::json!({"which": "first"})),
        Arc::clone(&order_first),
    );
    let second_classifier = TestClassifier::answering(
        RoutingClassification::new(serde_json::json!({"which": "second"})),
        Arc::clone(&order_second),
    );
    let last = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/a").unwrap(),
        operation: Operation::Chat,
    };
    let policy = TestPolicy::new(Some(last));
    let seen = Arc::clone(&policy.seen);
    let router = router
        .with_classifier(first_classifier)
        .with_classifier(second_classifier)
        .with_policy(policy);
    router.generate("a", request()).await.unwrap();
    assert!(order_first.lock().unwrap().is_empty());
    assert_eq!(order_second.lock().unwrap().as_slice(), ["classify"]);
    assert_eq!(
        seen.lock().unwrap()[0]
            .classification
            .as_ref()
            .map(|value| value.value().clone()),
        Some(serde_json::json!({"which": "second"}))
    );
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Alpha(u32);

impl ProviderOptions for Alpha {
    const ID: &'static str = "fake/alpha";
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Beta(&'static str);

impl ProviderOptions for Beta {
    const ID: &'static str = "fake/beta";
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EmbedAlpha(u32);

impl ProviderOptions for EmbedAlpha {
    const ID: &'static str = "fake/embed-alpha";
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EmbedBeta(u32);

impl ProviderOptions for EmbedBeta {
    const ID: &'static str = "fake/embed-beta";
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DecideAlpha(u32);

impl ProviderOptions for DecideAlpha {
    const ID: &'static str = "fake/decide-alpha";
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DecideBeta(u32);

impl ProviderOptions for DecideBeta {
    const ID: &'static str = "fake/decide-beta";
}

/// A name no recording provider declares.
#[derive(Debug)]
struct Stray;

impl ProviderOptions for Stray {
    const ID: &'static str = "fake/stray";
}

/// The options each recorded call received, by operation.
#[derive(Default)]
struct Observed {
    generate: Vec<Options>,
    stream: Vec<Options>,
    embed: Vec<Options>,
    decide: Vec<Options>,
}

type ObservedLog = Arc<Mutex<Observed>>;

struct Recorder {
    generate_accepts: &'static [&'static str],
    embed_accepts: &'static [&'static str],
    decide_accepts: &'static [&'static str],
    observed: ObservedLog,
    failure: Option<Error>,
}

impl Recorder {
    fn answer(&self, model: &ModelRef) -> GenerateResponse {
        GenerateResponse {
            model: model.clone(),
            message: Message::assistant("ok"),
            finish: FinishReason::Stop,
            outcome: Outcome::default(),
            warnings: Vec::new(),
        }
    }

    fn check(&self) -> Result<()> {
        match &self.failure {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }
}

#[async_trait]
impl Generator for Recorder {
    fn accepts(&self) -> &'static [&'static str] {
        self.generate_accepts
    }

    async fn generate(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        self.observed.lock().unwrap().generate.push(request.options);
        self.check()?;
        Ok(self.answer(model))
    }

    async fn generate_stream(
        &self,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        self.observed.lock().unwrap().stream.push(request.options);
        self.check()?;
        Ok(Box::new(FakeStream {
            answer: self.answer(model),
            sent: false,
        }))
    }
}

#[async_trait]
impl Embedder for Recorder {
    fn accepts(&self) -> &'static [&'static str] {
        self.embed_accepts
    }

    async fn embed(&self, model: &ModelRef, request: EmbedRequest) -> Result<EmbedResponse> {
        let count = request.input.len();
        self.observed.lock().unwrap().embed.push(request.options);
        self.check()?;
        Ok(EmbedResponse {
            model: model.clone(),
            vectors: vec![vec![0.0_f32]; count],
            outcome: Outcome::default(),
        })
    }
}

#[async_trait]
impl Decider for Recorder {
    fn accepts(&self) -> &'static [&'static str] {
        self.decide_accepts
    }

    async fn decide(&self, model: &ModelRef, request: DecisionRequest) -> Result<DecisionResponse> {
        let count = request.questions.len();
        self.observed.lock().unwrap().decide.push(request.options);
        self.check()?;
        Ok(DecisionResponse {
            model: model.clone(),
            verdicts: vec![Verdict::Refused { reason: None }; count],
            outcome: Outcome::default(),
        })
    }
}

fn recording_provider(
    generate_accepts: &'static [&'static str],
    embed_accepts: &'static [&'static str],
    decide_accepts: &'static [&'static str],
    observed: &ObservedLog,
) -> Arc<Provider> {
    recording_provider_with(
        generate_accepts,
        embed_accepts,
        decide_accepts,
        observed,
        None,
    )
}

fn failing_recording_provider(
    generate_accepts: &'static [&'static str],
    embed_accepts: &'static [&'static str],
    decide_accepts: &'static [&'static str],
    observed: &ObservedLog,
    failure: Error,
) -> Arc<Provider> {
    recording_provider_with(
        generate_accepts,
        embed_accepts,
        decide_accepts,
        observed,
        Some(failure),
    )
}

fn recording_provider_with(
    generate_accepts: &'static [&'static str],
    embed_accepts: &'static [&'static str],
    decide_accepts: &'static [&'static str],
    observed: &ObservedLog,
    failure: Option<Error>,
) -> Arc<Provider> {
    let recorder = Arc::new(Recorder {
        generate_accepts,
        embed_accepts,
        decide_accepts,
        observed: Arc::clone(observed),
        failure,
    });
    Arc::new(
        Provider::new(recorder.clone())
            .with_embedder(recorder.clone())
            .with_decider(recorder),
    )
}

fn observed_generate(observed: &ObservedLog) -> Vec<Options> {
    observed.lock().unwrap().generate.clone()
}

fn observed_stream(observed: &ObservedLog) -> Vec<Options> {
    observed.lock().unwrap().stream.clone()
}

fn observed_embed(observed: &ObservedLog) -> Vec<Options> {
    observed.lock().unwrap().embed.clone()
}

fn observed_decide(observed: &ObservedLog) -> Vec<Options> {
    observed.lock().unwrap().decide.clone()
}

fn option_ids(options: &Options) -> Vec<&'static str> {
    options.ids().collect()
}

fn embedding_capabilities() -> Capabilities {
    Capabilities {
        operations: vec![Operation::Embed],
        embedding_dimensions: Some(4),
        ..Capabilities::default()
    }
}

fn decision_capabilities() -> Capabilities {
    Capabilities {
        operations: vec![Operation::Decide],
        ..Capabilities::default()
    }
}

/// A generator whose own contract refuses a call without its option, like a driver that picks its
/// route from options.
struct RequiresAlpha;

#[async_trait]
impl Generator for RequiresAlpha {
    fn accepts(&self) -> &'static [&'static str] {
        &[Alpha::ID]
    }

    async fn generate(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        if request.options.get::<Alpha>().is_none() {
            return Err(
                Error::invalid("this driver chooses its route from the alpha option").at("options"),
            );
        }
        Ok(GenerateResponse {
            model: model.clone(),
            message: Message::assistant("ok"),
            finish: FinishReason::Stop,
            outcome: Outcome::default(),
            warnings: Vec::new(),
        })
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
async fn one_request_carrying_two_candidates_options_reaches_only_the_selected_provider() {
    let first_observed = ObservedLog::default();
    let second_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "first",
            recording_provider(&[Alpha::ID], &[], &[], &first_observed),
        )
        .unwrap();
    router
        .register_provider(
            "second",
            recording_provider(&[Beta::ID], &[], &[], &second_observed),
        )
        .unwrap();
    router
        .register_target(target("first", "vendor/a", "a", "first model"))
        .unwrap();
    router
        .register_target(target("second", "vendor/b", "b", "second model"))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let mut request = request();
    request.options.insert(Alpha(7));
    request.options.insert(Beta("second"));

    let response = router.generate("a", request.clone()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/a").unwrap());
    let received = observed_generate(&first_observed);
    assert_eq!(received.len(), 1);
    assert_eq!(option_ids(&received[0]), vec!["fake/alpha"]);
    assert_eq!(received[0].get::<Alpha>(), Some(&Alpha(7)));
    assert!(
        !received[0].contains(Beta::ID),
        "the other candidate's option must not reach this provider"
    );
    assert!(observed_generate(&second_observed).is_empty());

    let response = router.generate("b", request).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/b").unwrap());
    let received = observed_generate(&second_observed);
    assert_eq!(received.len(), 1);
    assert_eq!(option_ids(&received[0]), vec!["fake/beta"]);
    assert_eq!(received[0].get::<Beta>(), Some(&Beta("second")));
    assert!(
        !received[0].contains(Alpha::ID),
        "the first candidate's option must not reach this provider"
    );
}

#[tokio::test]
async fn a_streamed_call_projects_options_to_the_selected_provider() {
    let first_observed = ObservedLog::default();
    let second_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "first",
            recording_provider(&[Alpha::ID], &[], &[], &first_observed),
        )
        .unwrap();
    router
        .register_provider(
            "second",
            recording_provider(&[Beta::ID], &[], &[], &second_observed),
        )
        .unwrap();
    router
        .register_target(target("first", "vendor/a", "a", "first model"))
        .unwrap();
    router
        .register_target(target("second", "vendor/b", "b", "second model"))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let mut request = request();
    request.options.insert(Alpha(3));
    request.options.insert(Beta("stream"));

    let mut stream = router.generate_stream("b", request).await.unwrap();
    assert!(stream.next().await.is_some());
    assert!(stream.next().await.is_none());
    assert_eq!(
        stream.result().unwrap().model,
        ModelRef::new("vendor/b").unwrap()
    );

    let received = observed_stream(&second_observed);
    assert_eq!(received.len(), 1);
    assert_eq!(option_ids(&received[0]), vec!["fake/beta"]);
    assert_eq!(received[0].get::<Beta>(), Some(&Beta("stream")));
    assert!(received[0].get::<Alpha>().is_none());
    assert!(observed_stream(&first_observed).is_empty());
}

#[tokio::test]
async fn a_provider_runs_with_empty_options_when_none_of_them_match() {
    let first_observed = ObservedLog::default();
    let second_observed = ObservedLog::default();
    let third_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "first",
            recording_provider(&[Alpha::ID], &[], &[], &first_observed),
        )
        .unwrap();
    router
        .register_provider(
            "second",
            recording_provider(&[Beta::ID], &[], &[], &second_observed),
        )
        .unwrap();
    router
        .register_provider("third", recording_provider(&[], &[], &[], &third_observed))
        .unwrap();
    router
        .register_target(target("first", "vendor/a", "a", "first model"))
        .unwrap();
    router
        .register_target(target("second", "vendor/b", "b", "second model"))
        .unwrap();
    router
        .register_target(target("third", "vendor/c", "c", "third model"))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    // Only another candidate's option is present: the first provider still runs, with no options.
    let mut other_only = request();
    other_only.options.insert(Beta("b"));
    router.generate("a", other_only).await.unwrap();

    // No options at all also dispatches normally.
    router.generate("a", request()).await.unwrap();

    // A provider that accepts no option receives an empty set even when candidates do have options.
    let mut both = request();
    both.options.insert(Alpha(1));
    both.options.insert(Beta("b"));
    router.generate("c", both).await.unwrap();

    let first = observed_generate(&first_observed);
    assert_eq!(first.len(), 2);
    assert!(first[0].is_empty());
    assert!(first[1].is_empty());
    assert!(observed_generate(&second_observed).is_empty());
    let third = observed_generate(&third_observed);
    assert_eq!(third.len(), 1);
    assert!(third[0].is_empty());
}

#[tokio::test]
async fn a_provider_that_requires_an_option_still_refuses_an_empty_projection() {
    let other_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider("needs", Arc::new(Provider::new(Arc::new(RequiresAlpha))))
        .unwrap();
    router
        .register_provider(
            "other",
            recording_provider(&[Beta::ID], &[], &[], &other_observed),
        )
        .unwrap();
    router
        .register_target(target("needs", "vendor/needs", "needs", "needs its option"))
        .unwrap();
    router
        .register_target(target("other", "vendor/other", "other", "another model"))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let mut accepted = request();
    accepted.options.insert(Alpha(3));
    router.generate("needs", accepted).await.unwrap();

    let mut other_only = request();
    other_only.options.insert(Beta("other"));
    let error = router.generate("needs", other_only).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options"));
    assert!(error.message.contains("alpha"), "{error:?}");
    assert!(observed_generate(&other_observed).is_empty());
}

#[tokio::test]
async fn an_option_no_candidate_accepts_is_refused_before_dispatch() {
    let first_observed = ObservedLog::default();
    let second_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "first",
            recording_provider(&[Alpha::ID], &[], &[], &first_observed),
        )
        .unwrap();
    router
        .register_provider(
            "second",
            recording_provider(&[Beta::ID], &[], &[], &second_observed),
        )
        .unwrap();
    router
        .register_target(target("first", "vendor/a", "a", "first model"))
        .unwrap();
    router
        .register_target(target("second", "vendor/b", "b", "second model"))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let mut bad = request();
    bad.options.insert(Alpha(7));
    bad.options.insert(Stray);

    let error = router.generate("a", bad.clone()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.fake/stray"));
    assert!(error.message.contains(Stray::ID), "{error:?}");

    let error = router.generate_stream("a", bad).await.err().unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.fake/stray"));

    assert!(observed_generate(&first_observed).is_empty());
    assert!(observed_stream(&first_observed).is_empty());
    assert!(observed_generate(&second_observed).is_empty());
}

#[tokio::test]
async fn providers_sharing_an_accepted_option_name_both_receive_it() {
    let first_observed = ObservedLog::default();
    let second_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "first",
            recording_provider(&[Alpha::ID], &[], &[], &first_observed),
        )
        .unwrap();
    router
        .register_provider(
            "second",
            recording_provider(&[Alpha::ID], &[], &[], &second_observed),
        )
        .unwrap();
    router
        .register_target(target("first", "vendor/one", "one", "first deployment"))
        .unwrap();
    router
        .register_target(target("second", "vendor/two", "two", "second deployment"))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let mut request = request();
    request.options.insert(Alpha(42));

    router.generate("one", request.clone()).await.unwrap();
    router.generate("two", request).await.unwrap();

    let first = observed_generate(&first_observed);
    let second = observed_generate(&second_observed);
    for received in [first, second] {
        assert_eq!(received.len(), 1);
        assert_eq!(option_ids(&received[0]), vec!["fake/alpha"]);
        assert_eq!(received[0].get::<Alpha>(), Some(&Alpha(42)));
    }
}

#[tokio::test]
async fn a_fallback_to_another_target_projects_the_same_request_for_that_provider() {
    let first_observed = ObservedLog::default();
    let second_observed = ObservedLog::default();
    let failure = Error::new(ErrorKind::Unavailable, "first deployment down").at("upstream");
    let mut router = Router::new();
    router
        .register_provider(
            "first",
            failing_recording_provider(&[Alpha::ID], &[], &[], &first_observed, failure.clone()),
        )
        .unwrap();
    router
        .register_provider(
            "second",
            recording_provider(&[Beta::ID], &[], &[], &second_observed),
        )
        .unwrap();
    router
        .register_target(target("first", "vendor/a", "a", "first model"))
        .unwrap();
    router
        .register_target(target("second", "vendor/b", "b", "second model"))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let mut original = request();
    original.options.insert(Alpha(11));
    original.options.insert(Beta("fallback"));

    assert_eq!(
        router.generate("a", original.clone()).await.unwrap_err(),
        failure
    );
    let response = router.generate("b", original.clone()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/b").unwrap());

    let first = observed_generate(&first_observed);
    assert_eq!(first.len(), 1);
    assert_eq!(option_ids(&first[0]), vec!["fake/alpha"]);
    assert_eq!(first[0].get::<Alpha>(), Some(&Alpha(11)));
    assert!(!first[0].contains(Beta::ID));

    let second = observed_generate(&second_observed);
    assert_eq!(second.len(), 1);
    assert_eq!(option_ids(&second[0]), vec!["fake/beta"]);
    assert_eq!(second[0].get::<Beta>(), Some(&Beta("fallback")));
    assert!(!second[0].contains(Alpha::ID));
}

#[tokio::test]
async fn embed_projects_options_per_embedder_and_refuses_an_unknown_name() {
    let first_observed = ObservedLog::default();
    let second_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "first",
            recording_provider(&[], &[EmbedAlpha::ID], &[], &first_observed),
        )
        .unwrap();
    router
        .register_provider(
            "second",
            recording_provider(&[], &[EmbedBeta::ID], &[], &second_observed),
        )
        .unwrap();
    router
        .register_target(target_with(
            "first",
            "vendor/embed-a",
            "embed-a",
            "first embedding model",
            embedding_capabilities(),
        ))
        .unwrap();
    router
        .register_target(target_with(
            "second",
            "vendor/embed-b",
            "embed-b",
            "second embedding model",
            embedding_capabilities(),
        ))
        .unwrap();

    let mut request = embed_request();
    request.options.insert(EmbedAlpha(4));
    request.options.insert(EmbedBeta(5));

    let response = router.embed("embed-a", request.clone()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/embed-a").unwrap());
    let received = observed_embed(&first_observed);
    assert_eq!(received.len(), 1);
    assert_eq!(option_ids(&received[0]), vec!["fake/embed-alpha"]);
    assert_eq!(received[0].get::<EmbedAlpha>(), Some(&EmbedAlpha(4)));
    assert!(!received[0].contains(EmbedBeta::ID));

    let response = router.embed("embed-b", request.clone()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/embed-b").unwrap());
    let received = observed_embed(&second_observed);
    assert_eq!(received.len(), 1);
    assert_eq!(option_ids(&received[0]), vec!["fake/embed-beta"]);
    assert_eq!(received[0].get::<EmbedBeta>(), Some(&EmbedBeta(5)));
    assert!(!received[0].contains(EmbedAlpha::ID));

    let mut unknown = request.clone();
    unknown.options.insert(Stray);
    let error = router.embed("embed-a", unknown).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.fake/stray"));
    assert_eq!(
        observed_embed(&first_observed).len(),
        1,
        "the embedder must not be reached for an unknown option"
    );

    // A generation option is not accepted by any embedding candidate either.
    let mut generation_option = request;
    generation_option.options = Options::new();
    generation_option.options.insert(Alpha(1));
    let error = router
        .embed("embed-a", generation_option)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.fake/alpha"));
    assert_eq!(observed_embed(&second_observed).len(), 1);
}

#[tokio::test]
async fn embed_option_validation_counts_only_targets_that_declare_the_operation() {
    let embed_observed = ObservedLog::default();
    let other_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "embedder",
            recording_provider(&[], &[EmbedAlpha::ID], &[], &embed_observed),
        )
        .unwrap();
    router
        .register_provider(
            "other",
            recording_provider(&[], &[EmbedBeta::ID], &[], &other_observed),
        )
        .unwrap();
    router
        .register_target(target_with(
            "embedder",
            "vendor/embed-a",
            "embed-a",
            "an embedding model",
            embedding_capabilities(),
        ))
        .unwrap();
    router
        .register_target(target(
            "other",
            "vendor/chat",
            "chat",
            "a target that does not declare embeddings",
        ))
        .unwrap();

    let mut request = embed_request();
    request.options.insert(EmbedBeta(1));
    let error = router.embed("embed-a", request).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.fake/embed-beta"));
    assert!(observed_embed(&embed_observed).is_empty());
    assert!(observed_embed(&other_observed).is_empty());
}

#[tokio::test]
async fn decide_option_validation_counts_only_targets_that_declare_the_operation() {
    let decide_observed = ObservedLog::default();
    let other_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "decider",
            recording_provider(&[], &[], &[DecideAlpha::ID], &decide_observed),
        )
        .unwrap();
    router
        .register_provider(
            "other",
            recording_provider(&[], &[], &[DecideBeta::ID], &other_observed),
        )
        .unwrap();
    router
        .register_target(target_with(
            "decider",
            "vendor/judge-a",
            "judge-a",
            "a decision model",
            decision_capabilities(),
        ))
        .unwrap();
    router
        .register_target(target(
            "other",
            "vendor/chat",
            "chat",
            "a target that does not declare decisions",
        ))
        .unwrap();

    let mut request = decision_request();
    request.options.insert(DecideBeta(1));
    let error = router.decide("judge-a", request).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.fake/decide-beta"));
    assert!(observed_decide(&decide_observed).is_empty());
    assert!(observed_decide(&other_observed).is_empty());
}

#[tokio::test]
async fn a_target_without_an_embedder_reports_unsupported_before_option_validation() {
    let observed = ObservedLog::default();
    let recorder = Arc::new(Recorder {
        generate_accepts: &[],
        embed_accepts: &[EmbedAlpha::ID],
        decide_accepts: &[],
        observed: Arc::clone(&observed),
        failure: None,
    });
    let mut router = Router::new();
    router
        .register_provider("embedder", Arc::new(Provider::new(recorder)))
        .unwrap();
    router
        .register_target(target_with(
            "embedder",
            "vendor/embed-a",
            "embed-a",
            "a target that claims embeddings but has no embedder",
            embedding_capabilities(),
        ))
        .unwrap();

    let mut request = embed_request();
    request.options.insert(Stray);
    let error = router.embed("embed-a", request).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert!(observed.lock().unwrap().embed.is_empty());
}

#[tokio::test]
async fn decide_projects_options_per_decider_and_refuses_an_unknown_name() {
    let first_observed = ObservedLog::default();
    let second_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "first",
            recording_provider(&[], &[], &[DecideAlpha::ID], &first_observed),
        )
        .unwrap();
    router
        .register_provider(
            "second",
            recording_provider(&[], &[], &[DecideBeta::ID], &second_observed),
        )
        .unwrap();
    router
        .register_target(target_with(
            "first",
            "vendor/judge-a",
            "judge-a",
            "first decision model",
            decision_capabilities(),
        ))
        .unwrap();
    router
        .register_target(target_with(
            "second",
            "vendor/judge-b",
            "judge-b",
            "second decision model",
            decision_capabilities(),
        ))
        .unwrap();

    let mut request = decision_request();
    request.options.insert(DecideAlpha(6));
    request.options.insert(DecideBeta(8));

    let response = router.decide("judge-a", request.clone()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/judge-a").unwrap());
    let received = observed_decide(&first_observed);
    assert_eq!(received.len(), 1);
    assert_eq!(option_ids(&received[0]), vec!["fake/decide-alpha"]);
    assert_eq!(received[0].get::<DecideAlpha>(), Some(&DecideAlpha(6)));
    assert!(!received[0].contains(DecideBeta::ID));

    let response = router.decide("judge-b", request.clone()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/judge-b").unwrap());
    let received = observed_decide(&second_observed);
    assert_eq!(received.len(), 1);
    assert_eq!(option_ids(&received[0]), vec!["fake/decide-beta"]);
    assert_eq!(received[0].get::<DecideBeta>(), Some(&DecideBeta(8)));
    assert!(!received[0].contains(DecideAlpha::ID));

    let mut unknown = request;
    unknown.options.insert(Stray);
    let error = router.decide("judge-a", unknown).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.fake/stray"));
    assert_eq!(observed_decide(&first_observed).len(), 1);
    assert_eq!(observed_decide(&second_observed).len(), 1);

    // A generation option is not accepted by any decision candidate either.
    let mut generation_option = decision_request();
    generation_option.options.insert(Alpha(1));
    let error = router
        .decide("judge-a", generation_option)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.fake/alpha"));
    assert_eq!(observed_decide(&first_observed).len(), 1);
}

fn inline_source(bytes: usize) -> MediaSource {
    MediaSource::Inline {
        media_type: "application/octet-stream".to_owned(),
        bytes: vec![0_u8; bytes],
    }
}

fn media_part(kind: PartKind, source: MediaSource) -> Part {
    match kind {
        PartKind::Image => Part::Image { source },
        PartKind::Audio => Part::Audio {
            source,
            format: None,
            duration_millis: None,
            subtitles: None,
        },
        PartKind::Video => Part::Video { source },
        PartKind::File => Part::File { source, name: None },
        _ => panic!("not a media part kind"),
    }
}

fn message_with_parts(role: Role, parts: impl IntoIterator<Item = Part>) -> Message {
    Message {
        role,
        content: Content::new(parts),
        metadata: None,
    }
}

fn request_with_messages(messages: Vec<Message>) -> ModelRequest {
    ModelRequest {
        messages: messages.into(),
        ..ModelRequest::default()
    }
}

#[tokio::test]
async fn policies_and_classifiers_see_only_eligible_candidates() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/ok", "ok", "eligible model"))
        .unwrap();
    router
        .register_target(RouteTarget {
            lifecycle: Lifecycle {
                retires_at: Some(100),
            },
            ..target("primary", "vendor/retired", "retired", "retired model")
        })
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_tokens: Some(10),
                ..Limits::default()
            },
            ..target("primary", "vendor/small", "small", "small model")
        })
        .unwrap();

    let order = Arc::new(Mutex::new(Vec::new()));
    let classifier = TestClassifier::answering(
        RoutingClassification::new(serde_json::json!({})),
        Arc::clone(&order),
    );
    let classifier_seen = Arc::clone(&classifier.seen);
    let decision = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/ok").unwrap(),
        operation: Operation::Chat,
    };
    let policy = TestPolicy::new(Some(decision));
    let policy_seen = Arc::clone(&policy.seen);
    let mut router = router.with_classifier(classifier).with_policy(policy);
    router.set_time(200);

    let mut request = request();
    request.measurement = RequestMeasurement {
        input_tokens: Some(20),
        max_input_bytes: None,
    };
    router.generate("ok", request).await.unwrap();

    let classifier_seen = classifier_seen.lock().unwrap();
    assert_eq!(classifier_seen.len(), 1);
    let classifier_models: Vec<&str> = classifier_seen[0]
        .candidates
        .iter()
        .map(|candidate| candidate.model.as_str())
        .collect();
    assert_eq!(classifier_models, ["vendor/ok"]);

    let policy_seen = policy_seen.lock().unwrap();
    assert_eq!(policy_seen.len(), 1);
    let policy_models: Vec<&str> = policy_seen[0]
        .candidates
        .iter()
        .map(|candidate| candidate.model.as_str())
        .collect();
    assert_eq!(policy_models, ["vendor/ok"]);
}

#[tokio::test]
async fn a_retired_target_is_not_a_candidate_at_or_after_retirement() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            lifecycle: Lifecycle {
                retires_at: Some(1_000),
            },
            ..target("primary", "vendor/retired", "retired", "retired model")
        })
        .unwrap();
    let mut router = router.with_policy(ChatChoicePolicy);

    router.set_time(999);
    let response = router.generate("retired", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/retired").unwrap());

    router.set_time(1_000);
    let error = router.generate("retired", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("lifecycle"));

    router.set_time(1_001);
    let error = router.generate("retired", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("lifecycle"));
    assert_eq!(
        calls_of(&calls).len(),
        1,
        "only the active boundary dispatches"
    );
}

#[tokio::test]
async fn a_target_retired_during_classification_is_refused_at_final_revalidation() {
    struct AdvancingClassifier {
        clock: Arc<AtomicU64>,
        seen: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl Classifier for AdvancingClassifier {
        async fn classify(
            &self,
            context: &ClassificationContext<'_>,
        ) -> Result<RoutingClassification> {
            let model = context
                .candidates
                .first()
                .map(|candidate| candidate.model.to_string())
                .unwrap_or_default();
            self.seen.lock().unwrap().push(model);
            self.clock.store(1_000, Ordering::SeqCst);
            Ok(RoutingClassification::new(serde_json::json!({})))
        }
    }

    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            lifecycle: Lifecycle {
                retires_at: Some(1_000),
            },
            ..all_operations_target(Limits::default())
        })
        .unwrap();
    let clock = Arc::new(AtomicU64::new(999));
    router.clock = Some(Arc::clone(&clock));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let router = router
        .with_classifier(AdvancingClassifier {
            clock: Arc::clone(&clock),
            seen: Arc::clone(&seen),
        })
        .with_policy(ChatChoicePolicy);

    let error = router.generate("model", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("lifecycle"), "{error:?}");
    assert!(calls_of(&calls).is_empty());

    clock.store(999, Ordering::SeqCst);
    let error = router.embed("model", embed_request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("lifecycle"), "{error:?}");
    assert!(calls_of(&calls).is_empty());

    clock.store(999, Ordering::SeqCst);
    let error = router
        .decide("model", decision_request())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("lifecycle"), "{error:?}");
    assert!(calls_of(&calls).is_empty());

    assert_eq!(
        seen.lock().unwrap().as_slice(),
        ["vendor/model", "vendor/model", "vendor/model"],
        "the target was active for the pre-policy filter and retired by revalidation"
    );
}

#[tokio::test]
async fn a_declared_token_limit_requires_and_enforces_measurement() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_tokens: Some(100),
                ..Limits::default()
            },
            ..target("primary", "vendor/limited", "limited", "limited model")
        })
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let missing = request();
    let error = router.generate("limited", missing).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("measurement.input_tokens"));

    let mut over = request();
    over.measurement.input_tokens = Some(101);
    let error = router.generate("limited", over).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("measurement.input_tokens"));
    assert!(calls_of(&calls).is_empty());

    let mut fits = request();
    fits.measurement.input_tokens = Some(100);
    let response = router.generate("limited", fits).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/limited").unwrap());
    assert_eq!(calls_of(&calls).len(), 1);
}

#[tokio::test]
async fn a_missing_measurement_only_removes_targets_that_declare_the_limit() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_tokens: Some(10),
                ..Limits::default()
            },
            ..target("primary", "vendor/limited", "limited", "limited model")
        })
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/unlimited",
            "unlimited",
            "unlimited model",
        ))
        .unwrap();
    let decision = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/unlimited").unwrap(),
        operation: Operation::Chat,
    };
    let policy = TestPolicy::new(Some(decision));
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);

    let response = router.generate("limited", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/unlimited").unwrap());
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    let models: Vec<&str> = seen[0]
        .candidates
        .iter()
        .map(|candidate| candidate.model.as_str())
        .collect();
    assert_eq!(models, ["vendor/unlimited"]);
}

#[tokio::test]
async fn a_url_input_requires_a_byte_measurement_for_a_limited_target() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_bytes: Some(10),
                ..Limits::default()
            },
            ..target("primary", "vendor/limited", "limited", "limited model")
        })
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);
    let url = Part::File {
        source: MediaSource::Url {
            media_type: "application/pdf".to_owned(),
            url: "https://example.com/file.pdf".to_owned(),
        },
        name: None,
    };
    let request = request_with_messages(vec![message_with_parts(Role::User, [url])]);

    let error = router
        .generate("limited", request.clone())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("measurement.max_input_bytes"));

    let mut over = request.clone();
    over.measurement.max_input_bytes = Some(11);
    let error = router.generate("limited", over).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("measurement.max_input_bytes"));
    assert!(calls_of(&calls).is_empty());

    let mut fits = request;
    fits.measurement.max_input_bytes = Some(10);
    router.generate("limited", fits).await.unwrap();
    assert_eq!(calls_of(&calls).len(), 1);
}

#[tokio::test]
async fn a_missing_byte_measurement_leaves_an_unlimited_fallback_eligible() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_bytes: Some(10),
                ..Limits::default()
            },
            ..target("primary", "vendor/limited", "limited", "limited model")
        })
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/unlimited",
            "unlimited",
            "unlimited model",
        ))
        .unwrap();
    let decision = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/unlimited").unwrap(),
        operation: Operation::Chat,
    };
    let policy = TestPolicy::new(Some(decision));
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);
    let url = Part::File {
        source: MediaSource::Url {
            media_type: "application/pdf".to_owned(),
            url: "https://example.com/file.pdf".to_owned(),
        },
        name: None,
    };
    let request = request_with_messages(vec![message_with_parts(Role::User, [url])]);

    let response = router.generate("limited", request).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/unlimited").unwrap());
    let seen = seen.lock().unwrap();
    let models: Vec<&str> = seen[0]
        .candidates
        .iter()
        .map(|candidate| candidate.model.as_str())
        .collect();
    assert_eq!(models, ["vendor/unlimited"]);
}

#[tokio::test]
async fn inline_binary_payloads_are_measured_recursively_by_largest_size() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_bytes: Some(10),
                ..Limits::default()
            },
            ..target("primary", "vendor/limited", "chat", "limited model")
        })
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let build_request = |nested_bytes: usize| {
        let instructions = Content::new([
            media_part(PartKind::Image, inline_source(6)),
            media_part(PartKind::Audio, inline_source(7)),
        ]);
        let user = message_with_parts(
            Role::User,
            [
                media_part(PartKind::Video, inline_source(8)),
                media_part(PartKind::File, inline_source(9)),
            ],
        );
        let call = message_with_parts(
            Role::Assistant,
            [Part::ToolCall {
                call: ToolCall {
                    id: "call_1".to_owned(),
                    name: ToolName::new("lookup").unwrap(),
                    arguments: ToolArguments::empty(),
                },
            }],
        );
        let tool = Message {
            role: Role::Tool,
            content: Content::new([Part::ToolResult {
                result: ToolResult::ok(
                    "call_1",
                    Content::new([media_part(PartKind::Image, inline_source(nested_bytes))]),
                ),
            }]),
            metadata: None,
        };
        let mut request = request_with_messages(vec![user, call, tool]);
        request.instructions = Some(Arc::new(instructions));
        request
    };

    router.generate("chat", build_request(10)).await.unwrap();

    let error = router
        .generate("chat", build_request(11))
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("messages[2].content[0].content[0]")
    );
    assert_eq!(calls_of(&calls).len(), 1);
}

#[tokio::test]
async fn a_supplied_byte_measurement_cannot_contradict_a_larger_inline_payload() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_bytes: Some(100),
                ..Limits::default()
            },
            ..target("primary", "vendor/limited", "chat", "limited model")
        })
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);
    let parts = [
        media_part(PartKind::Image, inline_source(10)),
        Part::File {
            source: MediaSource::Url {
                media_type: "application/pdf".to_owned(),
                url: "https://example.com/file.pdf".to_owned(),
            },
            name: None,
        },
    ];
    let base = request_with_messages(vec![message_with_parts(Role::User, parts)]);

    let mut contradiction = base.clone();
    contradiction.measurement.max_input_bytes = Some(5);
    let error = router.generate("chat", contradiction).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("measurement.max_input_bytes"));

    let mut over = base.clone();
    over.measurement.max_input_bytes = Some(101);
    let error = router.generate("chat", over).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("measurement.max_input_bytes"));
    assert!(calls_of(&calls).is_empty());

    let mut fits = base;
    fits.measurement.max_input_bytes = Some(10);
    router.generate("chat", fits).await.unwrap();
    assert_eq!(calls_of(&calls).len(), 1);
}

#[tokio::test]
async fn an_empty_output_declaration_cannot_serve_a_generation_call() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/no-output",
            "chat",
            "declares no output",
            Capabilities {
                outputs: Vec::new(),
                operations: vec![Operation::Chat],
                ..Capabilities::default()
            },
        ))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let error = router.generate("chat", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("output"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn a_generation_output_kind_must_be_declared_by_the_target() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/text-only",
            "chat",
            "declares text only",
            Capabilities {
                outputs: vec![PartKind::Text],
                operations: vec![Operation::Chat, Operation::Image],
                ..Capabilities::default()
            },
        ))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);
    let mut request = request();
    request.output = Some(PartKind::Image);

    let error = router.generate("chat", request).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("output"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn offering_tool_definitions_does_not_require_tool_call_output() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/chat",
            "chat",
            "text chat only",
            Capabilities {
                outputs: vec![PartKind::Text],
                operations: vec![Operation::Chat],
                ..Capabilities::default()
            },
        ))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);
    let mut request = request();
    request.tools = vec![ToolDefinition {
        name: ToolName::new("lookup").unwrap(),
        description: "look something up".to_owned(),
        input_schema: serde_json::json!({"type": "object"}),
    }]
    .into();

    router.generate("chat", request).await.unwrap();
    assert_eq!(calls_of(&calls).len(), 1);
}

#[tokio::test]
async fn input_kinds_are_checked_across_instructions_messages_and_tool_results() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/chat",
            "chat",
            "text only",
            Capabilities {
                inputs: vec![PartKind::Text, PartKind::ToolResult],
                outputs: vec![PartKind::Text],
                operations: vec![Operation::Chat],
                ..Capabilities::default()
            },
        ))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let mut instructions = request();
    instructions.instructions = Some(Arc::new(Content::new([media_part(
        PartKind::Image,
        inline_source(1),
    )])));
    let error = router.generate("chat", instructions).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("instructions[0]"));

    let message = request_with_messages(vec![message_with_parts(
        Role::User,
        [media_part(PartKind::Image, inline_source(1))],
    )]);
    let error = router.generate("chat", message).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));

    let nested = request_with_messages(vec![Message {
        role: Role::Tool,
        content: Content::new([Part::ToolResult {
            result: ToolResult::ok(
                "call_1",
                Content::new([
                    Part::Text {
                        text: "ok".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                    media_part(PartKind::Image, inline_source(1)),
                ]),
            ),
        }]),
        metadata: None,
    }]);
    let error = router.generate("chat", nested).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(
        error.field.as_deref(),
        Some("messages[0].content[0].content[1]")
    );
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn an_empty_input_list_accepts_every_input_kind() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/chat", "chat", "accepts anything"))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);
    let request = request_with_messages(vec![message_with_parts(
        Role::User,
        [
            media_part(PartKind::Image, inline_source(1)),
            media_part(PartKind::Video, inline_source(2)),
        ],
    )]);

    router.generate("chat", request).await.unwrap();
    assert_eq!(calls_of(&calls).len(), 1);
}

#[tokio::test]
async fn embed_and_decision_inputs_are_checked_against_declared_inputs() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/model",
            "model",
            "text inputs only",
            Capabilities {
                inputs: vec![PartKind::Text],
                operations: vec![Operation::Embed, Operation::Decide],
                embedding_dimensions: Some(4),
                ..Capabilities::default()
            },
        ))
        .unwrap();

    let embed = EmbedRequest {
        input: vec![Content::new([media_part(
            PartKind::Image,
            inline_source(1),
        )])],
        ..EmbedRequest::default()
    };
    let error = router.embed("model", embed).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("input[0].content[0]"));

    let decide = DecisionRequest {
        input: Content::new([media_part(PartKind::Image, inline_source(1))]),
        ..DecisionRequest::default()
    };
    let error = router.decide("model", decide).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("input[0]"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn embed_and_decide_do_not_require_declared_outputs() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/model",
            "model",
            "no declared output",
            Capabilities {
                operations: vec![Operation::Embed, Operation::Decide],
                embedding_dimensions: Some(4),
                ..Capabilities::default()
            },
        ))
        .unwrap();

    router.embed("model", embed_request()).await.unwrap();
    router.decide("model", decision_request()).await.unwrap();
    assert_eq!(calls_of(&calls).len(), 2);
}

#[tokio::test]
async fn fixed_operations_filter_targets_before_policy() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/chat", "chat", "chat model"))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/embed",
            "embed",
            "embedding model",
            embedding_capabilities(),
        ))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/decide",
            "decide",
            "decision model",
            decision_capabilities(),
        ))
        .unwrap();
    let policy = TestPolicy::new(None);
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);

    router.embed("embed", embed_request()).await.unwrap();
    router.decide("decide", decision_request()).await.unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    let embed_models: Vec<&str> = seen[0]
        .candidates
        .iter()
        .map(|candidate| candidate.model.as_str())
        .collect();
    assert_eq!(embed_models, ["vendor/embed"]);
    let decide_models: Vec<&str> = seen[1]
        .candidates
        .iter()
        .map(|candidate| candidate.model.as_str())
        .collect();
    assert_eq!(decide_models, ["vendor/decide"]);
}

#[tokio::test]
async fn generation_without_a_policy_fails_at_operation() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/chat", "chat", "chat model"))
        .unwrap();

    let error = router.generate("chat", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("operation"));

    let error = router
        .generate_stream("chat", request())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("operation"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn generation_policy_returning_none_fails_at_operation() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/chat", "chat", "chat model"))
        .unwrap();
    let router = router.with_policy(TestPolicy::new(None));

    let error = router.generate("chat", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("operation"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn a_generation_policy_selects_the_operation() {
    let response = GenerateResponse {
        model: ModelRef::new("vendor/image").unwrap(),
        message: Message {
            role: Role::Assistant,
            content: Content::new([media_part(PartKind::Image, inline_source(1))]),
            metadata: None,
        },
        finish: FinishReason::Stop,
        outcome: Outcome::default(),
        warnings: Vec::new(),
    };
    let mut router = Router::new();
    router
        .register_provider(
            "primary",
            fixed_provider(FixedResponses {
                generate: response,
                embed: valid_embed_response("vendor/image"),
                decide: valid_decide_response("vendor/image"),
            }),
        )
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/image",
            "image",
            "image model",
            Capabilities {
                outputs: vec![PartKind::Image],
                operations: vec![Operation::Image],
                ..Capabilities::default()
            },
        ))
        .unwrap();
    let decision = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/image").unwrap(),
        operation: Operation::Image,
    };
    let router = router.with_policy(TestPolicy::new(Some(decision)));
    let mut request = request();
    request.output = Some(PartKind::Image);

    let response = router.generate("image", request).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/image").unwrap());
}

#[tokio::test]
async fn a_generation_operation_must_match_the_requested_output() {
    let build = |decision: RouteDecision| {
        let calls: Calls = Arc::new(Mutex::new(Vec::new()));
        let mut router = Router::new();
        router
            .register_provider("primary", provider(&calls))
            .unwrap();
        router
            .register_target(target_with(
                "primary",
                "vendor/imager",
                "imager",
                "image or text model",
                Capabilities {
                    outputs: vec![PartKind::Text, PartKind::Image],
                    operations: vec![Operation::Chat, Operation::Image],
                    ..Capabilities::default()
                },
            ))
            .unwrap();
        (router.with_policy(TestPolicy::new(Some(decision))), calls)
    };
    let decision = |operation| RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/imager").unwrap(),
        operation,
    };

    let (router, calls) = build(decision(Operation::Chat));
    let mut generate_request = request();
    generate_request.output = Some(PartKind::Image);
    let error = router
        .generate("imager", generate_request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("operation"));
    assert!(calls_of(&calls).is_empty());

    let (router, calls) = build(decision(Operation::Embed));
    let mut generate_request = request();
    generate_request.output = Some(PartKind::Image);
    let error = router
        .generate("imager", generate_request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("operation"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn a_policy_cannot_select_an_operation_the_target_does_not_support() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/chat", "chat", "chat model"))
        .unwrap();
    let decision = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/chat").unwrap(),
        operation: Operation::Transcribe,
    };
    let router = router.with_policy(TestPolicy::new(Some(decision)));

    let error = router.generate("chat", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("operation"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn a_fixed_operation_mismatch_is_refused_at_operation() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/embed",
            "embed",
            "embedding model",
            embedding_capabilities(),
        ))
        .unwrap();
    let decision = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/embed").unwrap(),
        operation: Operation::Chat,
    };
    let router = router.with_policy(TestPolicy::new(Some(decision)));

    let error = router.embed("embed", embed_request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("operation"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn a_stale_policy_selection_is_revalidated_before_dispatch() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/active", "active", "active model"))
        .unwrap();
    router
        .register_target(RouteTarget {
            lifecycle: Lifecycle {
                retires_at: Some(100),
            },
            ..target("primary", "vendor/retired", "retired", "retired model")
        })
        .unwrap();
    let decision = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/retired").unwrap(),
        operation: Operation::Chat,
    };
    let mut router = router.with_policy(TestPolicy::new(Some(decision)));
    router.set_time(200);

    let error = router.generate("retired", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("lifecycle"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn a_policy_cannot_bypass_a_measurement_filter() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/active", "active", "active model"))
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_tokens: Some(10),
                ..Limits::default()
            },
            ..target("primary", "vendor/limited", "limited", "limited model")
        })
        .unwrap();
    let decision = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/limited").unwrap(),
        operation: Operation::Chat,
    };
    let router = router.with_policy(TestPolicy::new(Some(decision)));

    let error = router.generate("limited", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("measurement.input_tokens"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn a_request_above_the_output_ceiling_is_refused_for_that_target() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_output_tokens: Some(100),
                ..Limits::default()
            },
            ..target("primary", "vendor/limited", "limited", "limited model")
        })
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);
    let mut request = request();
    request.max_output_tokens = Some(101);

    let error = router.generate("limited", request).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("max_output_tokens"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn a_selected_output_ceiling_is_installed_before_dispatch() {
    struct CapturingCeiling(Arc<Mutex<Vec<Option<u32>>>>);

    #[async_trait]
    impl Generator for CapturingCeiling {
        async fn generate(
            &self,
            model: &ModelRef,
            request: ModelRequest,
        ) -> Result<GenerateResponse> {
            self.0.lock().unwrap().push(request.max_output_tokens);
            Ok(GenerateResponse {
                model: model.clone(),
                message: Message::assistant("ok"),
                finish: FinishReason::Stop,
                outcome: Outcome::default(),
                warnings: Vec::new(),
            })
        }

        async fn generate_stream(
            &self,
            _model: &ModelRef,
            _request: ModelRequest,
        ) -> Result<Box<dyn Stream>> {
            Err(Error::internal("no stream"))
        }
    }

    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider(
            "primary",
            Arc::new(Provider::new(Arc::new(CapturingCeiling(Arc::clone(&seen))))),
        )
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_output_tokens: Some(100),
                ..Limits::default()
            },
            ..target("primary", "vendor/limited", "limited", "limited model")
        })
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    router.generate("limited", request()).await.unwrap();
    let mut lower = request();
    lower.max_output_tokens = Some(50);
    router.generate("limited", lower).await.unwrap();

    assert_eq!(seen.lock().unwrap().as_slice(), [Some(100), Some(50)]);
}

#[derive(Debug)]
struct HostedSearchOptions;

impl ProviderOptions for HostedSearchOptions {
    const ID: &'static str = "fake/hosted-search";

    fn requires_hosted_web_search(&self) -> bool {
        true
    }
}

#[tokio::test]
async fn a_hosted_web_search_option_filters_targets_without_the_capability() {
    let no_observed = ObservedLog::default();
    let yes_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "no",
            recording_provider(&[HostedSearchOptions::ID], &[], &[], &no_observed),
        )
        .unwrap();
    router
        .register_provider(
            "yes",
            recording_provider(&[HostedSearchOptions::ID], &[], &[], &yes_observed),
        )
        .unwrap();
    router
        .register_target(target_with(
            "no",
            "vendor/no-search",
            "no-search",
            "no hosted search",
            Capabilities {
                hosted_web_search: false,
                ..chat_capabilities()
            },
        ))
        .unwrap();
    router
        .register_target(target_with(
            "yes",
            "vendor/with-search",
            "with-search",
            "hosted search available",
            Capabilities {
                hosted_web_search: true,
                ..chat_capabilities()
            },
        ))
        .unwrap();
    let decision = RouteDecision {
        provider: "yes".to_owned(),
        model: ModelRef::new("vendor/with-search").unwrap(),
        operation: Operation::Chat,
    };
    let policy = TestPolicy::new(Some(decision));
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);

    let mut request = request();
    request.options.insert(HostedSearchOptions);
    let response = router.generate("with-search", request).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/with-search").unwrap());
    let seen = seen.lock().unwrap();
    let models: Vec<&str> = seen[0]
        .candidates
        .iter()
        .map(|candidate| candidate.model.as_str())
        .collect();
    assert_eq!(models, ["vendor/with-search"]);
    assert_eq!(
        option_ids(&observed_generate(&yes_observed)[0]),
        [HostedSearchOptions::ID]
    );
    assert!(observed_generate(&no_observed).is_empty());
}

#[tokio::test]
async fn a_hosted_web_search_option_without_a_capable_target_is_unsupported_at_options() {
    let observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "no",
            recording_provider(&[HostedSearchOptions::ID], &[], &[], &observed),
        )
        .unwrap();
    router
        .register_target(target_with(
            "no",
            "vendor/no-search",
            "no-search",
            "no hosted search",
            Capabilities {
                hosted_web_search: false,
                ..chat_capabilities()
            },
        ))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);
    let mut request = request();
    request.options.insert(HostedSearchOptions);

    let error = router.generate("no-search", request).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("options"));
    assert!(observed_generate(&observed).is_empty());
}

#[tokio::test]
async fn mixed_provider_hosted_search_options_are_projected_per_candidate() {
    let no_search_observed = ObservedLog::default();
    let search_observed = ObservedLog::default();
    let plain_observed = ObservedLog::default();
    let empty_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "no-search",
            recording_provider(&[HostedSearchOptions::ID], &[], &[], &no_search_observed),
        )
        .unwrap();
    router
        .register_provider(
            "with-search",
            recording_provider(&[HostedSearchOptions::ID], &[], &[], &search_observed),
        )
        .unwrap();
    router
        .register_provider(
            "plain",
            recording_provider(&[Alpha::ID], &[], &[], &plain_observed),
        )
        .unwrap();
    router
        .register_provider("empty", recording_provider(&[], &[], &[], &empty_observed))
        .unwrap();
    router
        .register_target(target_with(
            "no-search",
            "vendor/no-search",
            "search-no",
            "hosted search unavailable",
            Capabilities {
                hosted_web_search: false,
                ..chat_capabilities()
            },
        ))
        .unwrap();
    router
        .register_target(target_with(
            "with-search",
            "vendor/with-search",
            "with-search",
            "hosted search available",
            Capabilities {
                hosted_web_search: true,
                ..chat_capabilities()
            },
        ))
        .unwrap();
    router
        .register_target(target_with(
            "plain",
            "vendor/plain",
            "plain",
            "has its own option",
            Capabilities {
                hosted_web_search: false,
                ..chat_capabilities()
            },
        ))
        .unwrap();
    router
        .register_target(target_with(
            "empty",
            "vendor/empty",
            "empty",
            "accepts no options",
            Capabilities {
                hosted_web_search: false,
                ..chat_capabilities()
            },
        ))
        .unwrap();

    let mut request = request();
    request.options.insert(HostedSearchOptions);
    request.options.insert(Alpha(7));

    let empty_decision = RouteDecision {
        provider: "empty".to_owned(),
        model: ModelRef::new("vendor/empty").unwrap(),
        operation: Operation::Chat,
    };
    let policy = TestPolicy::new(Some(empty_decision));
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);
    let response = router.generate("empty", request.clone()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/empty").unwrap());
    {
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        let mut models: Vec<&str> = seen[0]
            .candidates
            .iter()
            .map(|candidate| candidate.model.as_str())
            .collect();
        models.sort_unstable();
        assert_eq!(
            models,
            ["vendor/empty", "vendor/plain", "vendor/with-search"],
            "another provider's hosted-search option must not remove unrelated candidates"
        );
    }
    let empty_received = observed_generate(&empty_observed);
    assert_eq!(empty_received.len(), 1);
    assert!(
        empty_received[0].is_empty(),
        "empty provider gets no option"
    );
    assert!(observed_generate(&plain_observed).is_empty());
    assert!(observed_generate(&no_search_observed).is_empty());

    let no_search_decision = RouteDecision {
        provider: "no-search".to_owned(),
        model: ModelRef::new("vendor/no-search").unwrap(),
        operation: Operation::Chat,
    };
    let router = router.with_policy(TestPolicy::new(Some(no_search_decision)));
    let error = router.generate("empty", request.clone()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("options"));
    assert!(observed_generate(&no_search_observed).is_empty());

    let plain_decision = RouteDecision {
        provider: "plain".to_owned(),
        model: ModelRef::new("vendor/plain").unwrap(),
        operation: Operation::Chat,
    };
    let router = router.with_policy(TestPolicy::new(Some(plain_decision)));
    let response = router.generate("plain", request).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/plain").unwrap());
    let plain_received = observed_generate(&plain_observed);
    assert_eq!(plain_received.len(), 1);
    assert_eq!(option_ids(&plain_received[0]), [Alpha::ID]);
}

#[tokio::test]
async fn hosted_search_projection_uses_the_fixed_operation_for_embedding_and_decisions() {
    let embed_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "embed",
            recording_provider(&[], &[HostedSearchOptions::ID], &[], &embed_observed),
        )
        .unwrap();
    router
        .register_target(target_with(
            "embed",
            "vendor/embed",
            "embed",
            "embedding model without hosted search",
            Capabilities {
                hosted_web_search: false,
                ..embedding_capabilities()
            },
        ))
        .unwrap();
    let mut embed = embed_request();
    embed.options.insert(HostedSearchOptions);

    let error = router.embed("embed", embed).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("options"));
    assert!(observed_embed(&embed_observed).is_empty());

    let decide_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "decide",
            recording_provider(&[], &[], &[HostedSearchOptions::ID], &decide_observed),
        )
        .unwrap();
    router
        .register_target(target_with(
            "decide",
            "vendor/decide",
            "decide",
            "decision model without hosted search",
            Capabilities {
                hosted_web_search: false,
                ..decision_capabilities()
            },
        ))
        .unwrap();
    let mut decide = decision_request();
    decide.options.insert(HostedSearchOptions);

    let error = router.decide("decide", decide).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("options"));
    assert!(observed_decide(&decide_observed).is_empty());
}

#[tokio::test]
async fn fixed_operation_projection_keeps_embedding_and_decision_targets_eligible() {
    let plain_embed_observed = ObservedLog::default();
    let search_embed_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "embed-plain",
            recording_provider(&[HostedSearchOptions::ID], &[], &[], &plain_embed_observed),
        )
        .unwrap();
    router
        .register_provider(
            "embed-search",
            recording_provider(&[], &[HostedSearchOptions::ID], &[], &search_embed_observed),
        )
        .unwrap();
    router
        .register_target(target_with(
            "embed-plain",
            "vendor/embed-plain",
            "embed-plain",
            "generator option only",
            Capabilities {
                hosted_web_search: false,
                ..embedding_capabilities()
            },
        ))
        .unwrap();
    router
        .register_target(target_with(
            "embed-search",
            "vendor/embed-search",
            "embed-search",
            "embedder hosted option",
            Capabilities {
                hosted_web_search: true,
                ..embedding_capabilities()
            },
        ))
        .unwrap();
    let mut embed = embed_request();
    embed.options.insert(HostedSearchOptions);

    let response = router.embed("embed-plain", embed).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/embed-plain").unwrap());
    let received = observed_embed(&plain_embed_observed);
    assert_eq!(received.len(), 1);
    assert!(received[0].is_empty());
    assert!(observed_embed(&search_embed_observed).is_empty());

    let plain_decide_observed = ObservedLog::default();
    let search_decide_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "decide-plain",
            recording_provider(&[HostedSearchOptions::ID], &[], &[], &plain_decide_observed),
        )
        .unwrap();
    router
        .register_provider(
            "decide-search",
            recording_provider(
                &[],
                &[],
                &[HostedSearchOptions::ID],
                &search_decide_observed,
            ),
        )
        .unwrap();
    router
        .register_target(target_with(
            "decide-plain",
            "vendor/decide-plain",
            "decide-plain",
            "generator option only",
            Capabilities {
                hosted_web_search: false,
                ..decision_capabilities()
            },
        ))
        .unwrap();
    router
        .register_target(target_with(
            "decide-search",
            "vendor/decide-search",
            "decide-search",
            "decider hosted option",
            Capabilities {
                hosted_web_search: true,
                ..decision_capabilities()
            },
        ))
        .unwrap();
    let mut decide = decision_request();
    decide.options.insert(HostedSearchOptions);

    let response = router.decide("decide-plain", decide).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/decide-plain").unwrap()
    );
    let received = observed_decide(&plain_decide_observed);
    assert_eq!(received.len(), 1);
    assert!(received[0].is_empty());
    assert!(observed_decide(&search_decide_observed).is_empty());
}

#[tokio::test]
async fn option_validation_and_projection_count_only_eligible_candidates() {
    let limited_observed = ObservedLog::default();
    let fallback_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "limited",
            recording_provider(&[Alpha::ID], &[], &[], &limited_observed),
        )
        .unwrap();
    router
        .register_provider(
            "fallback",
            recording_provider(&[Beta::ID], &[], &[], &fallback_observed),
        )
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_tokens: Some(10),
                ..Limits::default()
            },
            ..target("limited", "vendor/limited", "limited", "limited model")
        })
        .unwrap();
    router
        .register_target(target(
            "fallback",
            "vendor/fallback",
            "fallback",
            "fallback model",
        ))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let mut filtered = request();
    filtered.options.insert(Alpha(7));
    filtered.options.insert(Beta("fallback"));
    let error = router.generate("fallback", filtered).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.fake/alpha"));
    assert!(observed_generate(&limited_observed).is_empty());
    assert!(observed_generate(&fallback_observed).is_empty());

    let mut both_eligible = request();
    both_eligible.measurement.input_tokens = Some(5);
    both_eligible.options.insert(Alpha(7));
    both_eligible.options.insert(Beta("fallback"));
    let response = router.generate("fallback", both_eligible).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/fallback").unwrap());
    assert!(observed_generate(&limited_observed).is_empty());
    let received = observed_generate(&fallback_observed);
    assert_eq!(received.len(), 1);
    assert_eq!(option_ids(&received[0]), [Beta::ID]);
}

#[tokio::test]
async fn a_constraint_refusal_is_reported_for_a_matched_hint_instead_of_unknown_model() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_tokens: Some(100),
                ..Limits::default()
            },
            ..target_with(
                "primary",
                "vendor/limited",
                "limited",
                "limited model",
                embedding_capabilities(),
            )
        })
        .unwrap();

    let error = router.embed("limited", embed_request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("measurement.input_tokens"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn an_unknown_hint_stays_unknown_model_even_when_targets_are_filtered() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_tokens: Some(100),
                ..Limits::default()
            },
            ..target_with(
                "primary",
                "vendor/limited",
                "limited",
                "limited model",
                embedding_capabilities(),
            )
        })
        .unwrap();

    let error = router
        .embed("kubernetes", embed_request())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::UnknownModel);
    assert_eq!(error.field.as_deref(), Some("model_hint"));
    assert!(calls_of(&calls).is_empty());
}

#[tokio::test]
async fn the_most_actionable_constraint_error_is_reported() {
    let first_calls = Arc::new(Mutex::new(Vec::new()));
    let second_calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("first", provider(&first_calls))
        .unwrap();
    router
        .register_provider("second", provider(&second_calls))
        .unwrap();
    router
        .register_target(RouteTarget {
            lifecycle: Lifecycle {
                retires_at: Some(100),
            },
            ..target_with(
                "first",
                "vendor/shared",
                "one",
                "retired copy",
                embedding_capabilities(),
            )
        })
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_tokens: Some(10),
                ..Limits::default()
            },
            ..target_with(
                "second",
                "vendor/shared",
                "two",
                "unmeasured copy",
                embedding_capabilities(),
            )
        })
        .unwrap();
    router.set_time(200);

    let error = router
        .embed("vendor/shared", embed_request())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("measurement.input_tokens"));
    assert!(calls_of(&first_calls).is_empty());
    assert!(calls_of(&second_calls).is_empty());
}

#[tokio::test]
async fn every_generation_operation_serves_its_compatible_output_kind() {
    let cases = [
        (Operation::Chat, PartKind::Text, None),
        (Operation::Transcribe, PartKind::Text, Some(PartKind::Text)),
        (Operation::Speech, PartKind::Audio, Some(PartKind::Audio)),
        (Operation::Image, PartKind::Image, Some(PartKind::Image)),
        (Operation::Video, PartKind::Video, Some(PartKind::Video)),
    ];
    for (operation, output, requested) in cases {
        let message = match output {
            PartKind::Text => Message::assistant("ok"),
            kind => Message {
                role: Role::Assistant,
                content: Content::new([media_part(kind, inline_source(1))]),
                metadata: None,
            },
        };
        let generate = GenerateResponse {
            message,
            ..valid_generate_response("vendor/model")
        };
        let mut router = Router::new();
        router
            .register_provider(
                "primary",
                fixed_provider(FixedResponses {
                    generate,
                    embed: valid_embed_response("vendor/model"),
                    decide: valid_decide_response("vendor/model"),
                }),
            )
            .unwrap();
        router
            .register_target(target_with(
                "primary",
                "vendor/model",
                "model",
                "a model",
                Capabilities {
                    outputs: vec![output],
                    operations: vec![operation],
                    ..Capabilities::default()
                },
            ))
            .unwrap();
        let decision = RouteDecision {
            provider: "primary".to_owned(),
            model: ModelRef::new("vendor/model").unwrap(),
            operation,
        };
        let router = router.with_policy(TestPolicy::new(Some(decision)));
        let mut request = request();
        request.output = requested;
        router.generate("model", request).await.unwrap();
    }
}

#[tokio::test]
async fn a_generation_target_without_a_compatible_operation_is_not_a_candidate() {
    let no_op_observed = ObservedLog::default();
    let chat_observed = ObservedLog::default();
    let mut router = Router::new();
    router
        .register_provider(
            "no-op",
            recording_provider(&[Alpha::ID], &[], &[], &no_op_observed),
        )
        .unwrap();
    router
        .register_provider("chat", recording_provider(&[], &[], &[], &chat_observed))
        .unwrap();
    router
        .register_target(target_with(
            "no-op",
            "vendor/no-op",
            "no-op",
            "declares no operation",
            Capabilities {
                outputs: vec![PartKind::Text],
                operations: Vec::new(),
                ..Capabilities::default()
            },
        ))
        .unwrap();
    router
        .register_target(target("chat", "vendor/chat", "chat", "chat model"))
        .unwrap();
    let decision = RouteDecision {
        provider: "chat".to_owned(),
        model: ModelRef::new("vendor/chat").unwrap(),
        operation: Operation::Chat,
    };
    let policy = TestPolicy::new(Some(decision));
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);

    let mut with_option = request();
    with_option.options.insert(Alpha(1));
    let error = router.generate("chat", with_option).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.fake/alpha"));
    assert!(observed_generate(&no_op_observed).is_empty());

    router.generate("chat", request()).await.unwrap();
    let seen = seen.lock().unwrap();
    let models: Vec<&str> = seen[0]
        .candidates
        .iter()
        .map(|candidate| candidate.model.as_str())
        .collect();
    assert_eq!(models, ["vendor/chat"]);
    assert_eq!(observed_generate(&chat_observed).len(), 1);
}

struct FixedResponses {
    generate: GenerateResponse,
    embed: EmbedResponse,
    decide: DecisionResponse,
}

#[async_trait]
impl Generator for FixedResponses {
    fn accepts_for(&self, operation: Operation) -> Option<&'static [&'static str]> {
        operation.output_kind().is_some().then_some(&[])
    }

    async fn generate(
        &self,
        _model: &ModelRef,
        _request: ModelRequest,
    ) -> Result<GenerateResponse> {
        Ok(self.generate.clone())
    }

    async fn generate_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        if operation.output_kind().is_none() {
            return Err(Error::unsupported(format!(
                "this test generator does not serve generation operation {operation:?}"
            ))
            .at("operation"));
        }
        self.generate(model, request).await
    }

    async fn generate_stream(
        &self,
        _model: &ModelRef,
        _request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        Err(Error::internal("no stream"))
    }

    async fn generate_stream_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        if operation.output_kind().is_none() {
            return Err(Error::unsupported(format!(
                "this test generator does not serve generation operation {operation:?}"
            ))
            .at("operation"));
        }
        self.generate_stream(model, request).await
    }
}

#[async_trait]
impl Embedder for FixedResponses {
    async fn embed(&self, _model: &ModelRef, _request: EmbedRequest) -> Result<EmbedResponse> {
        Ok(self.embed.clone())
    }
}

#[async_trait]
impl Decider for FixedResponses {
    async fn decide(
        &self,
        _model: &ModelRef,
        _request: DecisionRequest,
    ) -> Result<DecisionResponse> {
        Ok(self.decide.clone())
    }
}

fn fixed_provider(responses: FixedResponses) -> Arc<Provider> {
    let responses = Arc::new(responses);
    Arc::new(
        Provider::new(responses.clone())
            .with_embedder(responses.clone())
            .with_decider(responses),
    )
}

fn valid_generate_response(model: &str) -> GenerateResponse {
    GenerateResponse {
        model: ModelRef::new(model).unwrap(),
        message: Message::assistant("ok"),
        finish: FinishReason::Stop,
        outcome: Outcome::default(),
        warnings: Vec::new(),
    }
}

fn valid_embed_response(model: &str) -> EmbedResponse {
    EmbedResponse {
        model: ModelRef::new(model).unwrap(),
        vectors: vec![vec![0.0]],
        outcome: Outcome::default(),
    }
}

fn valid_decide_response(model: &str) -> DecisionResponse {
    DecisionResponse {
        model: ModelRef::new(model).unwrap(),
        verdicts: vec![Verdict::Refused { reason: None }],
        outcome: Outcome::default(),
    }
}

fn all_operations_target(limits: Limits) -> RouteTarget {
    RouteTarget {
        limits,
        ..target_with(
            "primary",
            "vendor/model",
            "model",
            "all operations",
            Capabilities {
                outputs: vec![PartKind::Text],
                operations: vec![Operation::Chat, Operation::Embed, Operation::Decide],
                embedding_dimensions: Some(1),
                ..Capabilities::default()
            },
        )
    }
}

fn router_with_fixed_provider(provider: Arc<Provider>) -> Router {
    let mut router = Router::new();
    router.register_provider("primary", provider).unwrap();
    router
        .register_target(all_operations_target(Limits::default()))
        .unwrap();
    router.with_policy(ChatChoicePolicy)
}

#[tokio::test]
async fn a_wrong_response_model_is_unusable_at_model() {
    let router = router_with_fixed_provider(fixed_provider(FixedResponses {
        generate: valid_generate_response("vendor/other"),
        embed: valid_embed_response("vendor/other"),
        decide: valid_decide_response("vendor/other"),
    }));

    let error = router.generate("model", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("model"));

    let error = router.embed("model", embed_request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("model"));

    let error = router
        .decide("model", decision_request())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("model"));
}

#[tokio::test]
async fn a_non_assistant_generation_response_is_unusable_at_message_role() {
    let generate = GenerateResponse {
        message: Message::user("not an assistant turn"),
        ..valid_generate_response("vendor/model")
    };
    let router = router_with_fixed_provider(fixed_provider(FixedResponses {
        generate,
        embed: valid_embed_response("vendor/model"),
        decide: valid_decide_response("vendor/model"),
    }));

    let error = router.generate("model", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("message.role"));
}

fn response_with_content(content: Content) -> GenerateResponse {
    GenerateResponse {
        message: Message {
            role: Role::Assistant,
            content,
            metadata: None,
        },
        ..valid_generate_response("vendor/model")
    }
}

#[test]
fn response_check_classifies_transcript_text_and_subtitled_audio_by_part_kind() {
    let model = ModelRef::new("vendor/model").unwrap();
    let text_response = response_with_content(Content::new([Part::Text {
        text: "transcribed".to_owned(),
        citations: Vec::new(),
        transcript: Some(TranscriptMeta {
            language: Some("en".to_owned()),
            emotion: Some("calm".to_owned()),
            segments: Some(vec![TimedSpan {
                text: "segment".to_owned(),
                start_millis: Some(0.0),
                end_millis: Some(10.0),
                text_start: Some(0),
                text_end: Some(7),
                words: None,
                additional_fields: BTreeMap::new(),
            }]),
            words: None,
            additional_annotations: Vec::new(),
            additional_fields: BTreeMap::from([(
                "task".to_owned(),
                serde_json::json!("transcribe"),
            )]),
        }),
    }]));
    ResponseCheck::new(model.clone(), Limits::default(), vec![PartKind::Text])
        .generation(&text_response)
        .unwrap();

    let audio_response = response_with_content(Content::new([Part::Audio {
        source: MediaSource::Url {
            media_type: "audio/wav".to_owned(),
            url: "https://example.com/a.wav".to_owned(),
        },
        format: None,
        duration_millis: None,
        subtitles: Some(vec![TimedSpan {
            text: "hello".to_owned(),
            start_millis: Some(0.0),
            end_millis: Some(250.0),
            text_start: Some(0),
            text_end: Some(5),
            words: None,
            additional_fields: BTreeMap::new(),
        }]),
    }]));
    ResponseCheck::new(model, Limits::default(), vec![PartKind::Audio])
        .generation(&audio_response)
        .unwrap();
}

#[test]
fn response_check_refuses_an_external_subtitle_file_until_file_output_is_declared() {
    let model = ModelRef::new("vendor/model").unwrap();
    let response = response_with_content(Content::new([
        Part::Audio {
            source: MediaSource::Url {
                media_type: "audio/mpeg".to_owned(),
                url: "https://example.com/a.mp3".to_owned(),
            },
            format: Some("mp3".to_owned()),
            duration_millis: None,
            subtitles: None,
        },
        Part::File {
            source: MediaSource::Url {
                media_type: "application/json".to_owned(),
                url: "https://example.com/subtitles.json".to_owned(),
            },
            name: None,
        },
    ]));
    let error = ResponseCheck::new(model.clone(), Limits::default(), vec![PartKind::Audio])
        .generation(&response)
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("message.content[1]"));
    assert!(error.message.contains("File"), "{error:?}");

    ResponseCheck::new(
        model,
        Limits::default(),
        vec![PartKind::Audio, PartKind::File],
    )
    .generation(&response)
    .unwrap();
}

#[tokio::test]
async fn an_undeclared_whole_output_part_is_unusable_at_the_response_part() {
    let generate = GenerateResponse {
        message: Message {
            role: Role::Assistant,
            content: Content::new([
                Part::Text {
                    text: "ok".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                media_part(PartKind::Image, inline_source(1)),
            ]),
            metadata: None,
        },
        ..valid_generate_response("vendor/model")
    };
    let router = router_with_fixed_provider(fixed_provider(FixedResponses {
        generate,
        embed: valid_embed_response("vendor/model"),
        decide: valid_decide_response("vendor/model"),
    }));

    let error = router.generate("model", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("message.content[1]"));
}

#[tokio::test]
async fn usage_above_declared_token_limits_is_unusable() {
    let build = |usage: Usage, limits: Limits| {
        let generate = GenerateResponse {
            outcome: Outcome {
                usage,
                ..Outcome::default()
            },
            ..valid_generate_response("vendor/model")
        };
        let responses = FixedResponses {
            generate,
            embed: valid_embed_response("vendor/model"),
            decide: valid_decide_response("vendor/model"),
        };
        let mut router = Router::new();
        router
            .register_provider("primary", fixed_provider(responses))
            .unwrap();
        router
            .register_target(RouteTarget {
                limits,
                ..all_operations_target(Limits::default())
            })
            .unwrap();
        router.with_policy(ChatChoicePolicy)
    };

    let router = build(
        Usage {
            input_tokens: 101,
            ..Usage::default()
        },
        Limits {
            max_input_tokens: Some(100),
            ..Limits::default()
        },
    );
    let mut measured = request();
    measured.measurement.input_tokens = Some(1);
    let error = router.generate("model", measured).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("outcome.usage.input_tokens"));

    let router = build(
        Usage {
            output_tokens: 51,
            ..Usage::default()
        },
        Limits {
            max_output_tokens: Some(50),
            ..Limits::default()
        },
    );
    let error = router.generate("model", request()).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("outcome.usage.output_tokens"));
}

#[tokio::test]
async fn embedding_and_decision_usage_is_checked_against_declared_limits() {
    let responses = FixedResponses {
        generate: valid_generate_response("vendor/model"),
        embed: EmbedResponse {
            outcome: Outcome {
                usage: Usage {
                    input_tokens: 11,
                    ..Usage::default()
                },
                ..Outcome::default()
            },
            ..valid_embed_response("vendor/model")
        },
        decide: DecisionResponse {
            outcome: Outcome {
                usage: Usage {
                    output_tokens: 6,
                    ..Usage::default()
                },
                ..Outcome::default()
            },
            ..valid_decide_response("vendor/model")
        },
    };
    let mut router = Router::new();
    router
        .register_provider("primary", fixed_provider(responses))
        .unwrap();
    router
        .register_target(all_operations_target(Limits {
            max_input_tokens: Some(10),
            max_output_tokens: Some(5),
            ..Limits::default()
        }))
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let mut embed = embed_request();
    embed.measurement.input_tokens = Some(1);
    let error = router.embed("model", embed).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("outcome.usage.input_tokens"));

    let mut decide = decision_request();
    decide.measurement.input_tokens = Some(1);
    let error = router.decide("model", decide).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("outcome.usage.output_tokens"));
}

#[tokio::test]
async fn a_valid_whole_response_passes_declared_parts_and_ignores_undeclared_limits() {
    let generate = GenerateResponse {
        message: Message {
            role: Role::Assistant,
            content: Content::new([
                Part::Text {
                    text: "calling a tool".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                Part::ToolCall {
                    call: ToolCall {
                        id: "call_1".to_owned(),
                        name: ToolName::new("lookup").unwrap(),
                        arguments: ToolArguments::empty(),
                    },
                },
            ]),
            metadata: None,
        },
        outcome: Outcome {
            usage: Usage {
                input_tokens: 100,
                output_tokens: 1_000_000,
                ..Usage::default()
            },
            ..Outcome::default()
        },
        ..valid_generate_response("vendor/model")
    };
    let responses = FixedResponses {
        generate,
        embed: valid_embed_response("vendor/model"),
        decide: valid_decide_response("vendor/model"),
    };
    let mut router = Router::new();
    router
        .register_provider("primary", fixed_provider(responses))
        .unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_input_tokens: Some(100),
                max_output_tokens: None,
                ..Limits::default()
            },
            ..target_with(
                "primary",
                "vendor/model",
                "model",
                "text and tools",
                Capabilities {
                    outputs: vec![PartKind::Text, PartKind::ToolCall],
                    operations: vec![Operation::Chat],
                    ..Capabilities::default()
                },
            )
        })
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);
    let mut request = request();
    request.measurement.input_tokens = Some(1);

    let response = router.generate("model", request).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/model").unwrap());
    assert_eq!(response.message.content.0.len(), 2);
}

#[tokio::test]
async fn a_direct_provider_call_keeps_its_own_response_boundary() {
    let generate = GenerateResponse {
        message: Message::user("direct response"),
        ..valid_generate_response("vendor/other")
    };
    let provider = fixed_provider(FixedResponses {
        generate,
        embed: valid_embed_response("vendor/other"),
        decide: valid_decide_response("vendor/other"),
    });

    let response = provider
        .generate(&ModelRef::new("vendor/model").unwrap(), request())
        .await
        .unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/other").unwrap());
    assert_eq!(response.message.role, Role::User);
}

struct ScriptedRoutedGenerator {
    events: Vec<Result<StreamEvent>>,
    answer: Result<GenerateResponse>,
    closes: Option<Arc<AtomicUsize>>,
}

struct ScriptedRoutedStream {
    events: Vec<Result<StreamEvent>>,
    answer: Option<Result<GenerateResponse>>,
    closes: Option<Arc<AtomicUsize>>,
}

#[async_trait]
impl Stream for ScriptedRoutedStream {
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

    async fn close(self: Box<Self>) {
        if let Some(closes) = self.closes {
            closes.fetch_add(1, Ordering::SeqCst);
        }
    }
}

#[async_trait]
impl Generator for ScriptedRoutedGenerator {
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
        Ok(Box::new(ScriptedRoutedStream {
            events: self.events.clone(),
            answer: Some(self.answer.clone()),
            closes: self.closes.clone(),
        }))
    }
}

fn routed_stream_router(
    events: Vec<Result<StreamEvent>>,
    answer: Result<GenerateResponse>,
    closes: Option<Arc<AtomicUsize>>,
) -> Router {
    let provider = Arc::new(Provider::new(Arc::new(ScriptedRoutedGenerator {
        events,
        answer,
        closes,
    })));
    let mut router = Router::new();
    router.register_provider("primary", provider).unwrap();
    router
        .register_target(target("primary", "vendor/model", "model", "chat model"))
        .unwrap();
    router.with_policy(ChatChoicePolicy)
}

#[tokio::test]
async fn a_valid_streamed_response_returns_provider_events_and_answer() {
    let expected = vec![
        StreamEvent::Text {
            index: 0,
            text: "hi".to_owned(),
        },
        StreamEvent::PartEnd { index: 0 },
        StreamEvent::End {
            finish: FinishReason::Stop,
        },
    ];
    let events = expected.iter().cloned().map(Ok).collect();
    let answer = GenerateResponse {
        message: Message::assistant("hi"),
        ..valid_generate_response("vendor/model")
    };
    let router = routed_stream_router(events, Ok(answer.clone()), None);
    let mut stream = router.generate_stream("model", request()).await.unwrap();

    let mut seen = Vec::new();
    while let Some(event) = stream.next().await {
        seen.push(event.unwrap());
    }
    assert_eq!(seen, expected, "provider events pass through unchanged");
    let response = stream.result().unwrap();
    assert_eq!(response, answer);
}

#[tokio::test]
async fn an_undeclared_streamed_output_part_fails_at_result() {
    let answer = GenerateResponse {
        message: Message {
            role: Role::Assistant,
            content: Content::new([media_part(PartKind::Image, inline_source(1))]),
            metadata: None,
        },
        ..valid_generate_response("vendor/model")
    };
    let router = routed_stream_router(Vec::new(), Ok(answer), None);
    let mut stream = router.generate_stream("model", request()).await.unwrap();
    assert!(stream.next().await.is_none());

    let error = stream.result().unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("message.content[0]"));
}

#[tokio::test]
async fn closing_a_routed_stream_delegates_to_the_provider_stream() {
    let closes = Arc::new(AtomicUsize::new(0));
    let router = routed_stream_router(
        vec![Ok(StreamEvent::PartEnd { index: 0 })],
        Ok(valid_generate_response("vendor/model")),
        Some(Arc::clone(&closes)),
    );
    let mut stream = router.generate_stream("model", request()).await.unwrap();
    assert_eq!(
        stream.next().await.unwrap().unwrap(),
        StreamEvent::PartEnd { index: 0 }
    );

    stream.close().await;
    assert_eq!(closes.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_prior_stream_error_is_preserved_by_the_routed_stream() {
    let failure = Error::new(ErrorKind::Unavailable, "upstream failed").at("stream");
    let router = routed_stream_router(
        vec![
            Ok(StreamEvent::Text {
                index: 0,
                text: "partial".to_owned(),
            }),
            Err(failure.clone()),
        ],
        Ok(valid_generate_response("vendor/other")),
        None,
    );
    let mut stream = router.generate_stream("model", request()).await.unwrap();

    assert_eq!(
        stream.next().await.unwrap().unwrap(),
        StreamEvent::Text {
            index: 0,
            text: "partial".to_owned(),
        }
    );
    assert_eq!(stream.next().await.unwrap().unwrap_err(), failure);
    assert!(stream.next().await.is_none());
    assert_eq!(stream.result().unwrap_err(), failure);
}

#[tokio::test]
async fn invalid_generation_output_kinds_are_invalid_at_output_before_classifier_or_policy() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/model", "model", "chat model"))
        .unwrap();
    let order = Arc::new(Mutex::new(Vec::new()));
    let classifier = TestClassifier::answering(
        RoutingClassification::new(serde_json::json!({})),
        Arc::clone(&order),
    );
    let policy = TestPolicy::new(None);
    let seen = Arc::clone(&policy.seen);
    let router = router.with_classifier(classifier).with_policy(policy);

    for kind in [
        PartKind::File,
        PartKind::Data,
        PartKind::ToolCall,
        PartKind::ToolResult,
        PartKind::Reasoning,
    ] {
        let mut request = request();
        request.output = Some(kind);
        let error = router.generate("model", request).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid, "{kind:?}");
        assert_eq!(error.field.as_deref(), Some("output"), "{kind:?}");
    }
    assert!(calls_of(&calls).is_empty(), "provider must not be called");
    assert!(
        order.lock().unwrap().is_empty(),
        "classifier must not be called"
    );
    assert!(seen.lock().unwrap().is_empty(), "policy must not be called");
}

struct ChatOnlyGenerator {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Generator for ChatOnlyGenerator {
    async fn generate(&self, model: &ModelRef, _request: ModelRequest) -> Result<GenerateResponse> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(GenerateResponse {
            model: model.clone(),
            message: Message::assistant("ok"),
            finish: FinishReason::Stop,
            outcome: Outcome::default(),
            warnings: Vec::new(),
        })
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
async fn a_video_operation_the_provider_does_not_serve_is_filtered_before_policy() {
    let calls = Arc::new(AtomicUsize::new(0));
    let provider = Arc::new(Provider::new(Arc::new(ChatOnlyGenerator {
        calls: Arc::clone(&calls),
    })));
    let mut router = Router::new();
    router.register_provider("primary", provider).unwrap();
    router
        .register_target(target_with(
            "primary",
            "vendor/video",
            "video",
            "declares video",
            Capabilities {
                outputs: vec![PartKind::Video],
                operations: vec![Operation::Video],
                ..Capabilities::default()
            },
        ))
        .unwrap();
    let decision = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/video").unwrap(),
        operation: Operation::Video,
    };
    let policy = TestPolicy::new(Some(decision));
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);
    let mut request = request();
    request.output = Some(PartKind::Video);

    let error = router.generate("video", request).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("operation"), "{error:?}");
    assert!(seen.lock().unwrap().is_empty(), "policy must not run");
    assert_eq!(calls.load(Ordering::SeqCst), 0, "provider must not run");
}

struct FixedAnswerStream {
    answer: GenerateResponse,
}

#[async_trait]
impl Stream for FixedAnswerStream {
    async fn next(&mut self) -> Option<Result<StreamEvent>> {
        None
    }

    fn result(self: Box<Self>) -> Result<GenerateResponse> {
        Ok(self.answer)
    }

    async fn close(self: Box<Self>) {}
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CapturedCall {
    operation: Operation,
    max_output_tokens: Option<u32>,
    streamed: bool,
}

struct ChatAndImageGenerator {
    seen: Arc<Mutex<Vec<CapturedCall>>>,
}

#[async_trait]
impl Generator for ChatAndImageGenerator {
    fn accepts(&self) -> &'static [&'static str] {
        &[]
    }

    fn accepts_for(&self, operation: Operation) -> Option<&'static [&'static str]> {
        matches!(operation, Operation::Chat | Operation::Image).then_some(&[])
    }

    async fn generate(
        &self,
        _model: &ModelRef,
        _request: ModelRequest,
    ) -> Result<GenerateResponse> {
        Err(Error::internal("use the operation-aware door"))
    }

    async fn generate_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        self.seen.lock().unwrap().push(CapturedCall {
            operation,
            max_output_tokens: request.max_output_tokens,
            streamed: false,
        });
        match operation {
            Operation::Chat => Ok(GenerateResponse {
                model: model.clone(),
                message: Message::assistant("ok"),
                finish: FinishReason::Stop,
                outcome: Outcome::default(),
                warnings: Vec::new(),
            }),
            Operation::Image => Ok(GenerateResponse {
                model: model.clone(),
                message: Message {
                    role: Role::Assistant,
                    content: Content::new([media_part(PartKind::Image, inline_source(1))]),
                    metadata: None,
                },
                finish: FinishReason::Stop,
                outcome: Outcome::default(),
                warnings: Vec::new(),
            }),
            _ => Err(Error::unsupported(format!(
                "this test generator does not serve {operation:?}"
            ))
            .at("operation")),
        }
    }

    async fn generate_stream(
        &self,
        _model: &ModelRef,
        _request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        Err(Error::internal("use the operation-aware door"))
    }

    async fn generate_stream_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        self.seen.lock().unwrap().push(CapturedCall {
            operation,
            max_output_tokens: request.max_output_tokens,
            streamed: true,
        });
        if operation != Operation::Chat {
            return Err(Error::unsupported("only chat streams here").at("operation"));
        }
        Ok(Box::new(FixedAnswerStream {
            answer: GenerateResponse {
                model: model.clone(),
                message: Message::assistant("ok"),
                finish: FinishReason::Stop,
                outcome: Outcome {
                    usage: Usage {
                        output_tokens: 101,
                        ..Usage::default()
                    },
                    ..Outcome::default()
                },
                warnings: Vec::new(),
            },
        }))
    }
}

#[tokio::test]
async fn a_multi_operation_target_injects_its_ceiling_only_into_chat() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let provider = Arc::new(Provider::new(Arc::new(ChatAndImageGenerator {
        seen: Arc::clone(&seen),
    })));
    let build = |operation: Operation| {
        let mut router = Router::new();
        router
            .register_provider("primary", Arc::clone(&provider))
            .unwrap();
        router
            .register_target(RouteTarget {
                limits: Limits {
                    max_output_tokens: Some(100),
                    ..Limits::default()
                },
                ..target_with(
                    "primary",
                    "vendor/model",
                    "model",
                    "chat and image",
                    Capabilities {
                        outputs: vec![PartKind::Text, PartKind::Image],
                        operations: vec![Operation::Chat, Operation::Image],
                        ..Capabilities::default()
                    },
                )
            })
            .unwrap();
        let decision = RouteDecision {
            provider: "primary".to_owned(),
            model: ModelRef::new("vendor/model").unwrap(),
            operation,
        };
        router.with_policy(TestPolicy::new(Some(decision)))
    };

    build(Operation::Chat)
        .generate("model", request())
        .await
        .unwrap();
    let mut image_request = request();
    image_request.output = Some(PartKind::Image);
    build(Operation::Image)
        .generate("model", image_request)
        .await
        .unwrap();

    let mut stream = build(Operation::Chat)
        .generate_stream("model", request())
        .await
        .unwrap();
    assert!(stream.next().await.is_none());
    let error = stream.result().unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable, "{error:?}");
    assert_eq!(
        error.field.as_deref(),
        Some("outcome.usage.output_tokens"),
        "{error:?}"
    );

    assert_eq!(
        seen.lock().unwrap().as_slice(),
        [
            CapturedCall {
                operation: Operation::Chat,
                max_output_tokens: Some(100),
                streamed: false,
            },
            CapturedCall {
                operation: Operation::Image,
                max_output_tokens: None,
                streamed: false,
            },
            CapturedCall {
                operation: Operation::Chat,
                max_output_tokens: Some(100),
                streamed: true,
            },
        ]
    );
}

#[tokio::test]
async fn additional_reasoning_tokens_count_toward_the_output_ceiling() {
    let build = |usage: Usage, limits: Limits| {
        let generate = GenerateResponse {
            outcome: Outcome {
                usage,
                ..Outcome::default()
            },
            ..valid_generate_response("vendor/model")
        };
        let responses = FixedResponses {
            generate,
            embed: valid_embed_response("vendor/model"),
            decide: valid_decide_response("vendor/model"),
        };
        let mut router = Router::new();
        router
            .register_provider("primary", fixed_provider(responses))
            .unwrap();
        router
            .register_target(RouteTarget {
                limits,
                ..all_operations_target(Limits::default())
            })
            .unwrap();
        router.with_policy(ChatChoicePolicy)
    };
    let reasoning = |output_tokens, tokens, accounting| Usage {
        output_tokens,
        details: Details {
            output: OutputTokenUsage {
                reasoning_tokens: Some(tokens),
                reasoning_accounting: accounting,
            },
            ..Details::default()
        },
        ..Usage::default()
    };
    let limit = Limits {
        max_output_tokens: Some(100),
        ..Limits::default()
    };

    let error = build(reasoning(100, 1, ReasoningAccounting::Additional), limit)
        .generate("model", request())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("outcome.usage.output_tokens"));

    let error = build(reasoning(100, 1, ReasoningAccounting::Unknown), limit)
        .generate("model", request())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("outcome.usage.output_tokens"));

    build(
        reasoning(100, 1, ReasoningAccounting::IncludedInOutput),
        limit,
    )
    .generate("model", request())
    .await
    .unwrap();
    build(reasoning(99, 1, ReasoningAccounting::Additional), limit)
        .generate("model", request())
        .await
        .unwrap();

    let error = build(
        reasoning(u64::MAX, 1, ReasoningAccounting::Additional),
        Limits::default(),
    )
    .generate("model", request())
    .await
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("outcome.usage.output_tokens"));
}

#[tokio::test]
async fn streamed_additional_reasoning_tokens_are_checked_at_result() {
    let answer = GenerateResponse {
        outcome: Outcome {
            usage: Usage {
                output_tokens: 100,
                details: Details {
                    output: OutputTokenUsage {
                        reasoning_tokens: Some(1),
                        reasoning_accounting: ReasoningAccounting::Additional,
                    },
                    ..Details::default()
                },
                ..Usage::default()
            },
            ..Outcome::default()
        },
        ..valid_generate_response("vendor/model")
    };
    let provider = Arc::new(Provider::new(Arc::new(ScriptedRoutedGenerator {
        events: Vec::new(),
        answer: Ok(answer),
        closes: None,
    })));
    let mut router = Router::new();
    router.register_provider("primary", provider).unwrap();
    router
        .register_target(RouteTarget {
            limits: Limits {
                max_output_tokens: Some(100),
                ..Limits::default()
            },
            ..target("primary", "vendor/model", "model", "chat model")
        })
        .unwrap();
    let router = router.with_policy(ChatChoicePolicy);

    let mut stream = router.generate_stream("model", request()).await.unwrap();
    assert!(stream.next().await.is_none());
    let error = stream.result().unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("outcome.usage.output_tokens"));
}
