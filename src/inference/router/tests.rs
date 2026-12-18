#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use super::*;
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    Capabilities, Decider, DecisionRequest, DecisionResponse, EmbedRequest, EmbedResponse,
    Embedder, FinishReason, GenerateResponse, Generator, ModelRef, ModelRequest, Operation,
    Outcome, Provider, Question, QuestionKind, Stream, StreamEvent, Verdict,
};
use crate::message::{Content, Message};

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
    async fn generate(&self, model: &ModelRef, _request: ModelRequest) -> Result<GenerateResponse> {
        self.record(Call::Generate(model.clone()))?;
        Ok(self.answer(model))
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

fn target(provider: &str, model: &str, name: &str, description: &str) -> RouteTarget {
    RouteTarget {
        provider: provider.to_owned(),
        model: ModelRef::new(model).unwrap(),
        name: name.to_owned(),
        description: description.to_owned(),
        capabilities: Capabilities::default(),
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

struct CountingPolicy {
    calls: Arc<AtomicUsize>,
}

impl RoutingPolicy for CountingPolicy {
    fn choose(&self, _context: &RouteContext<'_>) -> Result<Option<RouteDecision>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(None)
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
        .register_target(target(
            "primary",
            "vendor/model-a",
            "alias-a",
            "a description",
        ))
        .unwrap();

    for hint in ["vendor/model-a", "MODEL-A", " alias-a ", "VENDOR/MODEL-A"] {
        let response = router.generate(hint, request()).await.unwrap();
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
        .register_target(target(
            "primary",
            "vendor/summarizer",
            "summarize",
            "condense a long document into a short brief",
        ))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/translator",
            "translate",
            "convert text between languages",
        ))
        .unwrap();

    let response = router
        .generate("condense document", request())
        .await
        .unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/summarizer").unwrap(),
        "a term in the description must reach the target"
    );

    let response = router.generate("transl", request()).await.unwrap();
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
        .register_target(target(
            "primary",
            "vendor/translator",
            "翻译",
            "把文本翻译成另一种语言",
        ))
        .unwrap();
    router
        .register_target(target("primary", "vendor/coder", "写代码", "生成程序代码"))
        .unwrap();

    let response = router.generate("翻译成", request()).await.unwrap();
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

    let policy = TestPolicy::new(None);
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
        .register_target(target("primary", "vendor/alpha", "alpha", "same words"))
        .unwrap();
    router
        .register_target(target("primary", "vendor/beta", "beta", "same words"))
        .unwrap();
    let policy = TestPolicy::new(None);
    let seen = Arc::clone(&policy.seen);
    let router = router.with_policy(policy);

    for _ in 0..3 {
        router.generate("same", request()).await.unwrap();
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
            Call::Generate(ModelRef::new("vendor/alpha").unwrap()),
            Call::Generate(ModelRef::new("vendor/alpha").unwrap()),
            Call::Generate(ModelRef::new("vendor/alpha").unwrap()),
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

    let error = router.generate("kubernetes", request()).await.unwrap_err();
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
        .register_target(target("first", "vendor/shared", "one", "first copy"))
        .unwrap();
    router
        .register_target(target("second", "vendor/shared", "two", "second copy"))
        .unwrap();

    for hint in ["shared", "vendor/shared"] {
        let response = router.generate(hint, request()).await.unwrap();
        assert_eq!(response.model, ModelRef::new("vendor/shared").unwrap());
    }
    assert_eq!(calls_of(&first_calls).len(), 2);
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
async fn a_policy_returning_none_uses_exact_then_bm25_default() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target("primary", "vendor/brief", "brief", "tiny note"))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/summary",
            "summary",
            "brief summary text",
        ))
        .unwrap();
    let router = router.with_policy(TestPolicy::new(None));

    let response = router.generate("brief", request()).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/brief").unwrap(),
        "an exact name wins even when another target scores higher on BM25"
    );

    let response = router.generate("summary text", request()).await.unwrap();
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
                operations: vec![Operation::Embed, Operation::Decide],
                ..Capabilities::default()
            },
        ))
        .unwrap();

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
            "a chat model without declared operations",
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
            "a chat model without declared operations",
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
        .register_target(target("primary", "vendor/a", "a", "a model"))
        .unwrap();
    let order = Arc::new(Mutex::new(Vec::new()));
    let classifier = TestClassifier::failing(
        Error::new(ErrorKind::Unavailable, "classifier down").at("classifier"),
        Arc::clone(&order),
    );
    let router = router.with_classifier(classifier);

    let response = router.generate("a", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/a").unwrap());
    assert!(
        order.lock().unwrap().is_empty(),
        "the classifier must not run"
    );
    assert_eq!(
        calls_of(&calls),
        vec![Call::Generate(ModelRef::new("vendor/a").unwrap())]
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
            Capabilities::default()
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
        .register_target(target("primary", "vendor/alpha", "alpha", "first model"))
        .unwrap();
    let response = router.generate("first model", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/alpha").unwrap());

    router
        .register_target(target("primary", "vendor/beta", "beta", "second model"))
        .unwrap();
    let response = router.generate("second model", request()).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/beta").unwrap(),
        "the target registered after the first query must be in the rebuilt index"
    );
    let response = router.generate("alpha", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/alpha").unwrap());
    assert_eq!(
        calls_of(&calls),
        vec![
            Call::Generate(ModelRef::new("vendor/alpha").unwrap()),
            Call::Generate(ModelRef::new("vendor/beta").unwrap()),
            Call::Generate(ModelRef::new("vendor/alpha").unwrap()),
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
        .register_target(target(
            "primary",
            "vendor/overlay",
            "ÜberModell",
            "a model with a non-ascii alias",
        ))
        .unwrap();
    let response = router.generate("  übermodell  ", request()).await.unwrap();
    assert_eq!(response.model, ModelRef::new("vendor/overlay").unwrap());
    assert_eq!(
        calls_of(&calls),
        vec![Call::Generate(ModelRef::new("vendor/overlay").unwrap())]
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
        operations: vec![Operation::Embed, Operation::Decide],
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
        .with_policy(TestPolicy::new(None));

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
    let policy = TestPolicy::new(None);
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
                return { provider = "primary", model = "vendor/code" }
            end
            return { provider = "primary", model = "vendor/chat" }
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
async fn a_lua_policy_returning_nil_uses_the_default_selection() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut router = Router::new();
    router
        .register_provider("primary", provider(&calls))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/translate",
            "translate",
            "convert text between languages",
        ))
        .unwrap();
    router
        .register_target(target(
            "primary",
            "vendor/summarize",
            "summarize",
            "condense a long document",
        ))
        .unwrap();
    let policy = LuaPolicy::new("function route(ctx) return nil end").unwrap();
    let router = router.with_policy(policy);

    let response = router.generate("languages", request()).await.unwrap();
    assert_eq!(
        response.model,
        ModelRef::new("vendor/translate").unwrap(),
        "nil fell through to the BM25 top candidate"
    );
    assert_eq!(
        calls_of(&calls),
        vec![Call::Generate(ModelRef::new("vendor/translate").unwrap())]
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
            return { provider = "missing", model = "vendor/chat" }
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
    };
    let second = RouteDecision {
        provider: "primary".to_owned(),
        model: ModelRef::new("vendor/b").unwrap(),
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
    let policy = TestPolicy::new(None);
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
