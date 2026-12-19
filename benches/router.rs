//! What the router costs to select a target and project a request's options.
//!
//! The rows separate the paths a caller can take through `Router`: an exact target alias never builds
//! the BM25 index, a fuzzy hint ranks every target through it, and a request carrying two provider
//! option sets pays for validation and projection before the provider runs. The cold row rebuilds
//! the router and asks its first fuzzy question, so a change to registration or lazy index building
//! shows up beside the warm dispatch rows.
//!
//! Run with `cargo bench --bench router`.

#![expect(
    clippy::expect_used,
    reason = "a benchmark that cannot build its fixture has no number to report"
)]

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use purr_kit::error::{Error, ErrorKind, Result};
use purr_kit::inference::{
    Capabilities, FinishReason, GenerateResponse, Generator, ModelRef, ModelRequest, Operation,
    Options, Outcome, Provider, ProviderOptions, RouteContext, RouteDecision, RouteTarget, Router,
    RoutingPolicy, Stream,
};
use purr_kit::message::{Message, PartKind};

/// One candidate's option set, and a second set that a mixed request carries beside it.
#[derive(Debug, Clone, PartialEq)]
struct Alpha(u64);

impl ProviderOptions for Alpha {
    const ID: &'static str = "bench/alpha";
}

#[derive(Debug, Clone, PartialEq)]
struct Beta(&'static str);

impl ProviderOptions for Beta {
    const ID: &'static str = "bench/beta";
}

/// A generator that answers immediately, so the measured rows are routing and projection.
struct Echo {
    accepts: &'static [&'static str],
}

#[async_trait]
impl Generator for Echo {
    fn accepts(&self) -> &'static [&'static str] {
        self.accepts
    }

    async fn generate(&self, model: &ModelRef, _request: ModelRequest) -> Result<GenerateResponse> {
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
        Err(Error::new(
            ErrorKind::Unsupported,
            "the router benchmark does not stream",
        ))
    }
}

/// Picks the exact alias when it is eligible, otherwise the first eligible candidate.
struct ChatPolicy;

impl RoutingPolicy for ChatPolicy {
    fn choose(&self, context: &RouteContext<'_>) -> Result<Option<RouteDecision>> {
        let hint = context.model_hint.trim();
        let chosen = context
            .candidates
            .iter()
            .find(|candidate| candidate.name.eq_ignore_ascii_case(hint))
            .or_else(|| context.candidates.first())
            .ok_or_else(|| {
                Error::new(ErrorKind::UnknownModel, "no eligible candidate").at("model_hint")
            })?;
        Ok(Some(RouteDecision {
            provider: chosen.provider.clone(),
            model: chosen.model.clone(),
            operation: Operation::Chat,
        }))
    }
}

fn chat_capabilities() -> Capabilities {
    Capabilities {
        inputs: vec![PartKind::Text],
        outputs: vec![PartKind::Text],
        operations: vec![Operation::Chat],
        embedding_dimensions: None,
        hosted_web_search: false,
    }
}

fn router(targets: usize) -> Router {
    let mut router = Router::new();
    router
        .register_provider(
            "primary",
            Arc::new(Provider::new(Arc::new(Echo {
                accepts: &[Alpha::ID],
            }))),
        )
        .expect("a provider");
    router
        .register_provider(
            "backup",
            Arc::new(Provider::new(Arc::new(Echo {
                accepts: &[Beta::ID],
            }))),
        )
        .expect("a backup provider");
    router
        .register_target(RouteTarget {
            provider: "backup".to_owned(),
            model: ModelRef::new("bench/backup-model").expect("a model reference"),
            name: "backup".to_owned(),
            description: "backup target handles fallback".to_owned(),
            capabilities: chat_capabilities(),
            limits: Default::default(),
            lifecycle: Default::default(),
        })
        .expect("a backup target");
    for index in 0..targets {
        router
            .register_target(RouteTarget {
                provider: "primary".to_owned(),
                model: ModelRef::new(format!("bench/model-{index:04}")).expect("a model reference"),
                name: format!("alias-{index:04}"),
                description: format!("target {index:04} handles documents and tables"),
                capabilities: chat_capabilities(),
                limits: Default::default(),
                lifecycle: Default::default(),
            })
            .expect("a target");
    }
    router.with_policy(ChatPolicy)
}

fn request(options: Options) -> ModelRequest {
    ModelRequest {
        messages: vec![Message::user("rank this request")].into(),
        options,
        ..ModelRequest::default()
    }
}

fn mixed_options() -> Options {
    let mut options = Options::new();
    options.insert(Alpha(7));
    options.insert(Beta("fallback"));
    options
}

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort();
    samples[samples.len() / 2]
}

fn time_rows(runs: usize, mut work: impl FnMut()) -> Duration {
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        work();
        samples.push(start.elapsed());
    }
    median(samples)
}

fn report(label: &str, elapsed: Duration) {
    println!("{label:<50} {:>10.1} µs", elapsed.as_secs_f64() * 1e6);
}

fn main() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let mixed = mixed_options();
    let provider = Provider::new(Arc::new(Echo {
        accepts: &[Alpha::ID],
    }));

    for targets in [10, 100, 1000] {
        let router = router(targets);
        let plain = request(Options::new());
        let with_options = request(mixed.clone());

        report(
            &format!("route exact hint, {targets} targets"),
            time_rows(200, || {
                let response = runtime
                    .block_on(router.generate("alias-0000", black_box(plain.clone())))
                    .expect("an exact route");
                black_box(response.model);
            }),
        );
        report(
            &format!("route exact hint + two option sets, {targets} targets"),
            time_rows(200, || {
                let response = runtime
                    .block_on(router.generate("alias-0000", black_box(with_options.clone())))
                    .expect("an exact route with options");
                black_box(response.model);
            }),
        );
        report(
            &format!("route fuzzy hint, {targets} targets"),
            time_rows(200, || {
                let response = runtime
                    .block_on(router.generate("documents tables", black_box(plain.clone())))
                    .expect("a fuzzy route");
                black_box(response.model);
            }),
        );
    }

    for targets in [10, 100, 1000] {
        report(
            &format!("build router + first fuzzy query, {targets} targets"),
            time_rows(20, || {
                let router = router(targets);
                let response = runtime
                    .block_on(router.generate("documents tables", request(Options::new())))
                    .expect("a cold fuzzy route");
                black_box(response.model);
            }),
        );
    }

    report(
        "project two option sets for one provider (1000 calls)",
        time_rows(200, || {
            for _ in 0..1000 {
                black_box(provider.project_options(Operation::Chat, black_box(&mixed)));
            }
        }),
    );
}
