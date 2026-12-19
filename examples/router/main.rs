//! A router over two scripted providers, with per-provider options and an application-owned fallback.
//!
//! Run with `cargo run --example router`. It needs no key and no network: both providers answer
//! from a script, and the options types stand in for the driver-specific settings a caller would
//! configure for each candidate.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use purr_kit::error::{Error, ErrorKind, Result};
use purr_kit::inference::{
    Capabilities, FinishReason, GenerateResponse, Generator, Lifecycle, Limits, ModelRef,
    ModelRequest, Operation, Options, Outcome, Provider, ProviderOptions, RouteContext,
    RouteDecision, RouteTarget, Router, RoutingPolicy, Stream,
};
use purr_kit::message::{Message, PartKind};

/// The option set one provider understands.
#[derive(Debug, Clone, PartialEq)]
struct PrimaryOptions {
    label: String,
}

impl ProviderOptions for PrimaryOptions {
    const ID: &'static str = "example/primary";
}

/// A second provider's option set; a mixed router carries both in one request.
#[derive(Debug, Clone, PartialEq)]
struct BackupOptions {
    temperature: f32,
}

impl ProviderOptions for BackupOptions {
    const ID: &'static str = "example/backup";
}

/// A scripted provider that succeeds once and then fails, so the fallback branch is exercised.
struct Primary {
    calls: AtomicUsize,
}

impl Primary {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl Generator for Primary {
    fn accepts(&self) -> &'static [&'static str] {
        &[PrimaryOptions::ID]
    }

    async fn generate(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let label = request
            .options
            .get::<PrimaryOptions>()
            .map_or("<no options>", |options| options.label.as_str());
        if call > 1 {
            return Err(
                Error::new(ErrorKind::Unavailable, "primary provider is down").at("upstream"),
            );
        }
        Ok(GenerateResponse {
            model: model.clone(),
            message: Message::assistant(format!("primary answered with {label:?}")),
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
        Err(Error::unsupported("this example only uses whole calls"))
    }
}

/// A scripted provider that succeeds and reports the option it received.
struct Backup;

#[async_trait]
impl Generator for Backup {
    fn accepts(&self) -> &'static [&'static str] {
        &[BackupOptions::ID]
    }

    async fn generate(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        let temperature = request
            .options
            .get::<BackupOptions>()
            .map_or("<no options>".to_owned(), |options| {
                format!("temperature={}", options.temperature)
            });
        Ok(GenerateResponse {
            model: model.clone(),
            message: Message::assistant(format!("backup answered with {temperature}")),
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
        Err(Error::unsupported("this example only uses whole calls"))
    }
}

fn target(provider: &str, model: &str, name: &str, description: &str) -> Result<RouteTarget> {
    Ok(RouteTarget {
        provider: provider.to_owned(),
        model: ModelRef::new(model)?,
        name: name.to_owned(),
        description: description.to_owned(),
        capabilities: Capabilities {
            inputs: vec![PartKind::Text],
            outputs: vec![PartKind::Text],
            operations: vec![Operation::Chat],
            embedding_dimensions: None,
            hosted_web_search: false,
        },
        limits: Limits::default(),
        lifecycle: Lifecycle::default(),
    })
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

#[tokio::main(flavor = "current_thread")]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let primary = Arc::new(Provider::new(Arc::new(Primary::new())));
    let backup = Arc::new(Provider::new(Arc::new(Backup)));

    let mut router = Router::new();
    router.register_provider("primary", Arc::clone(&primary))?;
    router.register_provider("backup", Arc::clone(&backup))?;
    let mut router = router.with_policy(ChatPolicy);
    router.register_target(target(
        "primary",
        "example/primary-model",
        "fast",
        "the primary scripted gateway",
    )?)?;
    router.register_target(target(
        "backup",
        "example/backup-model",
        "backup",
        "the fallback scripted gateway",
    )?)?;

    // One request carries both providers' options: the router projects the matching set to whichever
    // target it selects, and the other entry stays on the caller's request for a later attempt.
    let mut options = Options::new();
    options.insert(PrimaryOptions {
        label: "primary-settings".to_owned(),
    });
    options.insert(BackupOptions { temperature: 0.7 });
    let request = ModelRequest {
        messages: vec![Message::user("route this turn")].into(),
        options,
        ..ModelRequest::default()
    };

    let fast = router.generate("fast", request.clone()).await?;
    println!("fast -> {}", fast.message.content.as_text());
    let routed_backup = router.generate("backup", request.clone()).await?;
    println!("backup -> {}", routed_backup.message.content.as_text());

    // The application owns fallback: the primary target fails on its second call, and the same
    // request is projected for the backup provider with `Provider::project_options`.
    match router.generate("fast", request.clone()).await {
        Ok(response) => println!(
            "fast answered again: {}",
            response.message.content.as_text()
        ),
        Err(error) => {
            println!("fast failed: {error}");
            let mut fallback = request.clone();
            fallback.options = backup.project_options(Operation::Chat, &request.options);
            let response = backup
                .generate(&ModelRef::new("example/backup-model")?, fallback)
                .await?;
            println!("fallback -> {}", response.message.content.as_text());
        }
    }

    Ok(())
}
