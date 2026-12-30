//! The DashScope driver, over the vendor's native `/api/v1` surface.
//!
//! One driver, several operations, and no compatibility variant. The options a caller typed select
//! the operation; a model name never does:
//!
//! | The call | Its options | Goes to |
//! | --- | --- | --- |
//! | a conversation | none, or [`GenerationOptions`] | multimodal-generation |
//! | an image | [`ImagesOptions`] | multimodal-generation |
//! | Qwen-TTS | [`SpeechOptions::QwenTts`] | multimodal-generation |
//! | Qwen-Audio-TTS | [`SpeechOptions::AudioTts`] | `services/audio/tts/SpeechSynthesizer` |
//! | short-audio transcription | [`TranscriptionOptions`] | multimodal-generation |
//! | text embeddings | [`TextEmbeddingOptions`] | text-embedding |
//! | multimodal embeddings | [`MultiModalEmbeddingOptions`] | multimodal-embedding |
//!
//! Conversation, images, Qwen-TTS and synchronous transcription share the one conversation resource.
//! Their bodies differ; the endpoint does not. Speech selects the synthesiser resource by its variant,
//! and embeddings use their own resources through [`Embedder`](crate::inference::Embedder).
//!
//! Every ordinary conversation uses the multimodal-generation resource, including a text-only one.
//! Model IDs that serve only DashScope's separate text-generation resource are outside this driver's
//! scope; callers choose a documented multimodal-generation model.
//!
//! The media those routes carry is a picture, an audio clip, a video or a file, by URL or as inline
//! base64; the driver turns inline bytes into a data URI and never fetches a URL itself.
//!
//! # Building one
//!
//! ```no_run
//! # fn main() -> Result<(), purr_kit::Error> {
//! use purr_kit::inference::driver::dashscope::{Auth, Config, DashScope, Endpoint, Region};
//!
//! let config = Config {
//!     endpoint: Endpoint::Workspace {
//!         region: Region::Singapore,
//!         workspace: purr_kit::inference::driver::dashscope::WorkspaceId::new("team-1")?,
//!     },
//!     ..Config::new(
//!         Auth::Bearer(std::env::var("DASHSCOPE_API_KEY").unwrap_or_default()),
//!         Default::default(),
//!     )
//! };
//! let driver = DashScope::new(config)?;
//! let provider = driver.provider();
//! # let _ = provider;
//! # Ok(())
//! # }
//! ```
//!
//! A configuration that cannot work is refused here rather than at the first call: an empty
//! credential, a region with no host for the chosen access mode, a workspace id that cannot be a host
//! label, a custom prefix that is not one, or a deadline of zero. The credential is redacted in every
//! `Debug` form, because the one place it must never appear is a log line.
//!
//! # Several choices
//!
//! [`GenerateResponse`] has one assistant turn, so [`Generator::generate`] and
//! [`Generator::generate_stream`] accept `n` of `None` or `1` and refuse anything else before the
//! call. A caller that wants several answers asks [`DashScope::generate_native`], which returns every
//! choice and the call's one usage account.
//!
//! # What this driver does not do
//!
//! It does not retry: a retry spends the caller's money, and how many times to spend it is the
//! application's decision; a refusal that named a delay carries it in
//! [`Error::retry_after_millis`](crate::Error::retry_after_millis) instead. It does not poll a task,
//! run an agent loop, or download a signed URL an answer returned.
//!
//! Rerank, asynchronous tasks, Filetrans, embedding batches and Realtime are not in this scope. It
//! also does not speak the OpenAI-compatible or Anthropic-compatible endpoints under this host: those
//! are other drivers' wires, and enabling `dashscope` does not enable them.

mod audio;
mod config;
mod embeddings;
mod error;
mod generation;
mod images;
pub(crate) mod media;
mod request;
mod route;
mod transcription;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use async_trait::async_trait;
use reqwest::header::HeaderMap;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::transport::{
    Client, answered, body_text, body_text_within, header, insert, now, request_id, request_span,
    retry_after_millis,
};
use crate::inference::{
    GenerateResponse, Generator, ModelRef, ModelRequest, Operation, Provider, Stream, accept,
};
use crate::tracing::{Marked, event};

pub use crate::inference::driver::Auth;
pub use audio::{AudioFormat, AudioTtsOptions, HotFix, QwenTtsOptions, SpeechOptions};
pub use config::{Config, DataInspection, Endpoint, Extra, Region, WorkspaceId};
pub use embeddings::{
    EmbeddingOutput, MultiModalEmbeddingOptions, NativeEmbedding, NativeEmbeddingResponse,
    NativeModality, SparseEmbedding, TextEmbeddingOptions, TextType,
};
pub use generation::{
    CitationFormat, ContentOptions, GenerationOptions, ImageDetail, NativeChoice,
    NativeGenerationResponse, PartAddress, ReasoningEffort, ResponseFormat, SearchOptions,
    SearchStrategy, ToolChoice,
};
pub use images::{ImageResponseFormat, ImageSize, ImagesOptions, PromptExtendMode};
pub use transcription::TranscriptionOptions;

/// One host, one credential, and the deadlines between them.
#[derive(Debug, Clone)]
pub struct DashScope {
    config: Config,
    client: Client,
}

impl DashScope {
    /// Build one, or refuse the configuration.
    ///
    /// # Errors
    ///
    /// The credential, the endpoint, a workspace id, a header name, or a deadline cannot make a
    /// request the host would accept.
    pub fn new(config: Config) -> Result<Self> {
        config.validate()?;
        let client = Client::new(config.timeout)?;
        Ok(Self { config, client })
    }

    /// What this driver was built with, for a caller that logs its own wiring.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The generator and embedder this driver serves, assembled into the door an application calls.
    ///
    /// No decider: answering typed questions is not an operation this host implements.
    #[must_use]
    pub fn provider(&self) -> Provider {
        Provider::new(Arc::new(self.clone())).with_embedder(Arc::new(self.clone()))
    }

    /// One native call, with every choice it produced.
    ///
    /// This is the door for `n > 1`. The usage is the whole call's and is not divided among the
    /// choices. The request is checked exactly as a canonical one is: the conversation must be well
    /// formed, the options must be ones this driver declares, and the route must be one this driver
    /// serves.
    ///
    /// # Errors
    ///
    /// The conversation is not well formed, the call names a route it cannot serve, the options are
    /// unknown, the provider refused, or the answer cannot be read.
    pub async fn generate_native(
        &self,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<NativeGenerationResponse> {
        crate::message::validate_well_formed(&request.messages)?;
        accept(&request.options, route::ACCEPTS)?;
        let route = route::route(&request)?;
        if route != route::Route::Conversation {
            return Err(Error::invalid(
                "generate_native returns conversation choices, and this call names another operation",
            )
            .at("options"));
        }
        event!(
            info,
            route = crate::tracing::debug(route),
            model = crate::tracing::debug(model),
            "driver.route"
        );
        let mut prepared = generation::build(model, &request, &self.config, false)?;
        let request_warnings = std::mem::take(&mut prepared.warnings);
        let posted = self.post(prepared).await?;
        let mut answer = generation::response::parse(
            &posted.body,
            self.config.vendor(),
            &posted.model,
            posted.request_id,
        )?;
        // What the request could not carry comes first: it describes the call, not the answer.
        let mut warnings = request_warnings;
        warnings.append(&mut answer.warnings);
        answer.warnings = warnings;
        Ok(answer)
    }

    /// One conversation call, whole.
    async fn answer(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        let mut prepared = generation::build(model, &request, &self.config, false)?;
        let request_warnings = std::mem::take(&mut prepared.warnings);
        let posted = self.post(prepared).await?;
        let mut answer = generation::response::parse(
            &posted.body,
            self.config.vendor(),
            &posted.model,
            posted.request_id,
        )?
        .into_single()?;
        // What the request could not carry comes first: it describes the call, not the answer.
        let mut warnings = request_warnings;
        warnings.append(&mut answer.warnings);
        answer.warnings = warnings;
        Ok(answer)
    }

    /// One conversation call, incrementally.
    async fn stream(&self, model: &ModelRef, request: ModelRequest) -> Result<Box<dyn Stream>> {
        let mut prepared = generation::build(model, &request, &self.config, true)?;
        let request_warnings = std::mem::take(&mut prepared.warnings);
        let model = prepared.model.clone();
        let (response, request_id) = self.open_stream(prepared).await?;
        let assembler =
            generation::Assembler::new(self.config.vendor(), model, request_id, request_warnings);
        Ok(Box::new(
            crate::inference::driver::frames::ResponseStream::new(
                assembler,
                crate::inference::driver::frames::Network::new(response),
                self.config.stream_idle_timeout,
            ),
        ))
    }

    /// Open one streamed native request after its body is built.
    async fn open_stream(
        &self,
        prepared: request::Prepared,
    ) -> Result<(reqwest::Response, Option<String>)> {
        let url = self.config.endpoint.url(prepared.resource);
        let span = request_span(self.config.vendor(), prepared.resource.path(), true);
        let marked = Marked::now();
        let response = self
            .client
            .send(
                self.client
                    .post(url, true)
                    .headers(self.headers(true)?)
                    .header("accept", "text/event-stream")
                    .json(&prepared.body),
                true,
            )
            .await?;
        let status = response.status();
        let request_id = request_id(response.headers());
        let retry_after = header(response.headers(), "retry-after");
        answered(&span, status.as_u16(), None, request_id.as_deref(), marked);
        if !status.is_success() {
            let text = body_text_within(response, self.config.timeout).await?;
            let mut error = error::status_error(status.as_u16(), &text);
            if let Some(delay) = retry_after
                .as_deref()
                .and_then(|value| retry_after_millis(value, now()))
            {
                error = error.retry_after(delay);
            }
            return Err(error);
        }
        // A success status is not yet an event stream: a JSON refusal or a gateway page under 200
        // would otherwise reach the SSE parser and be reported as a truncated stream, hiding the
        // provider's own kind, message and request id.
        let event_stream = header(response.headers(), "content-type").is_some_and(|value| {
            value.split(';').next().is_some_and(|media_type| {
                media_type.trim().eq_ignore_ascii_case("text/event-stream")
            })
        });
        if !event_stream {
            let text = body_text_within(response, self.config.timeout).await?;
            let body = serde_json::from_str::<serde_json::Value>(&text).ok();
            let mut error = body
                .as_ref()
                .and_then(error::body_error)
                .unwrap_or_else(|| error::status_error(status.as_u16(), &text));
            if let Some(delay) = retry_after
                .as_deref()
                .and_then(|value| retry_after_millis(value, now()))
            {
                error = error.retry_after(delay);
            }
            return Err(error);
        }
        Ok((response, request_id))
    }

    /// One whole `POST`, with its body and resource already built.
    async fn post(&self, prepared: request::Prepared) -> Result<Posted> {
        let url = self.config.endpoint.url(prepared.resource);
        let span = request_span(self.config.vendor(), prepared.resource.path(), false);
        let marked = Marked::now();
        let response = self
            .client
            .send(
                self.client
                    .post(url, false)
                    .headers(self.headers(false)?)
                    .header("accept", "application/json")
                    .json(&prepared.body),
                false,
            )
            .await?;
        let status = response.status();
        // The headers are read before the body, because they are gone afterwards and both of them
        // are facts a caller acts on.
        let request_id = request_id(response.headers());
        let retry_after = header(response.headers(), "retry-after");
        let text = body_text(response).await?;
        answered(
            &span,
            status.as_u16(),
            Some(text.len()),
            request_id.as_deref(),
            marked,
        );
        if !status.is_success() {
            let mut error = error::status_error(status.as_u16(), &text);
            if let Some(delay) = retry_after
                .as_deref()
                .and_then(|value| retry_after_millis(value, now()))
            {
                error = error.retry_after(delay);
            }
            return Err(error);
        }
        let body: serde_json::Value = serde_json::from_str(&text).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("the answer is not JSON: {error}"),
            )
            .at("body")
        })?;
        // A success status with an error code is still a failure: reading it as an answer would hand
        // back an empty choice list as if the call had succeeded.
        if let Some(error) = error::body_error(&body) {
            return Err(error);
        }
        Ok(Posted {
            body,
            model: prepared.model,
            request_id,
        })
    }

    /// The headers every request carries.
    ///
    /// Custom headers go first and the route-owned ones after, so a gateway cannot turn off the SSE
    /// flag this route needs by spelling it in configuration. The credential and content type are the
    /// request builder's, not a caller's: a driver that let either be replaced would send a token to
    /// nowhere.
    fn headers(&self, streaming: bool) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        // A gateway's headers first, then the ones this configuration owns, then the credential:
        // a custom header may add a routing hint, and it may not replace a typed workspace, a data
        // inspection setting or the credential the driver was built with.
        for (name, value) in &self.config.headers {
            insert(&mut headers, name, value)?;
        }
        // The request builder owns framing and content negotiation; a gateway header may not turn
        // a JSON call into another encoding or collide with the route's accept header.
        headers.remove("accept");
        headers.remove("content-type");
        if let Some(workspace) = self.config.endpoint.workspace_header() {
            insert(&mut headers, "X-DashScope-WorkSpace", workspace.as_str())?;
        }
        if let Some(inspection) = self.config.extra.data_inspection {
            insert(
                &mut headers,
                "X-DashScope-DataInspection",
                inspection.header_value()?,
            )?;
        }
        let (name, value) = self.config.auth.header();
        insert(&mut headers, name, &value)?;
        // The SSE and async flags belong to the route, not to configuration: a whole call must not
        // turn into a stream because a gateway header said so, and this driver never submits a task.
        headers.remove("x-dashscope-async");
        if streaming {
            insert(&mut headers, "X-DashScope-SSE", "enable")?;
        } else {
            headers.remove("x-dashscope-sse");
        }
        Ok(headers)
    }
}

/// What one whole call answered with, before it is read.
#[derive(Debug)]
struct Posted {
    /// The JSON body.
    body: serde_json::Value,
    /// The model the call resolved to, for an answer that does not name one back.
    model: crate::inference::ModelRef,
    /// The provider's request id, from the response headers.
    request_id: Option<String>,
}

#[async_trait]
impl Generator for DashScope {
    fn accepts(&self) -> &'static [&'static str] {
        route::ACCEPTS
    }

    fn accepts_for(&self, operation: Operation) -> Option<&'static [&'static str]> {
        match operation {
            Operation::Chat => Some(route::CONVERSATION_ACCEPTS),
            Operation::Image => Some(route::IMAGE_ACCEPTS),
            Operation::Speech => Some(route::SPEECH_ACCEPTS),
            Operation::Transcribe => Some(route::TRANSCRIPTION_ACCEPTS),
            Operation::Video | Operation::Embed | Operation::Decide => None,
        }
    }

    async fn generate(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        let route = route::route(&request)?;
        self.dispatch_generate(route, model, request).await
    }

    async fn generate_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        let route = route::route_for(operation, &request)?;
        self.dispatch_generate(route, model, request).await
    }

    async fn generate_stream(
        &self,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        let route = route::route(&request)?;
        self.dispatch_stream(route, model, request).await
    }

    async fn generate_stream_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        let route = route::route_for(operation, &request)?;
        self.dispatch_stream(route, model, request).await
    }
}

impl DashScope {
    /// Log the selected route and answer one whole generation call.
    async fn dispatch_generate(
        &self,
        route: route::Route,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        event!(
            info,
            route = crate::tracing::debug(route),
            model = crate::tracing::debug(model),
            "driver.route"
        );
        match route {
            route::Route::Conversation => {
                route::single_choice(&request)?;
                self.answer(model, request).await
            }
            route::Route::Images => images::generate(self, model, request).await,
            route::Route::Speech => audio::generate(self, model, request).await,
            route::Route::Transcription => transcription::generate(self, model, request).await,
        }
    }

    /// Log the selected route and open one streamed generation call.
    async fn dispatch_stream(
        &self,
        route: route::Route,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        event!(
            info,
            route = crate::tracing::debug(route),
            model = crate::tracing::debug(model),
            "driver.route"
        );
        match route {
            route::Route::Conversation => {
                route::single_choice(&request)?;
                self.stream(model, request).await
            }
            route::Route::Images => Err(Error::unsupported(
                "this driver does not stream images: ask for the whole answer",
            )),
            route::Route::Speech => audio::stream(self, model, request).await,
            route::Route::Transcription => transcription::stream(self, model, request).await,
        }
    }
}

impl DashScope {
    /// One native embedding call, keeping sparse entries and modality labels.
    ///
    /// # Errors
    ///
    /// The options name two embedding routes, the input does not fit the selected route, the provider
    /// refused, or the answer does not answer every document exactly once.
    pub async fn embed_native(
        &self,
        model: &ModelRef,
        request: crate::inference::EmbedRequest,
    ) -> Result<NativeEmbeddingResponse> {
        accept(&request.options, embeddings::EMBED_ACCEPTS)?;
        embeddings::embed_native(self, model, request).await
    }
}
