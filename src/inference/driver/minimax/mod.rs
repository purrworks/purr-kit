//! The MiniMax media driver: H3 Images and T2A Speech, and nothing else.
//!
//! One driver, two operations, and no compatibility variant. The options a caller typed select the
//! operation; a model name never does:
//!
//! | The call | Its options | Goes to |
//! | --- | --- | --- |
//! | text-to-image | [`ImagesOptions`] | `POST /v1/images/generations` |
//! | an image edit | [`ImagesOptions`] beside reference images | `POST /v1/images/edits` |
//! | speech | [`SpeechOptions`] | `POST /v1/t2a_v2` |
//!
//! # What is deliberately absent
//!
//! MiniMax also serves conversations, and those are not this driver's wire: an Anthropic-compatible
//! endpoint already answers them, so a caller uses the `anthropic` driver with the vendor's
//! compatible host. Keeping a second conversation client here would be two
//! implementations of one thing, and the media operations would be buried under a chat surface.
//!
//! Video is absent for a different reason. H3 V2 is a task submission plus a query, not one
//! `ModelRequest -> GenerateResponse` call, so [`PartKind::Video`] returns `Unsupported` here. This driver does not poll inside `generate`, does not hide a task id in
//! a part, and does not grow a loop to make a task look unary.
//!
//! Voice Clone, Files, voice management, music, rerank, asynchronous tasks, WebSocket sessions and
//! automatic media downloads are absent as well. A URL an answer returned is a fact the caller acts
//! on; fetching it here would be a second network door.
//!
//! # Building one
//!
//! ```no_run
//! # fn main() -> Result<(), purr_kit::Error> {
//! use purr_kit::inference::driver::minimax::{Auth, Config, Endpoint, Extra, MiniMax};
//!
//! let config = Config {
//!     endpoint: Endpoint::China,
//!     // H3 generation waits up to ten minutes; a whole call needs a deadline that can.
//!     timeout: std::time::Duration::from_secs(600),
//!     // A streamed image can be silent longer than the shared idle window, so widen it too.
//!     stream_idle_timeout: std::time::Duration::from_secs(600),
//!     ..Config::new(
//!         Auth::Bearer(std::env::var("MINIMAX_API_KEY").unwrap_or_default()),
//!         Extra::default(),
//!     )
//! };
//! let driver = MiniMax::new(config)?;
//! let provider = driver.provider();
//! # let _ = provider;
//! # Ok(())
//! # }
//! ```
//!
//! A configuration that cannot work is refused here rather than at the first call: an empty
//! credential, a custom prefix that is not one, or a deadline of zero. The credential is redacted in
//! every `Debug` form, because the one place it must never appear is a log line.
//!
//! The endpoint is [`Endpoint::International`] by default. [`Endpoint::Custom`] is the escape hatch
//! for a gateway, the historical `api.minimaxi.com` host, or `https://api-uw.minimax.io`; the last
//! one serves TTS rather than every resource, so it is never a global default. A custom prefix stops
//! before `/v1`: the resource paths carry it, so a gateway is written as `https://gateway.example`,
//! not `https://gateway.example/v1`.
//!
//! # What this driver does not do
//!
//! It does not retry: H3 generation is not idempotent, and a retry after a timeout generates and
//! charges again. A refusal that named a delay carries it in
//! [`Error::retry_after_millis`](crate::Error::retry_after_millis) instead.

mod config;
mod error;
mod images;
mod media;
mod speech;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use async_trait::async_trait;
use reqwest::header::HeaderMap;
use serde_json::Value;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::transport::{
    Client, answered, body_text, body_text_within, header, insert, now, request_id, request_span,
    retry_after_millis,
};
use crate::inference::{
    GenerateResponse, Generator, ModelRef, ModelRequest, Operation, Provider, ProviderOptions,
    Stream, accept,
};
use crate::message::PartKind;
use crate::tracing::{Marked, event};

pub use crate::inference::driver::Auth;
pub use config::{Config, Endpoint, Extra};
pub use images::{
    AspectRatio, ImageArea, ImageOutputFormat, ImageResponseFormat, ImageSize, ImagesOptions,
};
pub use speech::{
    AudioFormat, AudioSetting, Emotion, LanguageBoost, PronunciationDict, SoundEffect,
    SpeechOptions, SpeechOutputFormat, SubtitleType, VoiceModify, VoiceSetting,
};

use config::Resource;

/// The option names this driver's generator understands.
const ACCEPTS: &[&str] = &[ImagesOptions::ID, SpeechOptions::ID];
const IMAGE_ACCEPTS: &[&str] = &[ImagesOptions::ID];
const SPEECH_ACCEPTS: &[&str] = &[SpeechOptions::ID];

/// One host, one credential, and the deadlines between them.
#[derive(Debug, Clone)]
pub struct MiniMax {
    config: Config,
    client: Client,
}

impl MiniMax {
    /// Build one, or refuse the configuration.
    ///
    /// # Errors
    ///
    /// The credential, the endpoint, a header name, or a deadline cannot make a request the host
    /// would accept.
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

    /// The generator this driver serves, assembled into the door an application calls.
    ///
    /// No embedder and no decider: this host serves image generation and speech synthesis, and a
    /// vendor that does not answer a question should not pretend it does.
    #[must_use]
    pub fn provider(&self) -> Provider {
        Provider::new(Arc::new(self.clone()))
    }

    /// One whole `POST`, with its body and resource already built.
    async fn post(&self, prepared: Prepared) -> Result<Posted> {
        let url = self.config.endpoint.url(prepared.resource);
        let span = request_span(self.config.vendor(), prepared.resource.path(), false);
        let marked = Marked::now();
        let response = self
            .client
            .send(
                self.client
                    .post(url, false)
                    .headers(self.headers()?)
                    .header("accept", "application/json")
                    .header("content-type", "application/json")
                    .body(prepared.body),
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
        let body: Value = serde_json::from_str(&text).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("the answer is not JSON: {error}"),
            )
            .at("body")
        })?;
        // A success status with a vendor error in it is still a failure: speech reports
        // `base_resp.status_code != 0` under HTTP 200.
        if let Some(error) = error::body_error(&body) {
            return Err(error);
        }
        Ok(Posted {
            body,
            model: prepared.model,
            request_id,
        })
    }

    /// Open one streamed request after its body is built.
    async fn open_stream(&self, prepared: Prepared) -> Result<(reqwest::Response, Option<String>)> {
        let url = self.config.endpoint.url(prepared.resource);
        let span = request_span(self.config.vendor(), prepared.resource.path(), true);
        let marked = Marked::now();
        let response = self
            .client
            .send(
                self.client
                    .post(url, true)
                    .headers(self.headers()?)
                    .header("accept", "text/event-stream")
                    .header("content-type", "application/json")
                    .body(prepared.body),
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
        Ok((response, request_id))
    }

    /// The headers every request carries.
    ///
    /// Custom headers go first and the credential after, so a gateway cannot replace the credential
    /// this driver was built with. `accept` and `content-type` are the request builder's: a whole
    /// call must not turn into a stream because a gateway header said so.
    fn headers(&self) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        for (name, value) in &self.config.headers {
            insert(&mut headers, name, value)?;
        }
        headers.remove("accept");
        headers.remove("content-type");
        let (name, value) = self.config.auth.header();
        insert(&mut headers, name, &value)?;
        Ok(headers)
    }
}

/// Which operation a call names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    /// H3 text-to-image or image edit.
    Images,
    /// T2A speech synthesis.
    Speech,
}

/// Read the operation out of a request, and refuse a call whose shape contradicts it.
fn route(request: &ModelRequest) -> Result<Route> {
    match request.output {
        Some(PartKind::Text) => {
            return Err(Error::unsupported(
                "this driver does not answer with text: MiniMax conversations use the anthropic \
                 driver, and this one serves images and speech",
            )
            .at("output"));
        }
        Some(PartKind::Video) => {
            return Err(Error::unsupported(
                "this driver does not answer with video: H3 video is a submitted task plus a \
                 query, not one generation call",
            )
            .at("output"));
        }
        Some(
            kind @ (PartKind::File
            | PartKind::Data
            | PartKind::ToolCall
            | PartKind::ToolResult
            | PartKind::Reasoning),
        ) => {
            return Err(Error::invalid(format!(
                "{kind:?} is not an output shape a generation request can ask for"
            ))
            .at("output"));
        }
        Some(PartKind::Image | PartKind::Audio) | None => {}
    }

    let images = request.options.contains(ImagesOptions::ID);
    let speech = request.options.contains(SpeechOptions::ID);
    if images && speech {
        return Err(Error::invalid(
            "this call names two operations: its options belong to both images and speech, and \
             only one of them can run",
        )
        .at("options"));
    }
    match (images, speech) {
        (true, false) => match request.output {
            None | Some(PartKind::Image) => Ok(Route::Images),
            Some(named) => Err(Error::invalid(format!(
                "{named:?} is not what the image options produce"
            ))
            .at("output")),
        },
        (false, true) => match request.output {
            None | Some(PartKind::Audio) => Ok(Route::Speech),
            Some(named) => Err(Error::invalid(format!(
                "{named:?} is not what the speech options produce"
            ))
            .at("output")),
        },
        _ => Err(Error::unsupported(
            "this driver has no default route: name minimax/images or minimax/speech, and use the \
             anthropic driver for a conversation",
        )
        .at("options")),
    }
}

/// Which route one selected generation operation names.
///
/// MiniMax serves only image and speech generation; no operation-less default exists here.
fn route_for(operation: Operation, request: &ModelRequest) -> Result<Route> {
    crate::inference::provider::operation_output(operation, request)?;
    match operation {
        Operation::Image => {
            accept(&request.options, IMAGE_ACCEPTS)?;
            require_option::<ImagesOptions>(&request.options, operation)?;
            Ok(Route::Images)
        }
        Operation::Speech => {
            accept(&request.options, SPEECH_ACCEPTS)?;
            require_option::<SpeechOptions>(&request.options, operation)?;
            Ok(Route::Speech)
        }
        _ => Err(Error::unsupported(format!(
            "this driver does not serve generation operation {operation:?}"
        ))
        .at("operation")),
    }
}

fn require_option<T: ProviderOptions>(
    options: &crate::inference::Options,
    operation: Operation,
) -> Result<()> {
    if options.get::<T>().is_some() {
        return Ok(());
    }
    Err(Error::invalid(format!(
        "the {operation:?} operation requires the {} option set",
        T::ID
    ))
    .at(format!("options.{}", T::ID)))
}

/// What one whole call answered with, before it is read.
#[derive(Debug)]
struct Posted {
    /// The JSON body.
    body: Value,
    /// The model the call resolved to, for an answer that does not name one back.
    model: ModelRef,
    /// The provider's request id, from the response headers.
    request_id: Option<String>,
}

/// One prepared request: where it goes, what it carries, and which model it names.
#[derive(Debug)]
pub(crate) struct Prepared {
    /// The resource this request posts to.
    pub(crate) resource: Resource,
    /// The JSON body, serialized once when built so the transport sends these exact bytes.
    pub(crate) body: Vec<u8>,
    /// The model the call resolved to.
    pub(crate) model: ModelRef,
}

impl Prepared {
    /// Encode one body once, so its size is the size that is sent.
    pub(crate) fn from_value(resource: Resource, body: Value, model: ModelRef) -> Result<Self> {
        let body = serde_json::to_vec(&body).map_err(|error| {
            Error::invalid(format!("the request body cannot be encoded: {error}")).at("body")
        })?;
        Ok(Self {
            resource,
            body,
            model,
        })
    }
}

#[async_trait]
impl Generator for MiniMax {
    fn accepts(&self) -> &'static [&'static str] {
        ACCEPTS
    }

    fn accepts_for(&self, operation: Operation) -> Option<&'static [&'static str]> {
        match operation {
            Operation::Image => Some(IMAGE_ACCEPTS),
            Operation::Speech => Some(SPEECH_ACCEPTS),
            Operation::Chat
            | Operation::Transcribe
            | Operation::Video
            | Operation::Embed
            | Operation::Decide => None,
        }
    }

    async fn generate(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        accept(&request.options, ACCEPTS)?;
        let route = route(&request)?;
        self.dispatch_generate(route, model, request).await
    }

    async fn generate_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        let route = route_for(operation, &request)?;
        self.dispatch_generate(route, model, request).await
    }

    async fn generate_stream(
        &self,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        accept(&request.options, ACCEPTS)?;
        let route = route(&request)?;
        self.dispatch_stream(route, model, request).await
    }

    async fn generate_stream_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        let route = route_for(operation, &request)?;
        self.dispatch_stream(route, model, request).await
    }
}

impl MiniMax {
    async fn dispatch_generate(
        &self,
        route: Route,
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
            Route::Images => images::generate(self, model, request).await,
            Route::Speech => speech::generate(self, model, request).await,
        }
    }

    async fn dispatch_stream(
        &self,
        route: Route,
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
            Route::Images => images::stream(self, model, request).await,
            Route::Speech => speech::stream(self, model, request).await,
        }
    }
}
