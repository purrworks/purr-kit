//! The OpenAI driver.
//!
//! One driver, one endpoint per operation. What a call does is decided by the options it carries and
//! the shape it asks for — the caller writes the route down, and nothing here guesses it from a model
//! name:
//!
//! | The call | Its options | Goes to |
//! | --- | --- | --- |
//! | a text turn | none, or [`ResponsesOptions`] | `POST /responses` |
//! | an image | [`ImagesOptions`] | `POST /images/generations` |
//! | an edited image | [`ImageEditOptions`] | `POST /images/edits` |
//! | speech | [`AudioSpeechOptions`] | `POST /audio/speech` |
//! | a transcript | [`AudioTranscriptionOptions`] | `POST /audio/transcriptions` |
//! | a batch of documents | [`EmbeddingsOptions`] | `POST /embeddings`, through [`Embedder`] |
//! | a batch of questions | [`DecisionsOptions`] | `POST /decisions`, through [`Decider`] |
//!
//! # Building one
//!
//! ```no_run
//! # fn main() -> Result<(), purr_kit::Error> {
//! use purr_kit::inference::driver::openai::{Auth, Config, Driver, Extra};
//!
//! let driver = Driver::new(Config::new(
//!     Auth::Bearer(std::env::var("OPENAI_API_KEY").unwrap_or_default()),
//!     Extra::default(),
//! ))?;
//! let provider = driver.provider();
//! # let _ = provider;
//! # Ok(())
//! # }
//! ```
//!
//! A configuration that cannot work is refused here rather than at the first call: an empty
//! credential, a base URL that is not one, a deadline of zero. The credential is redacted in every
//! `Debug` form, because the one place it must never appear is a log line.
//!
//! # What this driver does not do
//!
//! It does not retry. A retry spends the caller's money, and how many times to spend it is the
//! application's decision; a refusal that named a delay carries it in
//! [`Error::retry_after_millis`](crate::Error::retry_after_millis) instead.

mod audio;
mod config;
mod decisions;
mod embeddings;
mod http;
mod images;
mod responses;
mod route;

pub use audio::{
    AudioResponseFormat, AudioSpeechOptions, AudioTranscriptionOptions, Granularity,
    TranscriptionResponseFormat, Voice,
};
pub use config::{Azure, Config, Endpoint, Extra};
pub use decisions::DecisionsOptions;
pub use embeddings::EmbeddingsOptions;
pub use images::{
    ImageBackground, ImageEditOptions, ImageModeration, ImageOutputFormat, ImageQuality,
    ImagesOptions, InputFidelity,
};
pub use responses::{
    responses_body_for_bench, responses_parse_for_bench, stream_assembler_for_bench,
};

pub use images::images_form_for_bench;

pub use responses::{
    HostedTool, Include, PromptCacheMode, PromptCacheTtl, PromptTemplate, ReasoningEffort,
    ReasoningMode, ReasoningSummary, ResponseFormat, ResponsesOptions, SearchContextSize,
    ServiceTier, ToolChoice, Truncation, Verbosity,
};

pub use crate::inference::driver::Auth;

use std::sync::Arc;

use async_trait::async_trait;
use reqwest::header::HeaderMap;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::transport::{
    Client, answered, body_bytes, body_text, body_text_within, header, insert, now, request_id,
    request_span, retry_after_millis,
};
use crate::inference::{
    Decider, DecisionRequest, DecisionResponse, EmbedRequest, EmbedResponse, Embedder,
    GenerateResponse, Generator, ModelRef, ModelRequest, Operation, Provider, Stream,
    driver::openai::config::Resource,
};
use crate::tracing::{Marked, event};
use route::{
    ACCEPTS, CHAT_ACCEPTS, DECISION_ACCEPTS, EMBED_ACCEPTS, IMAGE_ACCEPTS, Route, SPEECH_ACCEPTS,
    TRANSCRIPTION_ACCEPTS, route, route_for,
};

/// One endpoint, one credential, and the deadlines between them.
#[derive(Debug, Clone)]
pub struct Driver {
    config: Config,
    client: Client,
}

impl Driver {
    /// Build one, or refuse the configuration.
    ///
    /// # Errors
    ///
    /// The credential, the base URL, a header name, or a deadline cannot make a request the provider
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

    /// One image call, whole: a generation or an edit.
    async fn image(
        &self,
        model: &ModelRef,
        request: ModelRequest,
        edits: bool,
    ) -> Result<GenerateResponse> {
        let url = self.config.endpoint.url(if edits {
            Resource::ImageEdits
        } else {
            Resource::Images
        });
        let (prepared, format) = if edits {
            let options = request
                .options
                .get::<ImageEditOptions>()
                .ok_or_else(|| Error::invalid("an image edit needs its own options").at("options"))?
                .clone();
            let format = options.output_format;
            (
                images::edits(model, &request, &self.config, &options)?,
                format,
            )
        } else {
            let options = request
                .options
                .get::<ImagesOptions>()
                .cloned()
                .unwrap_or_default();
            let format = options.output_format;
            (
                images::generations(model, &request, &self.config, &options)?,
                format,
            )
        };

        let span = request_span(
            self.config.vendor(),
            if edits {
                Resource::ImageEdits
            } else {
                Resource::Images
            }
            .path(),
            false,
        );
        let marked = Marked::now();
        let mut builder = self.client.post(url, false).headers(self.header_map()?);
        builder = match prepared.form {
            Some(form) => builder.multipart(form),
            None => builder.json(&prepared.body),
        };
        let response = self.client.send(builder, false).await?;
        let status = response.status();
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
            let mut error = http::status_error(status.as_u16(), &text);
            if let Some(delay) = retry_after.and_then(|value| retry_after_millis(&value, now())) {
                error = error.retry_after(delay);
            }
            return Err(error);
        }
        let body: serde_json::Value = serde_json::from_str(&text).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("the image answer is not JSON: {error}"),
            )
            .at("body")
        })?;
        images::parse(&body, &prepared.model, request_id, format)
    }

    /// The generator, embedder and decider this driver serves, assembled into the door an
    /// application calls.
    #[must_use]
    pub fn provider(&self) -> Provider {
        Provider::new(Arc::new(self.clone()))
            .with_embedder(Arc::new(self.clone()))
            .with_decider(Arc::new(self.clone()))
    }

    /// One `POST /embeddings`, whole.
    async fn vectors(&self, model: &ModelRef, request: EmbedRequest) -> Result<EmbedResponse> {
        let options = request
            .options
            .get::<EmbeddingsOptions>()
            .cloned()
            .unwrap_or_default();
        let prepared = embeddings::build(model, &request, &self.config, &options)?;
        let url = self.config.endpoint.url(Resource::Embeddings);
        let span = request_span(self.config.vendor(), Resource::Embeddings.path(), false);
        let marked = Marked::now();

        let response = self
            .client
            .send(
                self.client
                    .post(url, false)
                    .headers(self.header_map()?)
                    .json(&prepared.body),
                false,
            )
            .await?;
        let status = response.status();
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
            let mut error = http::status_error(status.as_u16(), &text);
            if let Some(delay) = retry_after.and_then(|value| retry_after_millis(&value, now())) {
                error = error.retry_after(delay);
            }
            return Err(error);
        }
        let body: serde_json::Value = serde_json::from_str(&text).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("the embedding answer is not JSON: {error}"),
            )
            .at("body")
        })?;
        embeddings::parse(&body, self.config.vendor(), &prepared.model, request_id)
    }

    /// One `POST /decisions`, whole.
    async fn judgments(
        &self,
        model: &ModelRef,
        request: DecisionRequest,
    ) -> Result<DecisionResponse> {
        let options = request
            .options
            .get::<DecisionsOptions>()
            .cloned()
            .unwrap_or_default();
        let prepared = decisions::build(model, &request, &self.config, &options)?;
        let url = self.config.endpoint.url(Resource::Decisions);
        let span = request_span(self.config.vendor(), Resource::Decisions.path(), false);
        let marked = Marked::now();

        let response = self
            .client
            .send(
                self.client
                    .post(url, false)
                    .headers(self.header_map()?)
                    .json(&prepared.body),
                false,
            )
            .await?;
        let status = response.status();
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
            let mut error = http::status_error(status.as_u16(), &text);
            if let Some(delay) = retry_after.and_then(|value| retry_after_millis(&value, now())) {
                error = error.retry_after(delay);
            }
            return Err(error);
        }
        let body: serde_json::Value = serde_json::from_str(&text).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("the decision answer is not JSON: {error}"),
            )
            .at("body")
        })?;
        decisions::parse(
            &body,
            self.config.vendor(),
            &prepared.model,
            &request.questions,
            request_id,
        )
    }

    /// One `POST /audio/speech`, whole: the clip is the answer.
    async fn speech(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        let options = request
            .options
            .get::<AudioSpeechOptions>()
            .ok_or_else(|| Error::invalid("a speech call needs its own options").at("options"))?;
        let prepared = audio::speech_request(model, &request, &self.config, options)?;
        let url = self.config.endpoint.url(Resource::AudioSpeech);
        let span = request_span(self.config.vendor(), Resource::AudioSpeech.path(), false);
        let marked = Marked::now();

        let response = self
            .client
            .send(
                self.client
                    .post(url, false)
                    .headers(self.header_map()?)
                    .json(&prepared.body),
                false,
            )
            .await?;
        let status = response.status();
        let request_id = request_id(response.headers());
        let retry_after = header(response.headers(), "retry-after");
        // Read as bytes rather than text, because a success is audio and `text()` would refuse
        // bytes that are not UTF-8. A refusal is still JSON, so the status path lossily decodes.
        let bytes = body_bytes(response).await?;
        answered(
            &span,
            status.as_u16(),
            Some(bytes.len()),
            request_id.as_deref(),
            marked,
        );
        if !status.is_success() {
            let mut error = http::status_error(status.as_u16(), &String::from_utf8_lossy(&bytes));
            if let Some(delay) = retry_after.and_then(|value| retry_after_millis(&value, now())) {
                error = error.retry_after(delay);
            }
            return Err(error);
        }
        // The endpoint's own default container is mp3, so a call that named none is read as one.
        let format = options.response_format.unwrap_or(AudioResponseFormat::Mp3);
        audio::speech(bytes, format, &prepared.model, request_id, &prepared.prompt)
    }

    /// One `POST /audio/transcriptions`, whole.
    async fn transcribe(
        &self,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        let options = request
            .options
            .get::<AudioTranscriptionOptions>()
            .ok_or_else(|| Error::invalid("a transcription needs its own options").at("options"))?;
        let prepared = audio::transcription_request(model, &request, &self.config, options)?;
        let url = self.config.endpoint.url(Resource::AudioTranscriptions);
        let span = request_span(
            self.config.vendor(),
            Resource::AudioTranscriptions.path(),
            false,
        );
        let marked = Marked::now();

        let response = self
            .client
            .send(
                self.client
                    .post(url, false)
                    .headers(self.header_map()?)
                    .multipart(prepared.form),
                false,
            )
            .await?;
        let status = response.status();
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
            // A refusal here can arrive as `text/plain` holding a JSON envelope, which the status
            // reader decodes as far as it can and otherwise reports as the status.
            let mut error = http::status_error(status.as_u16(), &text);
            if let Some(delay) = retry_after.and_then(|value| retry_after_millis(&value, now())) {
                error = error.retry_after(delay);
            }
            return Err(error);
        }
        let body: serde_json::Value = serde_json::from_str(&text).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("the transcript is not JSON: {error}"),
            )
            .at("body")
        })?;
        audio::transcription(body, &prepared.model, request_id)
    }

    /// One `POST /responses`, whole.
    async fn answer(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        let prepared = responses::request::build(model, &request, &self.config, false)?;
        let url = self.config.endpoint.url(Resource::Responses);
        let span = request_span(self.config.vendor(), Resource::Responses.path(), false);
        let marked = Marked::now();

        let response = self
            .client
            .send(
                self.client
                    .post(url, false)
                    .headers(self.header_map()?)
                    .json(&prepared.body),
                false,
            )
            .await?;
        let status = response.status();
        // The headers are read before the body is consumed, because they are gone afterwards and both
        // of them are facts a caller acts on.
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
            let mut error = http::status_error(status.as_u16(), &text);
            if let Some(delay) = retry_after.and_then(|value| retry_after_millis(&value, now())) {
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
        let mut answer =
            responses::response::parse(&body, self.config.vendor(), &prepared.model, request_id)?;
        // What the request could not carry comes first: it describes the call, not the answer.
        let mut warnings = prepared.warnings;
        warnings.append(&mut answer.warnings);
        answer.warnings = warnings;
        Ok(answer)
    }

    /// One `POST /responses`, as it arrives.
    async fn stream(&self, model: &ModelRef, request: ModelRequest) -> Result<Box<dyn Stream>> {
        let prepared = responses::request::build(model, &request, &self.config, true)?;
        let url = self.config.endpoint.url(Resource::Responses);
        let span = request_span(self.config.vendor(), Resource::Responses.path(), true);
        let marked = Marked::now();

        let response = self
            .client
            .send(
                self.client
                    .post(url, true)
                    .headers(self.header_map()?)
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
            let mut error = http::status_error(status.as_u16(), &text);
            if let Some(delay) = retry_after.and_then(|value| retry_after_millis(&value, now())) {
                error = error.retry_after(delay);
            }
            return Err(error);
        }

        let assembler = responses::stream::Assembler::new(
            self.config.vendor(),
            prepared.model,
            request_id,
            prepared.warnings,
        );
        Ok(Box::new(
            crate::inference::driver::frames::ResponseStream::new(
                assembler,
                crate::inference::driver::frames::Network::new(response),
                self.config.stream_idle_timeout,
            ),
        ))
    }

    /// The headers every request carries.
    ///
    /// Custom headers go first, then the credential and attribution headers this configuration
    /// owns. A gateway header may add a routing hint; it may not replace the credential, the
    /// organisation, the project or the request builder's framing headers.
    fn header_map(&self) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        for (name, value) in &self.config.headers {
            insert(&mut headers, name, value)?;
        }
        headers.remove("accept");
        headers.remove("content-type");
        let (name, value) = self.config.auth.header();
        insert(&mut headers, name, &value)?;
        if let Some(organization) = &self.config.extra.organization {
            insert(&mut headers, "openai-organization", organization)?;
        }
        if let Some(project) = &self.config.extra.project {
            insert(&mut headers, "openai-project", project)?;
        }
        Ok(headers)
    }
}

#[async_trait]
impl Embedder for Driver {
    fn accepts(&self) -> &'static [&'static str] {
        EMBED_ACCEPTS
    }

    async fn embed(&self, model: &ModelRef, request: EmbedRequest) -> Result<EmbedResponse> {
        self.vectors(model, request).await
    }
}

#[async_trait]
impl Decider for Driver {
    fn accepts(&self) -> &'static [&'static str] {
        DECISION_ACCEPTS
    }

    async fn decide(&self, model: &ModelRef, request: DecisionRequest) -> Result<DecisionResponse> {
        self.judgments(model, request).await
    }
}

#[async_trait]
impl Generator for Driver {
    fn accepts(&self) -> &'static [&'static str] {
        ACCEPTS
    }

    fn accepts_for(&self, operation: Operation) -> Option<&'static [&'static str]> {
        match operation {
            Operation::Chat => Some(CHAT_ACCEPTS),
            Operation::Transcribe => Some(TRANSCRIPTION_ACCEPTS),
            Operation::Speech => Some(SPEECH_ACCEPTS),
            Operation::Image => Some(IMAGE_ACCEPTS),
            Operation::Video | Operation::Embed | Operation::Decide => None,
        }
    }

    async fn generate(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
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

impl Driver {
    /// Log the selected route and answer one whole generation call.
    async fn dispatch_generate(
        &self,
        route: Route,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        // The one fact an operator cannot get any other way: which endpoint the caller's options or
        // validated operation selected, and for which model. What a call costs is decided here,
        // before anything is sent.
        event!(
            info,
            route = crate::tracing::debug(route),
            model = crate::tracing::debug(model),
            "driver.route"
        );
        match route {
            Route::Text => self.answer(model, request).await,
            Route::Images => self.image(model, request, false).await,
            Route::Edits => self.image(model, request, true).await,
            Route::Speech => self.speech(model, request).await,
            Route::Transcription => self.transcribe(model, request).await,
        }
    }

    /// Log the selected route and open one streamed generation call.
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
            Route::Text => self.stream(model, request).await,
            // A partial image is a `Chunk` with a template, and the SSE dialect for it is a second
            // parser; answering `Unsupported` is the honest half a driver can ship.
            Route::Images | Route::Edits => Err(Error::unsupported(
                "this driver does not stream images yet: ask for the whole answer",
            )),
            // Speech's `sse` stream and a transcription's fragment stream are two more dialects to
            // parse, and neither is the shape a caller can collect today: the whole clip and the
            // whole transcript are what these routes answer with.
            Route::Speech => Err(Error::unsupported(
                "this driver does not stream speech: the bytes arrive whole, so ask for the clip",
            )),
            Route::Transcription => Err(Error::unsupported(
                "this driver does not stream a transcription: the prose arrives whole, so ask for \
                 the transcript",
            )),
        }
    }
}

#[cfg(test)]
mod tests;
