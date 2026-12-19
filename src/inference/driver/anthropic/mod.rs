//! The Anthropic driver.
//!
//! One host, one route: `POST /v1/messages` answers one turn of a conversation, prose and tool calls
//! included. What a call does is decided by the options it carries — [`MessagesOptions`] — and nothing
//! here guesses it from a model name.
//!
//! # Building one
//!
//! ```no_run
//! # fn main() -> Result<(), purr_kit::Error> {
//! use purr_kit::inference::driver::anthropic::{Anthropic, Auth, Config, Extra};
//!
//! let config = Config::new(
//!     Auth::Header {
//!         name: "x-api-key".to_owned(),
//!         value: std::env::var("ANTHROPIC_API_KEY").unwrap_or_default(),
//!     },
//!     Extra::default(),
//! );
//! let driver = Anthropic::new(config)?;
//! let provider = driver.provider();
//! # let _ = provider;
//! # Ok(())
//! # }
//! ```
//!
//! A configuration that cannot work is refused here rather than at the first call: an empty
//! credential, a base URL that is not one, a version header that cannot be sent, a deadline of zero.
//! The credential is redacted in every `Debug` form, because the one place it must never appear is a
//! log line.
//!
//! # The version header
//!
//! `anthropic-version` is not optional. A request without it is a 400 rather than a request the host
//! fills a default in for, so [`Extra::api_version`] carries one and every request sends it.
//!
//! # What this driver does not do
//!
//! It does not retry: a retry spends the caller's money, and how many times to spend it is the
//! application's decision; a refusal that named a delay carries it in
//! [`Error::retry_after_millis`](crate::Error::retry_after_millis) instead.
//!
//! # Streaming, which is the opposite arrangement
//!
//! `POST /v1/messages` has no terminal object — `message_stop` carries nothing — so a streamed answer
//! arrives by being assembled from increments. Where the chat surface's driver reads its answer out of
//! one frame at the end, [`Generator::generate_stream`] here holds the half-built answer and reads it
//! with the same mapping a whole call uses once the last frame arrives.

mod config;
mod error;
mod messages;

use async_trait::async_trait;
use reqwest::header::HeaderMap;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::anthropic::config::Resource;
use crate::inference::driver::transport::{
    Client, body_text, body_text_within, header, insert, now, request_id, retry_after_millis,
};
use crate::inference::{
    GenerateResponse, Generator, ModelRef, ModelRequest, Operation, Provider, ProviderOptions,
    Stream, accept,
};

pub use crate::inference::driver::Auth;
pub use config::{Config, Endpoint, Extra};
use error::status_error;
pub(crate) use error::{Detail, refused};
pub use messages::{
    CacheControl, Effort, MessagesOptions, OutputFormat, ServiceTier, Speed, Thinking,
    ThinkingDisplay, ToolChoice,
};

pub use messages::{messages_body_for_bench, messages_parse_for_bench, stream_assembler_for_bench};

/// One host, one credential, and the deadlines between them.
#[derive(Debug, Clone)]
pub struct Anthropic {
    config: Config,
    client: Client,
}

impl Anthropic {
    /// Build one, or refuse the configuration.
    ///
    /// # Errors
    ///
    /// The credential, the base URL, the version header, a header name, or a deadline cannot make a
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

    /// The one operation this host serves, assembled into the door an application calls.
    ///
    /// One operation, so no embedder and no decider: this host has no embeddings endpoint and no
    /// decisions endpoint, and [`Provider`] answering `Unsupported` for them is the honest report
    /// rather than a stub that always refuses.
    #[must_use]
    pub fn provider(&self) -> Provider {
        Provider::new(std::sync::Arc::new(self.clone()))
    }

    /// One `POST /v1/messages`, whole.
    async fn answer(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        let prepared = messages::request::build(model, &request, &self.config, false)?;
        let url = self.config.endpoint.url(Resource::Messages);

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

        if !status.is_success() {
            let mut error = status_error(status.as_u16(), &text);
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
        let mut answer =
            messages::response::parse(&body, self.config.vendor(), &prepared.model, request_id)?;
        // What the request could not carry comes first: it describes the call, not the answer.
        let mut warnings = prepared.warnings;
        warnings.append(&mut answer.warnings);
        answer.warnings = warnings;
        Ok(answer)
    }

    /// One `POST /v1/messages`, incrementally.
    ///
    /// The body is the one a whole call sends, with `stream: true` in it, so the two ask for the same
    /// thing and differ only in how the answer comes back.
    async fn stream(&self, model: &ModelRef, request: ModelRequest) -> Result<Box<dyn Stream>> {
        let prepared = messages::request::build(model, &request, &self.config, true)?;
        let url = self.config.endpoint.url(Resource::Messages);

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
        // Read before the body is: they are gone once the stream is taken, and both of them are facts
        // a caller acts on.
        let request_id = request_id(response.headers());
        let retry_after = header(response.headers(), "retry-after");
        if !status.is_success() {
            let text = body_text_within(response, self.config.timeout).await?;
            let mut error = status_error(status.as_u16(), &text);
            if let Some(delay) = retry_after
                .as_deref()
                .and_then(|value| retry_after_millis(value, now()))
            {
                error = error.retry_after(delay);
            }
            return Err(error);
        }

        let assembler = messages::stream::Assembler::new(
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
    /// Custom headers go first; the credential and `anthropic-version` come after, so a gateway
    /// header cannot replace either. `accept` and `content-type` belong to the request builder and
    /// are dropped from configuration rather than allowed to collide with it.
    fn header_map(&self) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        for (name, value) in &self.config.headers {
            insert(&mut headers, name, value)?;
        }
        headers.remove("accept");
        headers.remove("content-type");
        let (name, value) = self.config.auth.header();
        insert(&mut headers, name, &value)?;
        // Sent on every request rather than only when a caller named a version: without it the host
        // answers 400, so it is part of the wire rather than a knob.
        insert(
            &mut headers,
            "anthropic-version",
            &self.config.extra.api_version,
        )?;
        Ok(headers)
    }
}

#[async_trait]
impl Generator for Anthropic {
    fn accepts(&self) -> &'static [&'static str] {
        ACCEPTS
    }

    fn accepts_for(&self, operation: Operation) -> Option<&'static [&'static str]> {
        (operation == Operation::Chat).then_some(ACCEPTS)
    }

    async fn generate(&self, model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        self.answer(model, request).await
    }

    async fn generate_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<GenerateResponse> {
        if operation != Operation::Chat {
            return Err(Error::unsupported(
                "this driver serves only the chat generation operation",
            )
            .at("operation"));
        }
        crate::inference::provider::operation_output(operation, &request)?;
        accept(&request.options, ACCEPTS)?;
        self.answer(model, request).await
    }

    async fn generate_stream(
        &self,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        self.stream(model, request).await
    }

    async fn generate_stream_for(
        &self,
        operation: Operation,
        model: &ModelRef,
        request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        if operation != Operation::Chat {
            return Err(Error::unsupported(
                "this driver serves only the chat generation operation",
            )
            .at("operation"));
        }
        crate::inference::provider::operation_output(operation, &request)?;
        accept(&request.options, ACCEPTS)?;
        self.stream(model, request).await
    }
}

/// The routes this driver's generator serves.
const ACCEPTS: &[&str] = &[MessagesOptions::ID];

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;
    use crate::inference::{DecisionRequest, EmbedRequest};

    fn model() -> ModelRef {
        ModelRef::new("anthropic/claude-sonnet-4-5").unwrap()
    }

    fn provider() -> Provider {
        let config = Config::new(
            Auth::Header {
                name: "x-api-key".to_owned(),
                value: "sk-ant-1".to_owned(),
            },
            Extra::default(),
        );
        Anthropic::new(config).unwrap().provider()
    }

    #[tokio::test]
    async fn only_chat_is_a_served_generation_operation() {
        let provider = provider();
        assert_eq!(
            provider.accepted_options(Operation::Chat),
            Some(&[MessagesOptions::ID][..])
        );
        for operation in [
            Operation::Transcribe,
            Operation::Speech,
            Operation::Image,
            Operation::Video,
            Operation::Embed,
            Operation::Decide,
        ] {
            assert_eq!(provider.accepted_options(operation), None, "{operation:?}");
        }
        let error = provider
            .generator()
            .unwrap()
            .generate_for(Operation::Transcribe, &model(), ModelRequest::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert_eq!(error.field.as_deref(), Some("operation"));
    }

    #[tokio::test]
    async fn a_stream_refusal_whose_body_stalls_is_bounded_by_the_timeout() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 4096];
            let _ = stream.read(&mut request).await;
            let _ = stream
                .write_all(
                    b"HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: 100\r\nConnection: close\r\n\r\n",
                )
                .await;
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
        });
        let config = Config {
            endpoint: Endpoint::Compatible {
                base_url: format!("http://{address}"),
            },
            auth: Auth::Header {
                name: "x-api-key".to_owned(),
                value: "sk-ant-1".to_owned(),
            },
            timeout: std::time::Duration::from_millis(100),
            ..Config::default()
        };
        let built = Anthropic::new(config).unwrap();
        let request = ModelRequest {
            messages: std::sync::Arc::from([crate::message::Message::user("hi")]),
            ..ModelRequest::default()
        };
        let started = std::time::Instant::now();
        let error = built
            .generate_stream(&model(), request)
            .await
            .err()
            .unwrap();
        assert_eq!(error.kind, ErrorKind::Timeout, "{error}");
        assert_eq!(error.field.as_deref(), Some("body"));
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "the refusal body wait was not bounded by the configured timeout"
        );
        server.abort();
    }

    #[tokio::test]
    async fn this_host_answers_no_embedding_and_no_decision_with_unsupported() {
        // One operation, so the door says what the vendor is rather than a stub pretending to try:
        // a caller routes on the kind, and `Internal` or `Unavailable` would be a lie about this host.
        let provider = provider();
        let error = provider
            .embed(&model(), EmbedRequest::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert!(error.message.contains("embedding"), "{error:?}");

        let error = provider
            .decide(&model(), DecisionRequest::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert!(error.message.contains("judgment"), "{error:?}");
    }
}
