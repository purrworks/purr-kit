//! One request shape and one failure mapping, so no two calls answer a bad status differently.

use reqwest::{Client, RequestBuilder, Response, Url};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::proto::{
    BoundaryAnswer, BoundaryRequest, CapabilityReport, Credential, Failure, OutputPage,
    PROTOCOL_HEADER, PROTOCOL_VERSION, SessionAnswer, SessionRequest, SessionState,
};

/// The connection to one endpoint, with the credential every request carries.
///
/// The base URL always ends in a slash, so a target under a path prefix keeps the prefix when a route
/// is joined onto it.
pub(super) struct Wire {
    client: Client,
    base: Url,
    credential: Credential,
}

impl Wire {
    pub(super) fn new(client: Client, base: Url, credential: Credential) -> Self {
        Self {
            client,
            base,
            credential,
        }
    }

    pub(super) async fn capabilities(&self) -> Result<CapabilityReport> {
        let request = self.request(reqwest::Method::GET, "v1/capabilities")?;
        self.decode(self.send(request).await?).await
    }

    pub(super) async fn open(&self, request: &BoundaryRequest) -> Result<String> {
        let builder = self.json(reqwest::Method::POST, "v1/boundaries", request)?;
        let answer: BoundaryAnswer = self.decode(self.send(builder).await?).await?;
        Ok(answer.id)
    }

    pub(super) async fn close_boundary(&self, id: &str) -> Result<()> {
        let path = format!("v1/boundaries/{id}");
        let request = self.request(reqwest::Method::DELETE, &path)?;
        self.empty(self.send(request).await?).await
    }

    pub(super) async fn start(&self, request: &SessionRequest) -> Result<SessionAnswer> {
        let builder = self.json(reqwest::Method::POST, "v1/sessions", request)?;
        self.decode(self.send(builder).await?).await
    }

    pub(super) async fn state(&self, id: &str) -> Result<SessionState> {
        let path = format!("v1/sessions/{id}");
        let request = self.request(reqwest::Method::GET, &path)?;
        self.decode(self.send(request).await?).await
    }

    pub(super) async fn output(&self, id: &str, after: u64, max: usize) -> Result<OutputPage> {
        let path = format!("v1/sessions/{id}/output?after={after}&max={max}");
        let request = self.request(reqwest::Method::GET, &path)?;
        self.decode(self.send(request).await?).await
    }

    pub(super) async fn write(&self, id: &str, bytes: &[u8]) -> Result<()> {
        let path = format!("v1/sessions/{id}/input");
        let request = self
            .request(reqwest::Method::POST, &path)?
            .body(bytes.to_vec());
        self.empty(self.send(request).await?).await
    }

    pub(super) async fn close_input(&self, id: &str) -> Result<()> {
        let path = format!("v1/sessions/{id}/input/close");
        let request = self.request(reqwest::Method::POST, &path)?;
        self.empty(self.send(request).await?).await
    }

    pub(super) async fn terminate(&self, id: &str) -> Result<()> {
        let path = format!("v1/sessions/{id}/terminate");
        let request = self.request(reqwest::Method::POST, &path)?;
        self.empty(self.send(request).await?).await
    }

    pub(super) async fn close_session(&self, id: &str) -> Result<()> {
        let path = format!("v1/sessions/{id}");
        let request = self.request(reqwest::Method::DELETE, &path)?;
        self.empty(self.send(request).await?).await
    }

    /// One request carrying the protocol and the credential, so a route cannot forget either.
    fn request(&self, method: reqwest::Method, path: &str) -> Result<RequestBuilder> {
        let url = self.base.join(path).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("the sandbox endpoint cannot be joined with {path:?}: {error}"),
            )
            .at("target")
        })?;
        let builder = self
            .client
            .request(method, url)
            .header(PROTOCOL_HEADER, PROTOCOL_VERSION.to_string());
        Ok(match &self.credential {
            Credential::None => builder,
            Credential::Bearer(token) => builder.bearer_auth(token),
        })
    }

    fn json<T: Serialize>(
        &self,
        method: reqwest::Method,
        path: &str,
        body: &T,
    ) -> Result<RequestBuilder> {
        Ok(self.request(method, path)?.json(body))
    }

    async fn send(&self, builder: RequestBuilder) -> Result<Response> {
        builder.send().await.map_err(|error| {
            let kind = if error.is_timeout() {
                ErrorKind::Timeout
            } else {
                ErrorKind::Unavailable
            };
            Error::new(
                kind,
                format!("the sandbox endpoint did not answer: {error}"),
            )
            .at("endpoint")
        })
    }

    async fn decode<T: DeserializeOwned>(&self, response: Response) -> Result<T> {
        let response = self.check(response).await?;
        let status = response.status();
        let bytes = response.bytes().await.map_err(|error| {
            Error::new(
                ErrorKind::Unavailable,
                format!("the answer to a request ended before it was read: {error}"),
            )
            .at("endpoint")
        })?;
        serde_json::from_slice(&bytes).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!(
                    "the endpoint answered {status} with a body this client cannot read: {error}"
                ),
            )
            .at("body")
        })
    }

    async fn empty(&self, response: Response) -> Result<()> {
        self.check(response).await.map(|_| ())
    }

    /// The response when it says success, and the failure it carries when it does not.
    async fn check(&self, response: Response) -> Result<Response> {
        if response.status().is_success() {
            return agreed(response);
        }
        let status = response.status();
        let body = response.bytes().await.unwrap_or_default();
        if let Ok(failure) = serde_json::from_slice::<Failure>(&body) {
            return Err(failure.into_error());
        }
        // A server that names no reason is still a failure of the class its status names; a 5xx names
        // no class the client can act on, so it is reported as the server's own fault.
        let kind = if status.is_server_error() {
            ErrorKind::Internal
        } else {
            kind_for_status(status)
        };
        Err(Error::new(
            kind,
            format!("the endpoint answered {status} without a reason"),
        )
        .at("status"))
    }
}

/// A success answer must name the version this client reads it with.
///
/// `connect` pins the version once, but a connection outlives that answer: an endpoint replaced behind
/// the same address, or a stream spliced in front of it, answers later requests with whatever
/// vocabulary it likes. A body decoded by the wrong rules is the failure mode this refuses.
fn agreed(response: Response) -> Result<Response> {
    let spoken = response
        .headers()
        .get(PROTOCOL_HEADER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u32>().ok());
    match spoken {
        Some(version) if version == PROTOCOL_VERSION => Ok(response),
        Some(version) => Err(Error::new(
            ErrorKind::Unusable,
            format!(
                "the endpoint answered in sandbox protocol {version} and this client speaks {PROTOCOL_VERSION}"
            ),
        )
        .at("protocol")),
        None => Err(Error::new(
            ErrorKind::Unusable,
            "the endpoint answered without naming a sandbox protocol".to_owned(),
        )
        .at("protocol")),
    }
}

/// What a bodyless failure of this status means, in the crate's vocabulary.
fn kind_for_status(status: reqwest::StatusCode) -> ErrorKind {
    match status.as_u16() {
        400 => ErrorKind::Invalid,
        401 | 403 => ErrorKind::Denied,
        404 => ErrorKind::NotFound,
        409 => ErrorKind::Conflict,
        429 => ErrorKind::Budget,
        503 => ErrorKind::Unavailable,
        504 => ErrorKind::Timeout,
        500..=599 => ErrorKind::Internal,
        _ => ErrorKind::Unusable,
    }
}
