//! One request shape and one failure mapping, so no two calls answer a bad status differently.

use std::time::Duration;

use reqwest::{Client, RequestBuilder, Response, Url};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::proto::{
    BoundaryAnswer, BoundaryRequest, CapabilityReport, Credential, Failure, MAX_ENCODED_BYTES,
    OutputPage, PROTOCOL_HEADER, PROTOCOL_VERSION, SessionAnswer, SessionRequest, SessionState,
};

/// The most one answer may carry, shared with the encoder so the two halves cannot disagree.
///
/// [`Response::bytes`] reads whatever the endpoint sends, and a page is bounded when it is encoded,
/// so a body past this size is either a bug on the far side or a socket someone is filling.
const ANSWER_LIMIT: usize = MAX_ENCODED_BYTES;

/// The connection to one endpoint, with the credential every request carries.
///
/// The base URL always ends in a slash, so a target under a path prefix keeps the prefix when a route
/// is joined onto it.
pub(super) struct Wire {
    client: Client,
    base: Url,
    credential: Credential,
    /// The bound put on ordinary requests, or `None` when the client's own timeout is the caller's
    /// choice. An output read ignores it because it long-polls like a local `Session::read`.
    timeout: Option<Duration>,
}

impl Wire {
    pub(super) fn new(
        client: Client,
        base: Url,
        credential: Credential,
        timeout: Option<Duration>,
    ) -> Self {
        Self {
            client,
            base,
            credential,
            timeout,
        }
    }

    pub(super) async fn capabilities(&self) -> Result<CapabilityReport> {
        let request = self.request(reqwest::Method::GET, "v1/capabilities")?;
        self.decode(self.send(request, true).await?).await
    }

    pub(super) async fn open(&self, request: &BoundaryRequest) -> Result<String> {
        let builder = self.json(reqwest::Method::POST, "v1/boundaries", request)?;
        let answer: BoundaryAnswer = self.decode(self.send(builder, true).await?).await?;
        Ok(answer.id)
    }

    pub(super) async fn close_boundary(&self, id: &str) -> Result<()> {
        let path = format!("v1/boundaries/{id}");
        let request = self.request(reqwest::Method::DELETE, &path)?;
        self.empty(self.send(request, true).await?).await
    }

    pub(super) async fn start(
        &self,
        boundary: &str,
        request: &SessionRequest,
    ) -> Result<SessionAnswer> {
        let path = format!("v1/boundaries/{boundary}/sessions");
        let builder = self.json(reqwest::Method::POST, &path, request)?;
        self.decode(self.send(builder, true).await?).await
    }

    pub(super) async fn state(&self, boundary: &str, id: &str) -> Result<SessionState> {
        let path = format!("v1/boundaries/{boundary}/sessions/{id}");
        let request = self.request(reqwest::Method::GET, &path)?;
        self.decode(self.send(request, true).await?).await
    }

    pub(super) async fn output(
        &self,
        boundary: &str,
        id: &str,
        after: u64,
        max: usize,
    ) -> Result<OutputPage> {
        let path = format!("v1/boundaries/{boundary}/sessions/{id}/output?after={after}&max={max}");
        let request = self.request(reqwest::Method::GET, &path)?;
        // An output read waits for output or the session's end on the server, just as a local
        // `Session::read` does, so no request deadline is placed on it.
        self.decode(self.send(request, false).await?).await
    }

    pub(super) async fn write(&self, boundary: &str, id: &str, bytes: &[u8]) -> Result<()> {
        let path = format!("v1/boundaries/{boundary}/sessions/{id}/input");
        let request = self
            .request(reqwest::Method::POST, &path)?
            .body(bytes.to_vec());
        self.empty(self.send(request, true).await?).await
    }

    pub(super) async fn close_input(&self, boundary: &str, id: &str) -> Result<()> {
        let path = format!("v1/boundaries/{boundary}/sessions/{id}/input/close");
        let request = self.request(reqwest::Method::POST, &path)?;
        self.empty(self.send(request, true).await?).await
    }

    pub(super) async fn terminate(&self, boundary: &str, id: &str) -> Result<()> {
        let path = format!("v1/boundaries/{boundary}/sessions/{id}/terminate");
        let request = self.request(reqwest::Method::POST, &path)?;
        self.empty(self.send(request, true).await?).await
    }

    pub(super) async fn close_session(&self, boundary: &str, id: &str) -> Result<()> {
        let path = format!("v1/boundaries/{boundary}/sessions/{id}");
        let request = self.request(reqwest::Method::DELETE, &path)?;
        self.empty(self.send(request, true).await?).await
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

    async fn send(&self, builder: RequestBuilder, bounded: bool) -> Result<Response> {
        let builder = match (bounded, self.timeout) {
            (true, Some(timeout)) => builder.timeout(timeout),
            _ => builder,
        };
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
        let bytes = body(response).await?;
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
        let body = body(response).await.unwrap_or_default();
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

/// The bytes of an answer, refused once they pass what one answer may carry.
///
/// Read chunk by chunk rather than with `Response::bytes`, because the bound has to hold for a body
/// that declares no length: a page is bounded when it is encoded, so no answer needs more than this,
/// and a caller that trusted the endpoint's `Content-Length` would be trusting the endpoint.
async fn body(mut response: Response) -> Result<Vec<u8>> {
    let mut held = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        let kind = if error.is_timeout() {
            ErrorKind::Timeout
        } else {
            ErrorKind::Unavailable
        };
        Error::new(
            kind,
            format!("the answer to a request ended before it was read: {error}"),
        )
        .at("endpoint")
    })? {
        if held.len() + chunk.len() > ANSWER_LIMIT {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "the endpoint answered with more than the {ANSWER_LIMIT} bytes one answer may carry"
                ),
            )
            .at("body"));
        }
        held.extend_from_slice(&chunk);
    }
    Ok(held)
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
///
/// Not the inverse of the endpoint's `status_for` for every kind: a status carries the class a caller
/// branches on, not the variant — `Cancelled` and `Invalid` share `400`, `UnknownModel` shares `404`
/// with `NotFound`, `Unsupported` shares `422` with `Unusable`, and `Truncated` shares `502` with a
/// gateway's own failures. A failure that has a body is read from its `kind` for that reason, and this
/// is the fallback for one that does not.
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

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    fn client() -> Client {
        super::super::install_provider();
        Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn an_output_read_is_not_cut_off_by_the_request_timeout() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            tokio::time::sleep(Duration::from_millis(150)).await;
            let body = r#"{"next_seq":1}"#;
            let answer = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n{PROTOCOL_HEADER}: {PROTOCOL_VERSION}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(answer.as_bytes()).await;
        });
        let base = Url::parse(&format!("http://{address}/")).unwrap();
        let wire = Wire::new(
            client(),
            base,
            Credential::None,
            Some(Duration::from_millis(40)),
        );
        let page = wire.output("build", "sess", 0, 1024).await.unwrap();
        assert_eq!(page.next_seq, 1);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn an_ordinary_request_is_cut_off_by_the_request_timeout() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            std::future::pending::<()>().await;
        });
        let base = Url::parse(&format!("http://{address}/")).unwrap();
        let wire = Wire::new(
            client(),
            base,
            Credential::None,
            Some(Duration::from_millis(50)),
        );
        let error = wire.state("build", "sess").await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Timeout);
        server.abort();
    }

    #[tokio::test]
    async fn a_stalled_answer_body_is_a_timeout() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            let head = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n{PROTOCOL_HEADER}: {PROTOCOL_VERSION}\r\ncontent-length: 10\r\nconnection: close\r\n\r\n"
            );
            let _ = stream.write_all(head.as_bytes()).await;
            tokio::time::sleep(Duration::from_millis(200)).await;
        });
        let base = Url::parse(&format!("http://{address}/")).unwrap();
        let wire = Wire::new(
            client(),
            base,
            Credential::None,
            Some(Duration::from_millis(50)),
        );
        let error = wire.capabilities().await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Timeout, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("endpoint"));
        server.abort();
    }

    #[tokio::test]
    async fn a_truncated_answer_body_is_unavailable() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            let head = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n{PROTOCOL_HEADER}: {PROTOCOL_VERSION}\r\ncontent-length: 10\r\nconnection: close\r\n\r\n"
            );
            let _ = stream.write_all(head.as_bytes()).await;
            let _ = stream.write_all(b"abc").await;
        });
        let base = Url::parse(&format!("http://{address}/")).unwrap();
        let wire = Wire::new(
            client(),
            base,
            Credential::None,
            Some(Duration::from_secs(5)),
        );
        let error = wire.capabilities().await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unavailable, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("endpoint"));
        server.await.unwrap();
    }
}
