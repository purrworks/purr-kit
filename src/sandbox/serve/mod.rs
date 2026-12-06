//! The server half of a remote boundary: one connection, over a stream the caller accepted.
//!
//! The listener, the accept loop, TLS and shutdown are the caller's, because a library that owned a
//! port would also own a policy about who may connect to it — and `serve` is handed bytes, so a Unix
//! socket's peer credentials are read before this is called, not inside it. What this module answers
//! is HTTP/1.1 on that stream, with the routes [`crate::sandbox::proto`] names.

mod route;
mod state;

#[cfg(test)]
mod tests;

use std::convert::Infallible;
use std::sync::Arc;

use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWrite};

use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::{Backend, Sandbox};

pub use super::proto::Credential;

use state::State;

/// What answers a connection: the sandbox it speaks for, and who may ask.
///
/// One endpoint owns the boundaries and sessions every connection reaches, so a client opens a
/// boundary over one connection and starts a session on the next; the endpoint is the scope a
/// boundary lives in.
pub struct Endpoint<B> {
    state: Arc<State<B>>,
}

impl<B: Backend + 'static> Endpoint<B> {
    /// An endpoint anyone who can reach the stream may use.
    ///
    /// That is the right default for a Unix socket whose file mode already decides who connects, and
    /// the wrong one for a port; [`Endpoint::with_credential`] is the other choice.
    pub fn new(sandbox: Sandbox<B>) -> Self {
        Self::with_credential(sandbox, Credential::None)
    }

    /// An endpoint that answers only a matching credential.
    pub fn with_credential(sandbox: Sandbox<B>, credential: Credential) -> Self {
        Self {
            state: Arc::new(State::new(sandbox, credential)),
        }
    }

    /// Answer one connection until the peer closes it.
    ///
    /// A connection that ends badly is reported as [`ErrorKind::Unavailable`] rather than logged
    /// here: an accept loop is the caller's, and so is the decision that a broken peer is not its
    /// problem.
    pub async fn serve(
        &self,
        io: impl AsyncRead + AsyncWrite + Unpin + Send + 'static,
    ) -> Result<()> {
        let state = Arc::clone(&self.state);
        let service = service_fn(move |request| {
            let state = Arc::clone(&state);
            async move { Ok::<_, Infallible>(route::answer(request, state).await) }
        });
        http1::Builder::new()
            .keep_alive(true)
            .serve_connection(TokioIo::new(io), service)
            .await
            .map_err(|error| {
                Error::new(
                    ErrorKind::Unavailable,
                    format!("the sandbox connection ended with an error: {error}"),
                )
                .at("connection")
            })
    }
}
