//! The server half of a remote boundary: one connection, over a stream the caller accepted.
//!
//! The listener, the accept loop, TLS and shutdown are the caller's, because a library that owned a
//! port would also own a policy about who may connect to it. The caller also knows who it accepted —
//! from a Unix socket's peer credentials, from a gateway that has already authenticated the request,
//! or because the stream only ever serves one caller — and says so by handing
//! [`Endpoint::serve_as`] an [`Identity`]. What this module answers is HTTP/1.1 on that stream, with
//! the routes [`crate::sandbox::proto`] names, and one identity cannot reach the boundaries another
//! opened.

mod identity;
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
pub use identity::Identity;

use state::State;

/// What answers a connection: the sandbox it speaks for, and who is asking.
///
/// One endpoint owns the boundaries and sessions every connection reaches, so a client opens a
/// boundary over one connection and starts a session on the next; the endpoint is the scope a
/// boundary lives in — it outlives the connection that opened it, but not an endpoint restart — and
/// the [`Identity`] it was served as is the scope that may reach it.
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

    /// Answer one connection until the peer closes it, as [`Identity::Anonymous`].
    ///
    /// This is the one-tenant deployment: an endpoint behind a socket whose file mode decides who
    /// connects does not need another name. [`Endpoint::serve_as`] is the other choice.
    pub async fn serve(
        &self,
        io: impl AsyncRead + AsyncWrite + Unpin + Send + 'static,
    ) -> Result<()> {
        self.serve_as(io, Identity::Anonymous).await
    }

    /// Answer one connection until the peer closes it, for the identity the caller accepted.
    ///
    /// Every boundary and session reached over this connection belongs to `identity`; a different
    /// identity naming one is refused rather than answered. A connection that ends badly is reported
    /// as [`ErrorKind::Unavailable`] rather than logged here: an accept loop is the caller's, and so
    /// is the decision that a broken peer is not its problem.
    pub async fn serve_as(
        &self,
        io: impl AsyncRead + AsyncWrite + Unpin + Send + 'static,
        identity: Identity,
    ) -> Result<()> {
        let state = Arc::clone(&self.state);
        let service = service_fn(move |request| {
            let state = Arc::clone(&state);
            let identity = identity.clone();
            async move { Ok::<_, Infallible>(route::answer(request, state, identity).await) }
        });
        http1::Builder::new()
            .keep_alive(true)
            // A caller that finishes its request and shuts its write side is still owed an answer;
            // without this, hyper reads the EOF as the end of the connection and drops the response,
            // which a client sees as a connection closed with nothing in it.
            .half_close(true)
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
