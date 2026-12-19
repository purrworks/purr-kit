//! An MCP server, as a [`Source`].
//!
//! The Model Context Protocol is a wire for asking a server what tools it has and for calling one of
//! them. That is the shape [`Source`] already has — a name, and a listing — so a
//! server is a source rather than a second registry: [`Mcp`] lists a server's tools as this crate's
//! tools, and calling one is a `tools/call` on the connection that listed it. [`Mcp::http_with_client`]
//! accepts a caller-owned `reqwest::Client` for authenticated headers, custom TLS roots, proxies and
//! redirect policy without making this source a second HTTP configuration surface.
//!
//! A source is a tool's *provenance*, not its transport, and this is the one implementation the crate
//! ships, behind the `mcp` feature. All three transports are that one feature, because a feature here
//! is a capability and not a wire: [`Mcp::child`] starts a server, [`Mcp::stream`] drives one over a pair
//! of streams this crate did not open, and [`Mcp::http`] reaches one at a Streamable HTTP endpoint.
//!
//! # Construction connects to nothing
//!
//! [`Mcp::child`], [`Mcp::stream`] and [`Mcp::http`] record where the server is and return. The first
//! [`list`](super::Source::list) connects, and no other operation does — the same rule
//! [`Registry::add_source`](super::Registry::add_source) keeps, because a connection is slow,
//! fallible, and belongs to a caller that is ready for it. It is also what lets a report name the
//! source before anything has been reached: [`Source::name`] is the name given
//! here, never one read out of an `initialize` handshake.
//!
//! # A listing reconnects; a call does not
//!
//! A connection that has been lost is replaced by the next [`list`](super::Source::list), which is
//! the one operation that asks for the catalogue again and can therefore afford to wait for a
//! handshake. A [`Tool::execute`] never reconnects and never retries: a tool
//! call may mutate state, so whether to repeat one is the caller's decision rather than a transport's.
//! A tool is bound to the connection that listed it, so a call through a connection that has since
//! died is an `Err` — which a dispatcher turns into a [`ToolResult`](crate::message::ToolResult) the
//! model reads as a failure — and the next refresh is what puts fresh tools in front of it.
//!
//! # Bounds and one connection
//!
//! Connecting and each request are bounded by timeouts — 30 seconds for a connect and handshake and
//! 60 seconds for a listing or call unless [`Mcp::with_connect_timeout`] or
//! [`Mcp::with_request_timeout`] changes them — so a server that never answers is a
//! [`Timeout`](crate::ErrorKind::Timeout) rather than a refresh that hangs forever. Cancellation is
//! best-effort: dropping a timed-out request stops this client waiting and sends the protocol's
//! cancellation where it can, but a call the server already received may still execute, and the
//! source never replays a call. The state lock is only held for quick reads and swaps, never across
//! a handshake or a request, and a second caller waits behind the same bounded connect attempt. The
//! HTTP transport does not replay an expired session automatically: a call fails, a listing drops
//! the old connection for the next refresh to replace, and each listing asks the server again rather
//! than serving a cached response.
//!
//! A source built from a pair of streams cannot reconnect: its first connection attempt consumes the
//! pair even when it is cancelled or fails, because a framed wire may already have read part of a
//! frame. A source that must come back is one this process starts or reaches over the network, or a
//! new source built from a fresh pair of streams.
//!
//! # Content is mapped, or the call is refused
//!
//! A result's blocks become [`Part`](crate::message::Part)s: text, an image or a recording the server
//! inlined, a resource's text, a blob's bytes, a link's URI. A block this adapter does not map is an
//! error naming it rather than a part quietly skipped, because a dropped block reads to a model as
//! "the tool returned nothing", which is the one answer a call must never invent.
//!
//! # Progress is opt-in
//!
//! A call whose binding carries a progress sink subscribes to the connection's `notifications/progress`
//! notifications for the request's progress token while `tools/call` runs, and emits each one as a
//! [`Part::Data`](crate::message::Part::Data) with `application/json` and keys `progress`, plus
//! `total` and `message` when the server sent them. Early notifications are kept in a bounded queue
//! until the call subscribes, and a bounded post-response drain lets notifications already spawned by
//! the service arrive before the token is dropped; progress remains observational and best-effort
//! (concurrent handler tasks may reorder it on a multi-thread runtime, and excess beyond the bounds
//! is dropped rather than held without limit). Progress never enters the returned content, and a
//! call without a sink sends the request without subscribing and discards any notifications. Each
//! connection keeps its own progress hub so tokens from a previous connection cannot reach a new one.
//!
//! # What it does not do
//!
//! No prompts, no resources, no sampling, no roots and no server-initiated requests: a client that
//! answered those would be answering for the application. A tool listed here declares no
//! [capability](super::Capability), and a server's tools therefore run with none — see
//! [`Source::list`] for why that is a boundary rather than an omission.

mod content;
mod error;
mod progress;
#[cfg(test)]
mod tests;
mod tool;
mod transport;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use rmcp::RoleClient;
use rmcp::service::Peer;

use crate::error::Result;
use crate::tracing::{Marked, event};

use self::progress::ProgressHub;
use self::tool::Remote;
use self::transport::{Connection, Streams, Target, Timeouts};
use super::{Source, Tool};

/// An MCP server, reached as a source of tools.
///
/// One connection is kept and answered through by every tool the last listing produced. The state is
/// behind a lock so that the source is `&self` like every other — a refresh reads it, and a registry
/// holds it behind an `Arc`. The lock is never held across a handshake or request, and connection
/// attempts are serialized separately and bounded.
pub struct Mcp {
    name: String,
    target: Arc<Target>,
    state: tokio::sync::Mutex<State>,
    connect: tokio::sync::Mutex<()>,
    timeouts: Timeouts,
    next_id: AtomicU64,
}

/// Where the server is, and the one connection it has.
struct State {
    /// The connection and the generation that built it, so a stale session can retire only itself.
    connection: Option<(u64, Connection)>,
}

impl Mcp {
    /// A server this process starts.
    ///
    /// The command's `stdin` and `stdout` are set to piped when the first listing spawns it, because
    /// those two pipes are the transport; everything else about the command is the caller's. The
    /// process is killed when this source replaces the connection and when it is dropped, so a server
    /// does not outlive the tools it answers for. Its `stderr` is left as the command sets it, which
    /// is inherited from this process unless the caller pipes it.
    #[must_use]
    pub fn child(name: impl Into<String>, command: tokio::process::Command) -> Self {
        Self::new(
            name,
            Target::Command(std::sync::Mutex::new(Box::new(command))),
        )
    }

    /// A server already reachable over a pair of streams: in-process, or a test.
    ///
    /// The pair is consumed by the first connection attempt and cannot be reopened, so a listing
    /// after that attempt — whether it connected, failed, timed out or was cancelled — is an `Err`
    /// saying so rather than a second connection. Reusing the streams would splice a second
    /// handshake onto bytes the first attempt already read. A source that can come back is one this
    /// process starts or reaches over the network, or a new source built from a fresh pair.
    #[must_use]
    pub fn stream(
        name: impl Into<String>,
        reader: impl tokio::io::AsyncRead + Send + Unpin + 'static,
        writer: impl tokio::io::AsyncWrite + Send + Unpin + 'static,
    ) -> Self {
        Self::new(name, Target::Streams(Streams::new(reader, writer)))
    }

    /// A server at a Streamable HTTP endpoint.
    ///
    /// The URL is not checked here: whether it is one is a fact the first listing learns from the
    /// client that has to use it, and a constructor that parsed it would be the one `Mcp` that can
    /// fail without anything having been reached.
    #[must_use]
    pub fn http(name: impl Into<String>, url: impl Into<String>) -> Self {
        Self::new(
            name,
            Target::Http {
                url: url.into(),
                client: None,
            },
        )
    }

    /// A Streamable HTTP endpoint reached through a caller-owned HTTP client.
    ///
    /// Default headers on `client` can carry a bearer token or other authentication; its TLS roots,
    /// proxy and redirect policy are likewise the caller's. A client built for `rustls-no-provider`
    /// must have a rustls `CryptoProvider` installed before its first TLS handshake; the application
    /// owns that provider choice for a caller-built client. The source still owns connect and request
    /// timeouts, reconnects and session-expiry behavior. Construction connects nothing, and neither
    /// the client nor its configuration appears in this source's `Debug` form.
    #[must_use]
    pub fn http_with_client(
        name: impl Into<String>,
        url: impl Into<String>,
        client: reqwest::Client,
    ) -> Self {
        Self::new(
            name,
            Target::Http {
                url: url.into(),
                client: Some(client),
            },
        )
    }

    /// Bound one connect attempt, including its handshake.
    ///
    /// The default is 30 seconds. Dropping a timed-out attempt cancels this client's wait and sends
    /// the protocol's cancellation where it can, but cancellation is best-effort: a server that
    /// already started the handshake may still finish it.
    #[must_use]
    pub fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.timeouts.connect = timeout;
        self
    }

    /// Bound one listing or tool call request.
    ///
    /// The default is 60 seconds. A timed-out request is dropped and cancellation is sent
    /// best-effort; the server may still execute a tool call that already reached it, and this
    /// source never replays one.
    #[must_use]
    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.timeouts.request = timeout;
        self
    }

    fn new(name: impl Into<String>, target: Target) -> Self {
        Self {
            name: name.into(),
            target: Arc::new(target),
            state: tokio::sync::Mutex::new(State { connection: None }),
            connect: tokio::sync::Mutex::new(()),
            timeouts: Timeouts::default(),
            next_id: AtomicU64::new(0),
        }
    }

    /// A live peer, its progress hub and its connection generation, if one is already
    /// connected.
    async fn live_peer(&self) -> Option<(Peer<RoleClient>, ProgressHub, u64)> {
        let state = self.state.lock().await;
        let (id, connection) = state.connection.as_ref()?;
        (!connection.is_lost()).then(|| (connection.peer(), connection.progress(), *id))
    }

    /// The peer and progress hub of a live connection, connecting if there is none or the last
    /// one was lost.
    ///
    /// The state lock is not held across the handshake: another operation reads a snapshot instead of
    /// waiting on the network. A separate gate serializes connection attempts so two listings do not
    /// start two servers; that wait and the handshake are both bounded by `timeouts.connect`.
    async fn peer(&self) -> Result<(Peer<RoleClient>, ProgressHub, u64)> {
        if let Some(live) = self.live_peer().await {
            return Ok(live);
        }
        let _gate = tokio::time::timeout(self.timeouts.connect, self.connect.lock())
            .await
            .map_err(|_| error::connect_timeout(&self.name, self.timeouts.connect))?;
        if let Some(live) = self.live_peer().await {
            return Ok(live);
        }
        // Taken out before the reconnect and dropped there, which kills the process behind a lost
        // child rather than leaving it running beside its replacement while the handshake waits.
        let lost = self.state.lock().await.connection.take();
        // The invisible half: a connection that is replaced and works leaves nothing in any return
        // value, so an operator watching a source flap between "fine" and "fine" would never see it.
        if lost.is_some() {
            event!(
                warn,
                source = crate::tracing::display(self.name.as_str()),
                kind = "transport closed",
                "mcp.reconnecting"
            );
        }
        drop(lost);
        let marked = Marked::now();
        let connection =
            tokio::time::timeout(self.timeouts.connect, self.target.connect(&self.name))
                .await
                .map_err(|_| error::connect_timeout(&self.name, self.timeouts.connect))??;
        let peer = connection.peer();
        let progress = connection.progress();
        // A handshake is slow, fallible and paid by whoever waits for it; `list` reports the tools it
        // produced and nothing about what reaching the server cost.
        event!(
            info,
            source = crate::tracing::display(self.name.as_str()),
            transport = self.target.label(),
            millis = marked.millis(),
            "mcp.connected"
        );
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        self.state.lock().await.connection = Some((id, connection));
        Ok((peer, progress, id))
    }

    /// Drop one generation's connection, leaving a newer one alone.
    async fn retire(&self, id: u64) {
        let mut state = self.state.lock().await;
        let retired = match state.connection.take() {
            Some((current, connection)) if current == id => Some(connection),
            Some((current, connection)) => {
                state.connection = Some((current, connection));
                None
            }
            None => None,
        };
        drop(state);
        drop(retired);
    }
}

#[async_trait]
impl Source for Mcp {
    fn name(&self) -> &str {
        &self.name
    }

    async fn list(&self) -> Result<Vec<Arc<dyn Tool>>> {
        let (peer, progress, id) = self.peer().await?;
        // rmcp's high-level list helper takes no per-request timeout option; dropping its future
        // sends the protocol's cancellation, so the bound wraps the whole listing here.
        let listed = match tokio::time::timeout(self.timeouts.request, peer.list_all_tools()).await
        {
            Ok(Ok(listed)) => listed,
            Ok(Err(error)) => {
                if error::loses_connection(&error) {
                    self.retire(id).await;
                }
                return Err(error::listing(&self.name, &error));
            }
            Err(_) => return Err(error::listing_timeout(&self.name, self.timeouts.request)),
        };
        let mut tools: Vec<Arc<dyn Tool>> = Vec::with_capacity(listed.len());
        for listed in listed {
            tools.push(Arc::new(Remote::new(
                &peer,
                &progress,
                listed,
                self.timeouts.request,
            )?));
        }
        Ok(tools)
    }
}

impl std::fmt::Debug for Mcp {
    /// The source's name, never the connection or the target's address: a `Debug` line is what a log
    /// keeps, and neither a peer's channel nor a URL that may carry a token is something to print.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Mcp")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}
