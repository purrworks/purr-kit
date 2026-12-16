//! An MCP server, as a [`Source`].
//!
//! The Model Context Protocol is a wire for asking a server what tools it has and for calling one of
//! them. That is the shape [`Source`] already has — a name, and a listing — so a
//! server is a source rather than a second registry: [`Mcp`] lists a server's tools as this crate's
//! tools, and calling one is a `tools/call` on the connection that listed it.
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
//! # Content is mapped, or the call is refused
//!
//! A result's blocks become [`Part`](crate::message::Part)s: text, an image or a recording the server
//! inlined, a resource's text, a blob's bytes, a link's URI. A block this adapter does not map is an
//! error naming it rather than a part quietly skipped, because a dropped block reads to a model as
//! "the tool returned nothing", which is the one answer a call must never invent.
//!
//! # What it does not do
//!
//! No prompts, no resources, no sampling, no roots and no server-initiated requests: a client that
//! answered those would be answering for the application. A tool listed here declares no
//! [capability](super::Capability), and a server's tools therefore run with none — see
//! [`Source::list`] for why that is a boundary rather than an omission.

mod content;
mod error;
#[cfg(test)]
mod tests;
mod tool;
mod transport;

use std::sync::Arc;

use async_trait::async_trait;
use rmcp::RoleClient;
use rmcp::service::Peer;

use crate::error::Result;
use crate::tracing::{Marked, event};

use self::tool::Remote;
use self::transport::{Connection, Streams, Target};
use super::{Source, Tool};

/// An MCP server, reached as a source of tools.
///
/// One connection is kept and answered through by every tool the last listing produced. The state is
/// behind a lock so that the source is `&self` like every other — a refresh reads it, and a registry
/// holds it behind an `Arc` — and so that two listings cannot open two servers at once.
pub struct Mcp {
    name: String,
    state: tokio::sync::Mutex<State>,
}

/// Where the server is, and the one connection it has.
struct State {
    target: Target,
    connection: Option<Connection>,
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
        Self::new(name, Target::Command(Box::new(command)))
    }

    /// A server already reachable over a pair of streams: in-process, or a test.
    ///
    /// The streams are consumed by the first connection and cannot be reopened, so a listing after
    /// that server has gone is an `Err` saying so rather than a second connection. A source that can
    /// come back is one this process starts or reaches over the network.
    #[must_use]
    pub fn stream(
        name: impl Into<String>,
        reader: impl tokio::io::AsyncRead + Send + Unpin + 'static,
        writer: impl tokio::io::AsyncWrite + Send + Unpin + 'static,
    ) -> Self {
        Self::new(name, Target::Streams(Some(Streams::new(reader, writer))))
    }

    /// A server at a Streamable HTTP endpoint.
    ///
    /// The URL is not checked here: whether it is one is a fact the first listing learns from the
    /// client that has to use it, and a constructor that parsed it would be the one `Mcp` that can
    /// fail without anything having been reached.
    #[must_use]
    pub fn http(name: impl Into<String>, url: impl Into<String>) -> Self {
        Self::new(name, Target::Http(url.into()))
    }

    fn new(name: impl Into<String>, target: Target) -> Self {
        Self {
            name: name.into(),
            state: tokio::sync::Mutex::new(State {
                target,
                connection: None,
            }),
        }
    }

    /// The peer of a live connection, connecting if there is none or the last one was lost.
    ///
    /// The lock is held across the handshake, deliberately: two listings asking at once would
    /// otherwise start two servers and keep one, and the second would be the one nothing can reach.
    /// The cost is that a server which hangs while initializing holds the next listing, which is the
    /// wait a caller making the two calls in order would have had anyway.
    async fn peer(&self) -> Result<Peer<RoleClient>> {
        let mut state = self.state.lock().await;
        if let Some(connection) = &state.connection
            && !connection.is_lost()
        {
            return Ok(connection.peer());
        }
        // Taken out before the reconnect and dropped there, which kills the process behind a lost
        // child rather than leaving it running beside its replacement while the handshake waits.
        let lost = state.connection.take();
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
        let connection = state.target.connect(&self.name).await?;
        let peer = connection.peer();
        // A handshake is slow, fallible and paid by whoever waits for it; `list` reports the tools it
        // produced and nothing about what reaching the server cost.
        event!(
            info,
            source = crate::tracing::display(self.name.as_str()),
            transport = state.target.label(),
            millis = marked.millis(),
            "mcp.connected"
        );
        state.connection = Some(connection);
        Ok(peer)
    }
}

#[async_trait]
impl Source for Mcp {
    fn name(&self) -> &str {
        &self.name
    }

    async fn list(&self) -> Result<Vec<Arc<dyn Tool>>> {
        let peer = self.peer().await?;
        let listed = peer
            .list_all_tools()
            .await
            .map_err(|error| error::listing(&self.name, &error))?;
        let mut tools: Vec<Arc<dyn Tool>> = Vec::with_capacity(listed.len());
        for listed in listed {
            tools.push(Arc::new(Remote::new(&peer, listed)?));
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
