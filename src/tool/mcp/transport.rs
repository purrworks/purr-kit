//! Where a server is, and the one connection this source keeps to it.
//!
//! A target is a location rather than a connection: the command has not been spawned, the streams have
//! not been read, the URL has not been dialled. Turning one into the other is [`Target::connect`],
//! which the source calls from its first listing and from every listing after a connection was lost.
//!
//! The three transports differ in one thing only — what a connection is made of — so they differ here
//! rather than in three modules. A child is a process whose two pipes are the wire, a stream pair is a
//! wire somebody else opened and the first connection attempt consumes, and an HTTP endpoint is a
//! session the client keeps for us; all three end as the same client service, and everything above
//! this file treats them the same.

use std::process::Stdio;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use rmcp::model::ProgressNotificationParam;
use rmcp::service::{ClientCacheConfig, NotificationContext, Peer, RunningService};
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::{ClientHandler, RoleClient, ServiceExt};

use super::progress::ProgressHub;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::process::{Child, Command};

use crate::error::{Error, ErrorKind, Result};

use super::error;

/// How long one connect attempt, including its handshake, may take.
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// How long one listing or tool call request may take.
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

/// The bounds one source applies to connecting and to requests.
#[derive(Debug, Clone, Copy)]
pub(super) struct Timeouts {
    /// The connect and handshake bound.
    pub(super) connect: Duration,
    /// The listing and call bound.
    pub(super) request: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            connect: DEFAULT_CONNECT_TIMEOUT,
            request: DEFAULT_REQUEST_TIMEOUT,
        }
    }
}

/// Where the server is.
pub(super) enum Target {
    /// A command this process starts, and starts again after a lost connection.
    Command(Mutex<Box<Command>>),
    /// Two streams, which the first connection attempt consumes.
    Streams(Streams),
    /// A Streamable HTTP endpoint, with an optional caller-owned client.
    Http {
        url: String,
        client: Option<reqwest::Client>,
    },
}

type Reader = Box<dyn AsyncRead + Send + Unpin>;
type Writer = Box<dyn AsyncWrite + Send + Unpin>;

/// The pair of streams a server is already reachable over.
///
/// The pair is consumed by the first connection attempt, even one that is cancelled, times out or
/// fails during the handshake: a framed wire may already have read part of a frame, so putting the
/// same bytes back would splice a second handshake onto the first. A source that must reconnect is
/// one this process starts or reaches over the network, or a new source built from a fresh pair.
pub(super) struct Streams {
    pair: Mutex<Option<(Reader, Writer)>>,
}

impl Streams {
    pub(super) fn new(
        reader: impl AsyncRead + Send + Unpin + 'static,
        writer: impl AsyncWrite + Send + Unpin + 'static,
    ) -> Self {
        Self {
            pair: Mutex::new(Some((Box::new(reader), Box::new(writer)))),
        }
    }

    fn take(&self) -> Result<Option<(Reader, Writer)>> {
        Ok(lock(&self.pair)?.take())
    }
}

/// The client handler for one connection, routing progress notifications to subscribed calls.
///
/// The hub lives with the connection rather than the source so a token cannot leak across a
/// reconnect: a new connection gets a new handler and a new token space.
struct Handler {
    progress: ProgressHub,
}

impl Handler {
    fn new() -> Self {
        Self {
            progress: ProgressHub::new(),
        }
    }

    fn progress(&self) -> ProgressHub {
        self.progress.clone()
    }
}

impl ClientHandler for Handler {
    async fn on_progress(
        &self,
        params: ProgressNotificationParam,
        _context: NotificationContext<RoleClient>,
    ) {
        self.progress.deliver(params).await;
    }
}

/// One live connection: the client service that drives the wire, and the process behind it when there
/// is one.
///
/// The service is a task of its own, so holding it is what keeps the connection open; every tool a
/// listing returns holds a [`Peer`] into it, and dropping the last of those does not end the service.
pub(super) struct Connection {
    service: RunningService<RoleClient, Handler>,
    child: Option<Child>,
}

impl Connection {
    /// A handle into this connection, for one tool to answer through.
    pub(super) fn peer(&self) -> Peer<RoleClient> {
        self.service.peer().clone()
    }

    /// The progress hub for this connection, for a tool call to subscribe to its token.
    pub(super) fn progress(&self) -> ProgressHub {
        self.service.service().progress()
    }

    /// Whether the wire has gone: the service task ends when the transport does, and the peer's
    /// channel closes with it.
    ///
    /// This is what a listing asks before it uses the connection it has. A lost connection is not
    /// reported to the caller — the next listing replaces it — because a source that could reach its
    /// server a moment ago and can reach it again is not something a report should be about.
    pub(super) fn is_lost(&self) -> bool {
        self.service.peer().is_transport_closed()
    }
}

impl Drop for Connection {
    /// Kill the process this connection started.
    ///
    /// A source drops a lost connection before it connects a replacement, and a source being dropped
    /// is a source whose tools are gone; either way the server is no longer answerable through
    /// anything and would be a process nobody can reach. `start_kill` rather than `kill`: a `Drop`
    /// cannot wait, and tokio reaps the child once it exits.
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            let _ = child.start_kill();
        }
    }
}

/// Give `reqwest` the provider this crate links.
///
/// `reqwest` 0.13 has no ring feature: `rustls` there expands to aws-lc-rs, a C and cmake build that
/// every consumer would then need a toolchain for. So this crate enables `rustls-no-provider`, which
/// leaves the provider to whoever links one, links ring itself, and installs it before the client that
/// will use it is built — because `reqwest` reads the **installed** default rather than deriving one
/// from crate features, and a provider that is linked but not installed is a panic on the first
/// handshake.
///
/// The same three lines are in `inference::driver::transport`, and the copy is deliberate: `tool` sits
/// above `inference`, but a driver's transport is not compiled unless a driver feature is on, so a
/// source that shipped alone could not reach it. Each place that builds a client installs the provider
/// itself.
///
/// `install_default` answers `Err` when a provider is already installed, and the answer is ignored: a
/// binary that chose aws-lc, or pinned a provider of its own, keeps it and this call changes nothing.
fn install_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

fn lock<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    mutex.lock().map_err(|_| {
        Error::new(
            ErrorKind::Internal,
            "an internal MCP lock was poisoned by an earlier failure",
        )
        .at("mcp")
    })
}

impl Target {
    /// Which of the three transports this is, for an event that reports a connection.
    pub(super) fn label(&self) -> &'static str {
        match self {
            Self::Command(_) => "child",
            Self::Streams(_) => "streams",
            Self::Http { .. } => "http",
        }
    }

    /// Open a connection, reporting why not if it cannot be opened.
    pub(super) async fn connect(&self, name: &str) -> Result<Connection> {
        match self {
            Self::Command(command) => {
                // The two pipes are the transport, so they are this adapter's to set: a command whose
                // stdout was inherited has no wire to speak on. `kill_on_drop` makes cancelling or
                // timing out the handshake kill the process instead of leaking it.
                let mut child = {
                    let mut command = lock(command)?;
                    command.stdin(Stdio::piped()).stdout(Stdio::piped());
                    command.kill_on_drop(true);
                    command
                        .spawn()
                        .map_err(|error| error::spawn(name, &error))?
                };
                let absent = || {
                    Error::new(
                        ErrorKind::Internal,
                        "a command spawned with piped stdio handed back no pipe",
                    )
                    .at("mcp")
                };
                let stdin = match child.stdin.take() {
                    Some(stdin) => stdin,
                    None => {
                        let _ = child.start_kill();
                        return Err(absent());
                    }
                };
                let stdout = match child.stdout.take() {
                    Some(stdout) => stdout,
                    None => {
                        let _ = child.start_kill();
                        return Err(absent());
                    }
                };
                let service = Handler::new()
                    .serve((stdout, stdin))
                    .await
                    .map_err(|error| {
                        // The handshake failed, so the process is not a server for anything: it is killed
                        // rather than left as a child of a connection that was never made.
                        let _ = child.start_kill();
                        error::connect(name, &error)
                    })?;
                Ok(finish(service, Some(child)).await)
            }
            Self::Streams(streams) => {
                let Some((reader, writer)) = streams.take()? else {
                    return Err(Error::new(
                        ErrorKind::Unavailable,
                        format!(
                            "{name} was built from a pair of streams, which its first connection \
                             attempt consumed: a stream source cannot be reconnected"
                        ),
                    )
                    .at("mcp"));
                };
                let service = Handler::new()
                    .serve((reader, writer))
                    .await
                    .map_err(|error| error::connect(name, &error))?;
                Ok(finish(service, None).await)
            }
            Self::Http { url, client } => {
                let config = StreamableHttpClientTransportConfig::with_uri(url.clone())
                    .reinit_on_expired_session(false);
                let transport = match client {
                    Some(client) => {
                        StreamableHttpClientTransport::with_client(client.clone(), config)
                    }
                    None => {
                        install_provider();
                        StreamableHttpClientTransport::from_config(config)
                    }
                };
                let service = Handler::new()
                    .serve(transport)
                    .await
                    .map_err(|error| error::connect(name, &error))?;
                Ok(finish(service, None).await)
            }
        }
    }
}

/// Finish one connection: this source asks the server each time, so rmcp's response cache is off.
async fn finish(service: RunningService<RoleClient, Handler>, child: Option<Child>) -> Connection {
    service
        .peer()
        .set_response_cache_config(ClientCacheConfig::disabled())
        .await;
    Connection { service, child }
}
