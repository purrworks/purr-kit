//! Where a server is, and the one connection this source keeps to it.
//!
//! A target is a location rather than a connection: the command has not been spawned, the streams have
//! not been read, the URL has not been dialled. Turning one into the other is [`Target::connect`],
//! which the source calls from its first listing and from every listing after a connection was lost.
//!
//! The three transports differ in one thing only — what a connection is made of — so they differ here
//! rather than in three modules. A child is a process whose two pipes are the wire, a stream pair is a
//! wire somebody else opened, and an HTTP endpoint is a session the client keeps for us; all three end
//! as the same client service, and everything above this file treats them the same.

use std::process::Stdio;

use rmcp::RoleClient;
use rmcp::ServiceExt;
use rmcp::service::{Peer, RunningService};
use rmcp::transport::StreamableHttpClientTransport;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::process::{Child, Command};

use crate::error::{Error, ErrorKind, Result};

use super::error;

/// Where the server is.
pub(super) enum Target {
    /// A command this process starts, and starts again after a lost connection.
    Command(Box<Command>),
    /// Two streams, which one connection consumes.
    Streams(Option<Streams>),
    /// A Streamable HTTP endpoint.
    Http(String),
}

/// The pair of streams a server is already reachable over.
pub(super) struct Streams {
    reader: Box<dyn AsyncRead + Send + Unpin>,
    writer: Box<dyn AsyncWrite + Send + Unpin>,
}

impl Streams {
    pub(super) fn new(
        reader: impl AsyncRead + Send + Unpin + 'static,
        writer: impl AsyncWrite + Send + Unpin + 'static,
    ) -> Self {
        Self {
            reader: Box::new(reader),
            writer: Box::new(writer),
        }
    }
}

/// One live connection: the client service that drives the wire, and the process behind it when there
/// is one.
///
/// The service is a task of its own, so holding it is what keeps the connection open; every tool a
/// listing returns holds a [`Peer`] into it, and dropping the last of those does not end the service.
pub(super) struct Connection {
    service: RunningService<RoleClient, ()>,
    child: Option<Child>,
}

impl Connection {
    /// A handle into this connection, for one tool to answer through.
    pub(super) fn peer(&self) -> Peer<RoleClient> {
        self.service.peer().clone()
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
    /// A source that replaced its connection has already spawned the replacement, and a source being
    /// dropped is a source whose tools are gone; either way the server is no longer answerable through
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

impl Target {
    /// Which of the three transports this is, for an event that reports a connection.
    pub(super) fn label(&self) -> &'static str {
        match self {
            Self::Command(_) => "child",
            Self::Streams(_) => "streams",
            Self::Http(_) => "http",
        }
    }

    /// Open a connection, reporting why not if it cannot be opened.
    pub(super) async fn connect(&mut self, name: &str) -> Result<Connection> {
        match self {
            Self::Command(command) => {
                // The two pipes are the transport, so they are this adapter's to set: a command whose
                // stdout was inherited has no wire to speak on.
                command.stdin(Stdio::piped()).stdout(Stdio::piped());
                let mut child = command
                    .spawn()
                    .map_err(|error| error::spawn(name, &error))?;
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
                let service = ().serve((stdout, stdin)).await.map_err(|error| {
                    // The handshake failed, so the process is not a server for anything: it is killed
                    // rather than left as a child of a connection that was never made.
                    let _ = child.start_kill();
                    error::connect(name, &error)
                })?;
                Ok(Connection {
                    service,
                    child: Some(child),
                })
            }
            Self::Streams(streams) => {
                let Some(streams) = streams.take() else {
                    return Err(Error::new(
                        ErrorKind::Unavailable,
                        format!(
                            "{name} was built from a pair of streams, which the first connection \
                             consumed: a stream source cannot be reconnected"
                        ),
                    )
                    .at("mcp"));
                };
                let service =
                    ().serve((streams.reader, streams.writer))
                        .await
                        .map_err(|error| error::connect(name, &error))?;
                Ok(Connection {
                    service,
                    child: None,
                })
            }
            Self::Http(url) => {
                install_provider();
                let service =
                    ().serve(StreamableHttpClientTransport::from_uri(url.clone()))
                        .await
                        .map_err(|error| error::connect(name, &error))?;
                Ok(Connection {
                    service,
                    child: None,
                })
            }
        }
    }
}
