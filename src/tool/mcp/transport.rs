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

use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll};
use std::time::Duration;

use rmcp::RoleClient;
use rmcp::ServiceExt;
use rmcp::service::{ClientCacheConfig, Peer, RunningService};
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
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
    /// Two streams, which one connection consumes.
    Streams(Streams),
    /// A Streamable HTTP endpoint.
    Http(String),
}

type Reader = Box<dyn AsyncRead + Send + Unpin>;
type Writer = Box<dyn AsyncWrite + Send + Unpin>;
type ReaderSlot = Arc<Mutex<Option<Reader>>>;
type WriterSlot = Arc<Mutex<Option<Writer>>>;

/// The pair of streams a server is already reachable over.
///
/// The slots stay behind the wrappers handed to the service, so a connect cancelled or failed during
/// the handshake returns both streams for a later attempt. Once a handshake completes the wrappers are
/// committed and the pair is consumed for good.
pub(super) struct Streams {
    reader: ReaderSlot,
    writer: WriterSlot,
}

impl Streams {
    pub(super) fn new(
        reader: impl AsyncRead + Send + Unpin + 'static,
        writer: impl AsyncWrite + Send + Unpin + 'static,
    ) -> Self {
        Self {
            reader: Arc::new(Mutex::new(Some(Box::new(reader)))),
            writer: Arc::new(Mutex::new(Some(Box::new(writer)))),
        }
    }

    fn take(&self) -> Result<Option<(Reader, Writer)>> {
        let mut reader_slot = lock(&self.reader)?;
        let mut writer_slot = lock(&self.writer)?;
        match (reader_slot.take(), writer_slot.take()) {
            (Some(reader), Some(writer)) => Ok(Some((reader, writer))),
            (reader, writer) => {
                // Two streams are one transport; never leave only half of the pair behind.
                if let Some(reader) = reader {
                    *reader_slot = Some(reader);
                }
                if let Some(writer) = writer {
                    *writer_slot = Some(writer);
                }
                Ok(None)
            }
        }
    }
}

/// One of the streams above, returning itself to its slot unless the connection was committed.
struct GuardedReader {
    inner: Option<Reader>,
    slot: ReaderSlot,
    committed: Arc<AtomicBool>,
}

impl GuardedReader {
    fn new(inner: Reader, slot: ReaderSlot, committed: Arc<AtomicBool>) -> Self {
        Self {
            inner: Some(inner),
            slot,
            committed,
        }
    }
}

impl Drop for GuardedReader {
    fn drop(&mut self) {
        if self.committed.load(Ordering::SeqCst) {
            return;
        }
        let Some(inner) = self.inner.take() else {
            return;
        };
        if let Ok(mut slot) = self.slot.lock()
            && slot.is_none()
        {
            *slot = Some(inner);
        }
    }
}

impl AsyncRead for GuardedReader {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        let Some(inner) = self.as_mut().get_mut().inner.as_mut() else {
            return Poll::Ready(Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the MCP stream was closed",
            )));
        };
        Pin::new(inner.as_mut()).poll_read(cx, buf)
    }
}

/// The writing half of a recoverable stream pair.
struct GuardedWriter {
    inner: Option<Writer>,
    slot: WriterSlot,
    committed: Arc<AtomicBool>,
}

impl GuardedWriter {
    fn new(inner: Writer, slot: WriterSlot, committed: Arc<AtomicBool>) -> Self {
        Self {
            inner: Some(inner),
            slot,
            committed,
        }
    }
}

impl Drop for GuardedWriter {
    fn drop(&mut self) {
        if self.committed.load(Ordering::SeqCst) {
            return;
        }
        let Some(inner) = self.inner.take() else {
            return;
        };
        if let Ok(mut slot) = self.slot.lock()
            && slot.is_none()
        {
            *slot = Some(inner);
        }
    }
}

impl AsyncWrite for GuardedWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        let Some(inner) = self.as_mut().get_mut().inner.as_mut() else {
            return Poll::Ready(Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the MCP stream was closed",
            )));
        };
        Pin::new(inner.as_mut()).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        let Some(inner) = self.as_mut().get_mut().inner.as_mut() else {
            return Poll::Ready(Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the MCP stream was closed",
            )));
        };
        Pin::new(inner.as_mut()).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        let Some(inner) = self.as_mut().get_mut().inner.as_mut() else {
            return Poll::Ready(Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the MCP stream was closed",
            )));
        };
        Pin::new(inner.as_mut()).poll_shutdown(cx)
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
            Self::Http(_) => "http",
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
                let service = ().serve((stdout, stdin)).await.map_err(|error| {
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
                            "{name} was built from a pair of streams, which the first connection \
                             consumed: a stream source cannot be reconnected"
                        ),
                    )
                    .at("mcp"));
                };
                let committed = Arc::new(AtomicBool::new(false));
                let reader =
                    GuardedReader::new(reader, Arc::clone(&streams.reader), Arc::clone(&committed));
                let writer =
                    GuardedWriter::new(writer, Arc::clone(&streams.writer), Arc::clone(&committed));
                let service = ().serve((reader, writer)).await.map_err(|error| {
                    // The guards return both streams while `committed` is false, so a failed
                    // handshake does not permanently swallow the one pair the source was given.
                    error::connect(name, &error)
                })?;
                committed.store(true, Ordering::SeqCst);
                Ok(finish(service, None).await)
            }
            Self::Http(url) => {
                install_provider();
                let config = StreamableHttpClientTransportConfig::with_uri(url.clone())
                    .reinit_on_expired_session(false);
                let service =
                    ().serve(StreamableHttpClientTransport::from_config(config))
                        .await
                        .map_err(|error| error::connect(name, &error))?;
                Ok(finish(service, None).await)
            }
        }
    }
}

/// Finish one connection: this source asks the server each time, so rmcp's response cache is off.
async fn finish(service: RunningService<RoleClient, ()>, child: Option<Child>) -> Connection {
    service
        .peer()
        .set_response_cache_config(ClientCacheConfig::disabled())
        .await;
    Connection { service, child }
}
