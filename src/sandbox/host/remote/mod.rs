//! A host whose boundary is on the other side of a connection.
//!
//! This is the client half of [`proto`](crate::sandbox::proto): a [`Remote`] answers
//! [`Backend`] by speaking the protocol to an `Endpoint` in `sandbox::serve` — the other half, which
//! is its own feature — and the sessions it hands back are handles that name work the endpoint runs. It is a host in the same
//! sense `local` and `bwrap` are — it binds a process, not a vendor — which is why it sits here and
//! not in `inference`.
//!
//! Connecting is async where the other hosts' constructors are not: [`BackendCapabilities`] is read
//! synchronously and before any session starts, so the first thing a `connect` does is ask the
//! endpoint what it can enforce. The copy it stores is what [`Backend::capabilities`] answers, so a
//! caller that opens a boundary the endpoint cannot keep is refused by `Sandbox::open` against the
//! endpoint's own claims rather than a guess made locally.
//!
//! What it promises is the seam and no more: sessions, their output by cursor, their writes, their
//! exit. A boundary lives in the endpoint process's memory, so it outlives the connection that opened
//! it — a reconnecting client can use the existing boundary id — but not a restart of the endpoint.
//! It does not promise that two clients see each other's sessions, or that a token is verified by
//! anything other than the endpoint.

mod manager;
mod session;
mod wire;

use std::net::IpAddr;
#[cfg(unix)]
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::Url;

use super::super::factory::Backend;
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::proto::{BoundaryRequest, Credential, PROTOCOL_VERSION};
use crate::sandbox::{BackendCapabilities, Confine, SessionManager};
use manager::Manager;
use wire::Wire;

/// How long an ordinary request to an endpoint may take.
///
/// Every route except an output read answers with one value, so anything past this is a connection
/// that is not there rather than a slow answer. An output read is the exception: it is a long poll
/// waiting for output or the session's end, like a local `Session::read`, so it carries no request
/// deadline here and the session's own lifetime — or the caller's deadline — bounds it.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// A host reached over a connection.
///
/// There is no `new`, because the capabilities are a fact the endpoint answers and not a claim the
/// caller can supply; [`Remote::connect`] is what reads them.
pub struct Remote {
    wire: Arc<Wire>,
    capabilities: BackendCapabilities,
}

impl std::fmt::Debug for Remote {
    /// Names the endpoint's claims and nothing about the credential, which is a secret.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Remote")
            .field("capabilities", &self.capabilities)
            .finish_non_exhaustive()
    }
}

/// Where a remote sandbox listens.
///
/// One struct over two transports rather than a public enum, so a build that does not have Unix
/// sockets still has the type and the enum's variants stay this module's business.
#[derive(Debug, Clone)]
pub struct RemoteTarget {
    transport: Transport,
}

#[derive(Debug, Clone)]
enum Transport {
    Tcp(Url),
    #[cfg(unix)]
    Uds(PathBuf),
}

impl RemoteTarget {
    /// A TCP target, given as the URL the endpoint answers on.
    ///
    /// `https` is accepted anywhere; `http` is accepted only on loopback, because a boundary request
    /// and a token in the clear are the two things a remote boundary must not hand to the network.
    ///
    /// The string is parsed here rather than taken as a [`Url`], so the caller does not need this
    /// crate's HTTP client as a dependency to name where the endpoint is.
    pub fn tcp(url: &str) -> Result<Self> {
        let parsed = Url::parse(url).map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("{url:?} is not a URL a target can be: {error}"),
            )
            .at("target")
        })?;
        Ok(Self {
            transport: Transport::Tcp(parsed),
        })
    }

    /// A Unix-socket target, where the socket is the transport and file permissions are the boundary
    /// the network would otherwise be.
    #[cfg(unix)]
    #[must_use]
    pub fn uds(path: impl Into<PathBuf>) -> Self {
        Self {
            transport: Transport::Uds(path.into()),
        }
    }

    /// The URL routes are joined onto, after the target is refused if it may not carry them.
    fn base(&self) -> Result<Url> {
        match &self.transport {
            Transport::Tcp(url) => {
                if url.query().is_some() || url.fragment().is_some() {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        format!("{url} names a query or a fragment, which a target is not"),
                    )
                    .at("target"));
                }
                match url.scheme() {
                    "https" => {}
                    "http" => {
                        let host = url.host_str().unwrap_or_default();
                        if !loopback(host) {
                            return Err(Error::new(
                                ErrorKind::Unusable,
                                format!(
                                    "{url} is plain HTTP to a host that is not loopback, so a token and a boundary would cross the network in the clear"
                                ),
                            )
                            .at("target"));
                        }
                    }
                    other => {
                        return Err(Error::new(
                            ErrorKind::Unusable,
                            format!(
                                "{other:?} is not a scheme a remote sandbox speaks; use https, or http over loopback"
                            ),
                        )
                        .at("target"));
                    }
                }
                // A path prefix is kept, so an endpoint behind a reverse proxy keeps its mount point.
                let mut base = url.clone();
                if !base.path().ends_with('/') {
                    let path = format!("{}/", base.path());
                    base.set_path(&path);
                }
                Ok(base)
            }
            #[cfg(unix)]
            Transport::Uds(_) => Url::parse("http://localhost/").map_err(|error| {
                Error::new(
                    ErrorKind::Internal,
                    format!("the fixed loopback URL does not parse: {error}"),
                )
                .at("target")
            }),
        }
    }
}

impl Remote {
    /// Connect to an endpoint and ask it what it can enforce.
    ///
    /// The client is this crate's: the rustls provider is installed here, because `rustls-no-provider`
    /// leaves the choice to whoever links one and a provider that is linked but not installed is a
    /// panic on the first handshake. It never consults an environment proxy: a proxy would see the
    /// bearer token and a boundary request, and the target is either loopback or a host the caller
    /// named. A caller that needs its own roots, a proxy or a client certificate uses
    /// [`Remote::with_client`] instead.
    pub async fn connect(target: RemoteTarget, credential: Credential) -> Result<Self> {
        // Refused before a socket is opened, so a target the credential must not cross fails as a
        // configuration mistake rather than as a handshake.
        target.base()?;
        install_provider();
        #[cfg(unix)]
        let builder = match &target.transport {
            Transport::Uds(path) => reqwest::Client::builder()
                .unix_socket(path.clone())
                .no_proxy(),
            Transport::Tcp(_) => reqwest::Client::builder().no_proxy(),
        };
        #[cfg(not(unix))]
        let builder = reqwest::Client::builder().no_proxy();
        // A redirect is not part of the protocol: an answer naming another location would carry the
        // boundary request, and the page it returns, to a host the target never named. The timeout is
        // applied per request rather than on the client, because an output read is a long poll that
        // waits for output or the session's end and a client-level deadline would cut a quiet session
        // off with `Timeout`.
        let client = builder
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|error| {
                Error::new(
                    ErrorKind::Internal,
                    format!("the HTTP client could not be built: {error}"),
                )
                .at("target")
            })?;
        Self::connect_with_client(target, credential, client, Some(REQUEST_TIMEOUT)).await
    }

    /// Connect with a client the caller built.
    ///
    /// The caller owns TLS roots, timeouts, proxies and redirects: a client that follows a redirect
    /// can carry a boundary request to a host the target never named, which is why
    /// [`Remote::connect`] asks its client not to; a client with a proxy configured may send the
    /// credential through it, while [`Remote::connect`] asks for no proxy. A Unix-socket target still
    /// needs a client built with `reqwest::ClientBuilder::unix_socket`, because which socket a client
    /// dials is a property of the client and not of the URL. A client-level timeout applies to output
    /// reads too, so a long-lived quiet session needs a client without one.
    pub async fn with_client(
        target: RemoteTarget,
        credential: Credential,
        client: reqwest::Client,
    ) -> Result<Self> {
        Self::connect_with_client(target, credential, client, None).await
    }

    /// Finish connecting with the request deadline this constructor decided on.
    async fn connect_with_client(
        target: RemoteTarget,
        credential: Credential,
        client: reqwest::Client,
        timeout: Option<Duration>,
    ) -> Result<Self> {
        let wire = Wire::new(client, target.base()?, credential, timeout);
        let report = wire.capabilities().await?;
        if report.protocol != PROTOCOL_VERSION {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "the endpoint speaks sandbox protocol {} and this client speaks {PROTOCOL_VERSION}",
                    report.protocol
                ),
            )
            .at("protocol"));
        }
        Ok(Self {
            wire: Arc::new(wire),
            capabilities: report.backend_capabilities(),
        })
    }
}

#[async_trait]
impl Backend for Remote {
    fn capabilities(&self) -> BackendCapabilities {
        self.capabilities.clone()
    }

    async fn open(&self, confine: &Confine) -> Result<Arc<dyn SessionManager>> {
        let request = BoundaryRequest {
            confine: confine.clone(),
            id: None,
        };
        let id = self.wire.open(&request).await?;
        Ok(Arc::new(Manager::new(Arc::clone(&self.wire), id)))
    }
}

/// Give `reqwest` the provider this crate links.
///
/// `install_default` answers `Err` when a provider is already installed, and the answer is ignored: a
/// binary that pinned a provider of its own keeps it and this call changes nothing.
fn install_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

/// Whether a URL's host names this machine.
fn loopback(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.trim_start_matches('[')
        .trim_end_matches(']')
        .parse::<IpAddr>()
        .is_ok_and(|address| address.is_loopback())
}
