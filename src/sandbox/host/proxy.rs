//! The host-side egress proxy behind `AllowList` and `Proxy`.
//!
//! A sandbox cannot have a host allow-list of its own: bwrap can unshare a network namespace but has
//! no proxy, and seatbelt's own network filters would put the resolver inside the sandbox. This
//! module supplies that half on the host. It answers `CONNECT` and absolute-form HTTP, applies
//! [`NetPolicy::rules`] and [`NetPolicy::allow_hosts`] before dialing, and then either connects
//! directly (`AllowList`) or relays through [`NetPolicy::proxy`] (`Proxy`).
//!
//! The policy is written once and each host supplies its own way in: `bwrap::proxy` binds a Unix
//! socket a `socat` bridge inside the sandbox forwards to, and `seatbelt::loopback` binds loopback.
//! Both hand the sandbox a proxy URL carrying the per-boundary token in `Proxy-Authorization`, and
//! every request must prove it: without the token, another process or another sandbox running as
//! this user could speak for the boundary.
//!
//! Nothing here is a general-purpose proxy: there is no `socks5`, no TLS interception and no
//! upstream authentication. A policy that asks for one is refused where the boundary is built, never
//! run with the part this module does not implement silently missing.
//!
//! The HTTP/1.1 side is hyper's: this module owns the policy that runs before anything is dialled,
//! and hands hyper the framing it has already decided. One connection carries one request, because
//! hyper's parser is told not to keep it alive, so a request a client pipelines behind the first is
//! dropped rather than relayed: in `Proxy` mode the far side is an HTTP proxy, which would dial
//! whatever those bytes named, past every rule this module applied. A body is read here first --
//! chunked or not, up to `BODY_LIMIT` -- and forwarded as the length it turned out to be, so what
//! the origin reads is the request this proxy checked and nothing follows it.

use std::convert::Infallible;
use std::future::Future;
use std::io;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::client::conn::http1::SendRequest;
use hyper::header::{
    CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, HOST, HeaderMap, HeaderName, HeaderValue,
    PROXY_AUTHENTICATE, PROXY_AUTHORIZATION,
};
use hyper::http::request::Parts;
use hyper::service::service_fn;
use hyper::upgrade::OnUpgrade;
use hyper::{Method, Request, Response, StatusCode, Uri};
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::io::{AsyncRead, AsyncWrite, copy_bidirectional};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::{NetAction, NetMode, NetPolicy, NetRule};

/// The most a request or response head may occupy.
const HEADER_LIMIT: usize = 64 * 1024;

/// How long a dial may take before it is a failure rather than a parked task.
const DIAL_TIMEOUT: Duration = Duration::from_secs(30);

/// How long a client may take to finish sending its request head.
///
/// A client that sends less than a full head and then parks would otherwise hold a task and a
/// descriptor for as long as it stays connected; hyper enforces this only when a timer is installed
/// beside it, which `serve` does.
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(10);

/// The most of a request body this proxy holds.
///
/// A body is read here before it is forwarded, because the length this proxy declares has to be the
/// length it read; a body it did not bound would also be memory it did not bound, so past this the
/// request is refused rather than buffered.
pub(super) const BODY_LIMIT: usize = 1024 * 1024;

/// What a relayed body fails with.
type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// The connection an upstream response arrives on.
///
/// A hyper client hands back two halves: the response, whose body is pulled by whoever writes it,
/// and the connection that keeps that body filled. This is the second half, driven beside the body
/// so a response is streamed rather than read into memory first.
type Drive = Pin<Box<dyn Future<Output = std::result::Result<(), hyper::Error>> + Send>>;

/// What one connection may reach, and where an upstream proxy is.
pub(in crate::sandbox::host) struct ProxyConfig {
    mode: NetMode,
    upstream: Option<Upstream>,
    rules: Vec<NetRule>,
    allow: Vec<HostPattern>,
}

impl ProxyConfig {
    pub(in crate::sandbox::host) fn new(net: &NetPolicy) -> Result<Self> {
        match net.mode {
            NetMode::AllowList | NetMode::Proxy => {}
            _ => {
                return Err(Error::unsupported(
                    "the egress proxy only serves allow-list and proxy network modes",
                )
                .at("net.mode"));
            }
        }
        let upstream = match net.mode {
            NetMode::Proxy => {
                let url = net
                    .proxy
                    .as_deref()
                    .ok_or_else(|| Error::invalid("proxy mode needs net.proxy").at("net.proxy"))?;
                Some(parse_upstream(url)?)
            }
            _ => None,
        };
        let allow = net
            .allow_hosts
            .iter()
            .map(|entry| HostPattern::parse(entry))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            mode: net.mode,
            upstream,
            rules: net.rules.clone(),
            allow,
        })
    }

    /// Whether this destination may be reached.
    ///
    /// The ordered rules are consulted first, so a deny rule can override an allow-list entry. An
    /// allow-list entry is the fallback permit. With neither list, `AllowList` permits nothing and
    /// `Proxy` permits everything, because the upstream proxy is then the whole policy.
    fn permits(&self, host: &str, port: u16) -> bool {
        for rule in &self.rules {
            if rule_matches(rule, host, port) {
                return rule.action == NetAction::Allow;
            }
        }
        if !self.allow.is_empty() {
            return self.allow.iter().any(|entry| entry.matches(host, port));
        }
        matches!(self.mode, NetMode::Proxy)
    }
}

#[derive(Clone, Debug)]
struct Upstream {
    host: String,
    port: u16,
}

/// Parse the upstream an `http://` proxy URL names.
///
/// Only `http://` is relayed: a `socks5://` upstream needs a different client, and an `https://`
/// upstream needs TLS between this host and the proxy. Both are refused rather than misread as HTTP.
fn parse_upstream(url: &str) -> Result<Upstream> {
    let Some((scheme, rest)) = url.split_once("://") else {
        return Err(Error::invalid("net.proxy must be an http://host:port URL").at("net.proxy"));
    };
    if !scheme.eq_ignore_ascii_case("http") {
        return Err(Error::unsupported(format!(
            "the bwrap egress proxy relays through an http:// upstream; {scheme}:// is not supported"
        ))
        .at("net.proxy"));
    }
    if rest.contains('@') {
        return Err(
            Error::unsupported("an upstream proxy with userinfo is not supported").at("net.proxy"),
        );
    }
    let (authority, path) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, ""),
    };
    if !path.is_empty() && path != "/" {
        return Err(Error::invalid("an upstream proxy URL cannot carry a path").at("net.proxy"));
    }
    let (host, port) = parse_authority(authority, 80).map_err(|_| {
        Error::invalid(format!(
            "the upstream proxy {url:?} has no usable host and port"
        ))
        .at("net.proxy")
    })?;
    if host.is_empty() {
        return Err(Error::invalid("the upstream proxy names no host").at("net.proxy"));
    }
    Ok(Upstream { host, port })
}

/// One entry of `NetPolicy::allow_hosts`: a suffix, an exact host, and an optional port.
struct HostPattern {
    host: String,
    port: Option<u16>,
}

impl HostPattern {
    fn parse(text: &str) -> Result<Self> {
        let text = text.trim();
        if text.is_empty() {
            return Err(
                Error::invalid("a net.allow_hosts entry cannot be empty").at("net.allow_hosts")
            );
        }
        let (host, port) = split_host_port(text).map_err(|_| {
            Error::invalid(format!(
                "net.allow_hosts entry {text:?} is not a host or host:port"
            ))
            .at("net.allow_hosts")
        })?;
        Ok(Self { host, port })
    }

    fn matches(&self, host: &str, port: u16) -> bool {
        host_matches(&self.host, host) && self.port.is_none_or(|wanted| wanted == port)
    }
}

fn rule_matches(rule: &NetRule, host: &str, port: u16) -> bool {
    host_matches(&rule.host, host) && rule.port.is_none_or(|wanted| wanted == port)
}

/// Whether a pattern names this host.
///
/// A pattern that parses as an IP is exact; otherwise it is a suffix, so `example.com` matches
/// `www.example.com` and not `notexample.com`.
fn host_matches(pattern: &str, host: &str) -> bool {
    let pattern = normalize_host(pattern);
    let host = normalize_host(host);
    if pattern.is_empty() {
        return false;
    }
    if let Ok(ip) = pattern.parse::<IpAddr>() {
        return host
            .parse::<IpAddr>()
            .is_ok_and(|candidate| candidate == ip);
    }
    let pattern = pattern.strip_prefix("*.").unwrap_or(&pattern).to_owned();
    if host == pattern {
        return true;
    }
    host.len() > pattern.len()
        && host.ends_with(&pattern)
        && host.as_bytes()[host.len() - pattern.len() - 1] == b'.'
}

fn normalize_host(host: &str) -> String {
    let host = host.trim();
    let host = host
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(host);
    host.trim_end_matches('.').to_ascii_lowercase()
}

fn split_host_port(text: &str) -> io::Result<(String, Option<u16>)> {
    if let Some(rest) = text.strip_prefix('[') {
        let Some((host, tail)) = rest.split_once(']') else {
            return Err(bad("an IPv6 literal has no closing bracket"));
        };
        if tail.is_empty() {
            return Ok((host.to_owned(), None));
        }
        let port = tail
            .strip_prefix(':')
            .ok_or_else(|| bad("an IPv6 literal may only be followed by a port"))?
            .parse::<u16>()
            .map_err(|_| bad("the port is not a number"))?;
        return Ok((host.to_owned(), Some(port)));
    }
    if let Some((host, port)) = text.rsplit_once(':')
        && !host.is_empty()
        && !host.contains(':')
        && !port.is_empty()
        && port.bytes().all(|byte| byte.is_ascii_digit())
    {
        let port = port
            .parse::<u16>()
            .map_err(|_| bad("the port is not a number"))?;
        return Ok((host.to_owned(), Some(port)));
    }
    Ok((text.to_owned(), None))
}

fn parse_authority(authority: &str, default_port: u16) -> io::Result<(String, u16)> {
    let authority = authority.trim();
    // A path, query or fragment in the authority means the target was not the absolute form this
    // proxy reads; treating it as a hostname would dial a name no policy rule could have matched.
    if authority.is_empty()
        || authority.contains('@')
        || authority
            .bytes()
            .any(|byte| matches!(byte, b'/' | b'?' | b'#' | b' ' | b'\t'))
    {
        return Err(bad("the authority names no host"));
    }
    let (host, port) = split_host_port(authority)?;
    Ok((host, port.unwrap_or(default_port)))
}

pub(in crate::sandbox::host) async fn serve(
    client: impl AsyncRead + AsyncWrite + Unpin + Send + 'static,
    config: Arc<ProxyConfig>,
    token: Arc<str>,
) -> io::Result<()> {
    serve_with_header_timeout(client, config, token, HEADER_READ_TIMEOUT).await
}

/// Serve one connection with an explicit request-head deadline.
///
/// `serve` passes the production ten-second limit; naming the deadline in the signature keeps the
/// timeout testable without holding a test open for ten seconds.
pub(in crate::sandbox::host) async fn serve_with_header_timeout(
    client: impl AsyncRead + AsyncWrite + Unpin + Send + 'static,
    config: Arc<ProxyConfig>,
    token: Arc<str>,
    header_read_timeout: Duration,
) -> io::Result<()> {
    let (tunnels, pending) = mpsc::channel::<Tunnel>(1);
    let service = service_fn(move |request: Request<Incoming>| {
        let config = Arc::clone(&config);
        let token = Arc::clone(&token);
        let tunnels = tunnels.clone();
        async move { Ok::<_, Infallible>(answer(request, config, token, tunnels).await) }
    });
    let connection = hyper::server::conn::http1::Builder::new()
        // One connection carries one request. With keep-alive, hyper would parse and answer the
        // request a client pipelined behind the first, and in `Proxy` mode that request would name
        // a destination no rule here ever saw.
        .keep_alive(false)
        // A client that finishes its request and shuts down its write side — `socat -`, a shell
        // pipeline, any HTTP/1.1 client that closes after sending — is still owed an answer. Without
        // this, hyper reads the EOF as the end of the connection and drops the response it was about
        // to write, which a caller sees as a connection closed with nothing in it.
        .half_close(true)
        .max_header_size(HEADER_LIMIT)
        // hyper needs a timer for a configured header timeout, and panics at `serve_connection`
        // without one; the timeout is what stops an idle client from parking here forever.
        .timer(TokioTimer::new())
        .header_read_timeout(header_read_timeout)
        .serve_connection(TokioIo::new(client), service)
        // A `CONNECT` ends by handing the socket over rather than by answering twice, and this is
        // what leaves it upgraded for the tunnel to take.
        .with_upgrades();
    let (answered, ()) = tokio::join!(connection, hold_tunnel(pending));
    answered.map_err(io::Error::other)
}

/// Waits for the one tunnel a connection may hand over, and carries it until it ends.
///
/// The service holds the only sender, so a connection that ends without a `CONNECT` closes the
/// channel and this ends with it; a `serve` future that is dropped drops the tunnel too.
async fn hold_tunnel(mut pending: mpsc::Receiver<Tunnel>) {
    let Some(tunnel) = pending.recv().await else {
        return;
    };
    let _ = relay(tunnel).await;
}

/// Answers one request: the token first, then the tunnel or the forward.
async fn answer(
    request: Request<Incoming>,
    config: Arc<ProxyConfig>,
    token: Arc<str>,
    tunnels: mpsc::Sender<Tunnel>,
) -> Response<Reply> {
    // Every boundary answers only a request that proves it knows the token, and the check comes
    // before the policy: an unauthorized request must learn nothing about what the boundary would
    // have permitted.
    if !carries_token(request.headers(), &token) {
        return page(
            StatusCode::UNAUTHORIZED,
            "the request did not carry this boundary's token",
        );
    }
    if request.method() == Method::CONNECT {
        connect(request, &config, tunnels).await
    } else {
        forward(request, &config).await
    }
}

/// Whether the request proves it was given the transport's token.
///
/// A client handed `http://<token>@127.0.0.1:<port>` sends `Basic` credentials of `<token>:` with the
/// empty password, so that is the one spelling checked.
fn carries_token(headers: &HeaderMap, token: &str) -> bool {
    let Some(value) = headers.get(PROXY_AUTHORIZATION) else {
        return false;
    };
    let Ok(value) = value.to_str() else {
        return false;
    };
    let Some((scheme, credentials)) = value.split_once(' ') else {
        return false;
    };
    scheme.eq_ignore_ascii_case("basic") && same_token(credentials.trim(), &basic_credential(token))
}

/// Compare the bytes in full, folding the difference rather than leaving early, so the time taken
/// does not say where the first wrong byte is. Lengths still have to match before there is anything
/// to compare, which is a fact about the token rather than about the comparison.
fn same_token(presented: &str, expected: &str) -> bool {
    let (presented, expected) = (presented.as_bytes(), expected.as_bytes());
    if presented.len() != expected.len() {
        return false;
    }
    presented
        .iter()
        .zip(expected)
        .fold(0u8, |difference, (left, right)| difference | (left ^ right))
        == 0
}

/// Sixteen bytes from the kernel's randomness, as hex.
///
/// Guessing it is the only way past the token, so it is drawn per boundary rather than derived from
/// anything about this process; the hex is what a URL can carry as userinfo unchanged.
pub(in crate::sandbox::host) fn token() -> Result<Arc<str>> {
    let mut bytes = [0u8; 16];
    let mut source = std::fs::File::open("/dev/urandom").map_err(unreadable)?;
    std::io::Read::read_exact(&mut source, &mut bytes).map_err(unreadable)?;
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push_str(&format!("{byte:02x}"));
    }
    Ok(Arc::from(text))
}

fn unreadable(error: std::io::Error) -> Error {
    Error::new(
        ErrorKind::Unavailable,
        format!("the egress proxy could not read its token: {error}"),
    )
    .at("net")
}

/// The `Basic` credential a userinfo of `<token>@` expands to, base64-encoded by hand.
pub(in crate::sandbox::host) fn basic_credential(token: &str) -> String {
    base64(format!("{token}:").as_bytes())
}

/// Standard base64, for the one value this module has to encode.
///
/// A dependency for an alphabet this short would be a dependency in every build for every host.
fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let second = chunk.get(1).map_or(0, |byte| u32::from(*byte));
        let third = chunk.get(2).map_or(0, |byte| u32::from(*byte));
        let packed = (u32::from(chunk[0]) << 16) | (second << 8) | third;
        for index in 0..4 {
            if index <= chunk.len() {
                let shift = 18 - index * 6;
                text.push(char::from(ALPHABET[((packed >> shift) & 0x3f) as usize]));
            } else {
                text.push('=');
            }
        }
    }
    text
}

/// A plain-text answer this proxy wrote itself.
fn page(status: StatusCode, message: &str) -> Response<Reply> {
    let mut response = Response::new(text(message));
    *response.status_mut() = status;
    response.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("text/plain; charset=utf-8"),
    );
    if status == StatusCode::UNAUTHORIZED {
        // `407` is the stock status for a proxy's own demand, but this token gates the socket before
        // any destination is chosen, so it is challenged the way the origin's credentials would be
        // and the scheme is named for a client that answers it.
        response.headers_mut().insert(
            PROXY_AUTHENTICATE,
            HeaderValue::from_static("Basic realm=\"purr-kit\""),
        );
    }
    response
}

/// A body of exactly these bytes.
fn text(message: &str) -> Reply {
    Reply::Page(Full::new(Bytes::copy_from_slice(message.as_bytes())))
}

/// Answers a `CONNECT`: the policy, and then the socket it is a tunnel to.
async fn connect(
    mut request: Request<Incoming>,
    config: &ProxyConfig,
    tunnels: mpsc::Sender<Tunnel>,
) -> Response<Reply> {
    let target = request.uri().to_string();
    let (host, port) = match parse_authority(&target, 443) {
        Ok(destination) => destination,
        Err(error) => return page(StatusCode::BAD_REQUEST, &error.to_string()),
    };
    if !config.permits(&host, port) {
        return page(
            StatusCode::FORBIDDEN,
            "the destination is not permitted by this boundary",
        );
    }
    // Taken before anything is answered: the socket is handed over once the response is written, and
    // the future that receives it has to exist by then.
    let client = hyper::upgrade::on(&mut request);
    let beyond = match &config.upstream {
        Some(upstream) => match through(upstream, &target).await {
            Ok(beyond) => beyond,
            Err(response) => return *response,
        },
        None => match dial(&host, port).await {
            Ok(server) => Beyond::Dialled(server),
            Err(_) => {
                return page(
                    StatusCode::BAD_GATEWAY,
                    "the destination could not be reached",
                );
            }
        },
    };
    // The tunnel is joined with the connection, so a `serve` future dropped before it ends takes the
    // tunnel with it; an empty body leaves the answer unframed, which is what a `CONNECT` handover
    // is.
    let _ = tunnels.send(Tunnel { client, beyond }).await;
    Response::new(text(""))
}

/// Opens the tunnel through the upstream proxy named by the policy.
///
/// The upstream's refusal is an answer, so it is boxed out rather than carrying the page-sized
/// response through every `?`.
async fn through(
    upstream: &Upstream,
    target: &str,
) -> std::result::Result<Beyond, Box<Response<Reply>>> {
    let unreachable = || {
        Box::new(page(
            StatusCode::BAD_GATEWAY,
            "the upstream proxy could not be reached",
        ))
    };
    let server = dial(&upstream.host, upstream.port)
        .await
        .map_err(|_| unreachable())?;
    let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(server))
        .await
        .map_err(|_| unreachable())?;
    // The target is already the `host:port` a `CONNECT` is written in, and `Host` names the same
    // authority: an upstream that routes by the header would otherwise read a second opinion.
    let head = Request::builder()
        .method(Method::CONNECT)
        .uri(target)
        .header(HOST, target)
        .body(Full::new(Bytes::new()))
        .map_err(|_| Box::new(page(StatusCode::BAD_REQUEST, "the authority names no host")))?;
    let pending = sender.send_request(head);
    let (mut response, connection) =
        match answered(carried(connection.with_upgrades(), sender), pending).await {
            Ok(answer) => answer,
            Err(_) => {
                return Err(Box::new(page(
                    StatusCode::BAD_GATEWAY,
                    "the upstream proxy closed without a response",
                )));
            }
        };
    if response.status().is_success() {
        let upgrade = hyper::upgrade::on(&mut response);
        return Ok(Beyond::Proxied {
            connection,
            upgrade,
        });
    }
    if response.status() == StatusCode::PROXY_AUTHENTICATION_REQUIRED {
        // The challenge names the credential the upstream wants, and this boundary has none to
        // offer: relaying the refusal with the challenge stripped would leave the client a 407 it
        // cannot act on, so the refusal is reported as one.
        return Err(Box::new(page(
            StatusCode::BAD_GATEWAY,
            "the upstream proxy refused this boundary",
        )));
    }
    Err(Box::new(relayed(response, connection)))
}

/// A `CONNECT` the client was promised, and the socket behind it.
struct Tunnel {
    client: OnUpgrade,
    beyond: Beyond,
}

/// What a tunnel reaches.
enum Beyond {
    /// A socket this proxy dialled itself.
    Dialled(TcpStream),
    /// A socket the upstream proxy dialled, handed over once it answered.
    Proxied {
        /// The connection the upstream's handover arrives on.
        connection: Carried,
        /// The upstream's half of the tunnel, once the connection hands it over.
        upgrade: OnUpgrade,
    },
}

/// Copies bytes both ways between the client and whatever the tunnel reaches.
async fn relay(tunnel: Tunnel) -> io::Result<()> {
    let mut client = TokioIo::new(tunnel.client.await.map_err(io::Error::other)?);
    match tunnel.beyond {
        Beyond::Dialled(mut server) => {
            let _ = copy_bidirectional(&mut client, &mut server).await;
        }
        Beyond::Proxied {
            connection,
            upgrade,
        } => {
            let ((), handed) = tokio::try_join!(connection, upgrade).map_err(io::Error::other)?;
            let mut server = TokioIo::new(handed);
            let _ = copy_bidirectional(&mut client, &mut server).await;
        }
    }
    Ok(())
}

/// Answers a forwarded request: the policy, the body, and then the origin's answer.
async fn forward(request: Request<Incoming>, config: &ProxyConfig) -> Response<Reply> {
    let (host, port, path) = match destination(request.uri(), request.headers()) {
        Ok(destination) => destination,
        Err(error) => return page(StatusCode::BAD_REQUEST, &error.to_string()),
    };
    if !config.permits(&host, port) {
        return page(
            StatusCode::FORBIDDEN,
            "the destination is not permitted by this boundary",
        );
    }
    let (parts, body) = request.into_parts();
    // The body is read here before any connection is made, so the request the origin reads is the
    // one this proxy checked: a chunked body arrives as the length it turned out to be, and bytes
    // pipelined behind it are not part of the request at all.
    let body = match Limited::new(body, BODY_LIMIT).collect().await {
        Ok(body) => body.to_bytes(),
        Err(error) if error.downcast_ref::<LengthLimitError>().is_some() => {
            return page(
                StatusCode::BAD_REQUEST,
                "the request body is larger than this proxy forwards",
            );
        }
        Err(_) => return page(StatusCode::BAD_REQUEST, "the request body did not arrive"),
    };
    let server = match &config.upstream {
        Some(upstream) => match dial(&upstream.host, upstream.port).await {
            Ok(server) => server,
            Err(_) => {
                return page(
                    StatusCode::BAD_GATEWAY,
                    "the upstream proxy could not be reached",
                );
            }
        },
        None => match dial(&host, port).await {
            Ok(server) => server,
            Err(_) => {
                return page(
                    StatusCode::BAD_GATEWAY,
                    "the destination could not be reached",
                );
            }
        },
    };
    // An upstream proxy reads the absolute form, an origin reads origin-form.
    let target = if config.upstream.is_some() {
        absolute_target(&host, port, &path)
    } else {
        path
    };
    let (mut sender, connection) =
        match hyper::client::conn::http1::handshake(TokioIo::new(server)).await {
            Ok(pair) => pair,
            Err(_) => {
                return page(
                    StatusCode::BAD_GATEWAY,
                    "the destination could not be reached",
                );
            }
        };
    let head = match forwarded(parts, &target, &authority(&host, port), body) {
        Ok(head) => head,
        Err(error) => return page(StatusCode::BAD_REQUEST, &error.to_string()),
    };
    let pending = sender.send_request(head);
    let (response, connection) =
        match answered(carried(connection.with_upgrades(), sender), pending).await {
            Ok(answer) => answer,
            Err(_) => {
                return page(
                    StatusCode::BAD_GATEWAY,
                    "the destination could not be reached",
                );
            }
        };
    relayed(response, connection)
}

/// Where a forwarded request is going, and the path its origin is asked for.
fn destination(uri: &Uri, headers: &HeaderMap) -> io::Result<(String, u16, String)> {
    if let Some(scheme) = uri.scheme_str() {
        if scheme.eq_ignore_ascii_case("http") {
            let Some(authority) = uri.authority() else {
                return Err(bad("the authority names no host"));
            };
            let (host, port) = parse_authority(authority.as_str(), 80)?;
            return Ok((host, port, path_of(uri)));
        }
        if scheme.eq_ignore_ascii_case("https") {
            return Err(bad("https uses CONNECT rather than a forwarded request"));
        }
        return Err(bad(UNSUPPORTED_TARGET));
    }
    if uri.path().starts_with('/') && uri.authority().is_none() {
        let Some(host) = headers.get(HOST).and_then(|value| value.to_str().ok()) else {
            return Err(bad("an origin-form request needs a Host header"));
        };
        let (host, port) = parse_authority(host, 80)?;
        return Ok((host, port, path_of(uri)));
    }
    Err(bad(UNSUPPORTED_TARGET))
}

/// What this proxy forwards besides `CONNECT`.
const UNSUPPORTED_TARGET: &str = "the proxy understands CONNECT, absolute http:// targets, and origin-form requests with a Host header";

/// The path and query an origin reads, which an absolute target only spells in part.
fn path_of(uri: &Uri) -> String {
    let path = uri.path();
    let path = if path.is_empty() { "/" } else { path };
    match uri.query() {
        Some(query) => format!("{path}?{query}"),
        None => path.to_owned(),
    }
}

/// The headers named by `Connection`, each of which is hop-by-hop whatever its name says.
fn connection_named(headers: &HeaderMap) -> Vec<HeaderName> {
    headers
        .get_all(CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|list| list.split(','))
        .filter_map(|token| token.trim().parse().ok())
        .collect()
}

/// The request the next hop reads: this proxy's framing, and the client's method and headers
/// otherwise.
fn forwarded(
    parts: Parts,
    target: &str,
    authority: &str,
    body: Bytes,
) -> io::Result<Request<Full<Bytes>>> {
    // A header the client named in `Connection` is hop-by-hop whatever its name says, so it is
    // collected here rather than trusted to be one of the names below.
    let named = connection_named(&parts.headers);
    let mut headers = HeaderMap::new();
    for (name, value) in &parts.headers {
        if !hop(name) && !framed(name) && !named.contains(name) {
            headers.append(name, value.clone());
        }
    }
    // The Host header is the authority this proxy dialled and permitted, not the one the client
    // wrote: an origin behind a shared address routes by this header, so forwarding the client's
    // would let it name one host in the target and another in the request it delivers.
    headers.insert(
        HOST,
        HeaderValue::from_str(authority).map_err(|_| bad("the authority is not a header value"))?,
    );
    // One request is what this proxy answered for, so the connection ends with it.
    headers.insert(CONNECTION, HeaderValue::from_static("close"));
    let mut head = Request::builder()
        .method(parts.method)
        .version(parts.version)
        .uri(target)
        .body(Full::new(body))
        .map_err(|_| bad("the request could not be forwarded"))?;
    *head.headers_mut() = headers;
    Ok(head)
}

/// Headers that describe one connection rather than the message carried over it.
///
/// The next hop gets the `Host` this proxy dialled and no credential spent on the hop before it; an
/// upgrade is dropped because this proxy carries a tunnel only where a `CONNECT` asked for one.
fn hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-connection"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "transfer-encoding"
            | "upgrade"
            | "te"
            | "trailer"
            | "host"
    )
}

/// Framing a request must not carry: hyper writes the length of the body it forwards.
///
/// An answer keeps the length the origin declared, because that header is part of what an answer
/// means — a `HEAD` reply declares a length and sends no body, and hyper writes no length of its own
/// there.
fn framed(name: &HeaderName) -> bool {
    name == CONTENT_LENGTH
}

/// Passes an answer through: its status, its headers, and a body that streams as it arrives.
fn relayed(response: Response<Incoming>, connection: Carried) -> Response<Reply> {
    let (parts, body) = response.into_parts();
    let named = connection_named(&parts.headers);
    let mut answer = Response::new(Reply::Relayed(Relayed { body, connection }));
    *answer.status_mut() = parts.status;
    for (name, value) in &parts.headers {
        // Everything the connection describes goes, including the headers named in `Connection`,
        // except the length: hyper relays the body the origin declared, and a `HEAD` answer is
        // nothing but that header.
        if !hop(name) && !named.contains(name) {
            answer.headers_mut().append(name.clone(), value.clone());
        }
    }
    answer
}

/// The body this proxy answers with: a page it wrote, or a body it is still relaying.
///
/// One type rather than a boxed trait object because a box would be either `!Send` -- no task could
/// carry the connection -- or require `Sync`, which a streamed body is not.
enum Reply {
    /// An answer this proxy wrote itself.
    Page(Full<Bytes>),
    /// An answer the origin is still producing.
    Relayed(Relayed),
}

impl Body for Reply {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<std::result::Result<Frame<Self::Data>, Self::Error>>> {
        match self.get_mut() {
            // A `Full` body cannot fail, so the impossible error is unwrapped by matching it away.
            Self::Page(body) => match Pin::new(body).poll_frame(cx) {
                Poll::Ready(Some(Ok(frame))) => Poll::Ready(Some(Ok(frame))),
                Poll::Ready(Some(Err(never))) => match never {},
                Poll::Ready(None) => Poll::Ready(None),
                Poll::Pending => Poll::Pending,
            },
            Self::Relayed(body) => Pin::new(body).poll_frame(cx),
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            Self::Page(body) => body.is_end_stream(),
            Self::Relayed(body) => body.is_end_stream(),
        }
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        match self {
            Self::Page(body) => body.size_hint(),
            Self::Relayed(body) => body.size_hint(),
        }
    }
}

/// A body that streams as the origin produces it.
///
/// The connection is owned here rather than spawned, so a body dropped before it ends -- an aborted
/// `serve`, a client that went away -- drops the connection to the origin with it.
struct Relayed {
    body: Incoming,
    connection: Carried,
}

impl Body for Relayed {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<std::result::Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        if let Poll::Ready(Err(error)) = Pin::new(&mut this.connection).poll(cx) {
            return Poll::Ready(Some(Err(Box::new(error))));
        }
        match Pin::new(&mut this.body).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => Poll::Ready(Some(Ok(frame))),
            Poll::Ready(Some(Err(error))) => Poll::Ready(Some(Err(Box::new(error)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.body.size_hint()
    }
}

/// Holds the client connection for as long as a response body is being pulled from it.
///
/// Dropping the sender is how hyper is told to stop: it closes the connection and abandons a body it
/// has not delivered yet, so the handle is owned by the future that drives the connection rather
/// than by whoever sends the request.
fn carried(
    connection: impl Future<Output = std::result::Result<(), hyper::Error>> + Send + 'static,
    sender: SendRequest<Full<Bytes>>,
) -> Carried {
    Carried(Some(Box::pin(async move {
        let _held = sender;
        connection.await
    })))
}

/// A connection driven for as long as something it carries is alive, and never polled again once it
/// has finished.
///
/// hyper's upgradeable connection panics when polled after handing its IO over, so the future is
/// taken out of the slot the moment it returns rather than trusted to answer twice.
struct Carried(Option<Drive>);

impl Future for Carried {
    type Output = std::result::Result<(), hyper::Error>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        match this.0.as_mut() {
            Some(connection) => match connection.as_mut().poll(cx) {
                Poll::Ready(result) => {
                    this.0 = None;
                    Poll::Ready(result)
                }
                Poll::Pending => Poll::Pending,
            },
            None => Poll::Ready(Ok(())),
        }
    }
}

/// Waits for the answer the upstream is writing while the connection writing it is polled.
///
/// hyper only moves a queued request and reads a response while its connection future runs, so
/// awaiting the answer alone would wait for a request that was never sent.
async fn answered<F>(
    mut connection: Carried,
    pending: F,
) -> std::result::Result<(Response<Incoming>, Carried), io::Error>
where
    F: Future<Output = std::result::Result<Response<Incoming>, hyper::Error>>,
{
    let mut pending = Box::pin(pending);
    let response = std::future::poll_fn(|cx| {
        if connection.0.is_some() {
            match Pin::new(&mut connection).poll(cx) {
                Poll::Ready(Err(error)) => return Poll::Ready(Err(io::Error::other(error))),
                Poll::Ready(Ok(())) | Poll::Pending => {}
            }
        }
        match pending.as_mut().poll(cx) {
            Poll::Ready(result) => Poll::Ready(result.map_err(io::Error::other)),
            Poll::Pending if connection.0.is_none() => Poll::Ready(Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "the upstream closed without a response",
            ))),
            Poll::Pending => Poll::Pending,
        }
    })
    .await?;
    Ok((response, connection))
}

/// The `host[:port]` an absolute target and a rewritten `Host` header both spell.
fn authority(host: &str, port: u16) -> String {
    let host = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    if port == 80 {
        host
    } else {
        format!("{host}:{port}")
    }
}

fn absolute_target(host: &str, port: u16, path: &str) -> String {
    format!("http://{}{path}", authority(host, port))
}

async fn dial(host: &str, port: u16) -> io::Result<TcpStream> {
    match tokio::time::timeout(DIAL_TIMEOUT, TcpStream::connect((host, port))).await {
        Ok(Ok(stream)) => Ok(stream),
        Ok(Err(error)) => Err(error),
        Err(_) => Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "connecting to the destination took too long",
        )),
    }
}

fn bad(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Where a head ends, which the fixtures that read a relayed head use to split it from its body.
///
/// Gated with the suite that calls it rather than with `test` alone, so a seatbelt-only test build
/// carries nothing for it.
#[cfg(all(test, feature = "sandbox-bwrap", target_os = "linux"))]
pub(super) fn head_end(buffer: &[u8]) -> Option<usize> {
    buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|index| index + 4)
        .or_else(|| {
            buffer
                .windows(2)
                .position(|window| window == b"\n\n")
                .map(|index| index + 2)
        })
}

// Transport-neutral, and the proxy module exists only where a host that reaches it compiles; a
// Unix pair or socket keeps the fixtures to those Unix platforms.
#[cfg(all(test, unix))]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, UnixStream};
    use tokio::time::timeout;

    use super::*;
    use crate::error::ErrorKind;

    fn policy(
        mode: NetMode,
        allow_hosts: &[&str],
        rules: Vec<NetRule>,
        proxy: Option<&str>,
    ) -> NetPolicy {
        NetPolicy {
            mode,
            allow_hosts: allow_hosts
                .iter()
                .map(|entry| (*entry).to_owned())
                .collect(),
            rules,
            proxy: proxy.map(str::to_owned),
            ..NetPolicy::default()
        }
    }

    fn deny(host: &str) -> NetRule {
        NetRule {
            action: NetAction::Deny,
            host: host.to_owned(),
            port: None,
            reason: None,
        }
    }

    #[test]
    fn a_deny_rule_beats_a_later_allow() {
        let config = ProxyConfig::new(&policy(
            NetMode::AllowList,
            &["example.com"],
            vec![deny("evil.example.com")],
            None,
        ))
        .unwrap();

        assert!(config.permits("example.com", 443));
        assert!(!config.permits("evil.example.com", 443), "rules come first");
    }

    #[test]
    fn an_allow_list_denies_what_it_does_not_name() {
        let config = ProxyConfig::new(&policy(
            NetMode::AllowList,
            &["example.com:443"],
            vec![],
            None,
        ))
        .unwrap();

        assert!(config.permits("example.com", 443));
        assert!(config.permits("api.example.com", 443), "a suffix matches");
        assert!(
            !config.permits("notexample.com", 443),
            "a suffix stops at a label"
        );
        assert!(
            !config.permits("example.com", 80),
            "the port is a condition"
        );
        assert!(!config.permits("other.test", 443));
    }

    #[test]
    fn an_exact_ip_is_not_a_suffix() {
        let config =
            ProxyConfig::new(&policy(NetMode::AllowList, &["10.0.0.1"], vec![], None)).unwrap();

        assert!(config.permits("10.0.0.1", 443));
        assert!(!config.permits("110.0.0.1", 443));
        assert!(!config.permits("10.0.0.10", 443));
    }

    #[test]
    fn a_proxy_without_a_list_allows_every_destination() {
        let config = ProxyConfig::new(&policy(
            NetMode::Proxy,
            &[],
            Vec::new(),
            Some("http://127.0.0.1:3128"),
        ))
        .unwrap();

        assert!(config.permits("anything.test", 443));
    }

    #[test]
    fn a_proxy_with_a_list_denies_what_the_list_does_not_name() {
        let config = ProxyConfig::new(&policy(
            NetMode::Proxy,
            &["example.com"],
            Vec::new(),
            Some("http://127.0.0.1:3128"),
        ))
        .unwrap();

        assert!(config.permits("example.com", 443));
        assert!(!config.permits("other.test", 443));
    }

    #[test]
    fn an_upstream_must_speak_http() {
        let error = parse_upstream("socks5://127.0.0.1:1080").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("net.proxy"));

        let error = parse_upstream("https://proxy.example").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");

        let upstream = parse_upstream("http://proxy.example:3128").unwrap();
        assert_eq!(upstream.host, "proxy.example");
        assert_eq!(upstream.port, 3128);
    }

    #[tokio::test]
    async fn a_duplicate_header_is_ignored_after_the_first() {
        // The destination dialled is the first `Host`, and the header the origin reads is rewritten
        // from it, so a second value the client wrote cannot name a host no rule checked.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let origin = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            read_until(&mut socket, b"\r\n\r\n").await;
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .unwrap();
        });
        let config = Arc::new(
            ProxyConfig::new(&policy(
                NetMode::AllowList,
                &["127.0.0.1"],
                Vec::new(),
                None,
            ))
            .unwrap(),
        );
        let (mut client, task) = serve_with(config).await;
        let credential = basic_credential(TOKEN);
        let head = format!(
            "GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nHost: blocked.test\r\nProxy-Authorization: Basic {credential}\r\n\r\n"
        );
        client.write_all(head.as_bytes()).await.unwrap();
        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200 "),
            "the first Host is reached and the second is not read: {}",
            String::from_utf8_lossy(&response)
        );
        origin.await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn a_response_connection_header_hides_the_headers_it_names() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let origin = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            read_until(&mut socket, b"\r\n\r\n").await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close, X-Hop\r\nX-Hop: secret\r\nX-Keep: yes\r\n\r\nok",
                )
                .await
                .unwrap();
        });
        let config = Arc::new(
            ProxyConfig::new(&policy(
                NetMode::AllowList,
                &["127.0.0.1"],
                Vec::new(),
                None,
            ))
            .unwrap(),
        );
        let (mut client, task) = serve_with(config).await;
        let credential = basic_credential(TOKEN);
        let head = format!(
            "GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nProxy-Authorization: Basic {credential}\r\n\r\n"
        );
        client.write_all(head.as_bytes()).await.unwrap();
        let response = read_until(&mut client, b"\r\n\r\n").await;
        let head = String::from_utf8_lossy(&response).to_ascii_lowercase();
        assert!(head.starts_with("http/1.1 200 "), "{head}");
        assert!(
            !head.contains("\r\nx-hop:"),
            "the origin named X-Hop as hop-by-hop: {head}"
        );
        assert!(
            head.contains("\r\nx-keep: yes"),
            "an ordinary response header was dropped: {head}"
        );
        origin.await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[test]
    fn a_basic_credential_is_the_token_and_an_empty_password() {
        // The vector is RFC 4648's, so the encoder is pinned by something other than itself.
        assert_eq!(basic_credential("abc"), "YWJjOg==");
        assert_eq!(basic_credential("ab"), "YWI6");
    }

    #[test]
    fn a_token_comparison_folds_every_byte() {
        assert!(same_token("abcdef", "abcdef"));
        assert!(!same_token("abcdef", "abcdeg"));
        assert!(!same_token("abcde", "abcdef"));
        assert!(!same_token("abcdef", "abcde"));
    }

    const TOKEN: &str = "0123456789abcdef0123456789abcdef";

    fn allowed(host: &str) -> Arc<ProxyConfig> {
        Arc::new(ProxyConfig::new(&policy(NetMode::AllowList, &[host], Vec::new(), None)).unwrap())
    }

    async fn serve_with(
        config: Arc<ProxyConfig>,
    ) -> (
        tokio::net::UnixStream,
        tokio::task::JoinHandle<io::Result<()>>,
    ) {
        let (server, client) = UnixStream::pair().unwrap();
        let task = tokio::spawn(serve(server, config, Arc::from(TOKEN)));
        (client, task)
    }

    async fn serve_with_token(
        token: &str,
    ) -> (
        tokio::net::UnixStream,
        tokio::task::JoinHandle<io::Result<()>>,
    ) {
        let (server, client) = UnixStream::pair().unwrap();
        let task = tokio::spawn(serve(server, allowed("example.com"), Arc::from(token)));
        (client, task)
    }

    #[tokio::test]
    async fn a_transport_with_a_token_refuses_a_request_without_one() {
        let (mut client, task) = serve_with_token("0123456789abcdef0123456789abcdef").await;
        client
            .write_all(b"GET http://other.test/ HTTP/1.1\r\nHost: other.test\r\n\r\n")
            .await
            .unwrap();
        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 401 "),
            "an unauthorized request must be refused before the policy answers: {}",
            String::from_utf8_lossy(&response)
        );
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn a_transport_with_a_token_refuses_the_wrong_one() {
        let (mut client, task) = serve_with_token(TOKEN).await;
        let credential = basic_credential("ffffffffffffffffffffffffffffffff");
        let head = format!(
            "GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\nProxy-Authorization: Basic {credential}\r\n\r\n"
        );
        client.write_all(head.as_bytes()).await.unwrap();
        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 401 "),
            "a wrong credential must be refused: {}",
            String::from_utf8_lossy(&response)
        );
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn a_transport_with_a_token_passes_a_request_that_carries_it_to_the_policy() {
        let (mut client, task) = serve_with_token("0123456789abcdef0123456789abcdef").await;
        let credential = basic_credential("0123456789abcdef0123456789abcdef");
        let head = format!(
            "GET http://other.test/ HTTP/1.1\r\nHost: other.test\r\nProxy-Authorization: Basic {credential}\r\n\r\n"
        );
        client.write_all(head.as_bytes()).await.unwrap();
        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 403 "),
            "with the token the policy decides, and it denies this host: {}",
            String::from_utf8_lossy(&response)
        );
        task.await.unwrap().unwrap();
    }

    async fn read_until(stream: &mut (impl AsyncRead + Unpin), marker: &[u8]) -> Vec<u8> {
        let mut buffer = Vec::new();
        loop {
            if buffer.windows(marker.len()).any(|window| window == marker) {
                return buffer;
            }
            let mut chunk = [0u8; 1024];
            let read = timeout(Duration::from_secs(5), stream.read(&mut chunk))
                .await
                .unwrap()
                .unwrap();
            if read == 0 {
                return buffer;
            }
            buffer.extend_from_slice(&chunk[..read]);
        }
    }

    #[test]
    fn an_authority_with_a_path_or_query_is_refused() {
        for authority in ["example.com/path", "example.com?x", "example.com#x"] {
            assert!(
                parse_authority(authority, 80).is_err(),
                "{authority} is not a host and a port"
            );
        }
    }

    #[tokio::test]
    async fn a_head_that_ends_past_the_limit_is_refused() {
        let (mut client, task) = serve_with(allowed("example.com")).await;
        // Written without its terminator and larger than the limit, so the parser reaches the limit
        // with the head incomplete rather than accepting one that arrived in the same read.
        let mut head = format!(
            "GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\nProxy-Authorization: Basic {}\r\nX-Big: ",
            basic_credential(TOKEN)
        )
        .into_bytes();
        head.extend(std::iter::repeat_n(b'a', HEADER_LIMIT + 8));
        let _ = client.write_all(&head).await;
        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 431 "),
            "a head past the limit is refused before any policy runs: {}",
            String::from_utf8_lossy(&response)
        );
        // The refusal is also a failure of the connection, so a host that logs `serve`'s result
        // sees a head it could not parse rather than a request it answered.
        assert!(task.await.unwrap().is_err());
    }

    #[tokio::test]
    async fn a_half_head_is_closed_at_the_header_timeout_and_a_full_head_is_answered() {
        assert_eq!(
            HEADER_READ_TIMEOUT,
            Duration::from_secs(10),
            "the production header deadline is the documented ten seconds"
        );
        let short = Duration::from_millis(100);
        let config = allowed("other.test");

        // A connection that sends less than a full head must be closed once its deadline passes
        // rather than holding a task and descriptor forever.
        let (server, mut client) = UnixStream::pair().unwrap();
        let task = tokio::spawn(serve_with_header_timeout(
            server,
            Arc::clone(&config),
            Arc::from(TOKEN),
            short,
        ));
        client
            .write_all(b"GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\n")
            .await
            .unwrap();
        let mut chunk = [0u8; 64];
        match timeout(Duration::from_secs(2), client.read(&mut chunk)).await {
            Ok(Ok(0)) | Ok(Err(_)) => {}
            Ok(Ok(read)) => panic!(
                "a partial head was answered instead of timed out: {}",
                String::from_utf8_lossy(&chunk[..read])
            ),
            Err(_) => panic!("a partial request head stayed open past the header timeout"),
        }
        assert!(
            task.await.unwrap().is_err(),
            "the timed-out connection reports its failure"
        );

        // A head that arrives whole inside the same deadline still gets the policy's answer.
        let (server, mut client) = UnixStream::pair().unwrap();
        let task = tokio::spawn(serve_with_header_timeout(
            server,
            config,
            Arc::from(TOKEN),
            short,
        ));
        let credential = basic_credential(TOKEN);
        let head = format!(
            "GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\nProxy-Authorization: Basic {credential}\r\n\r\n"
        );
        client.write_all(head.as_bytes()).await.unwrap();
        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 403 "),
            "a complete head inside the deadline is answered by the policy: {}",
            String::from_utf8_lossy(&response)
        );
        task.await.unwrap().unwrap();
    }
}
