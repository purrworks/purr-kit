//! bwrap's way into the host-side egress proxy: a Unix socket a `socat` bridge forwards to.
//!
//! The policy, the request parsing and the relay are the host's, so they sit in `host::proxy`; what
//! this module supplies is where a bwrap sandbox reaches them. bwrap has no proxy of its own and its
//! network namespace has no route out, so the socket's directory is bind-mounted into the sandbox at
//! [`PROXY_DIR`], and a `socat` inside it bridges loopback to that socket: [`ProxyEndpoint`] carries
//! the two paths the bridge needs, and the profile's wrapper starts `socat` before execing the
//! session's own argv.
//!
//! The socket's directory is 0700, which keeps other local users out, but bwrap keeps the caller's
//! uid and `/tmp` is reachable from a boundary that can read the host: another sandbox of the same
//! user could open the socket too. So this transport draws a token per boundary, as the seatbelt
//! loopback one does, and every request must carry it in `Proxy-Authorization`. The sandbox is handed
//! the token only through its proxy URL's userinfo; nothing else that can open the socket knows it.
//!
//! The file carries no gate of its own: the `mod` line in `bwrap` compiles it only for
//! `sandbox-bwrap` on Linux, so every item here is written without one.

use std::io;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::net::UnixListener;
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};

use super::super::proxy::{ProxyConfig, serve, token};
use super::super::supervisor::managed::Guard;
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::NetPolicy;

/// Where the host-side proxy's socket directory is mounted inside the sandbox.
///
/// Under `/dev`, which bwrap replaces with a tmpfs of its own: a mount point can be created there
/// however read-only the rest of the root is, and a top-level path cannot be created at all when
/// `/` is the host, bound read-only.
pub(super) const PROXY_DIR: &str = "/dev/purr-kit";

/// Where the sandbox reaches the host's egress proxy.
///
/// The socket is a Unix domain socket under `host_dir`, mounted at `socket` read-only. `socat`
/// listens on `127.0.0.1:port` inside the sandbox and forwards to it, and `shell` is the program
/// that starts `socat` and then execs the session's own argv.
#[derive(Clone)]
pub(super) struct ProxyEndpoint {
    pub(super) host_dir: PathBuf,
    pub(super) socket: String,
    pub(super) port: u16,
    /// The proxy URL the sandbox sets as `HTTP_PROXY`, with the boundary token as userinfo.
    pub(super) url: String,
    pub(super) socat: PathBuf,
    pub(super) shell: PathBuf,
}

/// The socket file's name inside [`PROXY_DIR`], and the loopback port `socat` listens on.
const SANDBOX_SOCKET: &str = "egress.sock";
const SANDBOX_PORT: u16 = 18_080;

/// Makes a temp directory name unique without a dependency.
static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

/// One running proxy, and the socket it is reachable at.
pub(super) struct Proxy {
    host_dir: PathBuf,
    socket_host: PathBuf,
    token: Arc<str>,
    stop: watch::Sender<bool>,
    task: JoinHandle<()>,
}

impl Proxy {
    /// Bind the socket and start answering.
    pub(super) fn start(net: &NetPolicy) -> Result<Self> {
        let config = Arc::new(ProxyConfig::new(net)?);
        let token = token()?;
        let (host_dir, socket_host) = socket_dir()?;
        let listener = match UnixListener::bind(&socket_host) {
            Ok(listener) => listener,
            Err(error) => {
                let _ = std::fs::remove_dir_all(&host_dir);
                return Err(Error::new(
                    ErrorKind::Unavailable,
                    format!("the bwrap egress proxy could not bind its socket: {error}"),
                )
                .at("net"));
            }
        };
        // The directory is 0700, so no other user can reach the socket; the socket's own mode keeps
        // it that way if the directory is ever replaced or its mode changed underneath us. Another
        // sandbox of the same user is kept out by the boundary token every request must carry.
        if let Err(error) =
            std::fs::set_permissions(&socket_host, std::fs::Permissions::from_mode(0o600))
        {
            let _ = std::fs::remove_file(&socket_host);
            let _ = std::fs::remove_dir_all(&host_dir);
            return Err(Error::new(
                ErrorKind::Unavailable,
                format!("the bwrap egress proxy could not secure its socket: {error}"),
            )
            .at("net"));
        }
        let (stop, halted) = watch::channel(false);
        let task = tokio::spawn(accept(listener, config, Arc::clone(&token), halted));
        Ok(Self {
            host_dir,
            socket_host,
            token,
            stop,
            task,
        })
    }

    /// Where the sandbox reaches this proxy, once its bridge tools are known.
    pub(super) fn endpoint(&self, socat: PathBuf, shell: PathBuf) -> ProxyEndpoint {
        ProxyEndpoint {
            host_dir: self.host_dir.clone(),
            socket: format!("{PROXY_DIR}/{SANDBOX_SOCKET}"),
            port: SANDBOX_PORT,
            url: format!("http://{}@127.0.0.1:{SANDBOX_PORT}", self.token),
            socat,
            shell,
        }
    }

    /// The host-side socket, for a test that speaks the proxy directly.
    #[cfg(test)]
    fn socket_host(&self) -> &std::path::Path {
        &self.socket_host
    }

    /// Stop accepting, close every live tunnel, and remove the socket's directory.
    ///
    /// A tunnel is a task on this runtime too, and aborting the accept loop would leave it relaying
    /// after the boundary was released: the channel is what reaches it, the abort is what reaches a
    /// loop parked in `accept`. Calling this twice is harmless, which is what makes `close` and
    /// `Drop` both able to call it.
    fn stop(&self) {
        let _ = self.stop.send(true);
        self.task.abort();
        // The directory is the one the host made, and the socket is the only entry in it. Removing
        // the file first keeps a failed directory removal from leaving a stale socket behind.
        let _ = std::fs::remove_file(&self.socket_host);
        let _ = std::fs::remove_dir_all(&self.host_dir);
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Guard for Proxy {
    fn stop(&self) {
        Proxy::stop(self);
    }
}

/// The host side of the proxy, before the sandbox bridge is built.
fn socket_dir() -> Result<(PathBuf, PathBuf)> {
    let base = std::env::temp_dir();
    for _ in 0..64 {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let name = format!(
            "purr-kit-bwrap-{}-{stamp}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        );
        let dir = base.join(name);
        // Created at 0700 rather than created and then narrowed: a directory that exists for even a
        // moment at the umask's mode is one another local user can traverse to the socket this user
        // is about to bind. The `chmod` after it is the guarantee, because a strict umask masks the
        // mode handed to `mkdir` too.
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        match builder.create(&dir) {
            Ok(()) => {
                // The directory is the only thing between another local user and a socket that
                // speaks for this boundary, so its mode is set rather than inherited from the
                // umask. 0700 also means only this user can traverse it to reach the socket.
                let mode = std::fs::Permissions::from_mode(0o700);
                std::fs::set_permissions(&dir, mode).map_err(|error| {
                    let _ = std::fs::remove_dir_all(&dir);
                    Error::new(
                        ErrorKind::Unavailable,
                        format!(
                            "the bwrap egress proxy could not secure its socket directory: {error}"
                        ),
                    )
                    .at("net")
                })?;
                return Ok((dir.clone(), dir.join("egress.sock")));
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(Error::new(
                    ErrorKind::Unavailable,
                    format!(
                        "the bwrap egress proxy could not create its socket directory: {error}"
                    ),
                )
                .at("net"));
            }
        }
    }
    Err(Error::new(
        ErrorKind::Unavailable,
        "the bwrap egress proxy could not find an unused socket directory",
    )
    .at("net"))
}

/// Accept connections until the boundary is closed.
async fn accept(
    listener: UnixListener,
    config: Arc<ProxyConfig>,
    token: Arc<str>,
    mut halted: watch::Receiver<bool>,
) {
    let mut connections = JoinSet::new();
    loop {
        let accepted = tokio::select! {
            biased;
            _ = halted.changed() => break,
            accepted = listener.accept() => accepted,
        };
        let stream = match accepted {
            Ok((stream, _)) => stream,
            Err(_) => {
                // One connection's failure — a descriptor limit, a peer that vanished before
                // accept returned — must not end the boundary's listener. A short pause keeps a
                // permanently broken listener from spinning, while a stop still wakes the select.
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                continue;
            }
        };
        // Reap here rather than in the select: a `join_next` held across the spawn below would
        // borrow the set the spawn needs.
        while connections.try_join_next().is_some() {}
        let config = Arc::clone(&config);
        let token = Arc::clone(&token);
        let mut halted = halted.clone();
        // The same signal closes a tunnel that is already relaying, and the initial check covers a
        // stop that landed between the clone and this task being polled. The set owns the task, so
        // dropping it on the way out aborts whatever the signal did not reach yet.
        connections.spawn(async move {
            if *halted.borrow_and_update() {
                return;
            }
            tokio::select! {
                biased;
                _ = halted.changed() => {}
                _ = serve(stream, config, token) => {}
            }
        });
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use std::time::Duration;

    use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, UnixStream};
    use tokio::task::JoinHandle;
    use tokio::time::timeout;

    use super::super::super::proxy::{BODY_LIMIT, basic_credential, head_end};
    use super::*;
    use crate::sandbox::{NetMode, NetPolicy, NetRule};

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

    fn authorization(proxy: &Proxy) -> String {
        format!(
            "Proxy-Authorization: Basic {}\r\n",
            basic_credential(&proxy.token)
        )
    }

    fn authorized(proxy: &Proxy, head: &str) -> Vec<u8> {
        format!("{head}{}\r\n", authorization(proxy)).into_bytes()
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

    async fn echo_server() -> (u16, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let task = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buffer = [0u8; 64];
            loop {
                let read = stream.read(&mut buffer).await.unwrap();
                if read == 0 {
                    break;
                }
                stream.write_all(&buffer[..read]).await.unwrap();
            }
        });
        (port, task)
    }

    #[tokio::test]
    async fn an_allow_list_tunnels_a_permitted_connect() {
        let (port, server) = echo_server().await;
        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &[&format!("127.0.0.1:{port}")],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(&authorized(
                &proxy,
                &format!("CONNECT 127.0.0.1:{port} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"),
            ))
            .await
            .unwrap();

        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&response)
        );

        client.write_all(b"ping").await.unwrap();
        let mut echoed = [0u8; 4];
        timeout(Duration::from_secs(5), client.read_exact(&mut echoed))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(&echoed, b"ping");
        server.abort();
    }

    #[tokio::test]
    async fn an_allow_list_refuses_a_connect_it_did_not_name() {
        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &["example.com"],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(&authorized(
                &proxy,
                "CONNECT 127.0.0.1:9 HTTP/1.1\r\nHost: 127.0.0.1:9\r\n",
            ))
            .await
            .unwrap();

        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 403"),
            "{}",
            String::from_utf8_lossy(&response)
        );
    }

    #[tokio::test]
    async fn an_upstream_that_asks_for_credentials_is_refused_rather_than_relayed() {
        // The challenge names a credential this boundary has none of, and the header that carries it
        // is stripped on the way through, so the refusal is reported instead of passed on.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_port = listener.local_addr().unwrap().port();
        let upstream = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let _ = read_until(&mut stream, b"\r\n\r\n").await;
            stream
                .write_all(
                    b"HTTP/1.1 407 Proxy Authentication Required\r\n\
                      Proxy-Authenticate: Basic realm=\"upstream\"\r\n\
                      Content-Length: 0\r\n\r\n",
                )
                .await
                .unwrap();
        });

        let proxy = Proxy::start(&policy(
            NetMode::Proxy,
            &[],
            Vec::new(),
            Some(&format!("http://127.0.0.1:{upstream_port}")),
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(&authorized(
                &proxy,
                "CONNECT 127.0.0.1:443 HTTP/1.1\r\nHost: 127.0.0.1:443\r\n",
            ))
            .await
            .unwrap();

        let response = read_until(&mut client, b"\r\n\r\n").await;
        let head = String::from_utf8_lossy(&response).to_ascii_lowercase();
        assert!(head.starts_with("http/1.1 502"), "{head}");
        assert!(!head.contains("proxy-authenticate"), "{head}");
        upstream.await.unwrap();
    }

    #[tokio::test]
    async fn a_proxy_relays_a_connect_through_its_upstream() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_port = listener.local_addr().unwrap().port();
        let upstream = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let head = read_until(&mut stream, b"\r\n\r\n").await;
            assert!(
                head.starts_with(b"CONNECT 127.0.0.1:443"),
                "{}",
                String::from_utf8_lossy(&head)
            );
            stream
                .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                .await
                .unwrap();
            let mut buffer = [0u8; 64];
            let read = stream.read(&mut buffer).await.unwrap();
            stream.write_all(&buffer[..read]).await.unwrap();
        });

        let proxy = Proxy::start(&policy(
            NetMode::Proxy,
            &[],
            Vec::new(),
            Some(&format!("http://127.0.0.1:{upstream_port}")),
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(&authorized(
                &proxy,
                "CONNECT 127.0.0.1:443 HTTP/1.1\r\nHost: 127.0.0.1:443\r\n",
            ))
            .await
            .unwrap();
        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&response)
        );

        client.write_all(b"ping").await.unwrap();
        let mut echoed = [0u8; 4];
        timeout(Duration::from_secs(5), client.read_exact(&mut echoed))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(&echoed, b"ping");
        upstream.await.unwrap();
    }

    #[tokio::test]
    async fn an_allow_list_rewrites_a_forward_request_for_its_origin() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let origin = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let head = read_until(&mut stream, b"\r\n\r\n").await;
            assert!(
                head.starts_with(b"GET /path HTTP/1.1"),
                "{}",
                String::from_utf8_lossy(&head)
            );
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .unwrap();
        });

        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &[&format!("127.0.0.1:{port}")],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(&authorized(
                &proxy,
                &format!("GET http://127.0.0.1:{port}/path HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"),
            ))
            .await
            .unwrap();

        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&response)
        );
        origin.await.unwrap();
    }

    #[tokio::test]
    async fn a_header_the_connection_names_is_not_forwarded() {
        // RFC 9110: a field named by `Connection` is hop-by-hop, so the next hop must not read it.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let origin = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let head = read_until(&mut stream, b"\r\n\r\n").await;
            let head = String::from_utf8_lossy(&head).to_ascii_lowercase();
            assert!(
                !head.contains("x-boundary"),
                "a header the connection named was forwarded: {head}"
            );
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                .await
                .unwrap();
        });

        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &[&format!("127.0.0.1:{port}")],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(&authorized(
                &proxy,
                &format!(
                    "GET http://127.0.0.1:{port}/ HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
                     Connection: X-Boundary\r\nX-Boundary: secret\r\n"
                ),
            ))
            .await
            .unwrap();

        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&response)
        );
        origin.await.unwrap();
    }

    #[tokio::test]
    async fn a_head_answer_keeps_the_length_the_origin_declared() {
        // A HEAD answer is the header: hyper writes no length of its own when there is no body, so
        // the one the origin declared is the whole of what the client learns.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let origin = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let head = read_until(&mut stream, b"\r\n\r\n").await;
            assert!(
                head.starts_with(b"HEAD "),
                "{}",
                String::from_utf8_lossy(&head)
            );
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\n")
                .await
                .unwrap();
        });

        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &[&format!("127.0.0.1:{port}")],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(&authorized(
                &proxy,
                &format!("HEAD http://127.0.0.1:{port}/ HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"),
            ))
            .await
            .unwrap();

        let response = read_until(&mut client, b"\r\n\r\n").await;
        let head = String::from_utf8_lossy(&response).to_ascii_lowercase();
        assert!(response.starts_with(b"HTTP/1.1 200"), "{head}");
        assert!(
            head.contains("content-length: 6"),
            "the declared length was lost: {head}"
        );
        origin.await.unwrap();
    }

    #[tokio::test]
    async fn a_forwarded_request_carries_the_host_it_was_dialled_for() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let origin = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let head = read_until(&mut stream, b"\r\n\r\n").await;
            let head = String::from_utf8_lossy(&head).to_ascii_lowercase();
            assert!(
                head.contains(&format!("host: 127.0.0.1:{port}")),
                "the dialled authority is the Host header: {head}"
            );
            assert!(
                !head.contains("internal.test"),
                "a client cannot name one host in the target and another in Host: {head}"
            );
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                .await
                .unwrap();
        });

        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &[&format!("127.0.0.1:{port}")],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(&authorized(
                &proxy,
                &format!("GET http://127.0.0.1:{port}/ HTTP/1.1\r\nHost: internal.test\r\n"),
            ))
            .await
            .unwrap();
        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&response)
        );
        origin.await.unwrap();
    }

    #[tokio::test]
    async fn a_request_pipelined_behind_the_first_never_reaches_the_server() {
        // An upstream proxy honours the target each request names, so relaying the bytes behind the
        // first request would let a client reach a destination no rule in this boundary permitted.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_port = listener.local_addr().unwrap().port();
        let (report, mut reported) = tokio::sync::mpsc::channel::<Vec<u8>>(1);
        let upstream = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            // The head read can carry the first bytes behind it, so what it kept past the head is
            // part of what the proxy forwarded.
            let received = read_until(&mut stream, b"\r\n\r\n").await;
            let end = head_end(&received).unwrap();
            let head = String::from_utf8_lossy(&received[..end]).to_ascii_lowercase();
            assert!(head.starts_with("get http://allowed.test/a"), "{head}");
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .await
                .unwrap();
            let mut after = received[end..].to_vec();
            let mut chunk = [0u8; 256];
            while let Ok(Ok(read)) =
                timeout(Duration::from_millis(300), stream.read(&mut chunk)).await
            {
                if read == 0 {
                    break;
                }
                after.extend_from_slice(&chunk[..read]);
            }
            let _ = report.send(after).await;
        });

        let proxy = Proxy::start(&policy(
            NetMode::Proxy,
            &[],
            Vec::new(),
            Some(&format!("http://127.0.0.1:{upstream_port}")),
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        let mut pipelined = authorized(
            &proxy,
            "GET http://allowed.test/a HTTP/1.1\r\nHost: allowed.test\r\n",
        );
        pipelined
            .extend_from_slice(b"GET http://blocked.test/b HTTP/1.1\r\nHost: blocked.test\r\n\r\n");
        client.write_all(&pipelined).await.unwrap();

        let response = read_until(&mut client, b"ok").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&response)
        );
        let after = reported.recv().await.unwrap();
        assert!(
            after.is_empty(),
            "the second request was relayed: {}",
            String::from_utf8_lossy(&after)
        );
        upstream.await.unwrap();
    }

    #[tokio::test]
    async fn a_body_is_bounded_by_the_length_the_request_declared() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (report, mut reported) = tokio::sync::mpsc::channel::<Vec<u8>>(1);
        let origin = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut received = Vec::new();
            let mut chunk = [0u8; 64];
            let end = loop {
                if let Some(end) = head_end(&received) {
                    break end;
                }
                let read = stream.read(&mut chunk).await.unwrap();
                assert!(read > 0, "the proxy closed before it wrote the request");
                received.extend_from_slice(&chunk[..read]);
            };
            let head = String::from_utf8_lossy(&received[..end]).to_ascii_lowercase();
            assert!(head.contains("connection: close"), "{head}");
            assert!(!head.contains("keep-alive"), "{head}");
            assert_eq!(head.matches("content-length: 3").count(), 1, "{head}");
            while received.len() < end + 3 {
                let read = stream.read(&mut chunk).await.unwrap();
                assert!(read > 0, "the proxy closed before it wrote the body");
                received.extend_from_slice(&chunk[..read]);
            }
            let _ = report.send(received[end..end + 3].to_vec()).await;
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .unwrap();
        });

        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &[&format!("127.0.0.1:{port}")],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(
                format!(
                    "POST http://127.0.0.1:{port}/ HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
                     Content-Length: 3\r\nConnection: keep-alive\r\n{}\r\nabc\
                     GET http://blocked.test/ HTTP/1.1\r\nHost: blocked.test\r\n\r\n",
                    authorization(&proxy)
                )
                .as_bytes(),
            )
            .await
            .unwrap();

        let response = read_until(&mut client, b"ok").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&response)
        );
        assert_eq!(reported.recv().await.unwrap(), b"abc");
        // One request is what this proxy answered for: the connection closes with it, and the
        // request pipelined behind the body never reaches this side either.
        let head = String::from_utf8_lossy(&response).to_ascii_lowercase();
        assert!(head.contains("connection: close"), "{head}");
        let mut after = [0u8; 64];
        let read = timeout(Duration::from_millis(300), client.read(&mut after))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(read, 0, "the proxy relayed a request behind the first");
        origin.await.unwrap();
    }

    #[tokio::test]
    async fn a_chunked_body_reaches_the_origin() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (report, mut reported) = tokio::sync::mpsc::channel::<Vec<u8>>(1);
        let origin = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut received = Vec::new();
            let mut chunk = [0u8; 1024];
            let end = loop {
                if let Some(end) = head_end(&received) {
                    break end;
                }
                let read = stream.read(&mut chunk).await.unwrap();
                assert!(read > 0, "the proxy closed before it wrote the request");
                received.extend_from_slice(&chunk[..read]);
            };
            let head = String::from_utf8_lossy(&received[..end]).to_ascii_lowercase();
            // The origin reads a length and no chunk framing, because the proxy is what read the
            // chunks: a body it forwards is the body it has already bounded.
            assert!(!head.contains("transfer-encoding"), "{head}");
            assert_eq!(head.matches("content-length: 4").count(), 1, "{head}");
            while received.len() < end + 4 {
                let read = stream.read(&mut chunk).await.unwrap();
                assert!(read > 0, "the proxy closed before it wrote the body");
                received.extend_from_slice(&chunk[..read]);
            }
            let _ = report.send(received[end..end + 4].to_vec()).await;
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .unwrap();
        });

        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &["127.0.0.1"],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(
                format!(
                    "POST http://127.0.0.1:{port}/ HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
                     Transfer-Encoding: chunked\r\n{}\r\n2\r\nab\r\n2\r\ncd\r\n0\r\n\r\n",
                    authorization(&proxy)
                )
                .as_bytes(),
            )
            .await
            .unwrap();

        let response = read_until(&mut client, b"ok").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&response)
        );
        assert_eq!(reported.recv().await.unwrap(), b"abcd");
        origin.await.unwrap();
    }

    #[tokio::test]
    async fn a_body_past_the_cap_is_refused_before_anything_is_dialled() {
        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &["127.0.0.1"],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(&authorized(
                &proxy,
                "POST http://127.0.0.1:9/ HTTP/1.1\r\nHost: 127.0.0.1:9\r\nContent-Length: 1048577\r\n",
            ))
            .await
            .unwrap();
        // Fed from a task that stays open once it has written: the answer is written back on the
        // same connection, and a half-closed client would have ended it before that.
        let (mut reader, mut writer) = client.into_split();
        let body = tokio::spawn(async move {
            let _ = writer.write_all(&vec![b'a'; BODY_LIMIT + 1]).await;
            std::future::pending::<()>().await;
        });

        // 400 rather than 502: the body was refused for its size, before anything was dialled.
        let response = read_until(&mut reader, b"\r\n\r\n").await;
        let response = String::from_utf8_lossy(&response);
        assert!(response.starts_with("HTTP/1.1 400"), "{response}");
        assert!(!response.contains("502"), "{response}");
        body.abort();
    }

    #[tokio::test]
    async fn a_header_with_a_bare_carriage_return_is_refused() {
        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &["127.0.0.1"],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(&authorized(
                &proxy,
                "GET http://127.0.0.1:9/ HTTP/1.1\r\nHost: 127.0.0.1:9\r\nX-Split: left\rright\r\n",
            ))
            .await
            .unwrap();

        // A lone `\r` would end the header line the client meant and start one of its choosing
        // inside the origin's request, so the value is refused rather than passed on.
        let response = read_until(&mut client, b"\r\n\r\n").await;
        let response = String::from_utf8_lossy(&response);
        assert!(response.starts_with("HTTP/1.1 400"), "{response}");
    }

    #[test]
    fn the_socket_directory_is_reachable_only_by_this_user() {
        let (dir, socket) = socket_dir().unwrap();
        let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "another user must not reach the proxy socket");
        assert_eq!(socket, dir.join("egress.sock"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn the_proxy_socket_is_reachable_only_by_this_user() {
        let proxy = Proxy::start(&policy(NetMode::AllowList, &[], Vec::new(), None)).unwrap();
        let mode = std::fs::metadata(proxy.socket_host())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            mode, 0o600,
            "another user must not speak through the socket"
        );
    }

    #[tokio::test]
    async fn stopping_the_proxy_closes_a_live_tunnel() {
        let (port, server) = echo_server().await;
        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &[&format!("127.0.0.1:{port}")],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(&authorized(
                &proxy,
                &format!("CONNECT 127.0.0.1:{port} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"),
            ))
            .await
            .unwrap();
        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&response)
        );
        client.write_all(b"ping").await.unwrap();
        let mut echoed = [0u8; 4];
        timeout(Duration::from_secs(5), client.read_exact(&mut echoed))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(&echoed, b"ping");

        proxy.stop();

        // The tunnel was relaying and is now closed, so the next read is an end of stream rather
        // than another byte forwarded after the boundary was released.
        let mut byte = [0u8; 1];
        match timeout(Duration::from_secs(5), client.read(&mut byte))
            .await
            .unwrap()
        {
            Ok(0) => {}
            Ok(read) => panic!("a stopped proxy relayed {read} byte(s)"),
            Err(error) => assert_eq!(error.kind(), io::ErrorKind::ConnectionReset),
        }
        server.abort();
    }

    #[tokio::test]
    async fn a_request_without_the_token_is_refused() {
        let proxy = Proxy::start(&policy(
            NetMode::AllowList,
            &["example.com"],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(proxy.socket_host()).await.unwrap();
        client
            .write_all(b"CONNECT 127.0.0.1:9 HTTP/1.1\r\nHost: 127.0.0.1:9\r\n\r\n")
            .await
            .unwrap();
        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 401"),
            "a request without the boundary token must be refused before the policy runs: {}",
            String::from_utf8_lossy(&response)
        );

        let mut wrong = UnixStream::connect(proxy.socket_host()).await.unwrap();
        wrong
            .write_all(
                format!(
                    "CONNECT 127.0.0.1:9 HTTP/1.1\r\nHost: 127.0.0.1:9\r\nProxy-Authorization: Basic {}\r\n\r\n",
                    basic_credential("not-this-boundary")
                )
                .as_bytes(),
            )
            .await
            .unwrap();
        let response = read_until(&mut wrong, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 401"),
            "a wrong token must be refused: {}",
            String::from_utf8_lossy(&response)
        );
    }

    #[tokio::test]
    async fn another_boundarys_token_does_not_open_this_one() {
        let first = Proxy::start(&policy(
            NetMode::AllowList,
            &["example.com"],
            Vec::new(),
            None,
        ))
        .unwrap();
        let second = Proxy::start(&policy(
            NetMode::AllowList,
            &["example.com"],
            Vec::new(),
            None,
        ))
        .unwrap();
        let mut client = UnixStream::connect(second.socket_host()).await.unwrap();
        let credential = basic_credential(&first.token);
        client
            .write_all(
                format!(
                    "CONNECT 127.0.0.1:9 HTTP/1.1\r\nHost: 127.0.0.1:9\r\nProxy-Authorization: Basic {credential}\r\n\r\n"
                )
                .as_bytes(),
            )
            .await
            .unwrap();
        let response = read_until(&mut client, b"\r\n\r\n").await;
        assert!(
            response.starts_with(b"HTTP/1.1 401"),
            "one boundary's token must not open another's socket: {}",
            String::from_utf8_lossy(&response)
        );
    }

    #[tokio::test]
    async fn the_endpoint_url_carries_the_boundary_token() {
        let proxy = Proxy::start(&policy(NetMode::AllowList, &[], Vec::new(), None)).unwrap();
        let endpoint = proxy.endpoint(
            std::path::PathBuf::from("/usr/bin/socat"),
            std::path::PathBuf::from("/bin/sh"),
        );
        assert_eq!(
            endpoint.url,
            format!("http://{}@127.0.0.1:{SANDBOX_PORT}", proxy.token)
        );
    }
}
