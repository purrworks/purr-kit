//! The loopback transport the seatbelt host reaches the egress proxy over.
//!
//! bwrap reaches the proxy through a Unix socket a `socat` bridge forwards to; seatbelt has no such
//! bridge, and a sandboxed process speaks HTTP to a proxy URL, so the proxy listens on loopback
//! instead. A loopback port is reachable by any process running as this user, so every request must
//! carry a token drawn for the boundary: the one thing a sandboxed process has that another process
//! does not is the URL it was handed.
//!
//! The policy, the request parsing and the relay are the host's, so they sit in `host::proxy`; what
//! this module supplies is the port a seatbelt sandbox reaches them on.

use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::sync::{Semaphore, watch};
use tokio::task::{JoinHandle, JoinSet};

use super::super::proxy::{ProxyConfig, serve, token};
use super::super::supervisor::managed::Guard;
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::NetPolicy;

/// How many connections one boundary's loopback proxy serves at once.
const MAX_CONNECTIONS: usize = 64;

/// How long the accept loop pauses after refusing a connection over the cap, so a flood cannot spin.
const ACCEPT_BACKOFF: Duration = Duration::from_millis(10);

/// A proxy on loopback, and the one port its boundary's profile names.
pub(super) struct Loopback {
    port: u16,
    url: String,
    stop: watch::Sender<bool>,
    task: JoinHandle<()>,
}

impl Loopback {
    /// Bind loopback and start answering.
    ///
    /// The port is chosen by the kernel so two boundaries can run at once, and it is reported so the
    /// profile can allow exactly that address.
    pub(super) async fn start(net: &NetPolicy) -> Result<Self> {
        Self::start_bounded(net, MAX_CONNECTIONS).await
    }

    /// Bind loopback and start answering, with an explicit connection cap for the accept loop.
    async fn start_bounded(net: &NetPolicy, limit: usize) -> Result<Self> {
        let config = Arc::new(ProxyConfig::new(net)?);
        let token = token()?;
        let listener = match TcpListener::bind(("127.0.0.1", 0)).await {
            Ok(listener) => listener,
            Err(error) => {
                return Err(Error::new(
                    ErrorKind::Unavailable,
                    format!("the egress proxy could not bind loopback: {error}"),
                )
                .at("net"));
            }
        };
        let port = match listener.local_addr() {
            Ok(address) => address.port(),
            Err(error) => {
                return Err(Error::new(
                    ErrorKind::Unavailable,
                    format!("the egress proxy could not read its loopback port: {error}"),
                )
                .at("net"));
            }
        };
        let url = format!("http://{token}@127.0.0.1:{port}");
        let (stop, halted) = watch::channel(false);
        let limit = Arc::new(Semaphore::new(limit));
        let task = tokio::spawn(accept(listener, config, token, halted, limit));
        Ok(Self {
            port,
            url,
            stop,
            task,
        })
    }

    /// The proxy URL the sandbox sets as `HTTP_PROXY`, with the token as userinfo.
    pub(super) fn url(&self) -> &str {
        &self.url
    }

    /// The one loopback port the seatbelt profile has to name.
    pub(super) fn port(&self) -> u16 {
        self.port
    }

    /// Stop accepting, and close every live tunnel.
    ///
    /// The abort reaches a loop parked in `accept`; the channel reaches a task already serving, the
    /// same pair the Unix transport uses. Calling this twice is harmless.
    fn stop(&self) {
        let _ = self.stop.send(true);
        self.task.abort();
    }
}

impl Drop for Loopback {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Guard for Loopback {
    fn stop(&self) {
        Loopback::stop(self);
    }
}

/// Wait out the accept backoff unless the boundary stops first; answers whether to stop.
async fn backoff(halted: &mut watch::Receiver<bool>) -> bool {
    tokio::select! {
        biased;
        _ = halted.changed() => true,
        _ = tokio::time::sleep(ACCEPT_BACKOFF) => false,
    }
}

/// Accept connections until the boundary is closed.
async fn accept(
    listener: TcpListener,
    config: Arc<ProxyConfig>,
    token: Arc<str>,
    mut halted: watch::Receiver<bool>,
    limit: Arc<Semaphore>,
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
                if backoff(&mut halted).await {
                    break;
                }
                continue;
            }
        };
        while connections.try_join_next().is_some() {}
        let Ok(permit) = Arc::clone(&limit).try_acquire_owned() else {
            // At the cap: close the accepted socket and wait briefly before accepting again, so a
            // flood cannot spin this loop; the stop signal still ends it at once.
            drop(stream);
            if backoff(&mut halted).await {
                break;
            }
            continue;
        };
        let config = Arc::clone(&config);
        let token = Arc::clone(&token);
        let mut halted = halted.clone();
        connections.spawn(async move {
            let _permit = permit;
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
    #![expect(
        clippy::expect_used,
        reason = "a deadline that expires is the failure the test is looking for, so it is a panic too"
    )]

    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::Notify;
    use tokio::time::timeout;

    use super::super::super::proxy::basic_credential;
    use super::*;
    use crate::sandbox::{NetMode, NetPolicy};

    fn policy(allow_hosts: &[&str]) -> NetPolicy {
        NetPolicy {
            mode: NetMode::AllowList,
            allow_hosts: allow_hosts
                .iter()
                .map(|entry| (*entry).to_owned())
                .collect(),
            ..NetPolicy::default()
        }
    }

    /// The token the URL carries, which is only reachable there: nothing else exposes it.
    fn url_token(proxy: &Loopback) -> String {
        let (_, rest) = proxy.url().split_once("//").unwrap();
        let (userinfo, _) = rest.split_once('@').unwrap();
        userinfo.to_owned()
    }

    async fn request(proxy: &Loopback, authorization: Option<&str>) -> String {
        let mut client = TcpStream::connect(("127.0.0.1", proxy.port()))
            .await
            .unwrap();
        let mut head =
            "GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\nConnection: close\r\n"
                .to_owned();
        if let Some(value) = authorization {
            head.push_str(&format!("Proxy-Authorization: {value}\r\n"));
        }
        head.push_str("\r\n");
        client.write_all(head.as_bytes()).await.unwrap();
        let mut response = Vec::new();
        timeout(Duration::from_secs(5), client.read_to_end(&mut response))
            .await
            .unwrap()
            .unwrap();
        String::from_utf8(response).unwrap()
    }

    #[tokio::test]
    async fn a_loopback_request_without_the_token_is_refused() {
        let proxy = Loopback::start(&policy(&["allowed.example"]))
            .await
            .unwrap();
        let response = request(&proxy, None).await;
        assert!(
            response.starts_with("HTTP/1.1 401 "),
            "a request without the token must be refused before the policy runs: {response}"
        );
    }

    #[tokio::test]
    async fn another_boundarys_token_does_not_open_this_one() {
        let first = Loopback::start(&policy(&["allowed.example"]))
            .await
            .unwrap();
        let second = Loopback::start(&policy(&["allowed.example"]))
            .await
            .unwrap();
        let credential = format!("Basic {}", basic_credential(&url_token(&first)));
        let response = request(&second, Some(&credential)).await;
        assert!(
            response.starts_with("HTTP/1.1 401 "),
            "a token drawn for one boundary must not be accepted by another: {response}"
        );
    }

    #[tokio::test]
    async fn the_token_lets_the_policy_answer_for_the_destination() {
        let proxy = Loopback::start(&policy(&["allowed.example"]))
            .await
            .unwrap();
        let credential = format!("Basic {}", basic_credential(&url_token(&proxy)));
        let response = request(&proxy, Some(&credential)).await;
        assert!(
            response.starts_with("HTTP/1.1 403 "),
            "a request that carries the token must reach the policy, which denies `example.com`: {response}"
        );
    }

    #[tokio::test]
    async fn the_url_carries_the_token_as_userinfo_and_the_bound_port() {
        let proxy = Loopback::start(&policy(&["allowed.example"]))
            .await
            .unwrap();
        let token = url_token(&proxy);
        assert_eq!(
            proxy.url(),
            format!("http://{token}@127.0.0.1:{}", proxy.port())
        );
    }

    #[tokio::test]
    async fn connections_past_the_cap_are_refused_without_blocking_shutdown() {
        let origin = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let origin_port = origin.local_addr().unwrap().port();
        let reached = Arc::new(Notify::new());
        let origin_task = tokio::spawn({
            let reached = Arc::clone(&reached);
            async move {
                let (_stream, _) = origin.accept().await.unwrap();
                reached.notify_one();
                // Keep the forwarded request open so the proxy's connection task keeps its permit.
                std::future::pending::<()>().await;
            }
        });
        let proxy = Loopback::start_bounded(&policy(&[&format!("127.0.0.1:{origin_port}")]), 1)
            .await
            .unwrap();

        let credential = format!("Basic {}", basic_credential(&url_token(&proxy)));
        let mut held = TcpStream::connect(("127.0.0.1", proxy.port()))
            .await
            .unwrap();
        let head = format!(
            "GET http://127.0.0.1:{origin_port}/ HTTP/1.1\r\nHost: 127.0.0.1:{origin_port}\r\n\
             Proxy-Authorization: {credential}\r\n\r\n"
        );
        held.write_all(head.as_bytes()).await.unwrap();
        timeout(Duration::from_secs(5), reached.notified())
            .await
            .expect("the first connection was not forwarded");

        // The only permit is held by the forwarded connection, so the next one is accepted and closed
        // rather than spawned.
        let mut refused = TcpStream::connect(("127.0.0.1", proxy.port()))
            .await
            .unwrap();
        let mut byte = [0u8; 1];
        match timeout(Duration::from_secs(2), refused.read(&mut byte))
            .await
            .expect("a connection over the cap stayed open")
        {
            Ok(0) | Err(_) => {}
            Ok(read) => panic!("a connection over the cap received {read} byte(s)"),
        }

        // Stopping reaches the accept loop and drops the live task without waiting on its permit.
        proxy.stop();
        match timeout(Duration::from_secs(2), held.read(&mut byte))
            .await
            .expect("stopping a saturated proxy hung")
        {
            Ok(0) | Err(_) => {}
            Ok(read) => panic!("a stopped proxy relayed {read} byte(s)"),
        }
        origin_task.abort();
    }

    #[test]
    fn a_token_is_sixteen_bytes_of_hex_drawn_afresh() {
        let first = super::super::super::proxy::token().unwrap();
        let second = super::super::super::proxy::token().unwrap();
        assert_eq!(first.len(), 32);
        assert!(first.chars().all(|character| character.is_ascii_hexdigit()));
        assert_ne!(first, second, "two boundaries must not share a token");
    }
}
