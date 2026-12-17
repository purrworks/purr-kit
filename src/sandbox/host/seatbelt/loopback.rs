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

use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};

use super::super::proxy::{ProxyConfig, serve, token};
use super::super::supervisor::managed::Guard;
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::NetPolicy;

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
        let task = tokio::spawn(accept(listener, config, token, halted));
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

/// Accept connections until the boundary is closed.
async fn accept(
    listener: TcpListener,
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
        while connections.try_join_next().is_some() {}
        let config = Arc::clone(&config);
        let token = Arc::clone(&token);
        let mut halted = halted.clone();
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

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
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

    #[test]
    fn a_token_is_sixteen_bytes_of_hex_drawn_afresh() {
        let first = super::super::super::proxy::token().unwrap();
        let second = super::super::super::proxy::token().unwrap();
        assert_eq!(first.len(), 32);
        assert!(first.chars().all(|character| character.is_ascii_hexdigit()));
        assert_ne!(first, second, "two boundaries must not share a token");
    }
}
