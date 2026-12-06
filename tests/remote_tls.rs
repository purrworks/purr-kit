//! What the client half promises over TLS, against an endpoint that terminates it.
//!
//! `remote_host.rs` drives the pair over plain loopback, which is a deployment a Unix socket's file
//! mode or a caller's own loopback already protects. This file reaches the same endpoint through a
//! TLS acceptor built here, with a certificate minted here and trusted only by this test's client: a
//! client that merely builds proves nothing, so the test counts the handshakes the acceptor completed
//! and runs capabilities to close through them.

#![cfg(all(
    feature = "sandbox-local",
    feature = "sandbox-remote",
    feature = "sandbox-serve"
))]
#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use purr_kit::error::ErrorKind;
use purr_kit::sandbox::host::local::Local;
use purr_kit::sandbox::host::remote::{Remote, RemoteTarget};
use purr_kit::sandbox::proto::Credential;
use purr_kit::sandbox::serve::Endpoint;
use purr_kit::sandbox::{Backend, Confine, ExitReason, Sandbox, Session, SessionSpec};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;
use tokio_rustls::rustls::ServerConfig;
use tokio_rustls::rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};

/// One page, as the protocol defines it.
const PAGE: usize = 64 * 1024;

/// A command line both platforms have, so a test can name a program without naming a shell.
fn shell(script: &str) -> Vec<String> {
    if cfg!(unix) {
        vec!["sh".to_owned(), "-c".to_owned(), script.to_owned()]
    } else {
        vec!["cmd".to_owned(), "/C".to_owned(), script.to_owned()]
    }
}

/// A command line that copies its input to its output, so a test can see what it wrote arrive.
fn echo_stdin() -> Vec<String> {
    if cfg!(unix) {
        // `read` and `printf` are builtins, so this names no program at all.
        shell(r#"while IFS= read -r line; do printf '%s\n' "$line"; done"#)
    } else {
        // `findstr` is Windows' filter that reads until its input closes.
        vec!["findstr".to_owned(), ".".to_owned()]
    }
}

fn spec(argv: Vec<String>) -> SessionSpec {
    SessionSpec {
        stdin: true,
        argv,
        ..SessionSpec::default()
    }
}

/// Run a test against a deadline, so a promise that stops holding reports a failure instead of hanging.
async fn within<F: Future>(future: F) -> F::Output {
    tokio::time::timeout(Duration::from_secs(60), future)
        .await
        .unwrap()
}

async fn read_all(session: &dyn Session) -> Vec<u8> {
    let mut after = 0;
    let mut bytes = Vec::new();
    loop {
        let page = session.read(after, PAGE).await.unwrap();
        for chunk in &page.chunks {
            bytes.extend_from_slice(&chunk.bytes);
        }
        if page.eof {
            return bytes;
        }
        assert!(
            page.next_seq > after,
            "a page that is not the end must move the cursor"
        );
        after = page.next_seq;
    }
}

/// An endpoint behind a TLS acceptor built from a certificate this test mints, and its address.
///
/// The certificate names both loopback spellings, so the client verifies the host it dials rather than
/// being told to accept any name. The returned client trusts that certificate as a root and nothing
/// else: a successful request therefore proves the handshake, not that a client was built.
async fn serve_tls() -> (String, reqwest::Client, Arc<AtomicUsize>) {
    let certified =
        rcgen::generate_simple_self_signed(vec!["localhost".to_owned(), "127.0.0.1".to_owned()])
            .unwrap();
    let root = reqwest::Certificate::from_pem(certified.cert.pem().as_bytes()).unwrap();
    // `reqwest` was asked for `rustls-no-provider`, and a provider that is linked but not installed is
    // a panic on the first handshake. This is the test's binary, so the test installs it.
    let _ = tokio_rustls::rustls::crypto::ring::default_provider().install_default();
    let config = ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(
            vec![certified.cert.der().clone()],
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
                certified.signing_key.serialize_der(),
            )),
        )
        .unwrap();
    let acceptor = TlsAcceptor::from(Arc::new(config));

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let address = listener.local_addr().unwrap();
    let endpoint = Arc::new(Endpoint::new(Sandbox::new(Local::new())));
    let handshakes = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&handshakes);
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            let acceptor = acceptor.clone();
            let endpoint = Arc::clone(&endpoint);
            let counted = Arc::clone(&counted);
            tokio::spawn(async move {
                let Ok(tls) = acceptor.accept(stream).await else {
                    return;
                };
                counted.fetch_add(1, Ordering::Relaxed);
                // A connection that ends with an error is the client hanging up at the end.
                let _ = endpoint.serve(tls).await;
            });
        }
    });

    let client = reqwest::Client::builder()
        .add_root_certificate(root)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    (format!("https://{address}/"), client, handshakes)
}

#[tokio::test]
async fn a_remote_session_runs_over_tls_to_a_certificate_the_client_trusts() {
    within(async {
        let (address, client, handshakes) = serve_tls().await;
        let remote = Remote::with_client(
            RemoteTarget::tcp(&address).unwrap(),
            Credential::None,
            client,
        )
        .await
        .unwrap();

        assert!(
            handshakes.load(Ordering::Relaxed) >= 1,
            "the client never completed a TLS handshake, so the path was not proved"
        );
        assert_eq!(
            remote.capabilities(),
            Sandbox::new(Local::new()).capabilities(),
            "the copy the client stores is what the endpoint answered"
        );

        let manager = Sandbox::new(remote)
            .open(&Confine::default())
            .await
            .unwrap();
        let session = manager.start(spec(echo_stdin())).await.unwrap();

        session.write(b"ping\n").await.unwrap();
        session.close_input().await.unwrap();
        let output = read_all(session.as_ref()).await;
        assert_eq!(
            String::from_utf8_lossy(&output).trim(),
            "ping",
            "what was written came back through the TLS boundary"
        );

        let exit = session.wait().await.unwrap();
        assert_eq!(exit.reason, ExitReason::Exited);
        assert_eq!(exit.code, Some(0));
        session.close().await.unwrap();
        manager.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn a_target_that_would_carry_a_boundary_in_the_clear_is_refused_before_connecting() {
    within(async {
        let refused = Remote::connect(
            RemoteTarget::tcp("http://192.0.2.1:8080").unwrap(),
            Credential::None,
        )
        .await
        .unwrap_err();
        assert_eq!(refused.kind, ErrorKind::Unusable);
        assert_eq!(refused.field.as_deref(), Some("target"));
    })
    .await;
}
