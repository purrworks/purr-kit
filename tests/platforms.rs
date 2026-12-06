//! What a caller can reach where this crate has no Unix.
//!
//! The file is empty on Linux and macOS, and the Windows job in `.github/workflows/ci.yml` is the
//! only one that compiles it. `RemoteTarget::uds` does not exist here — `src/sandbox/host/remote`
//! gates it with `#[cfg(unix)]` — so a Windows caller of a remote boundary has one transport, and
//! these are the answers its targets and its processes give.
//!
//! Two arms under `src/` compile only on a platform that is not Unix, and both are exercised here:
//! `Remote::connect` builds its client without a Unix-socket branch, and
//! `sandbox/host/supervisor/exit.rs` reports an exit with a code and no signal. The rest of what a
//! Windows endpoint answers with — `Confine` validation, `NetPolicy::narrows_to` — is
//! platform-independent and already asserted in `src/sandbox/tests.rs`; repeating it here would be a
//! test for the sake of one.

#![cfg(not(unix))]
#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use purr_kit::error::ErrorKind;
use purr_kit::sandbox::host::local::Local;
use purr_kit::sandbox::host::remote::{Remote, RemoteTarget};
use purr_kit::sandbox::proto::{Credential, PROTOCOL_HEADER, PROTOCOL_VERSION};
use purr_kit::sandbox::{Backend, Confine, ExitReason, Sandbox, SessionSpec};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Answer one capabilities request, then close.
async fn answer_capabilities(listener: TcpListener) {
    let (mut stream, _) = listener.accept().await.unwrap();
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        match stream.read(&mut byte).await {
            Ok(1) => head.push(byte[0]),
            _ => break,
        }
    }
    let body = format!(
        r#"{{"protocol":{PROTOCOL_VERSION},"host":"platforms-fixture","enforcement":{{}},"features":{{"signal":true}}}}"#
    );
    let answer = format!(
        "HTTP/1.1 200 OK\r\n{PROTOCOL_HEADER}: {PROTOCOL_VERSION}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(answer.as_bytes()).await.unwrap();
    let _ = stream.shutdown().await;
}

#[tokio::test]
async fn an_https_target_is_accepted_and_dialled() {
    // https is accepted for any host, because the token and the boundary cross the network inside TLS.
    // The peer here is not a TLS server: accepting and closing makes the handshake fail, and a
    // failure at the endpoint is what proves the target itself was accepted and a socket was opened.
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let address = listener.local_addr().unwrap();
    let peer = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        drop(stream);
    });
    let refused = Remote::connect(
        RemoteTarget::tcp(&format!("https://{address}/")).unwrap(),
        Credential::None,
    )
    .await
    .unwrap_err();
    peer.await.unwrap();

    assert_eq!(
        refused.field.as_deref(),
        Some("endpoint"),
        "https is a scheme a target may be: {refused}"
    );
    assert_ne!(refused.kind, ErrorKind::Unusable);
}

#[tokio::test]
async fn a_plain_http_target_on_loopback_is_accepted_and_answered() {
    // Loopback is where plain HTTP is allowed, and a Windows caller reaches it over the branch of
    // `Remote::connect` that has no Unix socket. The answer is a hand-written capabilities report:
    // what is asserted is that the client got there and stored what the endpoint claimed.
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let address = listener.local_addr().unwrap();
    let endpoint = tokio::spawn(answer_capabilities(listener));

    let remote = Remote::connect(
        RemoteTarget::tcp(&format!("http://{address}/")).unwrap(),
        Credential::None,
    )
    .await
    .unwrap();
    endpoint.await.unwrap();

    assert!(
        remote.capabilities().features.signal,
        "the report's non-default field reached the client instead of being replaced by a default"
    );
}

#[tokio::test]
async fn plain_http_to_a_host_that_is_not_loopback_is_refused_at_the_target() {
    // A boundary request and a token in the clear are the two things a remote boundary must not hand
    // to the network. This is refused before a socket is opened, so it needs no network to assert.
    let refused = Remote::connect(
        RemoteTarget::tcp("http://192.0.2.1:8080").unwrap(),
        Credential::None,
    )
    .await
    .unwrap_err();

    assert_eq!(refused.kind, ErrorKind::Unusable);
    assert_eq!(
        refused.field.as_deref(),
        Some("target"),
        "the refusal names the target, not a handshake that never happened: {refused}"
    );
}

#[tokio::test]
async fn a_process_that_exits_reports_a_code_and_no_signal() {
    // The `#[cfg(not(unix))]` arm of `sandbox/host/supervisor/exit.rs`: Windows reports a code and
    // no signal, so a caller branching on `ExitReason::Signaled` can never reach that branch here.
    let manager = Sandbox::new(Local::new())
        .open(&Confine::default())
        .await
        .unwrap();
    let session = manager
        .start(SessionSpec {
            id: "platforms-exit".to_owned(),
            argv: vec!["cmd".to_owned(), "/C".to_owned(), "exit 7".to_owned()],
            ..SessionSpec::default()
        })
        .await
        .unwrap();
    let exit = session.wait().await.unwrap();
    session.close().await.unwrap();
    manager.close().await.unwrap();

    assert_eq!(exit.code, Some(7));
    assert_eq!(exit.signal, None, "Windows has no signal to report");
    assert_eq!(exit.reason, ExitReason::Exited);
}
