//! What the client half promises against a real endpoint, on a real socket.
//!
//! The unit tests in `serve` assert the bytes the endpoint writes and the ones in `proto` assert that
//! a shape survives serde. These drive the pair: an [`Endpoint`] on a loopback listener runs the
//! `local` host, a [`Remote`] connects to it, and a session goes from capabilities to close. A frame
//! that reads correctly on both sides and a connection dropped mid-page look the same until the
//! requests are actually sent, which is the reason this file exists.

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
use std::time::Duration;

use purr_kit::error::ErrorKind;
use purr_kit::sandbox::host::local::Local;
use purr_kit::sandbox::host::remote::{Remote, RemoteTarget};
use purr_kit::sandbox::proto::Credential;
use purr_kit::sandbox::serve::Endpoint;
use purr_kit::sandbox::{Backend, Confine, ExitReason, Sandbox, Session, SessionExit, SessionSpec};
use tokio::net::TcpListener;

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

/// A command line that writes more than one page and exits.
fn two_pages() -> Vec<String> {
    if cfg!(unix) {
        shell(r#"i=0; while [ "$i" -lt 8192 ]; do printf '0123456789abcdef'; i=$((i+1)); done"#)
    } else {
        shell(r#"for /L %i in (1,1,8192) do @echo 0123456789abcdef"#)
    }
}

fn spec(argv: Vec<String>) -> SessionSpec {
    SessionSpec {
        stdin: true,
        argv,
        ..SessionSpec::default()
    }
}

/// The endpoint on a loopback port, and the address to reach it at.
async fn serve(sandbox: Sandbox<Local>, credential: Credential) -> String {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let address = listener.local_addr().unwrap();
    let endpoint = Arc::new(Endpoint::with_credential(sandbox, credential));
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            let endpoint = Arc::clone(&endpoint);
            tokio::spawn(async move {
                // A connection that ends with an error is the client hanging up in most tests.
                let _ = endpoint.serve(stream).await;
            });
        }
    });
    format!("http://{address}/")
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
        let taken = page
            .chunks
            .iter()
            .map(|chunk| chunk.bytes.len())
            .sum::<usize>();
        assert!(taken <= PAGE, "one answer carried {taken} bytes");
        for chunk in &page.chunks {
            assert!(
                chunk.seq >= after,
                "a chunk arrived behind the cursor it was asked for"
            );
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

#[tokio::test]
async fn a_remote_session_runs_from_capabilities_to_close() {
    within(async {
        let address = serve(Sandbox::new(Local::new()), Credential::None).await;
        let remote = Remote::connect(RemoteTarget::tcp(&address).unwrap(), Credential::None)
            .await
            .unwrap();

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
        assert!(!session.id().is_empty(), "the endpoint assigns an id");

        session.write(b"ping\n").await.unwrap();
        session.close_input().await.unwrap();
        let output = read_all(session.as_ref()).await;
        assert_eq!(
            String::from_utf8_lossy(&output).trim(),
            "ping",
            "what was written came back through the boundary"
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
async fn a_session_longer_than_one_page_is_read_across_answers() {
    within(async {
        let address = serve(Sandbox::new(Local::new()), Credential::None).await;
        let remote = Remote::connect(RemoteTarget::tcp(&address).unwrap(), Credential::None)
            .await
            .unwrap();
        let manager = Sandbox::new(remote)
            .open(&Confine::default())
            .await
            .unwrap();
        let session = manager.start(spec(two_pages())).await.unwrap();

        let mut after = 0;
        let mut pages = 0;
        let mut total = 0;
        loop {
            let page = session.read(after, PAGE).await.unwrap();
            let taken = page
                .chunks
                .iter()
                .map(|chunk| chunk.bytes.len())
                .sum::<usize>();
            assert!(taken <= PAGE, "one answer carried {taken} bytes");
            pages += 1;
            total += taken;
            if page.eof {
                break;
            }
            assert!(page.next_seq > after, "a non-final page must advance");
            after = page.next_seq;
            assert!(pages < 100, "the run did not finish in 100 pages");
        }
        assert!(
            total > PAGE,
            "the run carried {total} bytes in {pages} answers, so it never crossed a page"
        );

        let exit = session.wait().await.unwrap();
        assert_eq!(
            exit,
            SessionExit {
                code: Some(0),
                signal: None,
                reason: ExitReason::Exited,
            }
        );
        session.close().await.unwrap();
        manager.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn a_bearer_endpoint_refuses_the_wrong_token_and_admits_the_right_one() {
    within(async {
        let address = serve(
            Sandbox::new(Local::new()),
            Credential::Bearer("right".to_owned()),
        )
        .await;
        let refused = Remote::connect(
            RemoteTarget::tcp(&address).unwrap(),
            Credential::Bearer("wrong".to_owned()),
        )
        .await
        .unwrap_err();
        assert_eq!(refused.kind, ErrorKind::Denied);
        assert_eq!(refused.field.as_deref(), Some("authorization"));

        let admitted = Remote::connect(
            RemoteTarget::tcp(&address).unwrap(),
            Credential::Bearer("right".to_owned()),
        )
        .await
        .unwrap();
        assert_eq!(
            admitted.capabilities(),
            Sandbox::new(Local::new()).capabilities()
        );
    })
    .await;
}

#[tokio::test]
async fn an_endpoint_speaking_another_protocol_is_refused() {
    within(async {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let body = r#"{"protocol":2,"host":"impostor","enforcement":{},"features":{}}"#;
            let answer = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\npurr-sandbox-protocol: 1\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            use tokio::io::AsyncWriteExt;
            let _ = stream.write_all(answer.as_bytes()).await;
        });
        let refused = Remote::connect(
            RemoteTarget::tcp(&format!("http://{address}/")).unwrap(),
            Credential::None,
        )
        .await
        .unwrap_err();
        assert_eq!(refused.kind, ErrorKind::Unusable);
        assert_eq!(refused.field.as_deref(), Some("protocol"));
        assert!(
            refused.message.contains("protocol 2"),
            "the refusal names what the endpoint speaks: {}",
            refused.message
        );
    })
    .await;
}

#[tokio::test]
async fn an_answer_that_names_another_protocol_is_refused_rather_than_decoded() {
    // Two shapes, both after a successful `connect`: a body under a version the client does not read,
    // and a body that names no version at all. The first request is refused either way, so a client
    // that only checked at `connect` would answer with the wrong vocabulary here.
    for header in ["purr-sandbox-protocol: 2\r\n", ""] {
        within(async {
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let address = listener.local_addr().unwrap();
            tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let body = r#"{"protocol":1,"host":"impostor","enforcement":{},"features":{}}"#;
                let answer = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n{header}content-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                use tokio::io::AsyncWriteExt;
                let _ = stream.write_all(answer.as_bytes()).await;
            });
            let refused = Remote::connect(
                RemoteTarget::tcp(&format!("http://{address}/")).unwrap(),
                Credential::None,
            )
            .await
            .unwrap_err();
            assert_eq!(refused.kind, ErrorKind::Unusable);
            assert_eq!(refused.field.as_deref(), Some("protocol"));
        })
        .await;
    }
}

#[tokio::test]
async fn a_target_that_may_not_carry_a_token_is_refused_before_connecting() {
    within(async {
        for target in [
            RemoteTarget::tcp("http://example.com/sandbox/").unwrap(),
            RemoteTarget::tcp("ftp://example.com/").unwrap(),
        ] {
            let refused = Remote::connect(target, Credential::Bearer("token".to_owned()))
                .await
                .unwrap_err();
            assert_eq!(refused.kind, ErrorKind::Unusable);
            assert_eq!(refused.field.as_deref(), Some("target"));
        }
        // A string that is not a URL at all is the same kind of configuration mistake.
        assert!(RemoteTarget::tcp("127.0.0.1:8080").is_err());
    })
    .await;
}

#[cfg(unix)]
#[tokio::test]
async fn a_unix_socket_carries_the_same_session() {
    within(async {
        use std::time::{SystemTime, UNIX_EPOCH};
        use tokio::net::UnixListener;

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "purr-kit-remote-{}-{unique}.sock",
            std::process::id()
        ));
        let listener = UnixListener::bind(&path).unwrap();
        let endpoint = Arc::new(Endpoint::new(Sandbox::new(Local::new())));
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let endpoint = Arc::clone(&endpoint);
                tokio::spawn(async move {
                    let _ = endpoint.serve(stream).await;
                });
            }
        });

        let remote = Remote::connect(RemoteTarget::uds(path.clone()), Credential::None)
            .await
            .unwrap();
        assert_eq!(
            remote.capabilities(),
            Sandbox::new(Local::new()).capabilities()
        );
        let manager = Sandbox::new(remote)
            .open(&Confine::default())
            .await
            .unwrap();
        let session = manager
            .start(spec(shell("printf 'through the socket\\n'")))
            .await
            .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&read_all(session.as_ref()).await).trim(),
            "through the socket"
        );
        let exit = session.wait().await.unwrap();
        assert_eq!(exit.reason, ExitReason::Exited);
        session.close().await.unwrap();
        manager.close().await.unwrap();
        std::fs::remove_file(&path).ok();
    })
    .await;
}
