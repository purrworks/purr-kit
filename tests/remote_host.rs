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
#[cfg(unix)]
use purr_kit::sandbox::SessionStream;
use purr_kit::sandbox::host::local::Local;
use purr_kit::sandbox::host::remote::{Remote, RemoteTarget};
use purr_kit::sandbox::proto::{Credential, PROTOCOL_HEADER, PROTOCOL_VERSION};
use purr_kit::sandbox::serve::Endpoint;
use purr_kit::sandbox::{
    Backend, Confine, ExitReason, NetMode, NetPolicy, Sandbox, Session, SessionExit, SessionSpec,
};
use tokio::net::{TcpListener, TcpStream};

/// Reply to a request, once the request has been read.
///
/// A socket closed with the request still unread is a reset on Windows, and the client would then see
/// a broken connection instead of the answer the fixture exists to send.
async fn reply(stream: &mut TcpStream, bytes: &[u8]) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        match stream.read(&mut byte).await {
            Ok(1) => head.push(byte[0]),
            _ => break,
        }
    }
    let _ = stream.write_all(bytes).await;
    let _ = stream.shutdown().await;
}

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

/// A program's path on the test host, because the session's cleared environment has no `PATH`.
#[cfg(unix)]
fn program(name: &str) -> String {
    let on_path = std::env::var_os("PATH").and_then(|path| {
        std::env::split_paths(&path)
            .map(|directory| directory.join(name))
            .find(|candidate| candidate.is_file())
    });
    let found = on_path.or_else(|| {
        ["/bin", "/usr/bin"]
            .iter()
            .map(|directory| std::path::Path::new(directory).join(name))
            .find(|candidate| candidate.is_file())
    });
    found
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|| name.to_owned())
}

/// A command line that stays alive long enough for another test step to observe it.
#[cfg(unix)]
fn sleeping() -> Vec<String> {
    vec![program("sleep"), "30".to_owned()]
}

/// A command line that stays alive long enough for another test step to observe it.
#[cfg(not(unix))]
fn sleeping() -> Vec<String> {
    // The session's environment is cleared, so `cmd` cannot find `ping` through PATH; name the
    // absolute binary from `SystemRoot` just as `program` does on Unix.
    let ping = std::env::var_os("SystemRoot")
        .map(std::path::PathBuf::from)
        .map(|root| root.join("System32").join("ping.exe"))
        .filter(|path| path.is_file());
    match ping {
        Some(path) => vec![
            path.to_string_lossy().into_owned(),
            "-n".to_owned(),
            "31".to_owned(),
            "127.0.0.1".to_owned(),
        ],
        None => shell("ping -n 31 127.0.0.1 >NUL"),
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
/// How many bytes the fixture below writes, which is between two and three pages.
const WRITTEN: usize = if cfg!(windows) {
    // `echo` appends a line ending to each of the 8192 lines.
    8192 * (16 + 2)
} else {
    8192 * 16
};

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
            // `max_bytes` is a ceiling, not a promise: a page is as large as what the host had
            // read, which is the pipe's business rather than the client's. So the count of answers
            // is bounded by the output, one byte an answer at the absurd end, and by nothing else.
            assert!(
                !page.chunks.is_empty(),
                "answer {pages} carried no bytes and was not the end"
            );
            assert!(page.next_seq > after, "a non-final page must advance");
            after = page.next_seq;
            assert!(
                pages <= WRITTEN,
                "the run took {pages} answers for {WRITTEN} bytes, so answers are not carrying what the host read"
            );
        }
        assert_eq!(
            total, WRITTEN,
            "the run carried {total} bytes in {pages} answers, and wrote {WRITTEN}"
        );
        assert!(pages >= 2, "the run finished in one answer, so no page was crossed");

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

#[cfg(unix)]
#[tokio::test]
async fn a_page_of_many_interleaved_chunks_is_split_across_answers() {
    within(async {
        // Alternating streams with a pause between writes keeps each write in its own chunk, so the
        // session holds more than one page's worth of chunks while carrying only a few hundred bytes.
        let sleep = program("sleep");
        let script = format!(
            r#"i=0; while [ "$i" -lt 100 ]; do printf a; {sleep} 0.005; printf b >&2; {sleep} 0.005; i=$((i+1)); done"#
        );
        let address = serve(Sandbox::new(Local::new()), Credential::None).await;
        let remote = Remote::connect(RemoteTarget::tcp(&address).unwrap(), Credential::None)
            .await
            .unwrap();
        let manager = Sandbox::new(remote)
            .open(&Confine::default())
            .await
            .unwrap();
        let session = manager.start(spec(shell(&script))).await.unwrap();

        let mut after = 0;
        let mut pages = 0;
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        loop {
            let page = session.read(after, PAGE).await.unwrap();
            assert!(
                page.chunks.len() <= 64,
                "one answer carried {} chunks",
                page.chunks.len()
            );
            pages += 1;
            for chunk in &page.chunks {
                match chunk.stream {
                    SessionStream::Stdout => stdout.extend_from_slice(&chunk.bytes),
                    SessionStream::Stderr => stderr.extend_from_slice(&chunk.bytes),
                    SessionStream::Tty => panic!("no pty was asked for"),
                }
            }
            if page.eof {
                break;
            }
            assert!(page.next_seq > after, "a non-final page must advance");
            after = page.next_seq;
        }
        assert_eq!(stdout, vec![b'a'; 100]);
        assert_eq!(stderr, vec![b'b'; 100]);
        assert!(pages >= 2, "the chunk bound did not split the page");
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
        let stranger = PROTOCOL_VERSION + 1;
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let body = format!(
                r#"{{"protocol":{stranger},"host":"impostor","enforcement":{{}},"features":{{}}}}"#
            );
            let answer = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n{PROTOCOL_HEADER}: {PROTOCOL_VERSION}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            reply(&mut stream, answer.as_bytes()).await;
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
            refused
                .message
                .contains(&format!("protocol {stranger}")),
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
    let cases = [
        (
            format!("{PROTOCOL_HEADER}: {}\r\n", PROTOCOL_VERSION + 1),
            PROTOCOL_VERSION,
        ),
        (
            format!("{PROTOCOL_HEADER}: {PROTOCOL_VERSION}\r\n"),
            PROTOCOL_VERSION - 1,
        ),
        (String::new(), PROTOCOL_VERSION),
    ];
    for (header, spoken) in cases {
        within(async {
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let address = listener.local_addr().unwrap();
            tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let body = format!(
                    r#"{{"protocol":{spoken},"host":"impostor","enforcement":{{}},"features":{{}}}}"#
                );
                let answer = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n{header}content-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                reply(&mut stream, answer.as_bytes()).await;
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

#[tokio::test]
async fn closing_a_remote_boundary_twice_is_not_an_error() {
    within(async {
        let address = serve(Sandbox::new(Local::new()), Credential::None).await;
        let remote = Remote::connect(RemoteTarget::tcp(&address).unwrap(), Credential::None)
            .await
            .unwrap();
        let manager = Sandbox::new(remote)
            .open(&Confine::default())
            .await
            .unwrap();
        manager.close().await.unwrap();
        manager.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn a_boundary_the_endpoint_cannot_keep_is_refused_before_it_is_asked_for() {
    within(async {
        let address = serve(Sandbox::new(Local::new()), Credential::None).await;
        let remote = Remote::connect(RemoteTarget::tcp(&address).unwrap(), Credential::None)
            .await
            .unwrap();

        // The `local` host confines no network, so a boundary that names one is refused against the
        // capabilities the endpoint reported — before a boundary request is sent, not after it is
        // opened and found to be impossible.
        let refused = Sandbox::new(remote)
            .open(&Confine {
                net: NetPolicy {
                    mode: NetMode::DenyAll,
                    ..NetPolicy::default()
                },
                ..Confine::default()
            })
            .await;
        let Err(error) = refused else {
            panic!("a boundary the endpoint cannot keep was opened anyway");
        };
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert!(
            error.message.contains("network mode"),
            "the refusal did not name the dimension: {}",
            error.message
        );
    })
    .await;
}

#[tokio::test]
async fn the_client_does_not_print_the_token_it_carries() {
    within(async {
        let token = "a-token-that-must-not-be-printed";
        let address = serve(
            Sandbox::new(Local::new()),
            Credential::Bearer(token.to_owned()),
        )
        .await;
        let remote = Remote::connect(
            RemoteTarget::tcp(&address).unwrap(),
            Credential::Bearer(token.to_owned()),
        )
        .await
        .unwrap();

        let printed = format!("{remote:?}");
        assert!(
            !printed.contains(token),
            "the client's Debug printed its credential: {printed}"
        );
    })
    .await;
}

#[tokio::test]
async fn an_answer_that_redirects_is_refused_rather_than_followed() {
    // A redirect is not part of the protocol: following one would carry the boundary request — and the
    // page that answers it — to a host the target never named. The second listener is the proof: it
    // must never be dialled.
    within(async {
        let elsewhere = Arc::new(TcpListener::bind(("127.0.0.1", 0)).await.unwrap());
        let elsewhere_address = elsewhere.local_addr().unwrap();
        let dialled = Arc::clone(&elsewhere);
        tokio::spawn(async move {
            if let Ok((mut stream, _)) = dialled.accept().await {
                use tokio::io::AsyncWriteExt;
                let _ = stream
                    .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}")
                    .await;
            }
        });
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let answer = format!(
                "HTTP/1.1 307 Temporary Redirect\r\nlocation: http://{elsewhere_address}/\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            );
            reply(&mut stream, answer.as_bytes()).await;
        });

        let refused = Remote::connect(
            RemoteTarget::tcp(&format!("http://{address}/")).unwrap(),
            Credential::None,
        )
        .await
        .unwrap_err();
        assert_eq!(refused.kind, ErrorKind::Unusable);
        assert_eq!(refused.field.as_deref(), Some("status"));

        assert!(
            tokio::time::timeout(Duration::from_millis(300), elsewhere.accept())
                .await
                .is_err(),
            "the client followed a redirect to a host the target never named"
        );
    })
    .await;
}

#[tokio::test]
async fn an_answer_larger_than_one_page_is_refused_rather_than_held() {
    // A page is bounded when it is encoded, so an answer past that size is the endpoint's fault, and
    // the client refuses it while reading rather than holding whatever arrives.
    within(async {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let filler = "x".repeat(2 * PAGE);
            let answer = format!(
                "HTTP/1.1 200 OK\r\n{PROTOCOL_HEADER}: {PROTOCOL_VERSION}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{filler}",
                filler.len()
            );
            reply(&mut stream, answer.as_bytes()).await;
        });

        let refused = Remote::connect(
            RemoteTarget::tcp(&format!("http://{address}/")).unwrap(),
            Credential::None,
        )
        .await
        .unwrap_err();
        assert_eq!(refused.kind, ErrorKind::Unusable);
        assert_eq!(refused.field.as_deref(), Some("body"));
    })
    .await;
}

#[tokio::test]
async fn a_manager_cannot_terminate_a_session_in_another_boundary() {
    within(async {
        let address = serve(Sandbox::new(Local::new()), Credential::None).await;
        let remote = Remote::connect(RemoteTarget::tcp(&address).unwrap(), Credential::None)
            .await
            .unwrap();
        let sandbox = Sandbox::new(remote);
        let first = sandbox.open(&Confine::default()).await.unwrap();
        let second = sandbox.open(&Confine::default()).await.unwrap();
        let session = second.start(spec(sleeping())).await.unwrap();

        let error = first.terminate(session.id()).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::NotFound, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("id"));
        assert!(
            tokio::time::timeout(Duration::from_millis(150), session.wait())
                .await
                .is_err(),
            "the session was ended through another boundary's manager"
        );

        second.terminate(session.id()).await.unwrap();
        let exit = within(session.wait()).await.unwrap();
        assert_eq!(exit.reason, ExitReason::Terminated);
        session.close().await.unwrap();
        first.close().await.unwrap();
        second.close().await.unwrap();
    })
    .await;
}

/// A session id reused in another boundary is not reachable through an old manager or session
/// handle that still carries the old boundary and the same id.
#[tokio::test]
async fn an_old_boundary_handle_cannot_reach_a_reused_session_id_in_another_boundary() {
    within(async {
        let address = serve(Sandbox::new(Local::new()), Credential::None).await;
        let remote = Remote::connect(RemoteTarget::tcp(&address).unwrap(), Credential::None)
            .await
            .unwrap();
        let sandbox = Sandbox::new(remote);
        let first = sandbox.open(&Confine::default()).await.unwrap();
        let second = sandbox.open(&Confine::default()).await.unwrap();

        let old = first
            .start(SessionSpec {
                id: "job".to_owned(),
                ..spec(echo_stdin())
            })
            .await
            .unwrap();
        old.write(b"old-line\n").await.unwrap();
        old.close_input().await.unwrap();
        let old_output = read_all(old.as_ref()).await;
        assert_eq!(
            String::from_utf8_lossy(&old_output).trim(),
            "old-line",
            "the old session did not produce its own output"
        );
        let old_exit = old.wait().await.unwrap();
        assert_eq!(old_exit.reason, ExitReason::Exited);

        let new = second
            .start(SessionSpec {
                id: "job".to_owned(),
                ..spec(echo_stdin())
            })
            .await
            .unwrap();
        assert_eq!(new.id(), "job");

        // The old manager has no local filter; its request names the old boundary, so the endpoint
        // must not route it to the session that reused the id in the new boundary.
        assert_eq!(
            first.terminate("job").await.unwrap_err().kind,
            ErrorKind::NotFound
        );

        // Every old session handle path names the old boundary too and must report not found.
        assert_eq!(
            old.read(0, PAGE).await.unwrap_err().kind,
            ErrorKind::NotFound
        );
        assert_eq!(
            old.write(b"from-old\n").await.unwrap_err().kind,
            ErrorKind::NotFound
        );
        assert_eq!(
            old.close_input().await.unwrap_err().kind,
            ErrorKind::NotFound
        );
        assert_eq!(old.terminate().await.unwrap_err().kind, ErrorKind::NotFound);
        let old_state = tokio::time::timeout(Duration::from_secs(5), old.wait()).await;
        let error = match old_state {
            Ok(result) => result.unwrap_err(),
            Err(_) => panic!("the old handle waited on the new session"),
        };
        assert_eq!(error.kind, ErrorKind::NotFound);
        // Closing an already-absent old session is idempotent and must not close the new one.
        old.close().await.unwrap();

        // The new session is still alive and unaffected by all of the above.
        new.write(b"new-line\n").await.unwrap();
        new.close_input().await.unwrap();
        let new_output = read_all(new.as_ref()).await;
        assert_eq!(
            String::from_utf8_lossy(&new_output).trim(),
            "new-line",
            "an old handle closed, wrote or terminated the new session"
        );
        assert_eq!(
            first.terminate("job").await.unwrap_err().kind,
            ErrorKind::NotFound
        );

        let new_exit = new.wait().await.unwrap();
        assert_eq!(new_exit.reason, ExitReason::Exited);
        new.close().await.unwrap();
        first.close().await.unwrap();
        second.close().await.unwrap();
    })
    .await;
}

/// The child half of [`connect_does_not_use_an_environment_proxy`].
///
/// The proxy variables are process-wide, so the proof runs a nested test process with them set
/// rather than changing this process's environment, which is unsafe in the 2024 edition.
#[tokio::test]
async fn environment_proxy_probe_child() {
    let Ok(target) = std::env::var("PURR_KIT_PROXY_TEST_TARGET") else {
        return;
    };
    let result = Remote::connect(
        RemoteTarget::tcp(&target).unwrap(),
        Credential::Bearer("boundary-token".to_owned()),
    )
    .await;
    assert!(result.is_err(), "the dead direct target should not connect");
}

#[tokio::test]
async fn connect_does_not_use_an_environment_proxy() {
    use std::sync::atomic::{AtomicBool, Ordering};

    within(async {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let proxy = listener.local_addr().unwrap();
        let dialled = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&dialled);
        let proxy_task = tokio::spawn(async move {
            if let Ok((mut stream, _)) = listener.accept().await {
                use tokio::io::AsyncWriteExt;
                flag.store(true, Ordering::SeqCst);
                let _ = stream
                    .write_all(b"HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\n\r\n")
                    .await;
            }
        });

        // A port nothing listens on, so a direct dial fails and only a proxy dial reaches `proxy`.
        let dead = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let target = format!("http://{}/", dead.local_addr().unwrap());
        drop(dead);

        let exe = std::env::current_exe().unwrap();
        let output = tokio::task::spawn_blocking(move || {
            std::process::Command::new(exe)
                .arg("--exact")
                .arg("environment_proxy_probe_child")
                .arg("--nocapture")
                .env("PURR_KIT_PROXY_TEST_TARGET", &target)
                .env("HTTP_PROXY", format!("http://{proxy}"))
                .env("http_proxy", format!("http://{proxy}"))
                .env("HTTPS_PROXY", format!("http://{proxy}"))
                .env("https_proxy", format!("http://{proxy}"))
                .env("ALL_PROXY", format!("http://{proxy}"))
                .env("all_proxy", format!("http://{proxy}"))
                .env_remove("NO_PROXY")
                .env_remove("no_proxy")
                .output()
        })
        .await
        .unwrap()
        .unwrap();

        assert!(
            output.status.success(),
            "the child probe failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !dialled.load(Ordering::SeqCst),
            "Remote::connect sent the credential through an environment proxy at {proxy}"
        );
        proxy_task.abort();
    })
    .await;
}
