//! Who a connection serves, and what stopping the accept loop does not stop.
//!
//! `src/sandbox/serve/tests.rs` answers as an `Identity` it constructed, and `tests/remote_host.rs`
//! drives a real endpoint. What neither does is the step between: a socket's peer credential is the
//! only way a real deployment learns a uid, and the only code that reads one today lives in
//! `examples/serve/main.rs`, which no test runs. The first test drives that step, and then the rule
//! it exists to serve — a connection served as somebody else cannot name the boundary it opened.
//!
//! The second is the other half of the deployment story. `docs/sandbox.md` says an endpoint that
//! stops accepting does not stop the sessions already running, because a child belongs to the host
//! that spawned it rather than to the accept loop. That is a decision rather than an accident, and
//! it is pinned here: adding a `kill_on_drop` has to move this test and the document together.
//!
//! Both tests are Unix-only. A peer credential is a property of a Unix socket, and so is the file
//! mode that makes one user's socket unreachable by another's.

#![cfg(all(
    unix,
    feature = "sandbox-local",
    feature = "sandbox-remote",
    feature = "sandbox-serve"
))]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::future::Future;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use purr_kit::sandbox::host::local::Local;
use purr_kit::sandbox::host::remote::{Remote, RemoteTarget};
use purr_kit::sandbox::proto::{
    BoundaryRequest, Credential, PROTOCOL_HEADER, PROTOCOL_VERSION, SessionRequest,
};
use purr_kit::sandbox::serve::{Endpoint, Identity};
use purr_kit::sandbox::{Confine, Sandbox, SessionSpec};
use tokio::net::{UnixListener, UnixStream};

/// Run a test against a deadline, so a promise that stops holding reports a failure instead of
/// hanging — and a session the test leaves behind cannot take the suite with it.
async fn within<F: Future>(future: F) -> F::Output {
    tokio::time::timeout(Duration::from_secs(60), future)
        .await
        .unwrap()
}

/// A program by the path `PATH` says it lives at, falling back to the two directories that carry
/// one on a system without a `PATH`.
///
/// A session's environment is cleared, so a bare name like `sleep` is not found by the child even
/// when the test's own `PATH` would find it. Naming the path is what keeps the fixture working
/// where the layout is not FHS.
fn program(name: &str) -> String {
    let on_path = std::env::var_os("PATH").and_then(|path| {
        std::env::split_paths(&path)
            .map(|directory| directory.join(name))
            .find(|candidate| candidate.is_file())
    });
    let found = on_path.or_else(|| {
        ["/bin", "/usr/bin"]
            .iter()
            .map(|directory| Path::new(directory).join(name))
            .find(|candidate| candidate.is_file())
    });
    found
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|| name.to_owned())
}

/// A socket under its own directory, both private to this user.
///
/// This is the shape `examples/serve` writes out. The mode is part of the security story: a socket
/// whose directory was wide open would make the whole ownership rule beside the point.
struct Socket {
    directory: PathBuf,
    listener: Option<UnixListener>,
}

impl Socket {
    fn bind() -> Self {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};

        // A counter as well as the clock: two tests run in one process, and macOS's clock is
        // coarser than a nanosecond, so two bindings in the same instant read the same directory
        // and the second one finds a socket already there.
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let nonce = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory =
            std::env::temp_dir().join(format!("purr-peer-{}-{unique}-{nonce}", std::process::id()));
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&directory)
            .unwrap();
        std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700)).unwrap();
        let listener = UnixListener::bind(directory.join("sandbox.sock")).unwrap();
        std::fs::set_permissions(
            directory.join("sandbox.sock"),
            std::fs::Permissions::from_mode(0o600),
        )
        .unwrap();
        Self {
            directory,
            listener: Some(listener),
        }
    }

    fn path(&self) -> PathBuf {
        self.directory.join("sandbox.sock")
    }

    fn take(&mut self) -> UnixListener {
        self.listener.take().unwrap()
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        self.listener.take();
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

/// Serve connections until the accept loop is dropped, as the peer's uid.
///
/// This is the one line the example has and the library deliberately does not: `serve_as` is given
/// bytes and no peer, so the uid is read at accept time and becomes the identity here.
fn accept(
    endpoint: Arc<Endpoint<Local>>,
    listener: UnixListener,
    names: Arc<Mutex<Vec<String>>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            let credential = stream.peer_cred().unwrap();
            let name = format!("uid-{}", credential.uid());
            names.lock().unwrap().push(name.clone());
            let endpoint = Arc::clone(&endpoint);
            tokio::spawn(async move {
                // A peer that hangs up mid-request ends its own connection; that is not the test's
                // business, so an error here ends the task and nothing else.
                let _ = endpoint.serve_as(stream, Identity::Named(name)).await;
            });
        }
    })
}

/// One request on one connection, answered as a given identity.
///
/// `None` is what the accept loop answers as — the socket's peer, on a real socket. `Some` is what
/// a gateway would hand to `serve_as`, and it is served on an in-memory stream, because that is the
/// seam `serve_as` is: a stream the caller accepted and a name it authenticated.
///
/// The status is the fact under test. The client library would map a 403 into an `Error`, which is
/// the right shape for a caller and the wrong shape for this assertion.
async fn ask_as(
    endpoint: &Arc<Endpoint<Local>>,
    socket: Option<&Path>,
    body: &str,
    path: &str,
    identity: Option<Identity>,
) -> u16 {
    match (socket, identity) {
        (Some(socket), None) => {
            let stream = UnixStream::connect(socket).await.unwrap();
            exchange(stream, body, path).await
        }
        (None, Some(identity)) => {
            // A stream the endpoint answers, and the identity its caller authenticated: this is
            // the `serve_as` seam exactly, without a socket in the middle.
            let (client, server) = tokio::io::duplex(16 * 1024);
            let endpoint = Arc::clone(endpoint);
            tokio::spawn(async move {
                let _ = endpoint.serve_as(server, identity).await;
            });
            exchange(client, body, path).await
        }
        _ => panic!("a socket or an identity, not both"),
    }
}

/// Write one request and read its status line.
async fn exchange(
    io: impl tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
    body: &str,
    path: &str,
) -> u16 {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

    let mut stream = tokio::io::BufReader::new(io);
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\n{PROTOCOL_HEADER}: {PROTOCOL_VERSION}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .get_mut()
        .write_all(request.as_bytes())
        .await
        .unwrap();
    stream.get_mut().flush().await.unwrap();
    let mut status = String::new();
    stream.read_line(&mut status).await.unwrap();
    status
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("no status in {status:?}"))
}

#[tokio::test]
async fn a_sockets_peer_credential_becomes_the_identity_that_owns_a_boundary() {
    within(async {
        use std::os::unix::fs::PermissionsExt;

        let mut socket = Socket::bind();
        assert_eq!(
            std::fs::metadata(&socket.directory)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700,
            "the socket's directory is private to this user"
        );
        assert_eq!(
            std::fs::metadata(socket.path()).unwrap().permissions().mode() & 0o777,
            0o600,
            "the socket itself is private to this user"
        );

        let endpoint = Arc::new(Endpoint::new(Sandbox::new(Local::new())));
        let names = Arc::new(Mutex::new(Vec::new()));
        let accepting = accept(
            Arc::clone(&endpoint),
            socket.take(),
            Arc::clone(&names),
        );
        // One connection through the client, to show that a real `Remote` is served under the
        // peer's name before any request is written by hand.
        let remote = Remote::connect(RemoteTarget::uds(socket.path()), Credential::None)
            .await
            .unwrap();
        let manager = Sandbox::new(remote)
            .open(&Confine::default())
            .await
            .unwrap();

        // A boundary opened by hand, with an id the requests below can name. Opening it through the
        // client would be shorter, but then the raw request would have no id to reach for: the
        // endpoint assigns one and the client's handle does not expose it.
        let open = serde_json::to_string(&BoundaryRequest {
            confine: Confine::default(),
            id: Some("peer-boundary".to_owned()),
        })
        .unwrap();
        assert_eq!(
            ask_as(&endpoint, Some(&socket.path()), &open, "/v1/boundaries", None).await,
            200,
            "a boundary opened over the socket the accept loop is serving"
        );

        // What the credential turned into. The number is not the assertion: the shape is — the
        // identity is the peer's uid under a name, and every request on that connection was served
        // as it.
        let recorded = names.lock().unwrap().clone();
        assert_eq!(
            recorded.len(),
            2,
            "the client connection and the hand-written one each produced an identity"
        );
        assert!(
            recorded[0].starts_with("uid-") && recorded[0][4..].parse::<u32>().is_ok(),
            "the identity is the peer's uid, named: {recorded:?}"
        );

        // The owner may start a session in its own boundary. A refusal of everybody would pass the
        // assertion below for the wrong reason, so this one is checked first.
        let start = serde_json::to_string(&SessionRequest {
            spec: SessionSpec {
                argv: vec![program("sh"), "-c".to_owned(), "true".to_owned()],
                ..SessionSpec::default()
            },
        })
        .unwrap();
        assert_eq!(
            ask_as(
                &endpoint,
                Some(&socket.path()),
                &start,
                "/v1/boundaries/peer-boundary/sessions",
                None
            )
            .await,
            200,
            "the owner may start a session in its own boundary"
        );

        // The same request, on a connection served as somebody else. There is no second uid on
        // this machine to connect as, so the identity is handed to `serve_as` directly: that is the
        // seam a gateway uses, and it is exercised against the boundary the socket just opened.
        assert_eq!(
            ask_as(
                &endpoint,
                None,
                &start,
                "/v1/boundaries/peer-boundary/sessions",
                Some(Identity::Named("uid-somebody-else".to_owned()))
            )
            .await,
            403,
            "another identity naming this boundary is refused rather than answered"
        );

        // A boundary that identity opens for itself is its own, and is invisible from the socket.
        let other = serde_json::to_string(&BoundaryRequest {
            confine: Confine::default(),
            id: Some("other-boundary".to_owned()),
        })
        .unwrap();
        assert_eq!(
            ask_as(
                &endpoint,
                None,
                &other,
                "/v1/boundaries",
                Some(Identity::Named("uid-somebody-else".to_owned()))
            )
            .await,
            200,
            "the other identity opens its own boundary"
        );
        assert_eq!(
            ask_as(&endpoint, Some(&socket.path()), &other, "/v1/boundaries", None).await,
            409,
            "a taken id is a conflict, whoever asks"
        );

        // And the socket's peer cannot start a session in the boundary the other identity opened.
        let other_start = serde_json::to_string(&SessionRequest {
            spec: SessionSpec {
                argv: vec![program("sh"), "-c".to_owned(), "true".to_owned()],
                ..SessionSpec::default()
            },
        })
        .unwrap();
        assert_eq!(
            ask_as(
                &endpoint,
                Some(&socket.path()),
                &other_start,
                "/v1/boundaries/other-boundary/sessions",
                None
            )
            .await,
            403,
            "the refusal runs both ways: the socket's peer cannot reach the other identity's boundary"
        );

        manager.close().await.unwrap();
        accepting.abort();
    })
    .await;
}

#[tokio::test]
async fn an_endpoint_that_stops_accepting_does_not_stop_a_running_session() {
    within(async {
        let mut socket = Socket::bind();
        let endpoint = Arc::new(Endpoint::new(Sandbox::new(Local::new())));
        let names = Arc::new(Mutex::new(Vec::new()));
        let accepting = accept(Arc::clone(&endpoint), socket.take(), Arc::clone(&names));

        let remote = Remote::connect(RemoteTarget::uds(socket.path()), Credential::None)
            .await
            .unwrap();
        let manager = Sandbox::new(remote)
            .open(&Confine::default())
            .await
            .unwrap();
        let sleep = program("sleep");
        let session = manager
            .start(SessionSpec {
                argv: vec![sleep, "30".to_owned()],
                ..SessionSpec::default()
            })
            .await
            .unwrap();
        let pid = session.pid().expect("a real process has a pid");
        assert!(alive(pid), "the session started");

        // The process's parent is the endpoint's process, not this test's session handle: a
        // `kill_on_drop` anywhere in the chain would show up as a different answer below.
        let parent = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .ok()
            .and_then(|stat| {
                stat.rsplit_once(") ")?
                    .1
                    .split_whitespace()
                    .nth(1)?
                    .parse()
                    .ok()
            })
            .unwrap_or(0);

        // Stop the world the way the example's SIGTERM does: no more connections, and the endpoint
        // goes away. The process belongs to the host that spawned it, not to this accept loop.
        accepting.abort();
        drop(endpoint);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            alive(pid),
            "dropping the endpoint did not end the session it was holding"
        );
        // It did not merely survive for a moment: it is still running under the same parent, so
        // the boundary's lifetime really is the host's rather than the accept loop's.
        let still = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .ok()
            .and_then(|stat| {
                stat.rsplit_once(") ")?
                    .1
                    .split_whitespace()
                    .nth(1)?
                    .parse()
                    .ok()
            })
            .unwrap_or(0);
        if parent != 0 && still != 0 {
            assert_eq!(
                parent, still,
                "the process kept the parent it was started with"
            );
        }

        // The handle is still good, because the session outlived the accept loop. Terminating it is
        // the caller's job, and it is what keeps this test from leaving a process behind.
        session.terminate().await.unwrap();
        let exit = session.wait().await.unwrap();
        assert!(!alive(pid), "after terminate the process is gone: {exit:?}");
        session.close().await.unwrap();
        manager.close().await.unwrap();
    })
    .await;
}

/// Whether a pid is a live process.
///
/// `kill(pid, 0)` is the portable question, and a test that shelled out to `kill` would need a
/// shell whose `kill` is a builtin. `/proc` answers the same question on Linux; elsewhere the
/// process table is asked through `ps`.
fn alive(pid: u32) -> bool {
    if Path::new("/proc").is_dir() {
        return Path::new(&format!("/proc/{pid}")).exists();
    }
    std::process::Command::new("ps")
        .args(["-p", &pid.to_string()])
        .output()
        .map(|output| output.status.success() && output.stdout.len() > 1)
        .unwrap_or(false)
}
