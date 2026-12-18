#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]
#![expect(
    clippy::expect_used,
    reason = "a deadline that expires is the failure the test is looking for, so it is a panic too"
)]

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use tokio::io::{AsyncReadExt, AsyncWriteExt, DuplexStream, duplex};
use tokio::sync::{Notify, Semaphore};
use tokio::time::{Duration, timeout};

use super::*;
use crate::error::Result;
use crate::sandbox::proto::{
    BoundaryAnswer, CapabilityReport, Failure, OutputPage, PROTOCOL_HEADER, PROTOCOL_VERSION,
    SessionAnswer,
};
use crate::sandbox::{
    BackendCapabilities, Confine, Enforcement, ExecOptions, ExecPolicy, ExitReason, Files, NetMode,
    NetPolicy, OutputChunk, Resources, Session, SessionExit, SessionFeatures, SessionInfo,
    SessionManager, SessionOutput, SessionSpec, SessionStream,
};

/// What the fake host was asked to do, so the routes can be read without a process.
#[derive(Default)]
struct Calls {
    boundaries: Mutex<Vec<Confine>>,
    started: Mutex<Vec<SessionSpec>>,
    writes: Mutex<Vec<Vec<u8>>>,
    input_closes: AtomicU32,
    terminates: AtomicU32,
    closes: AtomicU32,
    boundary_closes: AtomicU32,
    /// Set when a test wants a close parked, so another request can run while it is in flight.
    hold_close: AtomicBool,
    closing: Notify,
    released: Gate,
    /// Set when a test wants a start parked, so a boundary can be replaced while a process is being
    /// started under it.
    hold_start: AtomicBool,
    starting: Notify,
    start_released: Gate,
    /// Makes the next `wait` fail, so a failed exit collection can be observed over the wire.
    fail_wait: AtomicBool,
    /// Held while a test wants a started session to look still running, with its watcher parked.
    hold_wait: AtomicBool,
    waiting: Notify,
    wait_released: Gate,
}

/// A semaphore with no permits, which `Default` does not give and a test wants.
struct Gate(Semaphore);

impl Default for Gate {
    fn default() -> Self {
        Self(Semaphore::new(0))
    }
}

#[derive(Clone, Default)]
struct Fake {
    calls: Arc<Calls>,
}

#[async_trait]
impl Backend for Fake {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            enforcement: Enforcement {
                env_allow_list: true,
                max_output_bytes: true,
                memory_cap: true,
                cpu_cap: true,
                disk_cap: true,
                deadline: true,
                ..Enforcement::default()
            },
            features: SessionFeatures {
                signal: true,
                ..SessionFeatures::default()
            },
        }
    }

    async fn open(&self, confine: &Confine) -> Result<Arc<dyn SessionManager>> {
        self.calls.boundaries.lock().unwrap().push(confine.clone());
        Ok(Arc::new(FakeManager {
            calls: Arc::clone(&self.calls),
        }))
    }
}

struct FakeManager {
    calls: Arc<Calls>,
}

#[async_trait]
impl SessionManager for FakeManager {
    async fn start(&self, spec: SessionSpec) -> Result<Box<dyn Session>> {
        self.calls.started.lock().unwrap().push(spec.clone());
        if self.calls.hold_start.load(Ordering::Relaxed) {
            self.calls.starting.notify_waiters();
            self.calls
                .start_released
                .0
                .acquire()
                .await
                .unwrap()
                .forget();
        }
        Ok(Box::new(FakeSession {
            calls: Arc::clone(&self.calls),
            id: spec.id,
            hold_wait: self.calls.hold_wait.load(Ordering::Relaxed),
        }))
    }

    async fn list(&self) -> Result<Vec<SessionInfo>> {
        Ok(Vec::new())
    }

    async fn terminate(&self, _id: &str) -> Result<()> {
        Ok(())
    }

    async fn close(&self) -> Result<()> {
        self.calls.boundary_closes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

struct FakeSession {
    calls: Arc<Calls>,
    id: String,
    hold_wait: bool,
}

#[async_trait]
impl Session for FakeSession {
    fn id(&self) -> &str {
        &self.id
    }

    fn pid(&self) -> Option<u32> {
        Some(7)
    }

    async fn read(&self, after_seq: u64, _max_bytes: usize) -> Result<SessionOutput> {
        Ok(if after_seq == 0 {
            SessionOutput {
                next_seq: 2,
                chunks: vec![
                    OutputChunk {
                        seq: 0,
                        stream: SessionStream::Stdout,
                        bytes: b"out".to_vec(),
                    },
                    OutputChunk {
                        seq: 1,
                        stream: SessionStream::Stderr,
                        bytes: b"err".to_vec(),
                    },
                ],
                eof: false,
                dropped_before: None,
                tail_lost: None,
            }
        } else {
            SessionOutput {
                next_seq: 2,
                chunks: Vec::new(),
                eof: true,
                dropped_before: None,
                tail_lost: Some(3),
            }
        })
    }

    async fn write(&self, bytes: &[u8]) -> Result<()> {
        self.calls.writes.lock().unwrap().push(bytes.to_vec());
        Ok(())
    }

    async fn close_input(&self) -> Result<()> {
        self.calls.input_closes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    async fn terminate(&self) -> Result<()> {
        self.calls.terminates.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    async fn wait(&self) -> Result<SessionExit> {
        if self.calls.fail_wait.load(Ordering::Relaxed) {
            return Err(crate::error::Error::new(
                crate::ErrorKind::Unavailable,
                "the fake host could not collect the exit",
            )
            .at("wait"));
        }
        if self.hold_wait {
            self.calls.waiting.notify_waiters();
            self.calls.wait_released.0.acquire().await.unwrap().forget();
        }
        Ok(SessionExit {
            code: Some(0),
            signal: None,
            reason: ExitReason::Exited,
        })
    }

    async fn close(&self) -> Result<()> {
        self.calls.closes.fetch_add(1, Ordering::Relaxed);
        if self.calls.hold_close.load(Ordering::Relaxed) {
            self.calls.closing.notify_waiters();
            self.calls.released.0.acquire().await.unwrap().forget();
        }
        Ok(())
    }
}

fn endpoint() -> (Arc<Endpoint<Fake>>, Arc<Calls>) {
    let fake = Fake::default();
    let calls = Arc::clone(&fake.calls);
    (Arc::new(Endpoint::new(Sandbox::new(fake))), calls)
}

fn request(method: &str, path: &str, body: &str) -> String {
    format!(
        "{method} {path} HTTP/1.1\r\nHost: sandbox\r\n{PROTOCOL_HEADER}: {PROTOCOL_VERSION}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

async fn call(endpoint: &Arc<Endpoint<Fake>>, request: &str) -> String {
    let (client, server) = duplex(64 * 1024);
    let serving = tokio::spawn({
        let endpoint = Arc::clone(endpoint);
        async move { endpoint.serve(server).await }
    });
    exchange(client, serving, request).await
}

async fn call_as(endpoint: &Arc<Endpoint<Fake>>, identity: Identity, request: &str) -> String {
    let (client, server) = duplex(64 * 1024);
    let serving = tokio::spawn({
        let endpoint = Arc::clone(endpoint);
        async move { endpoint.serve_as(server, identity).await }
    });
    exchange(client, serving, request).await
}

async fn call_as_patient(
    endpoint: &Arc<Endpoint<Fake>>,
    identity: Identity,
    request: &str,
) -> String {
    let (client, server) = duplex(64 * 1024);
    let serving = tokio::spawn({
        let endpoint = Arc::clone(endpoint);
        async move { endpoint.serve_as(server, identity).await }
    });
    exchange_patient(client, serving, request).await
}

/// The client writes its request, shuts its own write side, and still expects the answer.
///
/// This is what `socat -`, a shell pipeline or any HTTP/1.1 client that closes after sending does, and
/// hyper's default is to read the EOF as the end of the connection and drop the response it had not
/// written yet — a caller then sees a closed connection with nothing in it. `tests/bwrap_host.rs`
/// found it first, through the egress proxy, and only on a machine that actually has `socat`.
#[tokio::test]
async fn a_client_that_shuts_its_write_side_still_gets_the_answer() {
    let (endpoint, calls) = endpoint();
    let (mut client, server) = duplex(64 * 1024);
    let serving = tokio::spawn({
        let endpoint = Arc::clone(&endpoint);
        async move { endpoint.serve(server).await }
    });

    let request = request("GET", "/v1/capabilities", "");
    client.write_all(request.as_bytes()).await.unwrap();
    client.flush().await.unwrap();
    // A half close, not a drop: the request is complete and the response has not been read yet.
    client.shutdown().await.unwrap();

    let response = read_response(&mut client).await;
    assert!(
        response.starts_with("HTTP/1.1 200"),
        "the request was complete, so the answer owes nothing to the write side: {response:?}"
    );
    assert!(
        calls.boundaries.lock().unwrap().is_empty(),
        "a capability request opens no boundary"
    );
    serving.abort();
    let _ = serving.await;
}

async fn exchange(
    mut client: DuplexStream,
    serving: tokio::task::JoinHandle<Result<()>>,
    request: &str,
) -> String {
    client.write_all(request.as_bytes()).await.unwrap();
    client.flush().await.unwrap();
    let response = read_response(&mut client).await;
    serving.abort();
    let _ = serving.await;
    response
}

/// An exchange that may be held up on purpose: a test that parks a request must not be parked itself
/// by a read with no answer coming.
async fn exchange_patient(
    mut client: DuplexStream,
    serving: tokio::task::JoinHandle<Result<()>>,
    request: &str,
) -> String {
    client.write_all(request.as_bytes()).await.unwrap();
    client.flush().await.unwrap();
    let response = timeout(Duration::from_secs(30), read_response(&mut client))
        .await
        .expect("the parked exchange never answered");
    serving.abort();
    let _ = serving.await;
    response
}

async fn read_response(client: &mut DuplexStream) -> String {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 1024];
    loop {
        if let Some(end) = marker(&buffer, b"\r\n\r\n") {
            let length = content_length(&String::from_utf8_lossy(&buffer[..end]));
            if buffer.len() >= end + 4 + length {
                break;
            }
        }
        let read = timeout(Duration::from_secs(5), client.read(&mut chunk))
            .await
            .unwrap()
            .unwrap();
        assert!(read > 0, "the peer closed before the response was complete");
        buffer.extend_from_slice(&chunk[..read]);
    }
    String::from_utf8_lossy(&buffer).into_owned()
}

fn marker(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn content_length(head: &str) -> usize {
    head.lines()
        .filter_map(|line| line.split_once(':'))
        .find_map(|(name, value)| {
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().unwrap())
        })
        .unwrap_or(0)
}

fn status(response: &str) -> u16 {
    response.split_whitespace().nth(1).unwrap().parse().unwrap()
}

fn body(response: &str) -> &str {
    response.split_once("\r\n\r\n").unwrap().1
}

fn header<'a>(response: &'a str, name: &str) -> Option<&'a str> {
    let head = response.split_once("\r\n\r\n").unwrap().0;
    head.lines()
        .filter_map(|line| line.split_once(':'))
        .find_map(|(key, value)| key.eq_ignore_ascii_case(name).then_some(value.trim()))
}

fn failure(response: &str) -> Failure {
    serde_json::from_str(body(response)).unwrap()
}

fn boundary() -> Confine {
    Confine {
        env: crate::sandbox::EnvPolicy {
            allow: vec!["PATH".to_owned()],
            ..crate::sandbox::EnvPolicy::default()
        },
        ..Confine::default()
    }
}

async fn open(endpoint: &Arc<Endpoint<Fake>>, id: &str) -> String {
    open_as(endpoint, Identity::Anonymous, id).await
}

async fn open_as(endpoint: &Arc<Endpoint<Fake>>, identity: Identity, id: &str) -> String {
    let body = serde_json::to_string(&crate::sandbox::proto::BoundaryRequest {
        confine: boundary(),
        id: Some(id.to_owned()),
    })
    .unwrap();
    call_as(
        endpoint,
        identity,
        &request("POST", "/v1/boundaries", &body),
    )
    .await
}

async fn start(endpoint: &Arc<Endpoint<Fake>>, boundary: &str, id: &str) -> String {
    start_as(endpoint, Identity::Anonymous, boundary, id).await
}

async fn start_as(
    endpoint: &Arc<Endpoint<Fake>>,
    identity: Identity,
    boundary: &str,
    id: &str,
) -> String {
    let body = serde_json::to_string(&crate::sandbox::proto::SessionRequest {
        spec: SessionSpec {
            id: id.to_owned(),
            argv: vec!["echo".to_owned(), "hi".to_owned()],
            tty: false,
            rows: 0,
            cols: 0,
            stdin: true,
            options: ExecOptions::default(),
        },
    })
    .unwrap();
    let path = format!("/v1/boundaries/{boundary}/sessions");
    call_as(endpoint, identity, &request("POST", &path, &body)).await
}

#[tokio::test]
async fn capabilities_name_the_protocol_and_the_backend() {
    let (endpoint, _) = endpoint();
    let response = call(&endpoint, &request("GET", "/v1/capabilities", "")).await;
    assert_eq!(status(&response), 200);
    let report: CapabilityReport = serde_json::from_str(body(&response)).unwrap();
    assert_eq!(report.protocol, PROTOCOL_VERSION);
    assert_eq!(report.host, route::HOST);
    assert!(report.enforcement.env_allow_list);
    assert!(report.features.signal);
}

#[tokio::test]
async fn a_bearer_endpoint_refuses_a_missing_or_wrong_token() {
    let endpoint = Arc::new(Endpoint::with_credential(
        Sandbox::new(Fake::default()),
        Credential::Bearer("s3cret".to_owned()),
    ));
    let missing = call(&endpoint, &request("GET", "/v1/capabilities", "")).await;
    assert_eq!(status(&missing), 401);
    assert_eq!(
        header(&missing, "www-authenticate"),
        Some("Bearer realm=\"purr-kit\"")
    );
    let denied = failure(&missing);
    assert_eq!(denied.kind, "denied");
    assert_eq!(denied.field.as_deref(), Some("authorization"));

    let wrong = call(
        &endpoint,
        &format!(
            "GET /v1/capabilities HTTP/1.1\r\nHost: sandbox\r\n{PROTOCOL_HEADER}: {PROTOCOL_VERSION}\r\nAuthorization: Bearer guess\r\nConnection: close\r\n\r\n"
        ),
    )
    .await;
    assert_eq!(status(&wrong), 401);

    let good = call(
        &endpoint,
        &format!(
            "GET /v1/capabilities HTTP/1.1\r\nHost: sandbox\r\n{PROTOCOL_HEADER}: {PROTOCOL_VERSION}\r\nAuthorization: Bearer s3cret\r\nConnection: close\r\n\r\n"
        ),
    )
    .await;
    assert_eq!(status(&good), 200);
}

#[tokio::test]
async fn healthz_answers_without_protocol_or_credential() {
    let endpoint = Arc::new(Endpoint::with_credential(
        Sandbox::new(Fake::default()),
        Credential::Bearer("s3cret".to_owned()),
    ));
    let response = call(
        &endpoint,
        "GET /healthz HTTP/1.1\r\nHost: sandbox\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(status(&response), 200);
}

#[tokio::test]
async fn a_protocol_mismatch_is_refused_loudly() {
    let (endpoint, _) = endpoint();
    let stale = PROTOCOL_VERSION - 1;
    let wrong = call(
        &endpoint,
        &format!(
            "GET /v1/capabilities HTTP/1.1\r\nHost: sandbox\r\n{PROTOCOL_HEADER}: {stale}\r\nConnection: close\r\n\r\n"
        ),
    )
    .await;
    assert_eq!(status(&wrong), 409);
    let refused = failure(&wrong);
    assert_eq!(refused.kind, "conflict");
    assert_eq!(refused.field.as_deref(), Some("protocol"));
    assert!(
        refused
            .message
            .contains(&format!("protocol {PROTOCOL_VERSION}")),
        "{}",
        refused.message
    );

    let absent = call(
        &endpoint,
        "GET /v1/capabilities HTTP/1.1\r\nHost: sandbox\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(status(&absent), 409);
    assert_eq!(failure(&absent).field.as_deref(), Some("protocol"));
}

#[tokio::test]
async fn an_unknown_route_is_not_found() {
    let (endpoint, _) = endpoint();
    let response = call(&endpoint, &request("GET", "/v1/nothing", "")).await;
    assert_eq!(status(&response), 404);
    assert_eq!(failure(&response).kind, "not_found");
}

#[tokio::test]
async fn a_wrong_method_names_the_method() {
    let (endpoint, _) = endpoint();
    let response = call(&endpoint, &request("GET", "/v1/boundaries", "")).await;
    assert_eq!(status(&response), 405);
    assert_eq!(header(&response, "allow"), Some("POST"));
    assert_eq!(failure(&response).field.as_deref(), Some("method"));
}

#[tokio::test]
async fn a_boundary_is_opened_closed_and_answered_by_id() {
    let (endpoint, calls) = endpoint();
    let opened = open(&endpoint, "build").await;
    assert_eq!(status(&opened), 200);
    let answer: BoundaryAnswer = serde_json::from_str(body(&opened)).unwrap();
    assert_eq!(answer.id, "build");
    assert_eq!(calls.boundaries.lock().unwrap().len(), 1);

    let again = open(&endpoint, "build").await;
    assert_eq!(status(&again), 409);
    assert_eq!(failure(&again).field.as_deref(), Some("id"));
    assert_eq!(
        calls.boundaries.lock().unwrap().len(),
        1,
        "a taken id opened another backend boundary"
    );
    assert_eq!(
        calls.boundary_closes.load(Ordering::Relaxed),
        0,
        "a taken id opened a manager only to close it"
    );

    let closed = call(&endpoint, &request("DELETE", "/v1/boundaries/build", "")).await;
    assert_eq!(status(&closed), 204);
    assert_eq!(calls.boundary_closes.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn an_unnamed_boundary_and_session_are_numbered() {
    let (endpoint, _) = endpoint();
    let unnamed = call(
        &endpoint,
        &request(
            "POST",
            "/v1/boundaries",
            &serde_json::to_string(&crate::sandbox::proto::BoundaryRequest {
                confine: boundary(),
                id: None,
            })
            .unwrap(),
        ),
    )
    .await;
    let boundary: BoundaryAnswer = serde_json::from_str(body(&unnamed)).unwrap();
    assert_eq!(boundary.id, "1");

    let started = start(&endpoint, &boundary.id, "").await;
    let session: SessionAnswer = serde_json::from_str(body(&started)).unwrap();
    assert_eq!(session.id, "2");
    assert_ne!(session.id, boundary.id);
}

#[tokio::test]
async fn a_boundary_the_backend_cannot_enforce_is_refused() {
    let (endpoint, calls) = endpoint();
    let refused = call(
        &endpoint,
        &request(
            "POST",
            "/v1/boundaries",
            &serde_json::to_string(&crate::sandbox::proto::BoundaryRequest {
                confine: Confine {
                    net: NetPolicy {
                        mode: NetMode::DenyAll,
                        ..NetPolicy::default()
                    },
                    ..Confine::default()
                },
                id: None,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(status(&refused), 422);
    assert_eq!(failure(&refused).kind, "unsupported");
    assert!(calls.boundaries.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_file_boundary_the_backend_cannot_enforce_is_refused_before_opening() {
    let (endpoint, calls) = endpoint();
    let refused = call(
        &endpoint,
        &request(
            "POST",
            "/v1/boundaries",
            &serde_json::to_string(&crate::sandbox::proto::BoundaryRequest {
                confine: Confine {
                    files: Files::read_only(),
                    ..Confine::default()
                },
                id: None,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(status(&refused), 422);
    assert!(calls.boundaries.lock().unwrap().is_empty());
}

#[tokio::test]
async fn malformed_json_names_the_body() {
    let (endpoint, _) = endpoint();
    let response = call(&endpoint, &request("POST", "/v1/boundaries", "{")).await;
    assert_eq!(status(&response), 400);
    let refused = failure(&response);
    assert_eq!(refused.kind, "invalid");
    assert_eq!(refused.field.as_deref(), Some("body"));
}

#[tokio::test]
async fn a_session_runs_from_start_to_close() {
    let (endpoint, calls) = endpoint();
    open(&endpoint, "build").await;

    let started = start(&endpoint, "build", "first").await;
    assert_eq!(status(&started), 200);
    let answer: SessionAnswer = serde_json::from_str(body(&started)).unwrap();
    assert_eq!(answer.id, "first");
    assert_eq!(answer.pid, Some(7));
    assert_eq!(calls.started.lock().unwrap().len(), 1);

    let state = call(
        &endpoint,
        &request("GET", "/v1/boundaries/build/sessions/first", ""),
    )
    .await;
    assert_eq!(status(&state), 200);

    let written = call(
        &endpoint,
        &request("POST", "/v1/boundaries/build/sessions/first/input", "hello"),
    )
    .await;
    assert_eq!(status(&written), 204);
    assert_eq!(calls.writes.lock().unwrap().as_slice(), [b"hello".to_vec()]);

    let closed = call(
        &endpoint,
        &request(
            "POST",
            "/v1/boundaries/build/sessions/first/input/close",
            "",
        ),
    )
    .await;
    assert_eq!(status(&closed), 204);
    assert_eq!(calls.input_closes.load(Ordering::Relaxed), 1);

    let first = call(
        &endpoint,
        &request(
            "GET",
            "/v1/boundaries/build/sessions/first/output?after=0&max=1024",
            "",
        ),
    )
    .await;
    assert_eq!(status(&first), 200);
    let page: OutputPage = serde_json::from_str(body(&first)).unwrap();
    assert_eq!(page.next_seq, 2);
    assert_eq!(page.chunks.len(), 2);
    assert_eq!(
        page.chunks[0].stream,
        crate::sandbox::proto::WireStream::Stdout
    );
    assert!(page.decode().unwrap().chunks[1].bytes == b"err");

    let rest = call(
        &endpoint,
        &request(
            "GET",
            "/v1/boundaries/build/sessions/first/output?after=2",
            "",
        ),
    )
    .await;
    let page: OutputPage = serde_json::from_str(body(&rest)).unwrap();
    assert!(page.eof);
    assert!(page.chunks.is_empty());
    assert_eq!(page.tail_lost, Some(3));

    let terminated = call(
        &endpoint,
        &request("POST", "/v1/boundaries/build/sessions/first/terminate", ""),
    )
    .await;
    assert_eq!(status(&terminated), 204);
    assert_eq!(calls.terminates.load(Ordering::Relaxed), 1);

    let closed = call(
        &endpoint,
        &request("DELETE", "/v1/boundaries/build/sessions/first", ""),
    )
    .await;
    assert_eq!(status(&closed), 204);
    assert_eq!(calls.closes.load(Ordering::Relaxed), 1);

    let gone = call(
        &endpoint,
        &request("GET", "/v1/boundaries/build/sessions/first", ""),
    )
    .await;
    assert_eq!(status(&gone), 404);
}

#[tokio::test]
async fn an_id_whose_session_ended_is_free_again() {
    let (endpoint, _) = endpoint();
    open(&endpoint, "build").await;
    assert_eq!(status(&start(&endpoint, "build", "once").await), 200);

    // The exit is recorded by a watcher, so the id comes free when it lands, not when `start` returns.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let state = call(
            &endpoint,
            &request("GET", "/v1/boundaries/build/sessions/once", ""),
        )
        .await;
        let state: crate::sandbox::proto::SessionState =
            serde_json::from_str(body(&state)).unwrap();
        if state.exit.is_some() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "a session that ended stayed recorded as running"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let again = start(&endpoint, "build", "once").await;
    assert_eq!(status(&again), 200);
    let answer: SessionAnswer = serde_json::from_str(body(&again)).unwrap();
    assert_eq!(answer.id, "once");
}

#[tokio::test]
async fn a_session_that_ended_before_its_watcher_recorded_is_replaced_not_refused() {
    let (endpoint, calls) = endpoint();
    open(&endpoint, "build").await;
    assert_eq!(status(&start(&endpoint, "build", "once").await), 200);
    wait_for_exit(&endpoint, "build", "once").await;

    // Put the entry back in the window between the session's exit and the watcher recording it: the
    // manager already treats the id as free and the exit is known, but the slot is still empty.
    let ending = {
        let sessions = endpoint.state.sessions.lock().await;
        Arc::clone(&sessions.get("once").unwrap().ending)
    };
    *ending.lock().unwrap() = None;

    let again = start(&endpoint, "build", "once").await;
    assert_eq!(status(&again), 200, "{again}");
    assert_eq!(
        calls.closes.load(Ordering::Relaxed),
        0,
        "the endpoint killed a new session for an id whose previous session had already ended"
    );
    assert_eq!(calls.started.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn a_running_session_under_the_same_id_is_still_refused() {
    let (endpoint, calls) = endpoint();
    open(&endpoint, "build").await;
    calls.hold_wait.store(true, Ordering::Relaxed);
    let waiting = calls.waiting.notified();
    tokio::pin!(waiting);
    waiting.as_mut().enable();
    assert_eq!(status(&start(&endpoint, "build", "once").await), 200);
    waiting.await;
    calls.hold_wait.store(false, Ordering::Relaxed);

    let again = start(&endpoint, "build", "once").await;
    assert_eq!(status(&again), 409, "{again}");
    assert_eq!(failure(&again).field.as_deref(), Some("id"));
    assert_eq!(
        calls.closes.load(Ordering::Relaxed),
        1,
        "the conflicting new session must be closed rather than left running"
    );

    calls.wait_released.0.add_permits(1);
    wait_for_exit(&endpoint, "build", "once").await;
}

#[tokio::test]
async fn a_ready_wait_failure_does_not_replace_a_tracked_session_before_the_watcher() {
    use super::state::Served;

    let (endpoint, calls) = endpoint();
    open(&endpoint, "build").await;
    calls.fail_wait.store(true, Ordering::Relaxed);
    let manager = {
        let boundaries = endpoint.state.boundaries.lock().await;
        Arc::clone(&boundaries.get("build").unwrap().manager)
    };
    let original: Arc<dyn Session> = Arc::new(FakeSession {
        calls: Arc::clone(&calls),
        id: "once".to_owned(),
        hold_wait: false,
    });
    endpoint.state.sessions.lock().await.insert(
        "once".to_owned(),
        Served {
            boundary: "build".to_owned(),
            owner: Identity::Anonymous,
            manager,
            session: Arc::clone(&original),
            pid: Some(7),
            ending: Arc::new(Mutex::new(None)),
        },
    );

    // The tracked session's `wait` is ready with an error, while its watcher has not recorded a
    // failure yet. That is not an ending, so the id must stay taken and the new session closed.
    let again = start(&endpoint, "build", "once").await;
    assert_eq!(status(&again), 409, "{again}");
    assert_eq!(failure(&again).field.as_deref(), Some("id"));
    assert_eq!(
        calls.closes.load(Ordering::Relaxed),
        1,
        "the conflicting new session must be closed rather than left running"
    );
    let sessions = endpoint.state.sessions.lock().await;
    assert!(
        Arc::ptr_eq(&sessions.get("once").unwrap().session, &original),
        "a ready wait error replaced the session the endpoint still tracks"
    );
}

/// A session id belongs to its boundary: reusing the id elsewhere does not let the old boundary's
/// route, handle or manager reach the new session.
#[tokio::test]
async fn a_session_id_reused_in_another_boundary_is_not_reachable_through_the_old_boundary() {
    let (endpoint, _) = endpoint();
    open(&endpoint, "first").await;
    open(&endpoint, "second").await;

    assert_eq!(status(&start(&endpoint, "first", "job").await), 200);
    wait_for_exit(&endpoint, "first", "job").await;

    // The id is free in the second boundary once the first session ended.
    assert_eq!(status(&start(&endpoint, "second", "job").await), 200);

    // Every route scoped under the old boundary is not found: the session now belongs to the second
    // boundary, and the old boundary must not resolve it through the reused id.
    for (method, path) in [
        ("GET", "/v1/boundaries/first/sessions/job"),
        ("GET", "/v1/boundaries/first/sessions/job/output"),
        ("POST", "/v1/boundaries/first/sessions/job/input"),
        ("POST", "/v1/boundaries/first/sessions/job/terminate"),
        ("DELETE", "/v1/boundaries/first/sessions/job"),
    ] {
        let answer = call(&endpoint, &request(method, path, "")).await;
        assert_eq!(
            status(&answer),
            404,
            "{method} {path} reached the new session"
        );
    }

    let alive = call(
        &endpoint,
        &request("GET", "/v1/boundaries/second/sessions/job", ""),
    )
    .await;
    assert_eq!(
        status(&alive),
        200,
        "a route scoped under the old boundary removed the new boundary's session"
    );

    // Protocol 2 has no unscoped session route, so an old client cannot address a session globally.
    let old = call(&endpoint, &request("GET", "/v1/sessions/job", "")).await;
    assert_eq!(status(&old), 404);
}

#[tokio::test]
async fn a_session_that_asks_for_more_than_its_boundary_is_refused() {
    let (endpoint, calls) = endpoint();
    let body = serde_json::to_string(&crate::sandbox::proto::BoundaryRequest {
        confine: Confine {
            resources: Resources {
                memory_bytes: Some(1024),
                ..Resources::default()
            },
            ..boundary()
        },
        id: Some("tight".to_owned()),
    })
    .unwrap();
    let opened = call(&endpoint, &request("POST", "/v1/boundaries", &body)).await;
    assert_eq!(status(&opened), 200);

    let body = serde_json::to_string(&crate::sandbox::proto::SessionRequest {
        spec: SessionSpec {
            id: "greedy".to_owned(),
            argv: vec!["echo".to_owned()],
            tty: false,
            rows: 0,
            cols: 0,
            stdin: false,
            options: ExecOptions {
                resources: Resources {
                    memory_bytes: Some(1 << 20),
                    ..Resources::default()
                },
                ..ExecOptions::default()
            },
        },
    })
    .unwrap();
    let refused = call(
        &endpoint,
        &request("POST", "/v1/boundaries/tight/sessions", &body),
    )
    .await;
    assert_eq!(status(&refused), 409);
    assert_eq!(failure(&refused).field.as_deref(), Some("spec.options"));
    assert!(calls.started.lock().unwrap().is_empty());
}

#[tokio::test]
async fn closing_a_boundary_closes_what_lives_in_it() {
    let (endpoint, calls) = endpoint();
    open(&endpoint, "build").await;
    start(&endpoint, "build", "first").await;

    let closed = call(&endpoint, &request("DELETE", "/v1/boundaries/build", "")).await;
    assert_eq!(status(&closed), 204);
    assert_eq!(calls.boundary_closes.load(Ordering::Relaxed), 1);

    let gone = call(
        &endpoint,
        &request("GET", "/v1/boundaries/build/sessions/first", ""),
    )
    .await;
    assert_eq!(status(&gone), 404);
}

#[tokio::test]
async fn a_wrong_method_names_every_method_the_route_answers() {
    let (endpoint, _) = endpoint();
    open(&endpoint, "build").await;
    start(&endpoint, "build", "first").await;

    let response = call(
        &endpoint,
        &request("PUT", "/v1/boundaries/build/sessions/first", ""),
    )
    .await;
    assert_eq!(status(&response), 405);
    // A route that answers two methods must name both, or a client reads the one it sent as the only
    // one there is and never learns the other.
    assert_eq!(header(&response, "allow"), Some("GET, DELETE"));
}

#[tokio::test]
async fn a_session_that_asks_for_a_wider_resource_is_refused_for_every_resource() {
    let (endpoint, calls) = endpoint();
    let resources = Resources {
        cpu_millicores: 100,
        memory_bytes: Some(1024),
        disk_bytes: Some(1 << 20),
        max_output_bytes: Some(4096),
    };
    let options = ExecOptions {
        timeout_millis: Some(1_000),
        resources,
        ..ExecOptions::default()
    };
    let narrow = Confine {
        exec: ExecPolicy {
            timeout_millis: Some(1_000),
            ..ExecPolicy::default()
        },
        resources,
        ..boundary()
    };
    let body = serde_json::to_string(&crate::sandbox::proto::BoundaryRequest {
        confine: narrow,
        id: Some("tight".to_owned()),
    })
    .unwrap();
    let opened = call(&endpoint, &request("POST", "/v1/boundaries", &body)).await;
    assert_eq!(status(&opened), 200);

    let wider = [
        ExecOptions {
            timeout_millis: Some(2_000),
            ..options.clone()
        },
        ExecOptions {
            resources: Resources {
                cpu_millicores: 200,
                ..resources
            },
            ..options.clone()
        },
        ExecOptions {
            resources: Resources {
                disk_bytes: Some(2 << 20),
                ..resources
            },
            ..options.clone()
        },
        ExecOptions {
            resources: Resources {
                max_output_bytes: Some(8192),
                ..resources
            },
            ..options.clone()
        },
    ];
    for asked in wider {
        let body = serde_json::to_string(&crate::sandbox::proto::SessionRequest {
            spec: SessionSpec {
                id: "greedy".to_owned(),
                argv: vec!["echo".to_owned()],
                options: asked.clone(),
                ..SessionSpec::default()
            },
        })
        .unwrap();
        let refused = call(
            &endpoint,
            &request("POST", "/v1/boundaries/tight/sessions", &body),
        )
        .await;
        assert_eq!(
            status(&refused),
            409,
            "a session asking for {asked:?} was not refused"
        );
        assert_eq!(failure(&refused).field.as_deref(), Some("spec.options"));
    }
    assert!(
        calls.started.lock().unwrap().is_empty(),
        "a refused spec still started something"
    );
}

#[tokio::test]
async fn a_session_cannot_raise_the_default_output_cap_over_the_wire() {
    let (endpoint, calls) = endpoint();
    open(&endpoint, "default-cap").await;
    let body = serde_json::to_string(&crate::sandbox::proto::SessionRequest {
        spec: SessionSpec {
            id: "greedy".to_owned(),
            argv: vec!["echo".to_owned()],
            options: ExecOptions {
                resources: Resources {
                    max_output_bytes: Some(u64::MAX),
                    ..Resources::default()
                },
                ..ExecOptions::default()
            },
            ..SessionSpec::default()
        },
    })
    .unwrap();
    let refused = call(
        &endpoint,
        &request("POST", "/v1/boundaries/default-cap/sessions", &body),
    )
    .await;
    assert_eq!(status(&refused), 409, "{refused}");
    assert_eq!(failure(&refused).field.as_deref(), Some("spec.options"));
    assert!(
        calls.started.lock().unwrap().is_empty(),
        "a session raising the undeclared default cap must not start"
    );

    let smaller = serde_json::to_string(&crate::sandbox::proto::SessionRequest {
        spec: SessionSpec {
            id: "bounded".to_owned(),
            argv: vec!["echo".to_owned()],
            options: ExecOptions {
                resources: Resources {
                    max_output_bytes: Some(4096),
                    ..Resources::default()
                },
                ..ExecOptions::default()
            },
            ..SessionSpec::default()
        },
    })
    .unwrap();
    let admitted = call(
        &endpoint,
        &request("POST", "/v1/boundaries/default-cap/sessions", &smaller),
    )
    .await;
    assert_eq!(status(&admitted), 200, "{admitted}");
}

#[tokio::test]
async fn a_close_does_not_remove_the_session_that_replaced_it() {
    let (endpoint, calls) = endpoint();
    calls.hold_close.store(true, Ordering::Relaxed);
    open(&endpoint, "build").await;
    start(&endpoint, "build", "once").await;

    // The id comes free when the watcher records the exit, not when `start` returns.
    wait_for_exit(&endpoint, "build", "once").await;

    let closing = calls.closing.notified();
    tokio::pin!(closing);
    closing.as_mut().enable();
    let removing = {
        let endpoint = Arc::clone(&endpoint);
        tokio::spawn(async move {
            call(
                &endpoint,
                &request("DELETE", "/v1/boundaries/build/sessions/once", ""),
            )
            .await
        })
    };
    // The close is now parked, holding the handle of the session it looked up.
    closing.await;

    let started = start(&endpoint, "build", "once").await;
    assert_eq!(status(&started), 200, "the ended session never came free");

    calls.released.0.add_permits(1);
    let removed = removing.await.unwrap();
    assert_eq!(
        status(&removed),
        409,
        "a close of the old session answered for the new one"
    );
    assert_eq!(failure(&removed).field.as_deref(), Some("id"));

    let alive = call(
        &endpoint,
        &request("GET", "/v1/boundaries/build/sessions/once", ""),
    )
    .await;
    assert_eq!(
        status(&alive),
        200,
        "the session that replaced the closed one was dropped with it"
    );
}

/// A boundary another identity opened is not reachable under this one: every route that names it
/// answers `403` before reaching the backend. Opening under the taken id is the exception — a
/// conflict for every identity rather than a refusal of ownership.
#[tokio::test]
async fn an_identity_cannot_name_another_identitys_boundary() {
    let (endpoint, calls) = endpoint();
    let a = || Identity::Named("a".to_owned());
    let b = || Identity::Named("b".to_owned());
    assert_eq!(status(&open_as(&endpoint, a(), "build").await), 200);
    assert_eq!(
        status(&start_as(&endpoint, a(), "build", "first").await),
        200
    );

    let session = "/v1/boundaries/build/sessions/first";
    let input = format!("{session}/input");
    let input_close = format!("{session}/input/close");
    let output = format!("{session}/output");
    let terminate = format!("{session}/terminate");
    let start_body = serde_json::to_string(&crate::sandbox::proto::SessionRequest {
        spec: SessionSpec {
            id: "intruder".to_owned(),
            ..SessionSpec::default()
        },
    })
    .unwrap();
    let routes = [
        ("GET", session.to_owned()),
        ("POST", input),
        ("POST", input_close),
        ("GET", output.clone()),
        ("POST", terminate),
        ("DELETE", session.to_owned()),
        ("POST", "/v1/boundaries/build/sessions".to_owned()),
        ("DELETE", "/v1/boundaries/build".to_owned()),
    ];
    for (method, path) in routes {
        let answer = if path == "/v1/boundaries/build/sessions" {
            call_as(&endpoint, b(), &request(method, &path, &start_body)).await
        } else {
            call_as(&endpoint, b(), &request(method, &path, "")).await
        };
        assert_eq!(status(&answer), 403, "{method} {path} was not refused");
        let error = failure(&answer);
        assert_eq!(error.kind, "denied", "{method} {path}");
        assert_eq!(error.field.as_deref(), Some("id"), "{method} {path}");
    }

    // Opening another boundary under the same id is not a 403 but a conflict: the id is taken for
    // every identity, and the conflict is answered without asking the backend to open another
    // manager.
    let taken = open_as(&endpoint, b(), "build").await;
    assert_eq!(status(&taken), 409, "{taken}");
    assert_eq!(failure(&taken).kind, "conflict");
    assert_eq!(failure(&taken).field.as_deref(), Some("id"));
    assert_eq!(
        calls.boundaries.lock().unwrap().len(),
        1,
        "a conflicting open reached the backend"
    );

    // Reading the owner's own state proves the refusals were a policy, not a broken endpoint.
    let state = call_as(&endpoint, a(), &request("GET", session, "")).await;
    assert_eq!(status(&state), 200);
    assert_eq!(
        status(&call_as(&endpoint, a(), &request("GET", &output, "")).await),
        200
    );
    assert!(
        calls.started.lock().unwrap().len() == 1,
        "a refused start still reached the backend"
    );
}

/// A session's owner is its boundary's owner, so a second identity that knows the session id still
/// reaches nothing, while the identity that opened the boundary keeps the session.
#[tokio::test]
async fn a_reopened_boundary_owns_the_sessions_under_its_id() {
    let (endpoint, _) = endpoint();
    let a = Identity::Named("a".to_owned());
    let b = Identity::Named("b".to_owned());
    assert_eq!(status(&open_as(&endpoint, a.clone(), "build").await), 200);
    assert_eq!(
        status(&start_as(&endpoint, a.clone(), "build", "first").await),
        200
    );

    // Closing the boundary ends what lived in it, so both ids are free for the next owner.
    assert_eq!(
        status(
            &call_as(
                &endpoint,
                a.clone(),
                &request("DELETE", "/v1/boundaries/build", "")
            )
            .await
        ),
        204
    );
    assert_eq!(status(&open_as(&endpoint, b.clone(), "build").await), 200);
    assert_eq!(
        status(&start_as(&endpoint, b.clone(), "build", "first").await),
        200
    );

    let denied = call_as(
        &endpoint,
        a,
        &request("GET", "/v1/boundaries/build/sessions/first/output", ""),
    )
    .await;
    assert_eq!(
        status(&denied),
        403,
        "the old owner read the new owner's session"
    );
    assert_eq!(failure(&denied).kind, "denied");
    assert_eq!(failure(&denied).field.as_deref(), Some("id"));

    let read = call_as(
        &endpoint,
        b,
        &request("GET", "/v1/boundaries/build/sessions/first/output", ""),
    )
    .await;
    assert_eq!(status(&read), 200);
}

/// `Anonymous` is an identity, not a wildcard: it owns what anonymous opened and nothing else.
#[tokio::test]
async fn an_anonymous_boundary_belongs_to_anonymous() {
    let (endpoint, _) = endpoint();
    open(&endpoint, "build").await;
    start(&endpoint, "build", "first").await;

    let named = Identity::Named("b".to_owned());
    for (method, path) in [
        ("GET", "/v1/boundaries/build/sessions/first/output"),
        ("DELETE", "/v1/boundaries/build/sessions/first"),
        ("DELETE", "/v1/boundaries/build"),
    ] {
        let denied = call_as(&endpoint, named.clone(), &request(method, path, "")).await;
        assert_eq!(status(&denied), 403, "{method} {path} was not refused");
        assert_eq!(failure(&denied).kind, "denied", "{method} {path}");
        assert_eq!(
            failure(&denied).field.as_deref(),
            Some("id"),
            "{method} {path}"
        );
    }

    let written = call(
        &endpoint,
        &request("POST", "/v1/boundaries/build/sessions/first/input", "ping"),
    )
    .await;
    assert_eq!(status(&written), 204);
}

/// Ownership is checked before the close-replacement logic, so another identity cannot touch a close
/// that is in flight, and the owner's own close still keeps the session that replaced it.
#[tokio::test]
async fn another_identity_cannot_touch_a_close_that_is_in_flight() {
    let (endpoint, calls) = endpoint();
    calls.hold_close.store(true, Ordering::Relaxed);
    let a = Identity::Named("a".to_owned());
    let b = Identity::Named("b".to_owned());
    open_as(&endpoint, a.clone(), "build").await;
    start_as(&endpoint, a.clone(), "build", "once").await;
    wait_for_exit_as(&endpoint, a.clone(), "build", "once").await;

    let closing = calls.closing.notified();
    tokio::pin!(closing);
    closing.as_mut().enable();
    let removing = {
        let endpoint = Arc::clone(&endpoint);
        let a = a.clone();
        tokio::spawn(async move {
            call_as(
                &endpoint,
                a,
                &request("DELETE", "/v1/boundaries/build/sessions/once", ""),
            )
            .await
        })
    };
    closing.await;

    let started = start_as(&endpoint, a.clone(), "build", "once").await;
    assert_eq!(status(&started), 200, "the ended session never came free");

    let denied = call_as(
        &endpoint,
        b,
        &request("DELETE", "/v1/boundaries/build/sessions/once", ""),
    )
    .await;
    assert_eq!(status(&denied), 403);
    assert_eq!(failure(&denied).kind, "denied");
    assert_eq!(failure(&denied).field.as_deref(), Some("id"));

    calls.released.0.add_permits(1);
    let removed = removing.await.unwrap();
    assert_eq!(
        status(&removed),
        409,
        "a close of the old session answered for the new one"
    );
    assert_eq!(failure(&removed).field.as_deref(), Some("id"));

    let alive = call_as(
        &endpoint,
        a,
        &request("GET", "/v1/boundaries/build/sessions/once", ""),
    )
    .await;
    assert_eq!(
        status(&alive),
        200,
        "the session that replaced the closed one was dropped with it"
    );
}

/// Wait until the endpoint records an exit for a session, so its id is free again.
async fn wait_for_exit(endpoint: &Arc<Endpoint<Fake>>, boundary: &str, id: &str) {
    wait_for_exit_as(endpoint, Identity::Anonymous, boundary, id).await;
}

async fn wait_for_exit_as(
    endpoint: &Arc<Endpoint<Fake>>,
    identity: Identity,
    boundary: &str,
    id: &str,
) {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let state = call_as(
            endpoint,
            identity.clone(),
            &request(
                "GET",
                &format!("/v1/boundaries/{boundary}/sessions/{id}"),
                "",
            ),
        )
        .await;
        let state: crate::sandbox::proto::SessionState =
            serde_json::from_str(body(&state)).unwrap();
        if state.exit.is_some() {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "a session that ended stayed recorded as running"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A start that outlives its boundary must not be registered under the boundary that replaced it.
///
/// The window is real: `close_boundary` removes its entry before awaiting `close`, so while
/// `manager.start` is awaiting a process, another identity can open the same id. Registering then
/// would hand the new owner the old owner's process, because a session's owner is read through its
/// boundary.
#[tokio::test]
async fn a_start_cannot_join_a_boundary_that_replaced_the_authorized_one() {
    let (endpoint, calls) = endpoint();
    let a = Identity::Named("a".to_owned());
    let b = Identity::Named("b".to_owned());
    open_as(&endpoint, a.clone(), "build").await;

    calls.hold_start.store(true, Ordering::Relaxed);
    let starting = calls.starting.notified();
    tokio::pin!(starting);
    starting.as_mut().enable();
    let pending = {
        let endpoint = Arc::clone(&endpoint);
        let a = a.clone();
        tokio::spawn(async move {
            call_as_patient(
                &endpoint,
                a,
                &request(
                    "POST",
                    "/v1/boundaries/build/sessions",
                    &serde_json::to_string(&crate::sandbox::proto::SessionRequest {
                        spec: SessionSpec {
                            id: "late".to_owned(),
                            argv: vec!["echo".to_owned(), "hi".to_owned()],
                            tty: false,
                            rows: 0,
                            cols: 0,
                            stdin: true,
                            options: ExecOptions::default(),
                        },
                    })
                    .unwrap(),
                ),
            )
            .await
        })
    };
    starting.await;
    // Only the start under test parks, not every start the fixture makes afterwards.
    calls.hold_start.store(false, Ordering::Relaxed);

    let closed = call_as(
        &endpoint,
        a.clone(),
        &request("DELETE", "/v1/boundaries/build", ""),
    )
    .await;
    assert_eq!(status(&closed), 204);
    open_as(&endpoint, b.clone(), "build").await;

    calls.start_released.0.add_permits(1);
    let started = tokio::time::timeout(Duration::from_secs(30), pending)
        .await
        .expect("the parked start never finished")
        .unwrap();
    assert_eq!(
        status(&started),
        409,
        "a start under a replaced boundary answered as if nothing had changed: {started}"
    );
    assert_eq!(failure(&started).kind, "conflict");
    assert_eq!(failure(&started).field.as_deref(), Some("boundary"));
    assert_eq!(
        calls.closes.load(Ordering::Relaxed),
        1,
        "the process that was started anyway must be closed, not abandoned"
    );

    for identity in [a, b.clone()] {
        let answer = call_as(
            &endpoint,
            identity.clone(),
            &request("GET", "/v1/boundaries/build/sessions/late", ""),
        )
        .await;
        assert_eq!(
            status(&answer),
            404,
            "the session was registered under a boundary that replaced its own: {answer}"
        );
    }

    // The replacement boundary is still usable by its own owner, which is what a caller who
    // legitimately reuses an id needs.
    let fresh = start_as(&endpoint, b, "build", "late").await;
    assert_eq!(status(&fresh), 200, "{fresh}");
}

#[tokio::test]
async fn a_boundary_close_holds_both_maps_while_clearing_its_sessions() {
    let (endpoint, _) = endpoint();
    open(&endpoint, "build").await;

    // Park `close_boundary` after it removes the entry: it waits for the sessions lock held here.
    let guard = endpoint.state.sessions.lock().await;
    let closing = {
        let endpoint = Arc::clone(&endpoint);
        tokio::spawn(async move {
            call(&endpoint, &request("DELETE", "/v1/boundaries/build", "")).await
        })
    };

    // Wait until the close task has removed the boundary and is either holding `boundaries` while
    // it waits for `sessions` (fixed) or has already released `boundaries` (the old race).
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        match endpoint.state.boundaries.try_lock() {
            Err(_) => break,
            Ok(boundaries) => {
                let gone = !boundaries.contains_key("build");
                drop(boundaries);
                if gone {
                    break;
                }
            }
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the close never removed the boundary"
        );
        tokio::task::yield_now().await;
    }

    // A reopen of the same id must not slip in and have its new sessions deleted by the old close's
    // retain.
    let reopening = {
        let endpoint = Arc::clone(&endpoint);
        tokio::spawn(async move { open(&endpoint, "build").await })
    };
    let mut reopening = reopening;
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut reopening)
            .await
            .is_err(),
        "a boundary was reopened while the old close still had session cleanup pending"
    );

    drop(guard);
    let closed = closing.await.unwrap();
    assert_eq!(status(&closed), 204, "{closed}");
    let reopened = reopening.await.unwrap();
    assert_eq!(status(&reopened), 200, "{reopened}");

    let started = start(&endpoint, "build", "fresh").await;
    assert_eq!(status(&started), 200, "{started}");
    let alive = call(
        &endpoint,
        &request("GET", "/v1/boundaries/build/sessions/fresh", ""),
    )
    .await;
    assert_eq!(
        status(&alive),
        200,
        "the new boundary's session was dropped by the previous close: {alive}"
    );
}

#[tokio::test]
async fn a_session_owner_stays_the_identity_stamped_at_registration() {
    use super::state::Boundary;

    let (endpoint, _) = endpoint();
    let a = Identity::Named("a".to_owned());
    let b = Identity::Named("b".to_owned());
    open_as(&endpoint, a.clone(), "build").await;
    let started = start_as(&endpoint, a.clone(), "build", "sess").await;
    assert_eq!(status(&started), 200, "{started}");

    // Hold `boundaries` so a request from B runs `find` and then waits for the ownership lookup in
    // the old implementation. Replace the boundary under the reused id with one owned by B before
    // releasing the lock, which models a close and reopen by another identity in the TOCTOU window.
    let mut boundaries = endpoint.state.boundaries.lock().await;
    let requesting = {
        let endpoint = Arc::clone(&endpoint);
        let b = b.clone();
        tokio::spawn(async move {
            call_as(
                &endpoint,
                b,
                &request("GET", "/v1/boundaries/build/sessions/sess/output", ""),
            )
            .await
        })
    };
    for _ in 0..32 {
        tokio::task::yield_now().await;
    }
    let old = boundaries.remove("build").unwrap();
    boundaries.insert(
        "build".to_owned(),
        Boundary {
            manager: old.manager,
            confine: old.confine,
            owner: b.clone(),
        },
    );
    drop(boundaries);

    let refused = requesting.await.unwrap();
    assert_eq!(
        status(&refused),
        403,
        "B reached A's session through the reused boundary id: {refused}"
    );
    assert_eq!(failure(&refused).kind, "denied");
    assert_eq!(failure(&refused).field.as_deref(), Some("id"));

    // A still reaches its own session through the stamped owner.
    let allowed = call_as(
        &endpoint,
        a,
        &request("GET", "/v1/boundaries/build/sessions/sess", ""),
    )
    .await;
    assert_eq!(status(&allowed), 200, "{allowed}");
}

#[tokio::test]
async fn a_failed_wait_is_terminal_and_reports_the_failure() {
    let (endpoint, calls) = endpoint();
    calls.fail_wait.store(true, Ordering::Relaxed);
    open(&endpoint, "build").await;
    assert_eq!(status(&start(&endpoint, "build", "broken-wait").await), 200);

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let response = call(
            &endpoint,
            &request("GET", "/v1/boundaries/build/sessions/broken-wait", ""),
        )
        .await;
        let state: crate::sandbox::proto::SessionState =
            serde_json::from_str(body(&response)).unwrap();
        if let Some(failure) = state.failure {
            assert!(!state.running, "a failed wait is not still running");
            assert!(state.exit.is_none(), "no exit was fabricated");
            assert_eq!(failure.kind, "unavailable");
            assert_eq!(failure.field.as_deref(), Some("wait"));
            assert!(failure.message.contains("could not collect"), "{failure:?}");
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "a session whose wait failed stayed reported as running"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // The id comes free because the failure is terminal, like an exit.
    assert_eq!(status(&start(&endpoint, "build", "broken-wait").await), 200);
}

#[tokio::test]
async fn ended_sessions_are_retained_up_to_the_bound_and_then_pruned() {
    let (endpoint, _) = endpoint();
    open(&endpoint, "build").await;
    let total = crate::sandbox::serve::state::MAX_ENDED_SESSIONS + 1;
    for index in 0..total {
        let id = format!("kept-{index:03}");
        assert_eq!(status(&start(&endpoint, "build", &id).await), 200);
        wait_for_exit(&endpoint, "build", &id).await;
    }

    let oldest = call(
        &endpoint,
        &request("GET", "/v1/boundaries/build/sessions/kept-000", ""),
    )
    .await;
    assert_eq!(
        status(&oldest),
        404,
        "the oldest ended session was pruned once the bound was passed"
    );
    let newest_id = format!("kept-{:03}", total - 1);
    let newest = call(
        &endpoint,
        &request(
            "GET",
            &format!("/v1/boundaries/build/sessions/{newest_id}"),
            "",
        ),
    )
    .await;
    assert_eq!(status(&newest), 200);
    let state: crate::sandbox::proto::SessionState = serde_json::from_str(body(&newest)).unwrap();
    assert!(state.exit.is_some());
}

#[tokio::test]
async fn a_path_with_an_empty_segment_is_not_a_route() {
    let (endpoint, _) = endpoint();
    for path in [
        "//v1/capabilities",
        "/v1//capabilities",
        "/v1/boundaries/build/sessions//first",
    ] {
        let response = call(&endpoint, &request("GET", path, "")).await;
        assert_eq!(status(&response), 404, "{path}");
    }
}

#[tokio::test]
async fn ids_that_are_not_one_safe_segment_are_refused() {
    let (endpoint, calls) = endpoint();
    for id in ["", ".", "..", "a/b", "bad id", &"x".repeat(129)] {
        let response = open(&endpoint, id).await;
        assert_eq!(status(&response), 400, "{id:?}");
        let refused = failure(&response);
        assert_eq!(refused.kind, "invalid", "{id:?}");
        assert_eq!(refused.field.as_deref(), Some("id"), "{id:?}");
    }
    assert!(calls.boundaries.lock().unwrap().is_empty());

    open(&endpoint, "build").await;
    for id in [".", "a/b", "bad id"] {
        let response = start(&endpoint, "build", id).await;
        assert_eq!(status(&response), 400, "{id:?}");
        assert_eq!(failure(&response).field.as_deref(), Some("id"));
    }
}

#[tokio::test]
async fn a_request_body_past_the_limit_is_refused_with_413() {
    let (endpoint, calls) = endpoint();
    let body = "x".repeat(1_100_000);
    let request = request("POST", "/v1/boundaries", &body);
    let (mut client, server) = duplex(2 * 1024 * 1024);
    let serving = tokio::spawn({
        let endpoint = Arc::clone(&endpoint);
        async move { endpoint.serve(server).await }
    });
    client.write_all(request.as_bytes()).await.unwrap();
    client.flush().await.unwrap();
    let response = read_response(&mut client).await;
    serving.abort();
    let _ = serving.await;

    assert_eq!(status(&response), 413);
    let refused = failure(&response);
    assert_eq!(refused.kind, "invalid");
    assert_eq!(refused.field.as_deref(), Some("body"));
    assert!(calls.boundaries.lock().unwrap().is_empty());
}

#[tokio::test]
async fn malformed_output_query_numbers_are_refused() {
    let (endpoint, _) = endpoint();
    open(&endpoint, "build").await;
    start(&endpoint, "build", "first").await;
    for (query, field) in [("after=soon", "after"), ("max=-1", "max")] {
        let response = call(
            &endpoint,
            &request(
                "GET",
                &format!("/v1/boundaries/build/sessions/first/output?{query}"),
                "",
            ),
        )
        .await;
        assert_eq!(status(&response), 400, "{query}");
        let refused = failure(&response);
        assert_eq!(refused.kind, "invalid", "{query}");
        assert_eq!(refused.field.as_deref(), Some(field), "{query}");
    }
}
