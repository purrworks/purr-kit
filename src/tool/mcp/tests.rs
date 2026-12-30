//! A real MCP server, in this process, driven through [`Mcp`](super::Mcp).
//!
//! The pair of streams a test hands to [`Mcp::stream`](super::Mcp::stream) is a `tokio::io::duplex`,
//! so the server below is the one a caller would reach over a pipe or a socket: it decodes frames,
//! runs the router and answers on the wire. Nothing here mocks the protocol, which is the point —
//! what these tests hold is this crate's mapping, and a mapping tested against a mock proves only that
//! the mock agrees with it.
//!
//! Every transport is driven here the same way: `Mcp::stream` over a duplex pair, `Mcp::http` over a
//! real `rmcp` server on a loopback port, and `Mcp::child` over a shell process that speaks the wire.
//! Nothing is mocked, and nothing needs a server binary this crate does not ship.
//!
//! The child tests are Unix-only, because `sh` and `sed` are not things this crate may assume on
//! Windows. What such an item needs is therefore named where it is used rather than imported at the
//! top: a name imported for a `#[cfg(unix)]` item alone is an unused import on the platform that
//! compiles those items out, and this crate denies warnings.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rmcp::model::{
    CacheScope, CallToolRequestParams, CallToolResponse, CallToolResult,
    CancelledNotificationParam, ContentBlock, ListToolsResult, PaginatedRequestParams,
    ProgressNotificationParam, Resource, ResourceContents, ServerCapabilities, ServerConfig,
    Tool as ListedTool,
};
use rmcp::service::{NotificationContext, RequestContext};
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use rmcp::{ErrorData, RoleServer, ServerHandler, ServiceExt};
use serde_json::json;

use crate::error::ErrorKind;
use crate::message::{
    Content, MediaSource, Part, PartKind, ToolArguments, ToolCall, ToolDefinition, ToolName,
};
use crate::tool::{CapSet, Mcp, Registry, Source, ToolProgressSink};

/// A server whose answers are the blocks this adapter has to map, and which counts what it was asked.
///
/// `Clone` because the Streamable HTTP service builds one per session from a factory.
#[derive(Clone)]
struct Server {
    /// How many `tools/list` requests arrived, so a test can see whether a listing reconnected.
    listings: Arc<AtomicU32>,
    /// How many `tools/call` requests arrived, so a test can see whether a call was repeated.
    calls: Arc<AtomicU32>,
    /// Whether this server also lists a tool whose name this crate cannot carry.
    bad_name: bool,
    /// Whether this server also lists a tool the first one does not, which is how a test tells two
    /// servers apart behind one URL.
    extra: bool,
    /// How long `tools/list` waits before answering, for a request-timeout test.
    list_delay: Option<Duration>,
    /// How long `tools/call` waits before answering, for a request-timeout test.
    call_delay: Option<Duration>,
    /// Whether a listing advertises a long cache TTL and public scope.
    cache_hint: bool,
    /// Whether `tools/call` sends progress notifications for the request's progress token.
    notify_progress: bool,
    /// When non-zero, `tools/call` sends this many progress notifications before answering.
    progress_burst: usize,
    /// How many cancellation notifications arrived, so a test can see the protocol's cancel.
    cancellations: Arc<AtomicU32>,
}

impl Server {
    fn new() -> Self {
        Self {
            listings: Arc::new(AtomicU32::new(0)),
            calls: Arc::new(AtomicU32::new(0)),
            bad_name: false,
            extra: false,
            list_delay: None,
            call_delay: None,
            cache_hint: false,
            notify_progress: false,
            progress_burst: 0,
            cancellations: Arc::new(AtomicU32::new(0)),
        }
    }
}

/// The schema every listed tool carries, as a server would write it.
fn schema() -> rmcp::model::JsonObject {
    serde_json::from_value(json!({
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }))
    .unwrap()
}

/// One tool as a server lists it: a name, a description and a schema with a property in it.
fn listed(name: &str, description: &str) -> ListedTool {
    ListedTool::new(name.to_owned(), description.to_owned(), schema())
}

impl ServerHandler for Server {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        if let Some(delay) = self.list_delay {
            tokio::time::sleep(delay).await;
        }
        self.listings.fetch_add(1, Ordering::SeqCst);
        let mut tools = vec![
            listed("echo", "Echo the text back"),
            listed("failing", "Fail, and say why"),
            listed("structured", "Answer with structured content"),
            listed("blob", "Answer with a resource that is not base64"),
        ];
        if self.bad_name {
            tools.push(listed("not a name", "A name no provider can carry"));
        }
        if self.extra {
            tools.push(listed("second", "Only the second server has this one"));
        }
        let mut result = ListToolsResult::with_all_items(tools);
        if self.cache_hint {
            result.ttl_ms = Some(60_000);
            result.cache_scope = Some(CacheScope::Public);
        }
        Ok(result)
    }

    async fn on_cancelled(
        &self,
        _params: CancelledNotificationParam,
        _context: NotificationContext<RoleServer>,
    ) {
        self.cancellations.fetch_add(1, Ordering::SeqCst);
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        if let Some(delay) = self.call_delay {
            tokio::time::sleep(delay).await;
        }
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.notify_progress
            && let Some(token) = context.meta.get_progress_token()
        {
            let _ = context
                .peer
                .notify_progress(
                    ProgressNotificationParam::new(token.clone(), 1.0)
                        .with_total(3.0)
                        .with_message("working"),
                )
                .await;
            let _ = context
                .peer
                .notify_progress(ProgressNotificationParam::new(token.clone(), 2.0))
                .await;
            let _ = context
                .peer
                .notify_progress(
                    ProgressNotificationParam::new(token.clone(), 3.0).with_message("almost done"),
                )
                .await;
        }
        if self.progress_burst > 0
            && let Some(token) = context.meta.get_progress_token()
        {
            for step in 1..=self.progress_burst {
                let _ = context
                    .peer
                    .notify_progress(ProgressNotificationParam::new(token.clone(), step as f64))
                    .await;
            }
        }
        let result = match request.name.as_ref() {
            "echo" => {
                let text = request
                    .arguments
                    .as_ref()
                    .and_then(|arguments| arguments.get("text"))
                    .and_then(|text| text.as_str())
                    .unwrap_or("<no text>");
                CallToolResult::success(vec![ContentBlock::text(text)])
            }
            "failing" => {
                let mode = request
                    .arguments
                    .as_ref()
                    .and_then(|arguments| arguments.get("text"))
                    .and_then(|text| text.as_str())
                    .unwrap_or_default();
                match mode {
                    "structured" => {
                        let mut result = CallToolResult::success(Vec::new());
                        result.is_error = Some(true);
                        result.structured_content = Some(json!({"detail": "structured failure"}));
                        result
                    }
                    "image" => {
                        let mut result = CallToolResult::success(vec![ContentBlock::image(
                            "aGVsbG8=",
                            "image/png",
                        )]);
                        result.is_error = Some(true);
                        result
                    }
                    "large_image" => {
                        let mut result = CallToolResult::success(vec![ContentBlock::image(
                            "aGVsbG8h".repeat(10_000),
                            "image/png",
                        )]);
                        result.is_error = Some(true);
                        result
                    }
                    _ => {
                        let mut result =
                            CallToolResult::success(vec![ContentBlock::text("it did not work")]);
                        result.is_error = Some(true);
                        result
                    }
                }
            }
            "structured" => {
                let mut result = CallToolResult::success(Vec::new());
                result.structured_content = Some(json!({"answer": 42}));
                result
            }
            "blob" => CallToolResult::success(vec![ContentBlock::resource(
                ResourceContents::BlobResourceContents {
                    uri: "file:///tmp/notes.bin".to_owned(),
                    mime_type: Some("application/octet-stream".to_owned()),
                    blob: "not base64!".to_owned(),
                    meta: None,
                },
            )]),
            other => {
                return Err(ErrorData::invalid_params(
                    format!("{other} is not a tool of this server"),
                    None,
                ));
            }
        };
        Ok(result.into())
    }
}

/// One connection: a source, the server it reaches, and what that server was asked.
struct Connected {
    source: Mcp,
    calls: Arc<AtomicU32>,
    listings: Arc<AtomicU32>,
    /// The server's task, kept so that a test can end the connection by ending it.
    server: tokio::task::JoinHandle<()>,
}

impl Connected {
    /// Connect a source to a server over a duplex pair.
    fn new(server: Server) -> Self {
        let calls = Arc::clone(&server.calls);
        let listings = Arc::clone(&server.listings);
        let (reader, writer, task) = pair(server);
        Self {
            source: Mcp::stream("in-process", reader, writer),
            calls,
            listings,
            server: task,
        }
    }

    /// Apply the public timeout bounds to the source before its first listing.
    fn with_timeouts(mut self, connect: Duration, request: Duration) -> Self {
        self.source = self
            .source
            .with_connect_timeout(connect)
            .with_request_timeout(request);
        self
    }
}

/// One end of a duplex pair, and the server answering on the other.
fn pair(
    server: Server,
) -> (
    tokio::io::ReadHalf<tokio::io::DuplexStream>,
    tokio::io::WriteHalf<tokio::io::DuplexStream>,
    tokio::task::JoinHandle<()>,
) {
    let (client, server_side) = tokio::io::duplex(1 << 16);
    let (reader, writer) = tokio::io::split(client);
    let (server_reader, server_writer) = tokio::io::split(server_side);
    let task = tokio::spawn(async move {
        // `serve` returns once the handshake is done; the connection lives in the service's own task,
        // so waiting is what keeps this server answering.
        if let Ok(running) = server.serve((server_reader, server_writer)).await {
            let _ = running.waiting().await;
        }
    });
    (reader, writer, task)
}

/// What the gate in front of a test endpoint does to each POST.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateMode {
    /// Let the request reach the MCP server.
    Pass,
    /// Let only one static bearer token reach the MCP server.
    RequireBearer(&'static str),
    /// Refuse every POST with HTTP 401, with or without a challenge header.
    Unauthorized { challenge: bool },
    /// Refuse every POST with HTTP 403, with or without a challenge header.
    Forbidden { challenge: bool },
    /// Refuse every POST with HTTP 404, so a session-attached POST looks expired.
    NotFound,
}

/// A shared switch a test flips while the endpoint is running.
#[derive(Clone)]
struct Gate {
    mode: Arc<std::sync::Mutex<GateMode>>,
}

impl Gate {
    fn new(mode: GateMode) -> Self {
        Self {
            mode: Arc::new(std::sync::Mutex::new(mode)),
        }
    }

    fn set(&self, mode: GateMode) {
        *self.mode.lock().unwrap() = mode;
    }

    fn current(&self) -> GateMode {
        *self.mode.lock().unwrap()
    }
}

/// Refuse selected POSTs before they reach the MCP service.
async fn gate_middleware(
    axum::extract::State(gate): axum::extract::State<Gate>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::http::{HeaderValue, Method, StatusCode};
    use axum::response::IntoResponse;

    if request.method() != Method::POST {
        return next.run(request).await;
    }
    let refusal = match gate.current() {
        GateMode::Pass => return next.run(request).await,
        GateMode::RequireBearer(expected) => {
            let expected = format!("Bearer {expected}");
            if request
                .headers()
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value == expected)
            {
                return next.run(request).await;
            }
            Some((StatusCode::UNAUTHORIZED, false, ""))
        }
        GateMode::Unauthorized { challenge } => {
            Some((StatusCode::UNAUTHORIZED, challenge, "Bearer realm=\"test\""))
        }
        GateMode::Forbidden { challenge } => Some((
            StatusCode::FORBIDDEN,
            challenge,
            "Bearer error=\"insufficient_scope\"",
        )),
        GateMode::NotFound => {
            return StatusCode::NOT_FOUND.into_response();
        }
    };
    let Some((status, challenge, header)) = refusal else {
        return next.run(request).await;
    };
    let mut response = status.into_response();
    if challenge {
        response
            .headers_mut()
            .insert("www-authenticate", HeaderValue::from_static(header));
    }
    response
}

/// A server on a loopback port, with the router that serves it.
struct Endpoint {
    url: String,
    port: u16,
    /// The service's own token, kept so that stopping the endpoint stops its sessions too.
    config: StreamableHttpServerConfig,
    /// How many sessions the factory built, which is how a test sees a re-handshake.
    sessions: Arc<AtomicU32>,
    task: tokio::task::JoinHandle<()>,
}

/// Serve a server at `127.0.0.1:port`, or at an ephemeral port when `port` is zero.
///
/// The listener is bound here, before the task is spawned, so a returned `Endpoint` is already
/// accepting: there is nothing to sleep for, and a connection made immediately queues in the
/// backlog rather than being refused. That is what makes the reconnect test's second server ready the
/// moment it is built.
///
/// `port` is rebindable on purpose: the reconnect test puts a second server behind the same address,
/// which is the one thing a pair of streams cannot do.
async fn serve(port: u16, server: Server) -> Endpoint {
    serve_gated(port, server, Gate::new(GateMode::Pass)).await
}

/// Serve a server behind a gate that can refuse a request after the connection is established.
async fn serve_gated(port: u16, server: Server, gate: Gate) -> Endpoint {
    let config = StreamableHttpServerConfig::default();
    let sessions = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&sessions);
    let service: StreamableHttpService<Server, LocalSessionManager> = StreamableHttpService::new(
        move || {
            counted.fetch_add(1, Ordering::SeqCst);
            Ok(server.clone())
        },
        Default::default(),
        config.clone(),
    );
    let router = axum::Router::new()
        .nest_service("/mcp", service)
        .layer(axum::middleware::from_fn_with_state(gate, gate_middleware));
    let listener = bind(port).await;
    let port = listener.local_addr().unwrap().port();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    Endpoint {
        url: format!("http://127.0.0.1:{port}/mcp"),
        port,
        config,
        sessions,
        task,
    }
}

/// A listener on `port`, retried while the previous one is still on its way out.
///
/// A port that was just closed is not always bindable again in the same instant, and a fixed sleep
/// would be a guess about how long that takes on three platforms. A refusal is retried; anything else
/// is the test's own mistake and panics.
async fn bind(port: u16) -> tokio::net::TcpListener {
    for _ in 0..200 {
        match tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
            Ok(listener) => return listener,
            Err(error) if error.kind() == std::io::ErrorKind::AddrInUse => {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            Err(error) => panic!("could not bind 127.0.0.1:{port}: {error}"),
        }
    }
    panic!("127.0.0.1:{port} was still in use after two seconds");
}

impl Endpoint {
    /// Stop serving, and wait until the port is no longer held.
    async fn stop(self) {
        self.config.cancellation_token.cancel();
        self.task.abort();
        let _ = self.task.await;
    }
}

/// The definitions a source lists, in the order the server gave them.
async fn definitions(source: &Mcp) -> Vec<ToolDefinition> {
    source
        .list()
        .await
        .unwrap()
        .iter()
        .map(|tool| tool.definition())
        .collect()
}

/// The error a listing answered with, or a panic naming what came back instead.
async fn listing_error(source: &Mcp) -> crate::Error {
    match source.list().await {
        Ok(tools) => panic!("expected a refused listing, got {} tools", tools.len()),
        Err(error) => error,
    }
}

/// What a tool answers, with no capability assembled: a source's tools declare none.
async fn call(tool: &Arc<dyn crate::tool::Tool>) -> crate::Result<Content> {
    let caps = CapSet::new();
    let binding = crate::tool::Binding::new(caps.view());
    tool.execute(binding, &ToolArguments::empty()).await
}

/// What a tool answers for a particular argument object, with no capability assembled.
async fn call_with(tool: &Arc<dyn crate::tool::Tool>, arguments: &str) -> crate::Result<Content> {
    let caps = CapSet::new();
    let binding = crate::tool::Binding::new(caps.view());
    tool.execute(binding, &ToolArguments::new(arguments).unwrap())
        .await
}

/// One progress part a sink received, with the context the binding attached.
#[derive(Debug, Clone, PartialEq)]
struct ProgressEvent {
    tool: ToolName,
    call_id: Option<String>,
    part: Part,
}

/// A sink that records every progress part it is handed.
#[derive(Default)]
struct Recorder {
    events: Mutex<Vec<ProgressEvent>>,
}

impl Recorder {
    fn events(&self) -> Vec<ProgressEvent> {
        self.events.lock().unwrap().clone()
    }
}

impl ToolProgressSink for Recorder {
    fn report(&self, tool: &ToolName, call_id: Option<&str>, part: Part) {
        self.events.lock().unwrap().push(ProgressEvent {
            tool: tool.clone(),
            call_id: call_id.map(str::to_owned),
            part,
        });
    }
}

/// The three progress parts the server sends, with optional fields present and absent.
fn progress_parts() -> Vec<Part> {
    let data = |value: serde_json::Value| Part::Data {
        media_type: Some("application/json".to_owned()),
        value,
    };
    vec![
        data(json!({"progress": 1.0, "total": 3.0, "message": "working"})),
        data(json!({"progress": 2.0})),
        data(json!({"progress": 3.0, "message": "almost done"})),
    ]
}

/// The parts canonicalized by serialized JSON and sorted, keeping duplicates.
///
/// rmcp dispatches every notification to its own handler task, so on a multi-thread runtime the sink
/// sees scheduler order rather than the order the server wrote. Delivery is the documented contract,
/// not restored wire order, so comparing canonicalized parts still pins exact content, count and
/// multiplicity without depending on which handler ran first.
fn canonical_parts(parts: impl IntoIterator<Item = Part>) -> Vec<String> {
    let mut canonical: Vec<String> = parts
        .into_iter()
        .map(|part| serde_json::to_string(&part).unwrap())
        .collect();
    canonical.sort_unstable();
    canonical
}

/// Whether the connection's progress hub holds no subscription or buffered token.
async fn progress_idle(source: &Mcp) -> bool {
    let state = source.state.lock().await;
    let (_, connection) = state.connection.as_ref().unwrap();
    connection.progress().is_idle()
}

#[tokio::test]
async fn mcp_progress_notifications_arrive_in_order_with_the_call_context() {
    let connected = Connected::new(Server {
        notify_progress: true,
        ..Server::new()
    });
    let source = Arc::new(connected.source);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;
    let echo = ToolName::new("echo").unwrap();
    let arguments = ToolArguments::new(r#"{"text":"hello"}"#).unwrap();
    let caps = CapSet::new();
    let expected = progress_parts();

    let recorder = Recorder::default();
    let content = registry
        .call_with_progress(&echo, &caps.view(), &arguments, &recorder)
        .await
        .unwrap();
    assert_eq!(
        content,
        Content::text("hello"),
        "progress never enters the returned content"
    );
    let events = recorder.events();
    assert_eq!(events.len(), expected.len());
    assert!(
        events
            .iter()
            .all(|event| event.tool == echo && event.call_id.is_none()),
        "each part carries the tool name and no call id for a single call: {events:?}"
    );
    assert_eq!(
        events
            .into_iter()
            .map(|event| event.part)
            .collect::<Vec<_>>(),
        expected,
        "notifications arrive in order with the documented JSON shape"
    );
    assert!(
        progress_idle(&source).await,
        "the completed call unsubscribed its progress token"
    );

    let batch_recorder = Recorder::default();
    let results = registry
        .call_batch_with_progress(
            &[ToolCall {
                id: "call-1".to_owned(),
                name: echo.clone(),
                arguments: arguments.clone(),
            }],
            &caps.view(),
            &batch_recorder,
        )
        .await;
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].content, Content::text("hello"));
    let events = batch_recorder.events();
    assert_eq!(events.len(), expected.len());
    assert!(
        events
            .iter()
            .all(|event| event.tool == echo && event.call_id.as_deref() == Some("call-1")),
        "a batch call carries its own id: {events:?}"
    );
    assert_eq!(
        events
            .into_iter()
            .map(|event| event.part)
            .collect::<Vec<_>>(),
        expected
    );
}

#[tokio::test]
async fn a_call_without_a_sink_reports_no_progress_and_answers_normally() {
    let connected = Connected::new(Server {
        notify_progress: true,
        ..Server::new()
    });
    let tools = connected.source.list().await.unwrap();
    let echo = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "echo")
        .unwrap();

    let content = call_with(echo, r#"{"text":"quiet"}"#).await.unwrap();
    assert_eq!(content, Content::text("quiet"));
    assert_eq!(connected.calls.load(Ordering::SeqCst), 1);
    assert!(
        progress_idle(&connected.source).await,
        "a call without a sink subscribes to no progress token"
    );
}

#[tokio::test]
async fn progress_received_before_a_failed_mcp_call_is_kept() {
    let connected = Connected::new(Server {
        notify_progress: true,
        ..Server::new()
    });
    let mut registry = Registry::new();
    registry.add_source(Arc::new(connected.source) as Arc<dyn Source>);
    registry.refresh().await;
    let recorder = Recorder::default();
    let failing = ToolName::new("failing").unwrap();
    let expected = progress_parts();

    let error = registry
        .call_with_progress(
            &failing,
            &CapSet::new().view(),
            &ToolArguments::empty(),
            &recorder,
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Denied, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("tool"));
    assert!(error.message.contains("it did not work"), "{error:?}");
    let events = recorder.events();
    assert_eq!(events.len(), expected.len());
    assert!(
        events
            .iter()
            .all(|event| event.tool == failing && event.call_id.is_none()),
        "the progress before the failure carries the tool context: {events:?}"
    );
    assert_eq!(
        events
            .into_iter()
            .map(|event| event.part)
            .collect::<Vec<_>>(),
        expected
    );
}

#[tokio::test]
async fn a_timed_out_mcp_call_with_a_sink_unsubscribes_and_keeps_the_existing_error() {
    let server = Server {
        call_delay: Some(Duration::from_secs(5)),
        ..Server::new()
    };
    let cancellations = Arc::clone(&server.cancellations);
    let Connected { source, server, .. } =
        Connected::new(server).with_timeouts(Duration::from_secs(1), Duration::from_millis(50));
    let source = Arc::new(source);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;
    let recorder = Recorder::default();
    let echo = ToolName::new("echo").unwrap();
    let arguments = ToolArguments::new(r#"{"text":"slow"}"#).unwrap();

    let started = std::time::Instant::now();
    let error = registry
        .call_with_progress(&echo, &CapSet::new().view(), &arguments, &recorder)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Timeout, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("tool"));
    assert!(
        error.message.contains("echo") && error.message.contains("did not answer within"),
        "the timeout keeps the existing wording: {error:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "the call was bounded by the request timeout"
    );
    assert!(recorder.events().is_empty(), "no progress was sent");
    assert!(
        progress_idle(&source).await,
        "the timed-out call unsubscribed its progress token"
    );
    let mut cancelled = false;
    for _ in 0..100 {
        if cancellations.load(Ordering::SeqCst) > 0 {
            cancelled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        cancelled,
        "the timed-out call sent the protocol's cancellation"
    );
    let mut server = server;
    server.abort();
    let _ = (&mut server).await;
}

#[test]
fn a_contentless_or_meta_only_tool_result_matches_the_direct_path() {
    use rmcp::model::{CustomResult, EmptyResult, ServerResult, TaskAckResult};
    use rmcp::service::ServiceError;

    assert_eq!(
        super::tool::call_result(ServerResult::EmptyResult(EmptyResult {})).unwrap(),
        CallToolResult::default()
    );
    assert_eq!(
        super::tool::call_result(ServerResult::TaskAckResult(TaskAckResult::new())).unwrap(),
        CallToolResult::default()
    );
    assert_eq!(
        super::tool::call_result(ServerResult::CustomResult(CustomResult::new(
            json!({"_meta": {}})
        )))
        .unwrap(),
        CallToolResult::default()
    );
    assert!(matches!(
        super::tool::call_result(ServerResult::CustomResult(CustomResult::new(
            json!({"unexpected": true})
        ))),
        Err(ServiceError::UnexpectedResponse)
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_a_progress_call_sends_cancellation_and_releases_the_subscription() {
    let server = Server {
        call_delay: Some(Duration::from_secs(5)),
        ..Server::new()
    };
    let cancellations = Arc::clone(&server.cancellations);
    let Connected {
        source,
        server: server_task,
        ..
    } = Connected::new(server).with_timeouts(Duration::from_secs(1), Duration::from_secs(30));
    let source = Arc::new(source);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;
    let recorder = Recorder::default();
    let echo = ToolName::new("echo").unwrap();
    let arguments = ToolArguments::new(r#"{"text":"slow"}"#).unwrap();

    let dropped = tokio::time::timeout(
        Duration::from_millis(50),
        registry.call_with_progress(&echo, &CapSet::new().view(), &arguments, &recorder),
    )
    .await;
    assert!(
        dropped.is_err(),
        "the outer deadline dropped the call future"
    );
    assert!(
        recorder.events().is_empty(),
        "no progress arrived before the drop"
    );
    let mut cancelled = false;
    for _ in 0..100 {
        if cancellations.load(Ordering::SeqCst) > 0 {
            cancelled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        cancelled,
        "dropping the call sent the protocol's cancellation"
    );
    assert!(
        progress_idle(&source).await,
        "the dropped call unsubscribed its progress token"
    );
    server_task.abort();
    let _ = server_task.await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_connections_keep_their_progress_hubs_isolated() {
    let first = Connected::new(Server {
        notify_progress: true,
        ..Server::new()
    });
    let second = Connected::new(Server {
        notify_progress: true,
        ..Server::new()
    });
    let first_source = Arc::new(first.source);
    let second_source = Arc::new(second.source);
    let mut first_registry = Registry::new();
    first_registry.add_source(Arc::clone(&first_source) as Arc<dyn Source>);
    first_registry.refresh().await;
    let mut second_registry = Registry::new();
    second_registry.add_source(Arc::clone(&second_source) as Arc<dyn Source>);
    second_registry.refresh().await;
    let first_recorder = Recorder::default();
    let second_recorder = Recorder::default();
    let echo = ToolName::new("echo").unwrap();
    let first_args = ToolArguments::new(r#"{"text":"first"}"#).unwrap();
    let second_args = ToolArguments::new(r#"{"text":"second"}"#).unwrap();
    let first_caps = CapSet::new();
    let second_caps = CapSet::new();
    let first_view = first_caps.view();
    let second_view = second_caps.view();

    let (first_result, second_result) = tokio::join!(
        first_registry.call_with_progress(&echo, &first_view, &first_args, &first_recorder),
        second_registry.call_with_progress(&echo, &second_view, &second_args, &second_recorder),
    );
    assert_eq!(first_result.unwrap(), Content::text("first"));
    assert_eq!(second_result.unwrap(), Content::text("second"));
    assert_eq!(first_recorder.events().len(), progress_parts().len());
    assert_eq!(second_recorder.events().len(), progress_parts().len());
    let expected = canonical_parts(progress_parts());
    assert_eq!(
        canonical_parts(first_recorder.events().into_iter().map(|event| event.part)),
        expected,
        "the first sink only saw its own call"
    );
    assert_eq!(
        canonical_parts(second_recorder.events().into_iter().map(|event| event.part)),
        expected,
        "the second sink only saw its own call"
    );
}

#[test]
fn progress_notification_mapping_keeps_the_required_progress_and_handles_optional_fields() {
    use rmcp::model::{NumberOrString, ProgressToken};

    let token = ProgressToken(NumberOrString::Number(1));
    assert_eq!(
        super::tool::progress_part(
            ProgressNotificationParam::new(token.clone(), 0.5)
                .with_total(2.0)
                .with_message("halfway")
        ),
        Part::Data {
            media_type: Some("application/json".to_owned()),
            value: json!({"progress": 0.5, "total": 2.0, "message": "halfway"}),
        }
    );
    assert_eq!(
        super::tool::progress_part(ProgressNotificationParam::new(token.clone(), 1.0)),
        Part::Data {
            media_type: Some("application/json".to_owned()),
            value: json!({"progress": 1.0}),
        },
        "optional fields are absent when the notification did not carry them"
    );
    assert_eq!(
        super::tool::progress_part(
            ProgressNotificationParam::new(token.clone(), 2.0).with_message("only message")
        ),
        Part::Data {
            media_type: Some("application/json".to_owned()),
            value: json!({"progress": 2.0, "message": "only message"}),
        }
    );
    let non_finite = super::tool::progress_part(ProgressNotificationParam::new(token, f64::NAN));
    assert_eq!(
        non_finite,
        Part::Data {
            media_type: Some("application/json".to_owned()),
            value: json!({"progress": null}),
        },
        "a non-finite float becomes null rather than panicking"
    );
}

#[tokio::test]
async fn an_error_result_keeps_structured_or_image_content_in_its_message() {
    let connected = Connected::new(Server::new());
    let tools = connected.source.list().await.unwrap();
    let failing = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "failing")
        .unwrap();

    for (arguments, expected) in [
        (r#"{"text":"structured"}"#, "structured failure"),
        (r#"{"text":"image"}"#, "image/png"),
        (r#"{"text":"large_image"}"#, "image/png"),
    ] {
        let error = call_with(failing, arguments).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Denied, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("tool"));
        assert!(
            error.message.contains(expected),
            "the whole content is summarized, not just text: {error:?}"
        );
        assert!(
            !error.message.contains("said nothing"),
            "content was present, so the message must not claim silence: {error:?}"
        );
        assert!(
            error.message.len() < 1024,
            "a media summary must not expand inline bytes: {} chars",
            error.message.len()
        );
    }

    // A result the server marked as an error still reaches the model as a failed ToolResult.
    let mut registry = Registry::new();
    registry.add_source(Arc::new(connected.source) as Arc<dyn Source>);
    registry.refresh().await;
    let results = registry
        .call_batch(
            &[ToolCall {
                id: "call-1".to_owned(),
                name: ToolName::new("failing").unwrap(),
                arguments: ToolArguments::new(r#"{"text":"structured"}"#).unwrap(),
            }],
            &CapSet::new().view(),
        )
        .await;
    assert!(results[0].is_error);
    assert!(
        results[0].content.as_text().contains("structured failure"),
        "{:?}",
        results[0].content
    );
}

#[tokio::test]
async fn a_listing_arrives_with_its_names_descriptions_and_schemas_intact() {
    let connected = Connected::new(Server::new());
    let definitions = definitions(&connected.source).await;

    assert_eq!(
        definitions
            .iter()
            .map(|definition| definition.name.as_str())
            .collect::<Vec<_>>(),
        ["echo", "failing", "structured", "blob"],
        "the listing is mapped whole, in the order the server gave"
    );

    let echo = definitions
        .iter()
        .find(|definition| definition.name.as_str() == "echo")
        .unwrap();
    assert_eq!(echo.description, "Echo the text back");
    assert_eq!(
        echo.input_schema,
        json!({
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }),
        "the schema is the server's, copied rather than reinterpreted"
    );
    assert!(
        echo.input_schema.is_object(),
        "a definition's schema has to stay a JSON object"
    );
}

#[tokio::test]
async fn a_tool_a_source_lists_declares_no_capability() {
    let connected = Connected::new(Server::new());
    let tools = connected.source.list().await.unwrap();
    assert!(!tools.is_empty(), "the server listed nothing to check");
    for tool in &tools {
        assert!(
            tool.needs().is_empty(),
            "{} declares a capability, and a capability is a handle into this process",
            tool.definition().name
        );
    }
}

#[tokio::test]
async fn a_call_returns_the_text_the_server_sent() {
    let connected = Connected::new(Server::new());
    let tools = connected.source.list().await.unwrap();
    let echo = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "echo")
        .unwrap();

    let caps = CapSet::new();
    let content = echo
        .execute(
            crate::tool::Binding::new(caps.view()),
            &ToolArguments::new(r#"{"text":"hello"}"#).unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        content,
        Content::text("hello"),
        "the argument object crossed the wire as the model wrote it"
    );
    assert_eq!(connected.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_result_the_server_marks_as_an_error_reaches_the_model_as_one() {
    let connected = Connected::new(Server::new());
    let mut registry = Registry::new();
    registry.add_source(Arc::new(connected.source) as Arc<dyn Source>);
    registry.refresh().await;

    let results = registry
        .call_batch(
            &[ToolCall {
                id: "call-1".to_owned(),
                name: ToolName::new("failing").unwrap(),
                arguments: ToolArguments::empty(),
            }],
            &CapSet::new().view(),
        )
        .await;

    assert_eq!(results.len(), 1, "every call is answered");
    assert!(results[0].is_error, "{:?}", results[0]);
    assert!(
        results[0].content.as_text().contains("it did not work"),
        "the server's own words reach the model: {:?}",
        results[0].content
    );
}

#[tokio::test]
async fn a_resource_that_is_not_base64_is_refused_rather_than_read_as_empty_bytes() {
    let connected = Connected::new(Server::new());
    let tools = connected.source.list().await.unwrap();
    let blob = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "blob")
        .unwrap();

    let error = call(blob).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable, "{error}");
    assert!(
        error.message.contains("resource"),
        "the refusal names the block it could not map: {error}"
    );
}

#[tokio::test]
async fn a_structured_answer_is_a_data_part_rather_than_an_empty_result() {
    let connected = Connected::new(Server::new());
    let tools = connected.source.list().await.unwrap();
    let structured = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "structured")
        .unwrap();

    assert_eq!(
        call(structured).await.unwrap().0,
        vec![Part::Data {
            media_type: Some("application/json".to_owned()),
            value: json!({"answer": 42}),
        }],
        "a call that answered something does not answer nothing"
    );
}

#[tokio::test]
async fn a_tool_named_beyond_what_this_crate_can_carry_is_refused_rather_than_skipped() {
    let connected = Connected::new(Server {
        bad_name: true,
        ..Server::new()
    });

    let error = listing_error(&connected.source).await;
    assert_eq!(error.kind, ErrorKind::Invalid, "{error}");
    assert_eq!(error.field.as_deref(), Some("tool.name"), "{error}");
}

#[test]
fn the_debug_form_names_only_the_source() {
    let source = Mcp::http("remote", "http://user:secret@127.0.0.1:1/mcp");
    let printed = format!("{source:?}");
    assert!(printed.contains("remote"), "{printed}");
    assert!(!printed.contains("secret"), "{printed}");
    assert!(!printed.contains("127.0.0.1"), "{printed}");
}

#[test]
fn a_constructor_needs_no_runtime_and_reaches_nothing() {
    // Construction is a value, not an action: no runtime to be on, no command to spawn, no URL to
    // dial. This is the rule a caller relies on when it assembles its registry before the runtime
    // exists.
    let mut command = tokio::process::Command::new("purr-kit-no-such-server");
    command.arg("--stdio");
    let child = Mcp::child("spawned", command);
    let streamed = Mcp::stream("streamed", tokio::io::empty(), tokio::io::sink());
    let http = Mcp::http("dialled", "http://127.0.0.1:1/mcp");

    for (source, name) in [
        (&child, "spawned"),
        (&streamed, "streamed"),
        (&http, "dialled"),
    ] {
        assert_eq!(
            source.name(),
            name,
            "the name is the caller's, not one read out of a handshake"
        );
    }
}

#[tokio::test]
async fn an_http_source_reports_an_endpoint_that_answers_nothing() {
    // A port on loopback with nothing behind it: the constructor records the URL, and the first
    // listing is what fails, with the source's name in the message.
    let source = Mcp::http("remote", "http://127.0.0.1:1/mcp");
    let error = listing_error(&source).await;
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error}");
    assert!(error.message.contains("remote"), "{error}");
}

#[tokio::test]
async fn an_http_endpoint_lists_and_calls_over_a_real_socket() {
    let endpoint = serve(0, Server::new()).await;
    let source = Mcp::http("served", endpoint.url.clone());

    let definitions = definitions(&source).await;
    assert_eq!(
        definitions
            .iter()
            .map(|definition| definition.name.as_str())
            .collect::<Vec<_>>(),
        ["echo", "failing", "structured", "blob"],
        "the listing crossed the socket whole"
    );
    let echo = definitions
        .iter()
        .find(|definition| definition.name.as_str() == "echo")
        .unwrap();
    assert_eq!(echo.description, "Echo the text back");
    assert!(
        echo.input_schema["properties"]["text"]["type"] == "string",
        "the schema is the server's: {}",
        echo.input_schema
    );

    // A call returns the text the server sent, with the argument the model wrote.
    let tools = source.list().await.unwrap();
    let echo = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "echo")
        .unwrap();
    let caps = CapSet::new();
    let content = echo
        .execute(
            crate::tool::Binding::new(caps.view()),
            &ToolArguments::new(r#"{"text":"over the wire"}"#).unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(content, Content::text("over the wire"));

    // A result the server marked as an error arrives as one where a model reads it.
    let mut registry = Registry::new();
    registry.add_source(Arc::new(source) as Arc<dyn Source>);
    registry.refresh().await;
    let results = registry
        .call_batch(
            &[ToolCall {
                id: "call-1".to_owned(),
                name: ToolName::new("failing").unwrap(),
                arguments: ToolArguments::empty(),
            }],
            &CapSet::new().view(),
        )
        .await;
    assert!(results[0].is_error, "{:?}", results[0]);
    assert!(
        results[0].content.as_text().contains("it did not work"),
        "{:?}",
        results[0].content
    );

    endpoint.stop().await;
}

#[tokio::test]
async fn an_http_listing_reconnects_to_a_second_server_behind_the_same_address() {
    // The transport HTTP has and a pair of streams does not: the URL is the address, so a second
    // server listening on it *is* the same source, and the client opens a new session per connection.
    // A source built from streams was handed the only wire it will ever have.
    let first = serve(0, Server::new()).await;
    let port = first.port;
    let source = Mcp::http("served", first.url.clone());
    assert_eq!(definitions(&source).await.len(), 4);

    first.stop().await;

    // With nothing listening, the listing that discovers it is the one that fails: a source that
    // could not ask answers `Err`, never an empty catalogue.
    let error = listing_error(&source).await;
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error}");

    // The address comes back with a second server behind it, which lists one tool more so that an
    // answer from it is distinguishable from the first one's and from anything cached.
    let second = serve(
        port,
        Server {
            extra: true,
            ..Server::new()
        },
    )
    .await;
    assert_eq!(
        definitions(&source)
            .await
            .iter()
            .map(|definition| definition.name.as_str())
            .collect::<Vec<_>>(),
        ["echo", "failing", "structured", "blob", "second"],
        "the listing after the failure is the second server's"
    );

    second.stop().await;
}

#[tokio::test]
async fn a_reconnected_http_source_gets_a_fresh_progress_hub() {
    let first = serve(0, Server::new()).await;
    let port = first.port;
    let source = Mcp::http("served", first.url.clone());
    assert_eq!(definitions(&source).await.len(), 4);
    let before = {
        let state = source.state.lock().await;
        let (_, connection) = state.connection.as_ref().unwrap();
        connection.progress()
    };

    first.stop().await;
    let _ = listing_error(&source).await;
    let second = serve(port, Server::new()).await;
    assert_eq!(definitions(&source).await.len(), 4);
    let after = {
        let state = source.state.lock().await;
        let (_, connection) = state.connection.as_ref().unwrap();
        connection.progress()
    };
    assert!(
        !before.shares_with(&after),
        "a new connection must not reuse the previous connection's progress hub"
    );
    second.stop().await;
}

#[tokio::test]
async fn two_listings_reuse_the_one_connection() {
    // A second connection on these streams is impossible — the first consumed them — so a second
    // listing that answers proves the connection was reused rather than reopened.
    let connected = Connected::new(Server::new());
    assert_eq!(definitions(&connected.source).await.len(), 4);
    assert_eq!(definitions(&connected.source).await.len(), 4);
}

#[tokio::test]
async fn nothing_is_reached_before_the_first_listing() {
    // A command that does not exist: if construction spawned it, this would fail here, and a
    // constructor that touched the filesystem would be the one place a caller cannot check for it.
    let source = Mcp::child("ghost", {
        let mut command = tokio::process::Command::new("purr-kit-no-such-server");
        command.arg("--stdio");
        command
    });

    let error = listing_error(&source).await;
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error}");
    assert!(
        error.message.contains("ghost"),
        "the failure names the source that could not be reached: {error}"
    );
}

/// A shell server whose first process closes its wire but stays alive, so a reconnect has to drop it.
#[cfg(unix)]
const DROPPED_CHILD_SERVER: &str = r#"
marker=$1
printf 'started\n' >> "$marker"
printf '%s\n' "$$" > "$marker.new"
if [ -f "$marker.pid" ]; then
  old=$(cat "$marker.pid")
  dead=0
  i=0
  while [ "$i" -lt 40 ]; do
    if ! kill -0 "$old" 2>/dev/null; then dead=1; break; fi
    i=$((i+1))
    sleep 0.05
  done
  if [ "$dead" = "1" ]; then
    printf 'old-dead\n' >> "$marker.check"
  else
    printf 'old-alive\n' >> "$marker.check"
  fi
fi
mv "$marker.new" "$marker.pid"
while IFS= read -r line; do
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      version=$(printf '%s\n' "$line" | sed -n 's/.*"protocolVersion":"\([^"]*\).*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"%s","capabilities":{"tools":{}},"serverInfo":{"name":"dropping","version":"0"}}}\n' "$id" "$version"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo","description":"Echo","inputSchema":{"type":"object"}}]}}\n' "$id"
      if [ -n "$PURR_MCP_CLOSE_STDOUT" ]; then
        exec 1>&-
        sleep 5
        exit 0
      fi
      ;;
  esac
done
"#;

#[cfg(unix)]
#[tokio::test]
async fn a_lost_child_is_dropped_before_its_replacement_connects() {
    let marker = marker("dropped-before-reconnect");
    let pid_file = std::path::PathBuf::from(format!("{}.pid", marker.display()));
    let check_file = std::path::PathBuf::from(format!("{}.check", marker.display()));
    let _ = std::fs::remove_file(&pid_file);
    let _ = std::fs::remove_file(&check_file);
    let mut command = tokio::process::Command::new("sh");
    command
        .arg("-c")
        .arg(DROPPED_CHILD_SERVER)
        .arg("purr-kit-mcp")
        .arg(&marker)
        .env("PURR_MCP_CLOSE_STDOUT", "1");
    let source = Mcp::child("dropping", command);

    assert_eq!(definitions(&source).await.len(), 1);
    let listed = listing_eventually(&source).await;
    assert_eq!(listed.len(), 1, "the replacement answered a listing");
    assert_eq!(spawns(&marker), 2, "a second process was started");
    let check = std::fs::read_to_string(&check_file).unwrap_or_default();
    assert!(
        check.contains("old-dead") && !check.contains("old-alive"),
        "the lost child was still alive while its replacement handshook: {check:?}"
    );

    let _ = std::fs::remove_file(&marker);
    let _ = std::fs::remove_file(&pid_file);
    let _ = std::fs::remove_file(&check_file);
}

/// A server process this crate does not ship: the platform's own shell, answering three frames.
///
/// The request id and the protocol version are read out of each line rather than hard-coded, so the
/// only thing this script knows about the protocol is which method gets which answer. It is the same
/// hand-written wire the undecodable case above uses, with a process on the other end of it, which is
/// what makes `Mcp::child` testable without putting a server binary in the package.
#[cfg(unix)]
const SHELL_SERVER: &str = r#"
marker=$1
printf 'started\n' >> "$marker"
while IFS= read -r line; do
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      version=$(printf '%s\n' "$line" | sed -n 's/.*"protocolVersion":"\([^"]*\)".*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"%s","capabilities":{"tools":{}},"serverInfo":{"name":"shell","version":"0"}}}\n' "$id" "$version"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"shout","description":"Print a line","inputSchema":{"type":"object"}}]}}\n' "$id"
      if [ -n "$PURR_MCP_EXIT_AFTER_LIST" ]; then exit 0; fi
      ;;
    *'"method":"tools/call"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"from the shell"}]}}\n' "$id"
      ;;
  esac
done
"#;

/// A command that runs [`SHELL_SERVER`], noting each start in `marker`.
#[cfg(unix)]
fn shell_server(marker: &std::path::Path) -> tokio::process::Command {
    let mut command = tokio::process::Command::new("sh");
    command
        .arg("-c")
        .arg(SHELL_SERVER)
        .arg("purr-kit-mcp")
        .arg(marker);
    command
}

/// A marker path of this test's own, with any earlier run's file removed.
#[cfg(unix)]
fn marker(test: &str) -> std::path::PathBuf {
    let path =
        std::env::temp_dir().join(format!("purr-kit-mcp-{}-{test}.marker", std::process::id()));
    let _ = std::fs::remove_file(&path);
    path
}

/// How many times a server noted its own start, which is how many processes the source ran.
#[cfg(unix)]
fn spawns(marker: &std::path::Path) -> usize {
    std::fs::read_to_string(marker)
        .unwrap_or_default()
        .lines()
        .filter(|line| *line == "started")
        .count()
}

/// List until a listing answers, waiting for a source to notice that its process has gone.
///
/// A child that ended is noticed by the client's own task rather than at the instant the process
/// exits, so a listing made immediately afterwards may still be answered by the connection that is on
/// its way out. Waiting for the answering listing is what this is, and a sleep of a guessed length is
/// what it is not.
#[cfg(unix)]
async fn listing_eventually(source: &Mcp) -> Vec<Arc<dyn crate::tool::Tool>> {
    for _ in 0..200 {
        if let Ok(tools) = source.list().await
            && !tools.is_empty()
        {
            return tools;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("no listing arrived after the child ended");
}

#[cfg(unix)]
#[tokio::test]
async fn a_child_is_started_by_the_first_listing_and_not_before() {
    let marker = marker("started-by-listing");
    let source = Mcp::child("shell", shell_server(&marker));

    // Construction is a value: a command that has not been spawned has not run, so the process's own
    // note of its start is not there. A process that has just been started may not have written
    // anything yet, so the line that really catches a constructor which spawns is the count below —
    // this one records the intent and a clean start.
    assert_eq!(
        spawns(&marker),
        0,
        "the command ran before the first listing"
    );

    let definitions = definitions(&source).await;
    assert_eq!(
        definitions
            .iter()
            .map(|definition| definition.name.as_str())
            .collect::<Vec<_>>(),
        ["shout"]
    );
    assert_eq!(spawns(&marker), 1, "the first listing is what started it");

    // And the process answers a call on the pipes the transport opened.
    let tools = source.list().await.unwrap();
    let content = call(&tools[0]).await.unwrap();
    assert_eq!(content, Content::text("from the shell"));
    assert_eq!(spawns(&marker), 1, "a second listing reused the process");

    let _ = std::fs::remove_file(&marker);
}

#[cfg(unix)]
#[tokio::test]
async fn a_child_that_ends_is_started_again_by_the_next_listing() {
    let marker = marker("started-again");
    let mut command = shell_server(&marker);
    // This server answers one listing and exits, so the connection it leaves behind is a lost one.
    command.env("PURR_MCP_EXIT_AFTER_LIST", "1");
    let source = Mcp::child("shell", command);

    assert_eq!(definitions(&source).await.len(), 1);
    assert_eq!(spawns(&marker), 1);

    let listed = listing_eventually(&source).await;
    assert_eq!(listed.len(), 1, "the replacement answered a listing");
    assert_eq!(
        spawns(&marker),
        2,
        "the listing after the exit started the process again"
    );

    let _ = std::fs::remove_file(&marker);
}

#[tokio::test]
async fn a_call_through_a_lost_connection_fails_rather_than_reconnecting() {
    let mut connected = Connected::new(Server::new());
    let tools = connected.source.list().await.unwrap();
    let echo = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "echo")
        .unwrap()
        .clone();

    // The server goes away, which ends the transport under the connection that listed these tools.
    connected.server.abort();
    let _ = (&mut connected.server).await;

    // A tool is bound to the connection that listed it: a call fails rather than reconnecting, because
    // a tool may already have run and repeating one is the caller's decision.
    let error = call(&echo).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error}");
    assert_eq!(
        connected.calls.load(Ordering::SeqCst),
        0,
        "the call never reached a server, so nothing ran twice"
    );
}

#[tokio::test]
async fn a_stream_source_says_it_cannot_reconnect_instead_of_pretending() {
    let mut connected = Connected::new(Server::new());
    assert_eq!(definitions(&connected.source).await.len(), 4);
    connected.server.abort();
    let _ = (&mut connected.server).await;

    let error = listing_error(&connected.source).await;
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error}");
    assert!(
        error.message.contains("cannot be reconnected"),
        "the failure says which source it is and what it cannot do: {error}"
    );
}

#[tokio::test]
async fn a_result_that_does_not_decode_is_refused_rather_than_read_as_an_empty_result() {
    // The one case a server's own types cannot express: a block whose `type` the protocol does not
    // define. The client's decoder refuses it, and what this test holds is that the refusal reaches
    // the caller as an `Err` rather than as a result with nothing in it — "the tool returned nothing"
    // is an answer the server did not give.
    let (client, server_side) = tokio::io::duplex(1 << 16);
    let (reader, writer) = tokio::io::split(client);
    let source = Mcp::stream("hand-written", reader, writer);
    let wire = tokio::spawn(undecodable(server_side));

    let tools = source.list().await.unwrap();
    assert_eq!(tools.len(), 1, "the listing itself is an ordinary one");

    let Err(error) = call(&tools[0]).await else {
        panic!("a result that did not decode must not read as an empty answer");
    };
    assert_eq!(error.kind, ErrorKind::Unusable, "{error}");
    assert!(
        error.message.contains("hologram"),
        "the failure names the tool it was answering for: {error}"
    );
    wire.abort();
}

/// A wire that answers by hand, for the one exchange a typed server cannot produce.
///
/// The protocol version is echoed from the request rather than written here, so the only thing this
/// stub knows about the protocol is the shape of three frames.
async fn undecodable(server_side: tokio::io::DuplexStream) {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

    let (read, mut write) = tokio::io::split(server_side);
    let mut lines = tokio::io::BufReader::new(read).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let Ok(frame) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        // A notification carries no id and takes no answer.
        let (Some(id), Some(method)) = (
            frame.get("id").cloned(),
            frame.get("method").and_then(|method| method.as_str()),
        ) else {
            continue;
        };
        let result = match method {
            "initialize" => json!({
                "protocolVersion": frame["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "hand-written", "version": "0"},
            }),
            "tools/list" => json!({
                "tools": [{"name": "hologram", "description": "Answer with an unknown block", "inputSchema": {"type": "object"}}],
            }),
            _ => json!({"content": [{"type": "hologram", "data": "x"}]}),
        };
        let answer = json!({"jsonrpc": "2.0", "id": id, "result": result});
        if write
            .write_all(format!("{answer}\n").as_bytes())
            .await
            .is_err()
        {
            return;
        }
    }
}

#[test]
fn a_large_text_or_structured_failure_is_summarized_within_the_budget() {
    let text = "a".repeat(5_000);
    let summary = super::content::summary(&Content::new([Part::Text {
        text,
        citations: Vec::new(),
        transcript: None,
    }]));
    assert!(summary.len() <= 1024, "{} bytes", summary.len());
    assert!(summary.ends_with("..."), "{summary:?}");

    let multibyte = "\u{732b}".repeat(1_000);
    let summary = super::content::summary(&Content::new([Part::Text {
        text: multibyte,
        citations: Vec::new(),
        transcript: None,
    }]));
    assert!(summary.len() <= 1024, "{} bytes", summary.len());
    assert!(summary.ends_with("..."), "{summary:?}");
    assert!(
        summary.chars().all(|character| character != '\u{fffd}'),
        "the truncation kept whole UTF-8 characters: {summary:?}"
    );

    let summary = super::content::summary(&Content::new([Part::Data {
        media_type: Some("application/json".to_owned()),
        value: json!({"blob": "x".repeat(5_000)}),
    }]));
    assert!(summary.len() <= 1024, "{} bytes", summary.len());
    assert!(summary.ends_with("..."), "{summary:?}");
    assert!(summary.contains("blob"), "{summary:?}");
}

#[tokio::test]
async fn an_inlined_payload_arrives_as_the_bytes_it_encoded() {
    let inline = MediaSource::Inline {
        media_type: "image/png".to_owned(),
        bytes: b"hello".to_vec(),
    };
    let parts = super::content::parts(&CallToolResult::success(vec![
        ContentBlock::image("aGVsbG8=", "image/png"),
        ContentBlock::audio("aGVsbG8=", "image/png"),
    ]))
    .unwrap();
    assert_eq!(
        parts.0,
        vec![
            Part::Image {
                source: inline.clone(),
            },
            Part::Audio {
                source: inline,
                format: None,
                duration_millis: None,
                subtitles: None,
            },
        ],
        "a block's media type is its own, and a format or a duration nobody measured stays absent"
    );
}

#[tokio::test]
async fn a_text_resource_arrives_as_its_text_and_a_link_as_its_uri() {
    let text = super::content::parts(&CallToolResult::success(vec![ContentBlock::embedded_text(
        "file:///tmp/notes.txt",
        "the notes",
    )]))
    .unwrap();
    assert_eq!(
        text.0,
        vec![Part::Text {
            text: "the notes".to_owned(),
            citations: Vec::new(),
            transcript: None,
        }]
    );

    let link = super::content::parts(&CallToolResult::success(vec![ContentBlock::ResourceLink(
        Resource::new("https://example.invalid/notes.txt", "notes.txt"),
    )]))
    .unwrap();
    assert_eq!(
        link.0,
        vec![Part::File {
            source: MediaSource::Url {
                media_type: "application/octet-stream".to_owned(),
                url: "https://example.invalid/notes.txt".to_owned(),
            },
            name: Some("notes.txt".to_owned()),
        }]
    );

    // A link that names its media type keeps it; only a missing one falls back to octets.
    let typed = super::content::parts(&CallToolResult::success(vec![ContentBlock::ResourceLink(
        Resource::new("https://example.invalid/report.pdf", "report.pdf")
            .with_mime_type("application/pdf"),
    )]))
    .unwrap();
    assert_eq!(typed.0[0].kind(), PartKind::File);
    match &typed.0[0] {
        Part::File {
            source: MediaSource::Url { media_type, .. },
            ..
        } => assert_eq!(media_type, "application/pdf"),
        other => panic!("{other:?}"),
    }
}

/// A blob resource block the server sent.
fn blob(uri: &str, mime_type: Option<&str>, encoded: &str) -> ContentBlock {
    ContentBlock::resource(ResourceContents::BlobResourceContents {
        uri: uri.to_owned(),
        mime_type: mime_type.map(str::to_owned),
        blob: encoded.to_owned(),
        meta: None,
    })
}

#[test]
fn a_concrete_media_blob_becomes_its_media_part_without_its_uri() {
    let content = super::content::parts(&CallToolResult::success(vec![
        blob("file:///tmp/picture.png", Some("image/png"), "aGVsbG8="),
        blob("file:///tmp/sound.mp3", Some("audio/mpeg"), "aGVsbG8="),
        blob("file:///tmp/movie.mp4", Some("video/mp4"), "aGVsbG8="),
    ]))
    .unwrap();
    let inline = |media_type: &str| MediaSource::Inline {
        media_type: media_type.to_owned(),
        bytes: b"hello".to_vec(),
    };
    assert_eq!(
        content.0,
        vec![
            Part::Image {
                source: inline("image/png"),
            },
            Part::Audio {
                source: inline("audio/mpeg"),
                format: None,
                duration_millis: None,
                subtitles: None,
            },
            Part::Video {
                source: inline("video/mp4"),
            },
        ],
        "a concrete image, audio or video blob is its media part, with no format or duration guessed"
    );
    let serialized = serde_json::to_string(&content).unwrap();
    assert!(
        !serialized.contains("file:///tmp/"),
        "a media part keeps no resource URI: {serialized}"
    );
}

#[test]
fn blob_media_type_is_classified_by_its_essence_and_keeps_the_original_spelling() {
    let content = super::content::parts(&CallToolResult::success(vec![
        blob(
            "file:///tmp/a",
            Some("IMAGE/PNG; charset=utf-8"),
            "aGVsbG8=",
        ),
        blob(
            "file:///tmp/b",
            Some(" Audio/MPEG ; codecs=mp3"),
            "aGVsbG8=",
        ),
        blob("file:///tmp/c", Some("video/MP4;codecs=avc1"), "aGVsbG8="),
    ]))
    .unwrap();
    let mapped: Vec<(&str, &str)> = content
        .0
        .iter()
        .map(|part| match part {
            Part::Image { source } => ("image", source.media_type()),
            Part::Audio { source, .. } => ("audio", source.media_type()),
            Part::Video { source } => ("video", source.media_type()),
            other => panic!("unexpected part: {other:?}"),
        })
        .collect();
    assert_eq!(
        mapped,
        [
            ("image", "IMAGE/PNG; charset=utf-8"),
            ("audio", " Audio/MPEG ; codecs=mp3"),
            ("video", "video/MP4;codecs=avc1"),
        ],
        "classification reads the trimmed, lowercased essence while the source keeps the server's text"
    );
}

#[test]
fn non_media_and_non_concrete_blob_types_stay_files_named_by_their_uri() {
    let cases = [
        "application/pdf",
        "text/plain",
        "image/*",
        "image/",
        "image/png/extra",
        "application/x-custom",
    ];
    for (index, mime_type) in cases.into_iter().enumerate() {
        let uri = format!("file:///tmp/{index}");
        let content = super::content::parts(&CallToolResult::success(vec![blob(
            &uri,
            Some(mime_type),
            "aGVsbG8=",
        )]))
        .unwrap();
        assert_eq!(
            content.0,
            vec![Part::File {
                source: MediaSource::Inline {
                    media_type: mime_type.to_owned(),
                    bytes: b"hello".to_vec(),
                },
                name: Some(uri.clone()),
            }],
            "{mime_type} names no concrete media kind, so the blob stays a file"
        );
    }

    let content = super::content::parts(&CallToolResult::success(vec![blob(
        "file:///tmp/missing",
        None,
        "aGVsbG8=",
    )]))
    .unwrap();
    assert_eq!(
        content.0,
        vec![Part::File {
            source: MediaSource::Inline {
                media_type: "application/octet-stream".to_owned(),
                bytes: b"hello".to_vec(),
            },
            name: Some("file:///tmp/missing".to_owned()),
        }],
        "a missing media type is still application/octet-stream and keeps its URI as the name"
    );
}

#[test]
fn an_invalid_base64_blob_is_unusable_regardless_of_its_media_type() {
    for mime_type in [Some("image/png"), Some("application/pdf"), None] {
        let error = super::content::parts(&CallToolResult::success(vec![blob(
            "file:///tmp/bad",
            mime_type,
            "not base64!",
        )]))
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{mime_type:?}: {error}");
        assert_eq!(
            error.field.as_deref(),
            Some("content"),
            "{mime_type:?}: {error}"
        );
        assert!(error.message.contains("resource"), "{mime_type:?}: {error}");
    }
}

#[test]
fn mixed_blocks_keep_their_order_while_only_resource_blobs_are_classified_by_type() {
    let mut result = CallToolResult::success(vec![
        ContentBlock::text("before"),
        blob("file:///tmp/picture.png", Some("image/png"), "aGVsbG8="),
        blob(
            "file:///tmp/report.pdf",
            Some("application/pdf"),
            "aGVsbG8=",
        ),
        ContentBlock::embedded_text("file:///tmp/notes.txt", "the notes"),
        ContentBlock::ResourceLink(
            Resource::new("https://example.invalid/file.txt", "file.txt")
                .with_mime_type("text/plain"),
        ),
        ContentBlock::image("aGVsbG8=", "image/png"),
        ContentBlock::audio("aGVsbG8=", "audio/mpeg"),
        blob("file:///tmp/sound.mp3", Some("audio/mpeg"), "aGVsbG8="),
    ]);
    result.structured_content = Some(json!({"answer": 42}));

    let content = super::content::parts(&result).unwrap();
    let kinds: Vec<PartKind> = content.0.iter().map(Part::kind).collect();
    assert_eq!(
        kinds,
        [
            PartKind::Text,
            PartKind::Image,
            PartKind::File,
            PartKind::Text,
            PartKind::File,
            PartKind::Image,
            PartKind::Audio,
            PartKind::Audio,
            PartKind::Data,
        ],
        "every block is mapped in the order the server wrote it"
    );
    let inline = |media_type: &str| MediaSource::Inline {
        media_type: media_type.to_owned(),
        bytes: b"hello".to_vec(),
    };
    assert_eq!(
        content.0[2],
        Part::File {
            source: inline("application/pdf"),
            name: Some("file:///tmp/report.pdf".to_owned()),
        }
    );
    assert_eq!(
        content.0[3],
        Part::Text {
            text: "the notes".to_owned(),
            citations: Vec::new(),
            transcript: None,
        }
    );
    assert_eq!(
        content.0[4],
        Part::File {
            source: MediaSource::Url {
                media_type: "text/plain".to_owned(),
                url: "https://example.invalid/file.txt".to_owned(),
            },
            name: Some("file.txt".to_owned()),
        }
    );
    assert_eq!(
        content.0[5],
        Part::Image {
            source: inline("image/png"),
        }
    );
    assert_eq!(
        content.0[6],
        Part::Audio {
            source: inline("audio/mpeg"),
            format: None,
            duration_millis: None,
            subtitles: None,
        }
    );
    assert_eq!(
        content.0[8],
        Part::Data {
            media_type: Some("application/json".to_owned()),
            value: json!({"answer": 42}),
        },
        "structured content is appended after the blocks"
    );
}

#[tokio::test]
async fn a_hung_handshake_times_out_and_the_stream_pair_is_not_retried() {
    let (client, _server_side) = tokio::io::duplex(4096);
    let (reader, writer) = tokio::io::split(client);
    let source = Mcp::stream("hanging", reader, writer)
        .with_connect_timeout(Duration::from_millis(50))
        .with_request_timeout(Duration::from_secs(1));

    let started = std::time::Instant::now();
    let error = listing_error(&source).await;
    assert_eq!(error.kind, ErrorKind::Timeout, "{error:?}");
    assert!(error.message.contains("hanging"), "{error:?}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "the handshake wait was bounded"
    );

    let started = std::time::Instant::now();
    let error = listing_error(&source).await;
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error:?}");
    assert!(error.message.contains("hanging"), "{error:?}");
    assert!(
        error.message.contains("cannot be reconnected"),
        "the consumed pair is not offered for a retry: {error:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "the consumed stream pair did not start a second handshake"
    );
}

#[tokio::test]
async fn a_second_listing_is_not_blocked_forever_behind_a_hung_handshake() {
    let (client, _server_side) = tokio::io::duplex(4096);
    let (reader, writer) = tokio::io::split(client);
    let source = Mcp::stream("hanging", reader, writer)
        .with_connect_timeout(Duration::from_millis(50))
        .with_request_timeout(Duration::from_secs(1));

    let started = std::time::Instant::now();
    let (first, second) = tokio::join!(source.list(), source.list());
    let errors = [
        match first {
            Ok(_) => panic!("the first listing answered a hung handshake"),
            Err(error) => error,
        },
        match second {
            Ok(_) => panic!("the second listing answered a hung handshake"),
            Err(error) => error,
        },
    ];
    assert!(
        errors.iter().any(|error| error.kind == ErrorKind::Timeout),
        "the first listing hit the hung handshake: {errors:?}"
    );
    for error in errors {
        assert!(
            matches!(error.kind, ErrorKind::Timeout | ErrorKind::Unavailable),
            "a waiting listing failed with an unrelated error: {error:?}"
        );
    }
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "a second listing waited too long behind the first"
    );
}

#[tokio::test]
async fn a_cancelled_handshake_consumes_the_streams_and_a_later_listing_refuses_to_reuse_them() {
    let (client, server_side) = tokio::io::duplex(1 << 16);
    let (reader, writer) = tokio::io::split(client);
    let wire = tokio::spawn(async move {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

        let (read, mut write) = tokio::io::split(server_side);
        let mut lines = tokio::io::BufReader::new(read).lines();
        if let Ok(Some(_line)) = lines.next_line().await {
            // Half an initialize answer: a restored stream would read this partial frame before
            // the next handshake's bytes and mis-frame both.
            let _ = write
                .write_all(br#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersi"#)
                .await;
            let _ = write.flush().await;
        }
        std::future::pending::<()>().await;
    });
    let source = Mcp::stream("consumed", reader, writer)
        .with_connect_timeout(Duration::from_millis(100))
        .with_request_timeout(Duration::from_secs(1));

    let error = listing_error(&source).await;
    assert_eq!(error.kind, ErrorKind::Timeout, "{error:?}");

    let started = std::time::Instant::now();
    let error = listing_error(&source).await;
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error:?}");
    assert!(
        error.message.contains("consumed") && error.message.contains("cannot be reconnected"),
        "the failure says the pair was consumed and cannot be reused: {error:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "the second listing attempted another handshake over the consumed streams"
    );
    wire.abort();
}

#[tokio::test]
async fn a_listing_that_never_answers_times_out() {
    let mut connected = Connected::new(Server {
        list_delay: Some(Duration::from_secs(5)),
        ..Server::new()
    })
    .with_timeouts(Duration::from_secs(1), Duration::from_millis(50));

    let started = std::time::Instant::now();
    let error = listing_error(&connected.source).await;
    assert_eq!(error.kind, ErrorKind::Timeout, "{error:?}");
    assert!(error.message.contains("in-process"), "{error:?}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "the listing was not bounded"
    );
    connected.server.abort();
    let _ = (&mut connected.server).await;
}

#[tokio::test]
async fn a_call_that_never_answers_times_out() {
    let mut connected = Connected::new(Server {
        call_delay: Some(Duration::from_secs(5)),
        ..Server::new()
    })
    .with_timeouts(Duration::from_secs(1), Duration::from_millis(50));
    let tools = connected.source.list().await.unwrap();
    let echo = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "echo")
        .unwrap();

    let error = call(echo).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Timeout, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("tool"));
    assert!(error.message.contains("echo"), "{error:?}");
    connected.server.abort();
    let _ = (&mut connected.server).await;
}

#[cfg(unix)]
#[tokio::test]
async fn a_hung_child_is_killed_when_the_handshake_times_out() {
    let pid_file = marker("hung-child");
    let script = r#"printf '%s\n' "$$" > "$1"
i=0
while [ "$i" -lt 200 ]; do
  sleep 0.05
  i=$((i+1))
done
"#;
    let mut command = tokio::process::Command::new("sh");
    command
        .arg("-c")
        .arg(script)
        .arg("purr-kit-mcp")
        .arg(&pid_file);
    let source = Mcp::child("hung", command)
        .with_connect_timeout(Duration::from_millis(200))
        .with_request_timeout(Duration::from_secs(1));

    let error = listing_error(&source).await;
    assert_eq!(error.kind, ErrorKind::Timeout, "{error:?}");

    let mut pid = String::new();
    for _ in 0..100 {
        if let Ok(text) = std::fs::read_to_string(&pid_file) {
            let trimmed = text.trim().to_owned();
            if !trimmed.is_empty() {
                pid = trimmed;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!pid.is_empty(), "the child did not record its pid");
    let mut alive = true;
    for _ in 0..200 {
        let status = tokio::process::Command::new("sh")
            .arg("-c")
            .arg(format!("kill -0 {pid} 2>/dev/null"))
            .status()
            .await
            .unwrap();
        if !status.success() {
            alive = false;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        !alive,
        "the child process {pid} survived the cancelled handshake"
    );
    let _ = std::fs::remove_file(&pid_file);
}

#[tokio::test]
async fn every_listing_asks_the_server_and_failure_is_not_a_stale_cache() {
    let server = Server {
        cache_hint: true,
        ..Server::new()
    };
    let mut connected = Connected::new(server);
    assert_eq!(definitions(&connected.source).await.len(), 4);
    assert_eq!(connected.listings.load(Ordering::SeqCst), 1);
    assert_eq!(definitions(&connected.source).await.len(), 4);
    assert_eq!(
        connected.listings.load(Ordering::SeqCst),
        2,
        "a cached response must not hide the second request"
    );

    connected.server.abort();
    let _ = (&mut connected.server).await;
    let error = listing_error(&connected.source).await;
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error:?}");
}

#[tokio::test]
async fn an_http_failure_never_leaks_a_url_token() {
    const SECRET: &str = "sk-test-URL-SECRET";
    let source = Mcp::http(
        "remote",
        format!("http://user:{SECRET}@127.0.0.1:1/mcp?token={SECRET}"),
    );
    let error = listing_error(&source).await;
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error:?}");
    assert!(!error.message.contains(SECRET), "{error:?}");
    assert!(!error.message.contains("http://"), "{error:?}");
    assert!(error.message.contains("remote"), "{error:?}");
}

#[tokio::test]
async fn a_call_failure_never_leaks_a_url_token() {
    const SECRET: &str = "sk-test-CALL-URL-SECRET";
    let endpoint = serve(0, Server::new()).await;
    let source = Mcp::http("served", format!("{}?token={SECRET}", endpoint.url));
    let tools = source.list().await.unwrap();
    let echo = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "echo")
        .unwrap();
    endpoint.stop().await;
    let error = call(echo).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error:?}");
    assert!(!error.message.contains(SECRET), "{error:?}");
    assert!(!error.message.contains("http://"), "{error:?}");
}

#[tokio::test]
async fn an_http_auth_refusal_is_denied_with_or_without_a_challenge() {
    const SECRET: &str = "sk-test-AUTH-SECRET";
    for mode in [
        GateMode::Unauthorized { challenge: true },
        GateMode::Forbidden { challenge: true },
        GateMode::Unauthorized { challenge: false },
        GateMode::Forbidden { challenge: false },
    ] {
        let gate = Gate::new(mode);
        let endpoint = serve_gated(0, Server::new(), gate).await;
        let source = Mcp::http("served", format!("{}?token={SECRET}", endpoint.url));
        let error = listing_error(&source).await;
        assert_eq!(error.kind, ErrorKind::Denied, "{mode:?}: {error:?}");
        assert!(!error.message.contains(SECRET), "{error:?}");
        assert!(error.message.contains("served"), "{error:?}");
        endpoint.stop().await;
    }
}

#[tokio::test]
async fn a_caller_owned_http_client_carries_authentication_without_leaking_it() {
    const SECRET: &str = "sk-test-CUSTOM-CLIENT-SECRET";
    let endpoint = serve_gated(0, Server::new(), Gate::new(GateMode::RequireBearer(SECRET))).await;

    let refused = Mcp::http("default-client", endpoint.url.clone());
    assert_eq!(listing_error(&refused).await.kind, ErrorKind::Denied);

    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::AUTHORIZATION,
        reqwest::header::HeaderValue::from_str(&format!("Bearer {SECRET}")).unwrap(),
    );
    let client = reqwest::Client::builder()
        .default_headers(headers)
        .build()
        .unwrap();
    let source = Mcp::http_with_client("authenticated", endpoint.url.clone(), client);
    assert!(!format!("{source:?}").contains(SECRET));

    let tools = source.list().await.unwrap();
    let echo = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "echo")
        .unwrap();
    assert_eq!(
        call_with(echo, r#"{"text":"client"}"#).await.unwrap(),
        Content::text("client")
    );
    endpoint.stop().await;
}

#[tokio::test]
async fn a_call_after_authorization_is_refused_with_denied_and_never_replayed() {
    const SECRET: &str = "sk-test-CALL-SECRET";
    for mode in [
        GateMode::Unauthorized { challenge: true },
        GateMode::Forbidden { challenge: true },
        GateMode::Unauthorized { challenge: false },
        GateMode::Forbidden { challenge: false },
    ] {
        let gate = Gate::new(GateMode::Pass);
        let server = Server::new();
        let calls = Arc::clone(&server.calls);
        let endpoint = serve_gated(0, server, gate.clone()).await;
        let source = Mcp::http("served", format!("{}?token={SECRET}", endpoint.url));
        let tools = source.list().await.unwrap();
        let echo = tools
            .iter()
            .find(|tool| tool.definition().name.as_str() == "echo")
            .unwrap();
        gate.set(mode);
        let error = call(echo).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Denied, "{mode:?}: {error:?}");
        assert!(!error.message.contains(SECRET), "{error:?}");
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "the refused call was replayed"
        );
        endpoint.stop().await;
    }
}

#[tokio::test]
async fn a_session_expiry_is_reported_without_replay_and_the_next_refresh_reconnects() {
    let gate = Gate::new(GateMode::Pass);
    let server = Server::new();
    let calls = Arc::clone(&server.calls);
    let endpoint = serve_gated(0, server, gate.clone()).await;
    let source = Mcp::http("served", endpoint.url.clone());
    let tools = source.list().await.unwrap();
    assert_eq!(endpoint.sessions.load(Ordering::SeqCst), 1);
    let echo = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "echo")
        .unwrap();

    gate.set(GateMode::NotFound);
    let error = call(echo).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error:?}");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "the expired call was replayed"
    );
    assert_eq!(
        endpoint.sessions.load(Ordering::SeqCst),
        1,
        "a tool call must not trigger an automatic handshake"
    );

    let error = listing_error(&source).await;
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error:?}");
    assert_eq!(
        endpoint.sessions.load(Ordering::SeqCst),
        1,
        "a listing must not trigger an automatic handshake"
    );

    gate.set(GateMode::Pass);
    let tools = source.list().await.unwrap();
    assert_eq!(tools.len(), 4);
    assert_eq!(
        endpoint.sessions.load(Ordering::SeqCst),
        2,
        "the refresh after expiry reconnected"
    );
    endpoint.stop().await;
}

#[tokio::test]
async fn a_progress_burst_beyond_the_channel_capacity_is_delivered_without_blocking_the_response() {
    let connected = Connected::new(Server {
        progress_burst: 64,
        ..Server::new()
    });
    let mut registry = Registry::new();
    registry.add_source(Arc::new(connected.source) as Arc<dyn Source>);
    registry.refresh().await;
    let recorder = Recorder::default();
    let echo = ToolName::new("echo").unwrap();
    let arguments = ToolArguments::new(r#"{"text":"burst"}"#).unwrap();
    let started = std::time::Instant::now();
    let content = registry
        .call_with_progress(&echo, &CapSet::new().view(), &arguments, &recorder)
        .await
        .unwrap();
    assert_eq!(content, Content::text("burst"));
    assert!(started.elapsed() < Duration::from_secs(2));
    let events = recorder.events();
    assert_eq!(events.len(), 64, "every burst notification becomes a part");
    let values: Vec<serde_json::Value> = events
        .into_iter()
        .map(|event| match event.part {
            Part::Data { value, .. } => value,
            other => panic!("unexpected part: {other:?}"),
        })
        .collect();
    let expected: Vec<serde_json::Value> = (1..=64)
        .map(|step| json!({"progress": step as f64}))
        .collect();
    assert_eq!(values, expected, "burst notifications arrive in order");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_multi_thread_progress_burst_loses_no_notification() {
    let connected = Connected::new(Server {
        progress_burst: 128,
        ..Server::new()
    });
    let mut registry = Registry::new();
    registry.add_source(Arc::new(connected.source) as Arc<dyn Source>);
    registry.refresh().await;
    let recorder = Recorder::default();
    let echo = ToolName::new("echo").unwrap();
    let arguments = ToolArguments::new(r#"{"text":"burst"}"#).unwrap();
    let content = registry
        .call_with_progress(&echo, &CapSet::new().view(), &arguments, &recorder)
        .await
        .unwrap();
    assert_eq!(content, Content::text("burst"));
    let events = recorder.events();
    assert_eq!(events.len(), 128, "every burst notification becomes a part");
    let mut steps: Vec<u64> = events
        .into_iter()
        .map(|event| match event.part {
            Part::Data { value, .. } => value["progress"].as_f64().unwrap() as u64,
            other => panic!("unexpected part: {other:?}"),
        })
        .collect();
    steps.sort_unstable();
    assert_eq!(
        steps,
        (1..=128).collect::<Vec<_>>(),
        "every burst notification is delivered once"
    );
}
