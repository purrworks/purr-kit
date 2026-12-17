//! What telemetry is allowed to say, and the one thing it may never say.
//!
//! These are claims about the crate rather than about one function, which is why they are here rather
//! than in a `#[cfg(test)]` module: the catalogue spans six modules, and a test inside one of them
//! could only ever check its own quarter. Two of the four are the ones that matter — a secret must not
//! reach an event, and `error!` must not exist — because those are the two rules whose breach is
//! invisible until it is in somebody's log aggregator.
//!
//! The subscriber below is written by hand rather than taken from `tracing-subscriber`: what the
//! catalogue needs is a name and its fields, which is four methods, and a dev-dependency that spawns a
//! formatter for it would be a second dependency graph in a crate whose whole claim is an empty core.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

/// Everything one test heard, in the order it arrived.
#[derive(Clone, Default)]
struct Capture {
    lines: Arc<Mutex<Vec<String>>>,
    spans: Arc<AtomicU64>,
}

impl Capture {
    fn lines(&self) -> Vec<String> {
        self.lines.lock().unwrap().clone()
    }

    fn says(&self, name: &str) -> bool {
        self.lines().iter().any(|line| line.contains(name))
    }

    fn push(&self, line: String) {
        self.lines.lock().unwrap().push(line);
    }
}

/// The fields of one event or span, rendered as `name=value`.
#[derive(Default)]
struct Fields {
    seen: Vec<String>,
}

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.seen.push(format!("{}={:?}", field.name(), value));
    }
}

impl Subscriber for Capture {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let mut fields = Fields::default();
        span.record(&mut fields);
        self.push(format!(
            "span {} {}",
            span.metadata().name(),
            fields.seen.join(" ")
        ));
        // A span id has to be unique for the subscriber to be usable at all, and nothing here cares
        // which number a span got.
        Id::from_u64(self.spans.fetch_add(1, Ordering::SeqCst) + 1)
    }

    fn record(&self, _: &Id, _: &Record<'_>) {}

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut fields = Fields::default();
        event.record(&mut fields);
        self.push(format!(
            "event {} {}",
            event.metadata().name(),
            fields.seen.join(" ")
        ));
    }

    fn enter(&self, _: &Id) {}

    fn exit(&self, _: &Id) {}
}

/// One command line both platforms have, so the sandbox test names no Unix program.
///
/// The same rule `sandbox/host/local/tests.rs` keeps with its own `shell`: `sh -c` where there is one,
/// `cmd /C` where the crate ships to Windows too, and a script built from what both shells accept —
/// `echo` is the whole of it here. A hardcoded `/bin/sh` compiles on Windows, runs there, and fails with
/// `NotFound` before the session exists, which is a test about the platform rather than about a secret.
#[cfg(feature = "sandbox-local")]
fn shell(script: &str) -> Vec<String> {
    if cfg!(unix) {
        vec!["sh".to_owned(), "-c".to_owned(), script.to_owned()]
    } else {
        vec!["cmd".to_owned(), "/C".to_owned(), script.to_owned()]
    }
}

/// A tool that answers with a fixed line, so a registry has something to call.
struct Echo;

#[async_trait::async_trait]
impl purr_kit::tool::Tool for Echo {
    fn definition(&self) -> purr_kit::ToolDefinition {
        purr_kit::ToolDefinition {
            name: purr_kit::ToolName::new("echo").unwrap(),
            description: "says what it was given".to_owned(),
            input_schema: serde_json::json!({"type": "object"}),
        }
    }

    async fn execute(
        &self,
        _binding: purr_kit::tool::Binding<'_>,
        _arguments: &purr_kit::ToolArguments,
    ) -> purr_kit::Result<purr_kit::Content> {
        Ok(purr_kit::Content::text("ok"))
    }
}

#[tokio::test]
async fn the_tool_path_reports_what_no_return_value_carries() {
    // `Refresh` says which names changed and `ToolResult` says what a tool answered. Neither says how
    // long a refresh took, how long one source took to answer, or how long a call ran — which is the
    // whole reason these three exist.
    let capture = Capture::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let mut registry = purr_kit::tool::Registry::new();
    registry.add_source(Arc::new(purr_kit::tool::Static::new(
        "fixture",
        [Arc::new(Echo) as Arc<dyn purr_kit::tool::Tool>],
    )));
    registry.refresh().await;

    let capabilities = purr_kit::tool::CapSet::new();
    let name = purr_kit::ToolName::new("echo").unwrap();
    let arguments = purr_kit::ToolArguments::new("{}").unwrap();
    registry
        .call(&name, &capabilities.view(), &arguments)
        .await
        .unwrap();

    for expected in ["tools.refresh", "tools.source.listed", "tool.call"] {
        assert!(
            capture.says(expected),
            "{expected} never fired; heard {:?}",
            capture.lines()
        );
    }
    assert!(
        capture.lines().iter().any(|line| line.contains("millis=")),
        "a duration is the fact no return value carries, and none was recorded: {:?}",
        capture.lines()
    );
}

#[tokio::test]
async fn a_secret_in_an_argument_never_reaches_an_event() {
    // The gatekeeper, on the path this crate controls end to end: a tool's arguments are the model's
    // text, and a log line holding one is a log line holding a credential the model was handed.
    const SECRET: &str = "sk-test-DEADBEEF";
    let capture = Capture::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let mut registry = purr_kit::tool::Registry::new();
    registry.register(Arc::new(Echo));
    let capabilities = purr_kit::tool::CapSet::new();
    let name = purr_kit::ToolName::new("echo").unwrap();
    let arguments =
        purr_kit::ToolArguments::new(&format!(r#"{{"authorization":"Bearer {SECRET}"}}"#)).unwrap();
    registry
        .call(&name, &capabilities.view(), &arguments)
        .await
        .unwrap();

    assert!(
        !capture.lines().is_empty(),
        "the capture is empty, so this test would pass on nothing"
    );
    for line in capture.lines() {
        assert!(!line.contains(SECRET), "a secret reached an event: {line}");
    }
}

#[cfg(feature = "sandbox-local")]
#[tokio::test]
async fn a_secret_in_a_sessions_environment_or_argv_never_reaches_an_event() {
    // The other half of the gatekeeper, on the path whose two most sensitive values are the ones a
    // session is built from: the environment it is given and the command line it runs.
    use std::collections::BTreeMap;
    use std::time::Duration;

    use purr_kit::sandbox::{Backend, Confine, EnvPolicy, ExecOptions, Resources, SessionSpec};

    const SECRET: &str = "sk-test-DEADBEEF";
    let capture = Capture::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let confine = Confine {
        env: EnvPolicy {
            allow: Vec::new(),
            inject: BTreeMap::from([("LEASE_TOKEN".to_owned(), SECRET.to_owned())]),
        },
        ..Confine::default()
    };
    let host = purr_kit::sandbox::host::local::Local::new();
    let manager = host.open(&confine).await.unwrap();
    // The secret is in the script, and the script is one argv element on both platforms, so the
    // spec's own command line is what carries it — and `echo` puts it in the session's output as well,
    // which an event that logged either would fail on.
    let spec = SessionSpec {
        id: "secret-bearing".to_owned(),
        argv: shell(&format!("echo {SECRET}")),
        options: ExecOptions {
            resources: Resources::default(),
            ..ExecOptions::default()
        },
        ..SessionSpec::default()
    };
    let session = manager.start(spec).await.unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(5), session.wait()).await;

    assert!(
        capture.says("sandbox.session.started"),
        "the sandbox path emitted nothing: {:?}",
        capture.lines()
    );
    for line in capture.lines() {
        assert!(
            !line.contains(SECRET),
            "a session's secret reached an event: {line}"
        );
    }
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn a_credential_in_a_request_header_never_reaches_an_event() {
    // The path with the most to lose: the driver sends `Authorization: Bearer …` on every call, and an
    // event that dumped the request — headers, body, or a `Debug` of either — would publish it.
    use std::io::{Read, Write};
    use std::net::TcpListener;

    use purr_kit::inference::driver::openai::{Auth, Config, Driver, Endpoint, Extra};

    const SECRET: &str = "sk-test-DEADBEEF";
    let capture = Capture::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    // A loopback host that answers one call with the smallest usable body, so what is logged is a real
    // request with a real header on it.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = [0u8; 8192];
        let mut seen = Vec::new();
        stream
            .set_read_timeout(Some(std::time::Duration::from_millis(500)))
            .unwrap();
        // Read until the request heads and body are both in: the driver sends a JSON body, and the
        // response may be written before it is all read.
        while let Ok(read) = stream.read(&mut request) {
            if read == 0 {
                break;
            }
            seen.extend_from_slice(&request[..read]);
            if seen.windows(4).any(|window| window == b"\r\n\r\n") {
                break;
            }
        }
        let body = r#"{"id":"resp-1","object":"response","created_at":0,"model":"gpt-5",
            "status":"completed","output":[{"type":"message","role":"assistant",
            "content":[{"type":"output_text","text":"hi"}]}],"usage":{"input_tokens":1,
            "output_tokens":1,"total_tokens":2}}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nrequest-id: req-1\r\n\
             content-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
        String::from_utf8_lossy(&seen).into_owned()
    });

    let mut config = Config::new(Auth::Bearer(SECRET.to_owned()), Extra::default());
    config.endpoint = Endpoint::Compatible {
        base_url: format!("http://{address}"),
        api_version: None,
    };
    let driver = Driver::new(config).unwrap();
    let model = purr_kit::ModelRef::new("openai/gpt-5").unwrap();
    let request = purr_kit::inference::ModelRequest {
        messages: vec![purr_kit::Message::user("hi")].into(),
        ..purr_kit::inference::ModelRequest::default()
    };
    let _ = driver.provider().generate(&model, request).await;

    let heads = server.join().unwrap();
    assert!(
        heads.contains(SECRET),
        "the credential never reached the host, so this test proves nothing"
    );
    assert!(
        capture.says("driver.request"),
        "the request span never fired: {:?}",
        capture.lines()
    );
    for line in capture.lines() {
        assert!(
            !line.contains(SECRET),
            "the credential reached an event: {line}"
        );
    }
}

#[cfg(feature = "skill-directory")]
#[test]
fn the_catalogue_path_reports_its_duration_and_not_the_counts_it_returns() {
    let capture = Capture::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let root =
        std::env::temp_dir().join(format!("purr-kit-telemetry-skills-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("echo")).unwrap();
    std::fs::write(
        root.join("echo/SKILL.md"),
        "---\nname: echo\ndescription: Say what it was given\n---\n\nBody.\n",
    )
    .unwrap();
    let directory = purr_kit::skill::index::Directory::open(&root);
    let _ = std::fs::remove_dir_all(&root);
    let directory = directory.unwrap();
    assert!(!directory.skills().is_empty());

    let lines = capture.lines();
    let opened = lines
        .iter()
        .find(|line| line.contains("skills.opened"))
        .unwrap_or_else(|| panic!("skills.opened never fired; heard {lines:?}"));
    assert!(opened.contains("millis="), "{opened}");
    assert!(
        !opened.contains("skills=") && !opened.contains("warnings="),
        "the counts are returned on Directory, so logging them repeats a returned fact: {opened}"
    );
}
