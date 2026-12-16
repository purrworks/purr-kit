//! What a real bubblewrap boundary does, not what its argv says.
//!
//! The unit tests beside the module assert the command line; these run it. That distinction is the
//! point: a mount list that reads correctly and a namespace that is not denied look the same until a
//! process runs inside. Each test skips with a printed reason when the external binary it needs is
//! genuinely absent, so the suite still runs on a machine without bubblewrap — but the run that
//! counts is the one where `bwrap` is found.

#![cfg(target_os = "linux")]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use purr_kit::sandbox::host::bwrap::Bwrap;
use purr_kit::sandbox::{
    Confine, Files, NetMode, NetPolicy, Sandbox, SessionManager, SessionOutput, SessionSpec,
    SessionStream,
};

/// The binaries the bwrap host is a front end for, on this machine.
fn find_program(name: &str) -> Option<PathBuf> {
    let from_path = std::env::var_os("PATH").and_then(|path| {
        std::env::split_paths(&path)
            .map(|dir| dir.join(name))
            .find(|candidate| candidate.is_file())
    });
    let known = [
        "/usr/bin",
        "/bin",
        "/usr/local/bin",
        "/run/current-system/sw/bin",
    ]
    .into_iter()
    .map(|dir| Path::new(dir).join(name))
    .find(|candidate| candidate.is_file());
    from_path
        .or(known)
        .and_then(|found| found.canonicalize().ok())
}

/// Skip a test only when the binary is not there, and say which one.
fn skip(name: &str) -> Option<PathBuf> {
    let found = find_program(name);
    if found.is_none() {
        // A skipped test is a pass, and the gate must not report one it did not run: CI installs the
        // tools these tests drive and sets this variable, so a missing one there is a failure rather
        // than a green line nobody reads.
        assert!(
            std::env::var_os("PURR_KIT_REQUIRE_TOOLS").is_none(),
            "`{name}` is not on PATH and PURR_KIT_REQUIRE_TOOLS is set: this test has to run here"
        );
        println!("skipping: `{name}` was not found on PATH, so this test cannot run");
    }
    found
}

fn text(output: &SessionOutput, stream: SessionStream) -> String {
    let bytes: Vec<u8> = output
        .chunks
        .iter()
        .filter(|chunk| chunk.stream == stream)
        .flat_map(|chunk| chunk.bytes.iter().copied())
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Run one command to its exit inside the boundary, with a bound on how long that may take.
async fn run(
    manager: &Arc<dyn SessionManager>,
    id: &str,
    argv: &[&str],
) -> (Option<i32>, String, String) {
    let spec = SessionSpec {
        id: id.to_owned(),
        argv: argv.iter().map(|argument| (*argument).to_owned()).collect(),
        ..SessionSpec::default()
    };
    let session = manager.start(spec).await.expect("a bwrap session starts");
    let (exit, output) = tokio::time::timeout(Duration::from_secs(30), session.collect())
        .await
        .expect("a bwrap session ends within thirty seconds")
        .expect("the session's output is readable");
    (
        exit.code,
        text(&output, SessionStream::Stdout),
        text(&output, SessionStream::Stderr),
    )
}

/// A single-quoted word a shell reads back verbatim.
fn quote(path: &Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', "'\\''"))
}

fn read_only() -> Confine {
    Confine {
        files: Files {
            read_only: true,
            ..Files::default()
        },
        ..Confine::default()
    }
}

/// One request to the bridge's loopback port, carrying the token the sandbox's `HTTP_PROXY` names.
///
/// The token comes from the proxy URL bwrap put in the sandbox's environment, and the credential is
/// its `Basic` encoding. `base64` is resolved on the host and named by absolute path because the
/// session's environment carries no `PATH`.
fn request_through_bridge(port: u16, socat: &Path, base64: &Path) -> String {
    format!(
        concat!(
            "token=${{HTTP_PROXY#http://}}; token=${{token%@*}}; ",
            "credential=$(printf '%s:' \"$token\" | {}); ",
            "printf 'GET http://127.0.0.1:{port}/ HTTP/1.1\\r\\nHost: 127.0.0.1:{port}\\r\\n",
            "Proxy-Authorization: Basic %s\\r\\nConnection: close\\r\\n\\r\\n' \"$credential\" | ",
            "{} - TCP:127.0.0.1:18080"
        ),
        quote(base64),
        quote(socat),
        port = port
    )
}

async fn open(confine: &Confine) -> Arc<dyn SessionManager> {
    Sandbox::new(Bwrap::new())
        .open(confine)
        .await
        .expect("the boundary opens on a machine with bubblewrap")
}

#[tokio::test]
async fn a_denied_network_sees_only_loopback() {
    let Some(_) = skip("bwrap") else {
        return;
    };
    let confine = Confine {
        net: NetPolicy {
            mode: NetMode::DenyAll,
            ..NetPolicy::default()
        },
        ..read_only()
    };
    let manager = open(&confine).await;

    // Shell builtins only: the child's environment is empty, so it has no PATH to find `cat` with.
    let (code, stdout, stderr) = run(
        &manager,
        "netdev",
        &[
            "sh",
            "-c",
            "while read -r line; do echo \"$line\"; done < /proc/net/dev",
        ],
    )
    .await;
    manager.close().await.unwrap();

    assert_eq!(code, Some(0), "stderr: {stderr}");
    assert!(stdout.contains("lo:"), "loopback is missing: {stdout}");
    for device in ["eth0", "enp", "wlan", "docker"] {
        assert!(
            !stdout.contains(device),
            "a denied network still shows {device}: {stdout}"
        );
    }
}

#[tokio::test]
async fn a_read_only_boundary_refuses_a_write() {
    let Some(_) = skip("bwrap") else {
        return;
    };
    let manager = open(&read_only()).await;
    let marker = "/usr/purr-kit-e2e-denied";

    let (code, _stdout, stderr) = run(
        &manager,
        "write",
        &["sh", "-c", "echo denied > /usr/purr-kit-e2e-denied"],
    )
    .await;
    manager.close().await.unwrap();

    assert_ne!(code, Some(0), "a read-only boundary let a write through");
    assert!(
        stderr.contains("Read-only file system"),
        "the refusal is the filesystem's: {stderr}"
    );
    assert!(
        !Path::new(marker).exists(),
        "the write reached the host at {marker}"
    );
}

#[tokio::test]
async fn an_empty_write_list_makes_the_whole_host_writable() {
    let Some(_) = skip("bwrap") else {
        return;
    };
    // `Files::write` empty means "all", so this is the boundary the default builds, and a write
    // outside every declared root has to land on the host.
    let manager = open(&Confine::default()).await;
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("bwrap-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let marker = dir.join("marker");
    let script = format!("printf written > {}", quote(&marker));

    let (code, _stdout, stderr) = run(&manager, "write-all", &["sh", "-c", script.as_str()]).await;
    manager.close().await.unwrap();

    assert_eq!(code, Some(0), "stderr: {stderr}");
    assert_eq!(
        std::fs::read_to_string(&marker).unwrap(),
        "written",
        "an empty write list is the whole host, writable"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A loopback origin that answers once, and reports the head it was asked.
fn origin() -> (u16, mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(20)))
            .unwrap();
        let mut head = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            let read = stream.read(&mut chunk).unwrap_or(0);
            if read == 0 {
                break;
            }
            head.extend_from_slice(&chunk[..read]);
            if head.windows(4).any(|window| window == b"\r\n\r\n") {
                break;
            }
        }
        let _ = sender.send(String::from_utf8_lossy(&head).into_owned());
        let _ = stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\nConnection: close\r\n\r\nrelayed");
        let _ = stream.flush();
    });
    (port, receiver)
}

#[tokio::test]
async fn an_allow_list_relays_through_the_sandboxed_bridge() {
    let Some(_) = skip("bwrap") else {
        return;
    };
    let Some(socat) = skip("socat") else {
        return;
    };
    let Some(base64) = skip("base64") else {
        return;
    };
    let (port, received) = origin();
    let confine = Confine {
        net: NetPolicy {
            mode: NetMode::AllowList,
            allow_hosts: vec![format!("127.0.0.1:{port}")],
            ..NetPolicy::default()
        },
        ..read_only()
    };
    let manager = open(&confine).await;

    // The client is the bridge's other half: a request to the proxy's loopback port, written from
    // inside the network namespace, is what a real caller does.
    let script = request_through_bridge(port, &socat, &base64);
    let (code, stdout, stderr) = run(&manager, "bridge", &["sh", "-c", script.as_str()]).await;
    manager.close().await.unwrap();

    assert_eq!(code, Some(0), "stderr: {stderr}");
    assert!(stdout.contains("200 OK"), "the response was: {stdout}");
    assert!(stdout.contains("relayed"), "the body was: {stdout}");
    let head = received
        .recv_timeout(Duration::from_secs(10))
        .expect("the allow-listed origin was reached");
    assert!(head.starts_with("GET / HTTP/1.1"), "{head}");
}

#[tokio::test]
async fn a_first_outbound_request_finds_the_bridge_listening() {
    let Some(_) = skip("bwrap") else {
        return;
    };
    let Some(socat) = skip("socat") else {
        return;
    };
    let Some(base64) = skip("base64") else {
        return;
    };
    let (port, received) = origin();
    let confine = Confine {
        net: NetPolicy {
            mode: NetMode::AllowList,
            allow_hosts: vec![format!("127.0.0.1:{port}")],
            ..NetPolicy::default()
        },
        ..read_only()
    };
    let manager = open(&confine).await;

    // One attempt, as the command's first action: a bridge that is still binding its listener
    // answers ECONNREFUSED here, and no retry hides it.
    let script = request_through_bridge(port, &socat, &base64);
    let (code, stdout, stderr) =
        run(&manager, "first-request", &["sh", "-c", script.as_str()]).await;
    manager.close().await.unwrap();

    assert_eq!(
        code,
        Some(0),
        "the bridge refused the session's first request: {stderr}"
    );
    assert!(stdout.contains("200 OK"), "the response was: {stdout}");
    let head = received
        .recv_timeout(Duration::from_secs(10))
        .expect("the allow-listed origin was reached");
    assert!(head.starts_with("GET / HTTP/1.1"), "{head}");
}
