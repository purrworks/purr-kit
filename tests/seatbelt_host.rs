//! What a real Seatbelt boundary does, not what its profile says.
//!
//! The unit tests beside the module assert the profile text; these run a process inside it. A rule
//! that reads correctly and a sandbox that is not applying it look the same until something tries
//! the operation. Each test skips with a printed reason when the binary it needs is absent, so the
//! suite still runs on a machine without Seatbelt — but the run that counts is the one on macOS.

#![cfg(target_os = "macos")]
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

use purr_kit::sandbox::host::seatbelt::Seatbelt;
use purr_kit::sandbox::{
    Confine, EnvPolicy, Files, NetMode, NetPolicy, Sandbox, SessionExit, SessionManager,
    SessionOutput, SessionSpec, SessionStream,
};

/// The binaries this host is a front end for, on this machine.
fn find_program(name: &str) -> Option<PathBuf> {
    let from_path = std::env::var_os("PATH").and_then(|path| {
        std::env::split_paths(&path)
            .map(|dir| dir.join(name))
            .find(|candidate| candidate.is_file())
    });
    let known = ["/usr/bin", "/bin", "/usr/local/bin", "/usr/sbin", "/sbin"]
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
) -> (SessionExit, String, String) {
    let spec = SessionSpec {
        id: id.to_owned(),
        argv: argv.iter().map(|argument| (*argument).to_owned()).collect(),
        ..SessionSpec::default()
    };
    let session = manager
        .start(spec)
        .await
        .expect("a seatbelt session starts");
    let (exit, output) = tokio::time::timeout(Duration::from_secs(30), session.collect())
        .await
        .expect("a seatbelt session ends within thirty seconds")
        .expect("the session's output is readable");
    (
        exit,
        text(&output, SessionStream::Stdout),
        text(&output, SessionStream::Stderr),
    )
}

/// How a session ended, in the words a failing assertion needs: the code, or the signal.
fn ended(exit: &SessionExit) -> String {
    match exit.code {
        Some(code) => format!("the session exited {code}"),
        None => format!(
            "the session ended by signal {:?} ({:?})",
            exit.signal, exit.reason
        ),
    }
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

async fn open(confine: &Confine) -> Arc<dyn SessionManager> {
    Sandbox::new(Seatbelt::new())
        .open(confine)
        .await
        .expect("the boundary opens on a machine with sandbox-exec")
}

/// A loopback origin that says what reached it, and the port it listens on.
fn origin() -> (u16, mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("the test origin binds a port");
    let port = listener
        .local_addr()
        .expect("the origin has an address")
        .port();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(20)))
            .expect("the origin's read is bounded");
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while head.len() < 8 * 1024 {
            match stream.read(&mut byte) {
                Ok(0) | Err(_) => break,
                Ok(_) => head.push(byte[0]),
            }
            if head.ends_with(b"\r\n\r\n") {
                break;
            }
        }
        let _ = tx.send(String::from_utf8_lossy(&head).into_owned());
        let _ = stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\nConnection: close\r\n\r\nrelayed");
    });
    (port, rx)
}

#[tokio::test]
async fn a_denied_network_reaches_nothing() {
    let Some(curl) = skip("curl") else {
        return;
    };
    let (port, received) = origin();
    let confine = Confine {
        net: NetPolicy {
            mode: NetMode::DenyAll,
            ..NetPolicy::default()
        },
        ..read_only()
    };
    let manager = open(&confine).await;

    let url = format!("http://127.0.0.1:{port}/");
    let (exit, _stdout, stderr) = run(
        &manager,
        "deny",
        &[&curl.display().to_string(), "-sS", "--noproxy", "", &url],
    )
    .await;
    manager.close().await.unwrap();

    assert_ne!(
        exit.code,
        Some(0),
        "a denied network left the sandbox: {}",
        ended(&exit)
    );
    assert!(!stderr.is_empty(), "a denied dial says why it failed");
    assert!(
        received.recv_timeout(Duration::from_millis(200)).is_err(),
        "a denied network reached the origin"
    );
}

#[tokio::test]
async fn an_allow_list_reaches_the_host_it_names_and_no_other() {
    let Some(curl) = skip("curl") else {
        return;
    };
    let (allowed, allowed_traffic) = origin();
    let (refused, refused_traffic) = origin();
    let confine = Confine {
        net: NetPolicy {
            mode: NetMode::AllowList,
            allow_hosts: vec![format!("127.0.0.1:{allowed}")],
            ..NetPolicy::default()
        },
        ..read_only()
    };
    let manager = open(&confine).await;
    let curl = curl.display().to_string();

    let (exit, stdout, stderr) = run(
        &manager,
        "allowed",
        &[
            &curl,
            "-sS",
            "--noproxy",
            "",
            &format!("http://127.0.0.1:{allowed}/"),
        ],
    )
    .await;
    assert_eq!(
        exit.code,
        Some(0),
        "the allowed host was refused: {}: {stderr}",
        ended(&exit)
    );
    assert!(stdout.contains("relayed"), "the answer came back: {stdout}");
    assert!(allowed_traffic.recv_timeout(Duration::from_secs(5)).is_ok());

    // `-f` turns the proxy's refusal into a non-zero exit instead of a body to print.
    let (exit, stdout, stderr) = run(
        &manager,
        "refused",
        &[
            &curl,
            "-fsS",
            "--noproxy",
            "",
            &format!("http://127.0.0.1:{refused}/"),
        ],
    )
    .await;
    manager.close().await.unwrap();

    assert_ne!(exit.code, Some(0), "an unlisted host was reached: {stdout}");
    assert!(
        stderr.contains("403"),
        "the refusal names its status: {stderr}"
    );
    assert!(
        refused_traffic
            .recv_timeout(Duration::from_millis(200))
            .is_err(),
        "a refused host reached its origin"
    );
}

#[tokio::test]
async fn a_session_hears_only_what_its_command_wrote() {
    // `sandbox-exec` execs the command, so anything it prints lands in the session's own streams.
    // This asserts the streams are the command's: a wrapper that starts talking — a deprecation
    // notice, a warning — is a fact about the boundary the caller can see, not a footnote.
    let Some(_) = skip("sandbox-exec") else {
        return;
    };
    let manager = open(&read_only()).await;
    let (exit, stdout, stderr) = run(
        &manager,
        "quiet",
        &["/bin/sh", "-c", "printf out; printf err >&2"],
    )
    .await;
    manager.close().await.unwrap();

    assert_eq!(exit.code, Some(0), "{}: {stderr}", ended(&exit));
    assert_eq!(
        stdout, "out",
        "the boundary wrote to a session's stdout: {stdout:?}"
    );
    assert_eq!(
        stderr, "err",
        "the boundary wrote to a session's stderr: {stderr:?}"
    );
}

#[tokio::test]
async fn a_write_outside_the_write_list_is_denied() {
    let Some(_) = skip("sandbox-exec") else {
        return;
    };
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("seatbelt-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the test's writable directory is created");
    let host = Seatbelt::new();
    let mut read: Vec<String> = host
        .base_paths()
        .iter()
        .map(|path| path.display().to_string())
        .collect();
    read.push(dir.display().to_string());
    let confine = Confine {
        files: Files {
            read,
            write: vec![dir.display().to_string()],
            read_only: false,
        },
        ..Confine::default()
    };
    let manager = open(&confine).await;

    let inside = dir.join("allowed");
    let (exit, _stdout, stderr) = run(
        &manager,
        "write-inside",
        &["/bin/sh", "-c", &format!("printf ok > {}", quote(&inside))],
    )
    .await;
    assert_eq!(
        exit.code,
        Some(0),
        "a declared write was refused: {}: {stderr}",
        ended(&exit)
    );
    assert!(inside.is_file());

    let outside = Path::new("/private/tmp/purr-kit-e2e-denied");
    let (exit, _stdout, stderr) = run(
        &manager,
        "write-outside",
        &["/bin/sh", "-c", &format!("printf no > {}", quote(outside))],
    )
    .await;
    manager.close().await.unwrap();

    assert_ne!(
        exit.code,
        Some(0),
        "a write outside the list succeeded: {}",
        ended(&exit)
    );
    assert!(
        stderr.contains("Operation not permitted") || stderr.contains("Permission denied"),
        "the refusal names the denial: {stderr}"
    );
    assert!(!outside.exists(), "the denied write created its file");
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn the_environment_is_only_what_the_allow_list_names() {
    let Some(_) = skip("sandbox-exec") else {
        return;
    };
    let parent_home = std::env::var("HOME").ok();
    let confine = Confine {
        env: EnvPolicy {
            allow: vec!["HOME".to_owned()],
            ..EnvPolicy::default()
        },
        ..read_only()
    };
    let manager = open(&confine).await;

    let (exit, stdout, stderr) = run(
        &manager,
        "env",
        &["/bin/sh", "-c", "printf '%s|%s' \"${HOME-}\" \"${USER-}\""],
    )
    .await;
    manager.close().await.unwrap();

    assert_eq!(
        exit.code,
        Some(0),
        "the probe command failed: {}: {stderr}",
        ended(&exit)
    );
    if let Some(home) = parent_home {
        assert!(stdout.starts_with(&format!("{home}|")), "{stdout}");
    }
    assert_eq!(
        stdout.split('|').nth(1),
        Some(""),
        "a variable the allow list did not name reached the child: {stdout}"
    );
}
