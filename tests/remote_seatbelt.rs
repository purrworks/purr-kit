//! What a real Seatbelt boundary does when it is reached over the wire.
//!
//! `seatbelt_host.rs` runs a boundary this process made; `remote_host.rs` runs a session across a
//! connection on the `local` host, which confines nothing. This file is the pair: the endpoint owns a
//! real Seatbelt boundary, the client reaches it over a loopback socket, and the session that comes
//! back is confined by the profile rather than by the protocol's promise. It skips with a printed
//! reason when `sandbox-exec` is not installed, and only the macOS runner measures it.

#![cfg(all(
    target_os = "macos",
    feature = "sandbox-seatbelt",
    feature = "sandbox-remote",
    feature = "sandbox-serve"
))]
#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use purr_kit::sandbox::host::remote::{Remote, RemoteTarget};
use purr_kit::sandbox::host::seatbelt::Seatbelt;
use purr_kit::sandbox::proto::Credential;
use purr_kit::sandbox::serve::Endpoint;
use purr_kit::sandbox::{Confine, Files, Sandbox, Session, SessionSpec};
use tokio::net::TcpListener;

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

/// The program, or a skip — a failure when the gate says these tools have to be here.
fn skip(name: &str) -> Option<PathBuf> {
    let found = find_program(name);
    if found.is_none() {
        assert!(
            std::env::var_os("PURR_KIT_REQUIRE_TOOLS").is_none(),
            "`{name}` is not on PATH and PURR_KIT_REQUIRE_TOOLS is set: this test has to run here"
        );
        println!("skipping: `{name}` was not found, so this test cannot run");
    }
    found
}

#[tokio::test]
async fn a_seatbelt_boundary_confines_a_session_reached_over_the_wire() {
    // The claim the wire has to keep: a client that never saw the profile still gets a process the
    // profile applies to. A write inside the declared root succeeds, and one outside it is refused by
    // the kernel — if the endpoint dropped the confine on the floor, both would succeed.
    if skip("sandbox-exec").is_none() {
        return;
    }
    tokio::time::timeout(Duration::from_secs(120), async {
        // Not `temp_dir`: that answers `/var/folders/…`, and `/var` is a symlink to `/private/var`.
        // The profile's grants are subpaths of the spelling it is given, so a directory reached
        // through a symlink would be granted under one name and used under the other. The repository's
        // own `target` is where `seatbelt_host.rs` puts its writable directory for the same reason.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("purr-kit-remote-seatbelt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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

        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoint = Arc::new(Endpoint::new(Sandbox::new(Seatbelt::new())));
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let endpoint = Arc::clone(&endpoint);
                tokio::spawn(async move {
                    let _ = endpoint.serve(stream).await;
                });
            }
        });

        let remote = Remote::connect(
            RemoteTarget::tcp(&format!("http://{address}/")).unwrap(),
            Credential::None,
        )
        .await
        .unwrap();
        let manager = Sandbox::new(remote).open(&confine).await.unwrap();

        let inside = dir.join("allowed");
        let session = manager
            .start(SessionSpec {
                id: "inside".to_owned(),
                argv: vec![
                    "/bin/sh".to_owned(),
                    "-c".to_owned(),
                    format!("printf ok > {}", inside.display()),
                ],
                ..SessionSpec::default()
            })
            .await
            .unwrap();
        let (exit, output) = session.collect().await.unwrap();
        assert_eq!(
            exit.code,
            Some(0),
            "a declared write was refused: {exit:?}, and the session said: {output:?}"
        );
        assert!(inside.is_file(), "the write never reached the disk");

        let outside = Path::new("/private/tmp/purr-kit-remote-seatbelt-denied");
        let _ = std::fs::remove_file(outside);
        let session = manager
            .start(SessionSpec {
                id: "outside".to_owned(),
                argv: vec![
                    "/bin/sh".to_owned(),
                    "-c".to_owned(),
                    format!("printf no > {}", outside.display()),
                ],
                ..SessionSpec::default()
            })
            .await
            .unwrap();
        let exit = session.wait().await.unwrap();
        assert_ne!(
            exit.code,
            Some(0),
            "a write outside the list succeeded over the wire: {exit:?}"
        );
        assert!(!outside.exists(), "the denied write created its file");

        manager.close().await.unwrap();
        std::fs::remove_dir_all(&dir).ok();
        println!("ran a seatbelt boundary through an endpoint on {address}");
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn output_of_a_confined_session_replays_from_a_cursor() {
    // The other half of the pair: the cursor is the supervisor's own, so a client that reads the
    // first page, stops, and asks again from where it stopped must see the same bytes rather than a
    // re-run of the command. A replay that re-executed would print `started` twice.
    if skip("sandbox-exec").is_none() {
        return;
    }
    tokio::time::timeout(Duration::from_secs(120), async {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoint = Arc::new(Endpoint::new(Sandbox::new(Seatbelt::new())));
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let endpoint = Arc::clone(&endpoint);
                tokio::spawn(async move {
                    let _ = endpoint.serve(stream).await;
                });
            }
        });

        let remote = Remote::connect(
            RemoteTarget::tcp(&format!("http://{address}/")).unwrap(),
            Credential::None,
        )
        .await
        .unwrap();
        let manager = Sandbox::new(remote)
            .open(&Confine::default())
            .await
            .unwrap();
        let session = manager
            .start(SessionSpec {
                id: "replayed".to_owned(),
                argv: vec![
                    "/bin/sh".to_owned(),
                    "-c".to_owned(),
                    "echo started; echo ended".to_owned(),
                ],
                ..SessionSpec::default()
            })
            .await
            .unwrap();

        let first = session.read(0, 4).await.unwrap();
        assert!(
            !first.chunks.is_empty(),
            "a first page with nothing in it would make the replay assertion vacuous"
        );
        let replayed = read_stdout(session.as_ref(), first.next_seq).await;
        let mut initial = String::new();
        for chunk in &first.chunks {
            initial.push_str(&String::from_utf8_lossy(&chunk.bytes));
        }
        initial.push_str(&replayed);
        assert_eq!(
            initial.matches("started").count(),
            1,
            "replaying from the cursor ran the command again: {initial:?}"
        );
        assert!(initial.contains("ended"), "the tail was lost: {initial:?}");
        session.wait().await.unwrap();
        session.close().await.unwrap();
        manager.close().await.unwrap();

        println!("replayed a confined session from its own cursor on {address}");
    })
    .await
    .unwrap();
}

/// Everything a session wrote to stdout after `after`, until it ends.
async fn read_stdout(session: &dyn Session, after: u64) -> String {
    let mut after = after;
    let mut stdout = String::new();
    loop {
        let page = session.read(after, 64 * 1024).await.unwrap();
        for chunk in &page.chunks {
            stdout.push_str(&String::from_utf8_lossy(&chunk.bytes));
        }
        if page.eof {
            break;
        }
        after = page.next_seq;
    }
    stdout
}
