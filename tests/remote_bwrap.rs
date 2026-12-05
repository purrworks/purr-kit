//! What a real bubblewrap boundary does when it is reached over the wire.
//!
//! `bwrap_host.rs` runs a boundary this process made; `remote_host.rs` runs a session across a
//! connection on the `local` host, which confines nothing. This file is the pair: the endpoint owns a
//! real `bwrap` boundary, the client reaches it over a loopback socket, and the session that comes
//! back is confined by the kernel rather than by the protocol's promise. It skips with a printed
//! reason when `bwrap` is not installed, so a machine without bubblewrap still runs the suite.

#![cfg(all(
    target_os = "linux",
    feature = "sandbox-bwrap",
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

use purr_kit::sandbox::host::bwrap::Bwrap;
use purr_kit::sandbox::host::remote::{Remote, RemoteTarget};
use purr_kit::sandbox::proto::Credential;
use purr_kit::sandbox::serve::Endpoint;
use purr_kit::sandbox::{
    Backend, Confine, ExitReason, Files, NetMode, NetPolicy, Sandbox, SessionSpec,
};
use tokio::net::TcpListener;

/// The binaries the bwrap host is a front end for, on this machine.
///
/// A bare `argv[0]` is looked up in this process's `PATH`, so the test does not depend on `bwrap`
/// being on the invoking shell's path — but it does name the usual places, including the one NixOS
/// puts system packages in, rather than giving up on a machine that has it.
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

/// A boundary that cannot write and cannot reach the network.
fn confined() -> Confine {
    Confine {
        files: Files {
            read_only: true,
            ..Files::default()
        },
        net: NetPolicy {
            mode: NetMode::DenyAll,
            ..NetPolicy::default()
        },
        ..Confine::default()
    }
}

#[tokio::test]
async fn a_real_bwrap_boundary_confines_a_session_reached_over_the_wire() {
    let Some(bwrap) = find_program("bwrap") else {
        println!("skipping: `bwrap` was not found, so this test cannot run");
        return;
    };
    tokio::time::timeout(Duration::from_secs(120), async {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoint = Arc::new(Endpoint::new(Sandbox::new(Bwrap::new())));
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
        assert_eq!(
            remote.capabilities(),
            Sandbox::new(Bwrap::new()).capabilities(),
            "the client's copy is what the endpoint running bwrap answered"
        );

        let manager = Sandbox::new(remote).open(&confined()).await.unwrap();
        let session = manager
            .start(SessionSpec {
                argv: [
                    "sh",
                    "-c",
                    "while read -r line; do echo \"$line\"; done < /proc/net/dev",
                ]
                .into_iter()
                .map(str::to_owned)
                .collect(),
                stdin: false,
                ..SessionSpec::default()
            })
            .await
            .unwrap();

        let mut after = 0;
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
        let exit = session.wait().await.unwrap();
        assert_eq!(exit.reason, ExitReason::Exited);
        assert_eq!(exit.code, Some(0), "the boundary ran sh: {stdout}");
        assert!(
            stdout.contains("lo:"),
            "the boundary's loopback is missing: {stdout}"
        );
        assert!(
            !stdout.contains("eth0") && !stdout.contains("enp") && !stdout.contains("wlan"),
            "a DenyAll boundary behind the wire still shows a network device: {stdout}"
        );
        session.close().await.unwrap();
        manager.close().await.unwrap();
        println!("ran the boundary with {}", bwrap.display());
    })
    .await
    .unwrap();
}
