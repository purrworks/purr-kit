//! What the local host promises, asserted against a real process.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::time::Duration;

use super::super::supervisor::boundary;
use super::*;
use crate::error::ErrorKind;
use crate::sandbox::{
    Backend, ExecOptions, ExecPolicy, ExitReason, Files, NetMode, NetPolicy, OutputChunk,
    Resources, Sandbox, Session, SessionExit, SessionSpec, SessionStream,
};

/// The manager most tests start from: a confine that asks for no boundary at all.
async fn open() -> Arc<dyn SessionManager> {
    Sandbox::new(Local::new())
        .open(&Confine::default())
        .await
        .unwrap()
}

/// One command line that both platforms have, so a test can name a program without naming a shell.
///
/// The script has to be something `sh` and `cmd` both accept: `echo`, `exit`, `&&` and `1>&2` are the
/// shared vocabulary. Output is compared line by line rather than byte for byte, because the two
/// shells end a line differently.
fn shell(script: &str) -> Vec<String> {
    if cfg!(unix) {
        vec!["sh".to_owned(), "-c".to_owned(), script.to_owned()]
    } else {
        vec!["cmd".to_owned(), "/C".to_owned(), script.to_owned()]
    }
}

/// The absolute path of a program the caller's `PATH` names, or of where a system keeps it.
///
/// A test names a program, not a location: `/bin/sleep` is one layout's habit, and the same program
/// sits elsewhere on a host that keeps a store or a profile. The `PATH` is searched first, because
/// that is what a caller would use, and `/bin` and `/usr/bin` are the fallback for a process whose
/// own `PATH` names nothing. The search happens here rather than in the child: the supervisor clears
/// the environment, so a shell inside the boundary has no `PATH` to look in — which is also why a
/// script below is written with this path rather than with a bare name.
fn program(name: &str) -> String {
    let on_path = std::env::var_os("PATH").and_then(|path| {
        std::env::split_paths(&path)
            .map(|dir| dir.join(name))
            .find(|candidate| candidate.is_file())
    });
    let found = on_path.or_else(|| {
        ["/bin", "/usr/bin"]
            .iter()
            .map(|dir| std::path::Path::new(dir).join(name))
            .find(|candidate| candidate.is_file())
    });
    found
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|| name.to_owned())
}

/// A spec whose argv is already built, for a test that names its program through [`shell`].
fn spec_argv(id: &str, argv: Vec<String>) -> SessionSpec {
    SessionSpec {
        id: id.to_owned(),
        argv,
        stdin: true,
        ..SessionSpec::default()
    }
}

fn spec(id: &str, argv: &[&str]) -> SessionSpec {
    spec_argv(id, argv.iter().map(|arg| (*arg).to_owned()).collect())
}

/// A command line that stays running and never reads its input, so a test can end it.
///
/// There is no shell builtin that waits, so this is the one place the two platforms name different
/// programs: `ping` is what Windows has that waits without reading stdin, which a redirected
/// `timeout` refuses to do.
fn idle() -> Vec<String> {
    if cfg!(unix) {
        vec![program("sleep"), "30".to_owned()]
    } else {
        vec![
            "ping".to_owned(),
            "-n".to_owned(),
            "30".to_owned(),
            "127.0.0.1".to_owned(),
        ]
    }
}

/// A command line that copies its input to its output, so a test can see what it wrote arrive.
///
/// `cat` is Unix's filter and `more.com` is Windows': both read until the input closes and write what
/// they read.
fn echo_stdin() -> Vec<String> {
    if cfg!(unix) {
        vec![program("cat")]
    } else {
        // `more.com`, not `more`: Windows appends `.exe` to a bare name, and this one is a `.com`.
        vec!["more.com".to_owned()]
    }
}

/// Read a session to its end, checking the cursor the whole way.
///
/// The cursor is the contract every `read` has to keep, so the assertions live in the helper that
/// several tests use rather than in one of them.
async fn drain(session: &dyn Session) -> Vec<OutputChunk> {
    let mut chunks: Vec<OutputChunk> = Vec::new();
    let mut cursor = 0;
    loop {
        let page = session.read(cursor, 4096).await.unwrap();
        if page.chunks.is_empty() {
            assert!(page.eof, "a page with no chunks is the end of the output");
            assert!(
                page.tail_lost.is_none(),
                "a session that ended cleanly lost nothing"
            );
            break;
        }
        for (offset, chunk) in page.chunks.iter().enumerate() {
            assert_eq!(
                chunk.seq,
                cursor + offset as u64,
                "a page continues at the cursor: {chunk:?}"
            );
        }
        cursor = page.next_seq;
        chunks.extend(page.chunks);
        if page.eof {
            break;
        }
    }
    chunks
}

/// The bytes one stream produced, in order.
fn text(chunks: &[OutputChunk], stream: SessionStream) -> Vec<u8> {
    chunks
        .iter()
        .filter(|chunk| chunk.stream == stream)
        .flat_map(|chunk| chunk.bytes.clone())
        .collect()
}

/// Drive one call and fail rather than hang, so a `wait` that never returns fails the test instead of
/// the suite.
async fn wait_within(session: &Arc<dyn Session>, within: Duration) -> SessionExit {
    tokio::time::timeout(within, session.wait())
        .await
        .unwrap_or_else(|_| {
            panic!("a terminated session must be reaped, so its exit is already there")
        })
        .unwrap()
}

/// What `ps` says about one process: `Z` while it is a zombie, empty once it is gone.
///
/// A zombie is the one thing a reap leaves behind or not, and this is where a test can see it: the
/// child the host reaped is not reachable from here. `ps` is Unix's, so only a Unix test reads it.
fn process_state(pid: u32) -> String {
    let listing = std::process::Command::new("ps")
        .args(["-o", "stat=", "-p", &pid.to_string()])
        .output()
        .unwrap();
    String::from_utf8_lossy(&listing.stdout).trim().to_owned()
}

#[tokio::test]
async fn a_local_backend_cannot_enforce_a_file_boundary() {
    let sandbox = Sandbox::new(Local::new());
    let confine = Confine {
        files: Files::read_only(),
        ..Confine::default()
    };
    let Err(error) = sandbox.open(&confine).await else {
        panic!("a host with no OS file boundary must refuse one");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert!(error.message.contains("file boundary"), "{error}");
}

#[tokio::test]
async fn a_local_backend_cannot_enforce_a_read_boundary() {
    // The failure this guards: a read list is a boundary too, so a host with no OS file boundary that
    // accepted it would report a confinement while drawing nothing.
    let sandbox = Sandbox::new(Local::new());
    let confine = Confine {
        files: Files {
            read: vec!["/data".to_owned()],
            write: vec!["/data".to_owned()],
            ..Files::default()
        },
        ..Confine::default()
    };
    let Err(error) = sandbox.open(&confine).await else {
        panic!("a host with no OS file boundary must refuse a read list");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert!(error.message.contains("file boundary"), "{error}");
}

#[tokio::test]
async fn a_local_backend_cannot_enforce_a_network_posture() {
    let sandbox = Sandbox::new(Local::new());
    let confine = Confine {
        net: NetPolicy {
            mode: NetMode::DenyAll,
            ..NetPolicy::default()
        },
        ..Confine::default()
    };
    let Err(error) = sandbox.open(&confine).await else {
        panic!("a host with no OS network boundary must refuse one");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert!(error.message.contains("network mode"), "{error}");
}

#[tokio::test]
async fn a_local_backend_refuses_rules_without_a_network_mode() {
    let sandbox = Sandbox::new(Local::new());
    for net in [
        NetPolicy {
            allow_hosts: vec!["example.com".to_owned()],
            ..NetPolicy::default()
        },
        NetPolicy {
            rules: vec![crate::sandbox::NetRule {
                action: crate::sandbox::NetAction::Allow,
                host: "example.com".to_owned(),
                port: None,
                reason: None,
            }],
            ..NetPolicy::default()
        },
        NetPolicy {
            proxy: Some("http://127.0.0.1:3128".to_owned()),
            ..NetPolicy::default()
        },
    ] {
        let confine = Confine {
            net,
            ..Confine::default()
        };
        let Err(error) = sandbox.open(&confine).await else {
            panic!("a host with no network boundary must refuse rules it cannot enforce");
        };
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("net"), "{error:?}");
    }
}

#[tokio::test]
async fn a_direct_local_open_refuses_a_boundary_it_cannot_enforce() {
    // Calling `Backend::open` directly skips `Sandbox::open`; the host itself must still refuse a
    // boundary it cannot keep instead of handing out a weaker one.
    let host = Local::new();
    let Err(error) = host
        .open(&Confine {
            files: Files::read_only(),
            ..Confine::default()
        })
        .await
    else {
        panic!("a direct open must refuse a file boundary this host cannot enforce");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert!(error.message.contains("file boundary"), "{error}");

    let Err(error) = host
        .open(&Confine {
            exec: ExecPolicy {
                timeout_millis: Some(1_000),
                ..ExecPolicy::default()
            },
            ..Confine::default()
        })
        .await
    else {
        panic!("a direct open must refuse a deadline this host cannot enforce");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("exec.timeout_millis"));
}

#[tokio::test]
async fn a_local_backend_cannot_enforce_a_deadline() {
    // The failure this guards: a confine that declares a deadline and a host that keeps no clock is a
    // session that runs as long as it likes while its configuration says otherwise.
    let sandbox = Sandbox::new(Local::new());
    let confine = Confine {
        exec: ExecPolicy {
            timeout_millis: Some(1_000),
            ..ExecPolicy::default()
        },
        ..Confine::default()
    };
    let Err(error) = sandbox.open(&confine).await else {
        panic!("a host with no clock must refuse a deadline rather than run past it");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("exec.timeout_millis"));
}

/// Run a future once, with a waker that never wakes.
///
/// A test that must prove a refusal *before* the first await has no runtime to run it on, and this
/// crate carries no executor to borrow: one poll is enough to reach a check that sits at the top of the
/// body, and `Pending` is the honest answer for anything that got further.
fn poll_once<F: std::future::Future>(future: F) -> Option<F::Output> {
    use std::task::{Context, Poll, Waker};

    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    match future.as_mut().poll(&mut context) {
        Poll::Ready(output) => Some(output),
        Poll::Pending => None,
    }
}

#[test]
fn a_boundary_outside_a_runtime_is_refused_rather_than_panicking() {
    // `tokio::spawn` outside a runtime panics, so a host that did not check would take the caller's
    // process down at the first session instead of answering. The refusal happens in `open`, where the
    // caller can still decide what to do about it.
    let sandbox = Sandbox::new(Local::new());
    let confine = Confine::default();
    let Some(Err(error)) = poll_once(sandbox.open(&confine)) else {
        panic!("a host whose sessions are tasks cannot be opened without a runtime");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("runtime"), "{error:?}");
}

#[tokio::test]
async fn a_local_backend_opens_a_boundary_that_declares_a_cap() {
    // The other half of the gate: the cap is one of the two dimensions this host keeps, so a confine
    // that asks for one is opened rather than refused. A host that refused everything it was built
    // for would pass the refusal tests and do nothing.
    let sandbox = Sandbox::new(Local::new());
    let confine = Confine {
        resources: Resources {
            max_output_bytes: Some(1 << 20),
            ..Resources::default()
        },
        ..Confine::default()
    };
    let manager = sandbox.open(&confine).await.unwrap();
    manager.close().await.unwrap();
}

#[tokio::test]
async fn a_local_session_asking_for_a_pty_is_refused() {
    // The failure this guards: a pty that was never allocated looks exactly like a pipe until a
    // caller tries to resize it or read one merged stream out of it.
    let manager = open().await;
    let tty = SessionSpec {
        tty: true,
        ..spec("tty", &["/bin/sh", "-c", "true"])
    };
    let Err(error) = manager.start(tty).await else {
        panic!("a host that cannot allocate a pty must refuse one");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("tty"));
}

#[test]
fn a_chunk_boundary_never_splits_a_character() {
    assert_eq!(
        boundary("café".as_bytes()),
        5,
        "complete characters are all output"
    );
    assert_eq!(boundary(&[0xC3]), 0, "half a character waits for the rest");
    assert_eq!(boundary(&[b'c', 0xC3]), 1);
    assert_eq!(
        boundary(&[0xFF, b'a']),
        1,
        "bytes that are not UTF-8 are output too"
    );
}

#[tokio::test]
async fn a_local_manager_refuses_a_session_it_cannot_start() {
    let manager = open().await;
    let Err(error) = manager.start(SessionSpec::default()).await else {
        panic!("a session with no command must be refused");
    };
    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("argv"));

    let running = manager.start(spec_argv("once", idle())).await.unwrap();
    let Err(error) = manager.start(spec_argv("once", idle())).await else {
        panic!("an id already in the table must be refused");
    };
    assert_eq!(error.kind, ErrorKind::Conflict, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("id"));

    // A spec that asked for no input side has none, rather than a `write` that reports success
    // into nothing.
    let quiet = manager
        .start(SessionSpec {
            stdin: false,
            ..spec_argv("quiet", idle())
        })
        .await
        .unwrap();
    let Err(error) = quiet.write(b"x").await else {
        panic!("a session with no input side must refuse a write");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");

    quiet.close().await.unwrap();
    running.close().await.unwrap();
}

#[tokio::test]
async fn a_local_session_that_asks_for_a_bound_is_refused() {
    // The failure this guards: an option nothing reads is a bound the caller believes it set, and
    // a session that runs past it looks exactly like one that kept it.
    let manager = open().await;
    let asked = |resources: Resources| ExecOptions {
        resources,
        ..ExecOptions::default()
    };
    let cases = [
        (
            "options.timeout_millis",
            ExecOptions {
                timeout_millis: Some(1_000),
                ..ExecOptions::default()
            },
        ),
        (
            "options.stdin",
            ExecOptions {
                stdin: Some(b"early".to_vec()),
                ..ExecOptions::default()
            },
        ),
        (
            "options.resources.cpu_millicores",
            asked(Resources {
                cpu_millicores: 500,
                ..Resources::default()
            }),
        ),
        (
            "options.resources.memory_bytes",
            asked(Resources {
                memory_bytes: Some(1 << 30),
                ..Resources::default()
            }),
        ),
        (
            "options.resources.disk_bytes",
            asked(Resources {
                disk_bytes: Some(1 << 30),
                ..Resources::default()
            }),
        ),
    ];

    for (field, options) in cases {
        let refused = manager
            .start(SessionSpec {
                options,
                ..spec_argv("bound", idle())
            })
            .await;
        let Err(error) = refused else {
            panic!("this host cannot keep {field}, so it must refuse the session");
        };
        assert_eq!(error.kind, ErrorKind::Unsupported, "{field}: {error:?}");
        assert_eq!(error.field.as_deref(), Some(field), "{field}: {error:?}");
    }
    assert!(
        manager.list().await.unwrap().is_empty(),
        "a refused session must leave no process behind"
    );
}

#[tokio::test]
async fn a_local_session_reads_output_in_order() {
    let manager = open().await;
    let session = manager
        .start(spec_argv(
            "order",
            shell("echo first && echo second && echo third 1>&2"),
        ))
        .await
        .unwrap();
    let chunks = drain(session.as_ref()).await;

    assert!(chunks.len() >= 2, "both streams are reported: {chunks:?}");
    assert_eq!(
        chunks[0].seq, 0,
        "output starts at the beginning: {chunks:?}"
    );
    let printed = String::from_utf8(text(&chunks, SessionStream::Stdout)).unwrap();
    // Each platform's `echo` pads differently around a joined command; the rule here is order, so the
    // comparison is of what was said rather than of the whitespace a shell put round it.
    let lines: Vec<&str> = printed.lines().map(str::trim).collect();
    assert_eq!(
        lines,
        vec!["first", "second"],
        "one stream arrives in the order it was written"
    );
    let complained = String::from_utf8(text(&chunks, SessionStream::Stderr)).unwrap();
    assert_eq!(
        complained.trim(),
        "third",
        "a chunk says which stream it came from"
    );
}

#[tokio::test]
async fn a_local_session_can_be_terminated() {
    let manager = open().await;
    let session = manager.start(spec_argv("sleep", idle())).await.unwrap();
    session.terminate().await.unwrap();
    let exit = session.wait().await.unwrap();
    assert_eq!(exit.reason, ExitReason::Terminated, "{exit:?}");
    if cfg!(unix) {
        assert_eq!(exit.code, None);
        assert_eq!(exit.signal, Some(9), "SIGKILL is what this host sends");
    } else {
        assert_eq!(exit.signal, None, "no signal exists to report: {exit:?}");
        assert!(
            exit.code.is_some(),
            "a code is what Windows reports: {exit:?}"
        );
    }
}

#[tokio::test]
async fn a_terminated_session_is_reaped_and_its_exit_answers_twice() {
    // The failure this guards: `terminate` only killed, and a `Child` neither kills nor waits when it
    // is dropped, so every session this host ended left a zombie behind for the life of the
    // application and a `wait` after it polled a child nobody had reaped. The task that owns the child
    // is the one that reaps it, and `terminate` waits for that answer.
    let manager = open().await;
    let session: Arc<dyn Session> =
        Arc::from(manager.start(spec_argv("reaped", idle())).await.unwrap());
    let pid = session.pid().unwrap();
    session.terminate().await.unwrap();

    // Read before any `wait`, which would reap the process itself and hide the answer. A zombie is
    // Unix's, so only a Unix build looks for one.
    if cfg!(unix) {
        let state = process_state(pid);
        assert!(
            !state.starts_with('Z'),
            "the process was killed but not reaped, so it stays a zombie: {state:?}"
        );
    }

    let exit = wait_within(&session, Duration::from_secs(5)).await;
    assert_eq!(exit.reason, ExitReason::Terminated, "{exit:?}");
    if cfg!(unix) {
        assert_eq!(exit.signal, Some(9), "SIGKILL is what this host sends");
        assert_eq!(exit.code, None);
    } else {
        assert_eq!(exit.signal, None, "no signal exists to report: {exit:?}");
        assert!(
            exit.code.is_some(),
            "a code is what Windows reports: {exit:?}"
        );
    }

    let again = wait_within(&session, Duration::from_secs(5)).await;
    assert_eq!(
        again, exit,
        "a second wait reads the exit the reap stored rather than polling for another"
    );
}

#[tokio::test]
async fn a_local_session_can_be_written_to() {
    let manager = open().await;
    let session = manager.start(spec_argv("cat", echo_stdin())).await.unwrap();
    session.write(b"hello\n").await.unwrap();
    session.close_input().await.unwrap();
    let (exit, output) = session.collect().await.unwrap();
    let printed = String::from_utf8(text(&output.chunks, SessionStream::Stdout)).unwrap();
    assert_eq!(printed.trim(), "hello", "stdin reached the process");
    assert_eq!(exit.reason, ExitReason::Exited, "{exit:?}");
    assert_eq!(exit.code, Some(0));
}

#[tokio::test]
async fn a_write_after_the_input_is_closed_is_a_conflict() {
    // The failure this guards: a session that did have an input side reporting "no input side"
    // reads as a feature the spec never asked for, so a caller cannot tell it closed the pipe
    // itself.
    let manager = open().await;
    let session = manager
        .start(spec_argv("closed", echo_stdin()))
        .await
        .unwrap();
    session.close_input().await.unwrap();
    let Err(error) = session.write(b"late").await else {
        panic!("a write into a closed input must be refused");
    };
    assert_eq!(error.kind, ErrorKind::Conflict, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("stdin"));
    session.close().await.unwrap();
}

#[tokio::test]
async fn a_local_manager_can_list_sessions() {
    let manager = open().await;
    let _first = manager.start(spec_argv("first", idle())).await.unwrap();
    let _second = manager.start(spec_argv("second", idle())).await.unwrap();

    let listed = manager.list().await.unwrap();
    assert_eq!(listed.len(), 2, "{listed:?}");
    let ids: Vec<&str> = listed.iter().map(|info| info.id.as_str()).collect();
    assert_eq!(ids, vec!["first", "second"]);
    assert_eq!(
        listed[0].argv,
        idle(),
        "a listing reports the argv the session was started with"
    );
    for info in &listed {
        assert!(info.running, "{info:?}");
        assert!(info.pid.is_some(), "{info:?}");
        assert!(info.exit.is_none(), "{info:?}");
    }
    manager.close().await.unwrap();
}

#[tokio::test]
async fn an_ended_session_leaves_the_table_at_the_next_start() {
    // The failure this guards: `close` was the only prune, so a manager that ran a thousand short
    // sessions kept a child and every byte of output for every one of them, however long ago it
    // ended.
    let manager = open().await;
    let first = manager
        .start(spec_argv("short", shell("exit 0")))
        .await
        .unwrap();
    let exit = first.wait().await.unwrap();
    assert_eq!(exit.reason, ExitReason::Exited, "{exit:?}");
    assert_eq!(
        manager.list().await.unwrap().len(),
        1,
        "an ended session stays listed until something forgets it"
    );

    let _next = manager.start(spec_argv("next", idle())).await.unwrap();
    let listed = manager.list().await.unwrap();
    let ids: Vec<&str> = listed.iter().map(|info| info.id.as_str()).collect();
    assert_eq!(
        ids,
        vec!["next"],
        "a session that has ended is not what the boundary still holds: {listed:?}"
    );

    // The handle outlives the entry it came from, which is why the manager holds an `Arc<Run>`
    // rather than the caller's only way to the process.
    assert_eq!(
        first.wait().await.unwrap(),
        exit,
        "a pruned session's handle still answers its exit"
    );
    manager.close().await.unwrap();
}

#[tokio::test]
async fn a_local_manager_can_close_all_sessions() {
    let manager = open().await;
    let session = manager.start(spec_argv("sleep", idle())).await.unwrap();

    manager.close().await.unwrap();
    manager.close().await.unwrap();

    assert!(
        manager.list().await.unwrap().is_empty(),
        "a closed manager sees inside no boundary"
    );
    let exit = session.wait().await.unwrap();
    assert_eq!(
        exit.reason,
        ExitReason::Terminated,
        "close ended the process the session still described: {exit:?}"
    );
    let Err(error) = manager.start(spec_argv("late", idle())).await else {
        panic!("a closed manager must refuse a session");
    };
    assert_eq!(error.kind, ErrorKind::Conflict, "{error:?}");
}

#[tokio::test]
async fn a_start_after_close_is_refused_under_the_table_lock() {
    // The failure this guards: a `start` that reads the flag before the table's lock inserts into
    // a table `close` has cleared, and the process it leaves runs inside no boundary at all.
    let manager = open().await;
    let session = manager.start(spec_argv("first", idle())).await.unwrap();
    manager.close().await.unwrap();
    session.wait().await.unwrap();

    let Err(error) = manager.start(spec_argv("late", idle())).await else {
        panic!("a boundary that has been released must refuse a session");
    };
    assert_eq!(error.kind, ErrorKind::Conflict, "{error:?}");
    assert_eq!(
        error.field, None,
        "nothing about the request is wrong: the boundary is gone"
    );
}

#[tokio::test]
async fn a_close_ends_a_session_whose_input_is_blocked() {
    // The failure this guards: `write` holds the input side until the pipe drains, so a `close`
    // that closed the input before ending the process waits for a child that never reads.
    let manager = open().await;
    let session: Arc<dyn Session> =
        Arc::from(manager.start(spec_argv("blocked", idle())).await.unwrap());

    let writer = {
        let session = Arc::clone(&session);
        tokio::spawn(async move {
            // More than a pipe buffer, so the write parks inside `write_all` instead of returning.
            session.write(&vec![b'x'; 1 << 20]).await
        })
    };
    // Let the write reach the pipe, so `close` meets a writer that is already parked.
    tokio::time::sleep(Duration::from_millis(200)).await;

    let closed = tokio::time::timeout(Duration::from_secs(5), session.close()).await;
    assert!(
        closed.is_ok(),
        "close must end the process rather than wait behind a blocked writer"
    );
    closed.unwrap().unwrap();

    let Err(error) = writer.await.unwrap() else {
        panic!("a write into an ended process has nowhere to go");
    };
    assert_eq!(error.kind, ErrorKind::Conflict, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("stdin"));
    assert!(
        error.message.contains("process has ended"),
        "the writer was parked in the pipe, not turned away before it: {error}"
    );
}

#[tokio::test]
async fn a_process_that_ends_still_hands_over_what_it_wrote() {
    // The tail rule must not become a truncation rule: a child exits before its pumps have drained
    // the pipe, so the bytes written last are read after the exit is known.
    let manager = open().await;
    let session = manager
        .start(spec_argv("talker", shell("echo out && echo err 1>&2")))
        .await
        .unwrap();
    let (exit, output) = session.collect().await.unwrap();
    assert_eq!(exit.reason, ExitReason::Exited, "{exit:?}");
    assert_eq!(output.tail_lost, None, "a closed pipe is not a lost tail");
    let printed = String::from_utf8(text(&output.chunks, SessionStream::Stdout)).unwrap();
    assert!(printed.contains("out"), "{printed:?}");
    let complained = String::from_utf8(text(&output.chunks, SessionStream::Stderr)).unwrap();
    assert!(complained.contains("err"), "{complained:?}");
    manager.close().await.unwrap();
}

#[tokio::test]
async fn a_terminate_after_the_exit_keeps_buffered_output_readable() {
    // `terminate` stops the pumps even when the process is already gone; output the child wrote
    // before exiting must still be readable afterwards rather than dropped with the cancellation.
    let manager = open().await;
    let session = manager
        .start(spec_argv("buffered", shell("echo kept")))
        .await
        .unwrap();
    let exit = session.wait().await.unwrap();
    assert_eq!(exit.reason, ExitReason::Exited, "{exit:?}");
    session.terminate().await.unwrap();

    let output = drain(session.as_ref()).await;
    let printed = String::from_utf8(text(&output, SessionStream::Stdout)).unwrap();
    assert!(
        printed.contains("kept"),
        "terminate dropped output the child had already written: {output:?}"
    );
    manager.close().await.unwrap();
}

#[tokio::test]
async fn a_closed_manager_keeps_output_readable_through_a_held_handle() {
    // Releasing the boundary drops the manager's entries, not the log a held handle still reads.
    let manager = open().await;
    let session = manager
        .start(spec_argv("held", shell("echo held")))
        .await
        .unwrap();
    session.wait().await.unwrap();
    manager.close().await.unwrap();
    assert!(manager.list().await.unwrap().is_empty());

    let output = drain(session.as_ref()).await;
    let printed = String::from_utf8(text(&output, SessionStream::Stdout)).unwrap();
    assert!(
        printed.contains("held"),
        "a held handle lost the output the boundary closed over: {output:?}"
    );
}

#[tokio::test]
async fn a_session_without_input_still_refuses_writes_as_unsupported_after_terminate() {
    let manager = open().await;
    let session = manager
        .start(SessionSpec {
            id: "quiet".to_owned(),
            argv: idle(),
            stdin: false,
            ..SessionSpec::default()
        })
        .await
        .unwrap();
    let before = session.write(b"early").await.unwrap_err();
    assert_eq!(before.kind, ErrorKind::Unsupported, "{before:?}");
    session.terminate().await.unwrap();

    let after = session.write(b"late").await.unwrap_err();
    assert_eq!(
        after.kind,
        ErrorKind::Unsupported,
        "a session without an input side still has none after terminate: {after:?}"
    );
    assert_eq!(after.field.as_deref(), Some("stdin"));
    assert!(after.message.contains("no input side"), "{after}");
    manager.close().await.unwrap();
}

#[tokio::test]
async fn a_local_session_can_be_closed() {
    let manager = open().await;
    let session = manager.start(spec_argv("sleep", idle())).await.unwrap();
    session.close().await.unwrap();
    session.close().await.unwrap();
    let exit = session.wait().await.unwrap();
    assert_eq!(
        exit.reason,
        ExitReason::Terminated,
        "a handle that outlived its process would leak one: {exit:?}"
    );
    assert!(
        manager.list().await.unwrap()[0].exit.is_some(),
        "the manager sees the exit the handle produced"
    );
}

/// The tests that need something only Unix has.
///
/// A grandchild that keeps a pipe open is `&` in a shell, a bare `argv[0]` is resolved by `execvp`,
/// and `env` plus `HOME` are Unix's own; none of those has a spelling `cmd` also understands, so each
/// test here says why it cannot run elsewhere.
#[cfg(unix)]
mod processes {
    use std::collections::BTreeMap;

    use super::*;
    use crate::sandbox::EnvPolicy;

    #[tokio::test]
    async fn a_terminated_session_whose_descendant_holds_a_pipe_marks_the_tail_lost() {
        // A descendant inherited the write end, so the cancelled pump drains what is readable and
        // then cannot reach EOF. That must be reported as a possibly lost tail, never as a clean
        // end of output. The descendant writes a marker so the test terminates only after it is
        // running and holding the pipe, rather than racing the shell's fork.
        let manager = open().await;
        let script = format!("echo early; (echo held; {} 5) & wait", program("sleep"));
        let session = manager
            .start(spec("held-tail", &["/bin/sh", "-c", &script]))
            .await
            .unwrap();

        let mut cursor = 0;
        let mut printed = Vec::new();
        loop {
            let page = session.read(cursor, 4096).await.unwrap();
            cursor = page.next_seq;
            printed.extend(page.chunks.iter().flat_map(|chunk| chunk.bytes.clone()));
            let text = String::from_utf8_lossy(&printed);
            if text.contains("early") && text.contains("held") {
                break;
            }
        }
        assert!(cursor > 0, "the child wrote output before termination");

        session.terminate().await.unwrap();
        let tail = session.read(cursor, 4096).await.unwrap();
        assert!(tail.chunks.is_empty(), "{tail:?}");
        assert!(tail.eof, "{tail:?}");
        assert_eq!(
            tail.tail_lost,
            Some(cursor),
            "cancellation with a descendant holding the pipe must mark the tail lost: {tail:?}"
        );
        manager.close().await.unwrap();
    }

    #[tokio::test]
    async fn a_local_backend_can_enforce_an_environment_allow_list() {
        // `env` is a Unix program and `HOME` is a Unix variable, so neither has a Windows spelling.
        let mut inject = BTreeMap::new();
        inject.insert("PURR_KIT_INJECTED".to_owned(), "yes".to_owned());
        let confine = Confine {
            env: EnvPolicy {
                allow: vec!["HOME".to_owned()],
                inject,
            },
            ..Confine::default()
        };
        let manager = Sandbox::new(Local::new()).open(&confine).await.unwrap();
        let session = manager
            .start(spec_argv("env", vec![program("env")]))
            .await
            .unwrap();
        let (_, output) = session.collect().await.unwrap();

        let printed = String::from_utf8(text(&output.chunks, SessionStream::Stdout)).unwrap();
        let names: Vec<&str> = printed
            .lines()
            .filter_map(|line| line.split_once('=').map(|(name, _)| name))
            .collect();
        // A test that read no environment at all would pass the loop below for the wrong reason.
        assert!(names.contains(&"PURR_KIT_INJECTED"), "{printed}");
        assert!(names.contains(&"HOME"), "{printed}");
        let home = std::env::var("HOME").unwrap();
        assert!(
            printed.contains(&format!("HOME={home}")),
            "a listed variable is passed through: {printed}"
        );
        for name in &names {
            assert!(
                *name == "HOME" || *name == "PURR_KIT_INJECTED",
                "{name} is not on the allow-list, so the child must not see it:\n{printed}"
            );
        }
    }

    /// Whether one `PATH` value names an executable with this program name.
    ///
    /// The lookup `execvp` does, written out because the test's claim is about which `PATH` decides and
    /// this is the only way to say it without naming a platform.
    fn path_names(path: &std::ffi::OsStr, program: &str) -> bool {
        use std::os::unix::fs::PermissionsExt;

        std::env::split_paths(path).any(|dir| {
            std::fs::metadata(dir.join(program))
                .is_ok_and(|entry| entry.is_file() && entry.permissions().mode() & 0o111 != 0)
        })
    }

    #[tokio::test]
    async fn a_bare_program_name_resolves_against_the_callers_path() {
        // `PATH` and `execvp` are Unix's: a bare `argv[0]` is resolved through the calling process's
        // `PATH`, not a platform default, which is the rule this test pins.
        // The failure this guards: the doc said a child with no `PATH` resolved a bare `argv[0]` through a
        // platform default, so an allow-list that left `PATH` out looked independent of the host's own
        // environment. Every other test here names an absolute path, so nothing had checked it.
        let manager = open().await;
        let caller_path = std::env::var_os("PATH");
        let named = caller_path
            .as_deref()
            .is_some_and(|path| path_names(path, "sh"));

        let started = manager
            .start(spec("bare", &["sh", "-c", "printf ran"]))
            .await;

        match started {
            Ok(session) => {
                // A caller with no `PATH` of its own leaves the platform default to decide, which this
                // test cannot compute, so it judges only the run where the caller's `PATH` decides.
                assert!(
                    caller_path.is_none() || named,
                    "a bare argv started although the caller's PATH does not name it: {caller_path:?}"
                );
                let (exit, output) = session.collect().await.unwrap();
                assert_eq!(
                    text(&output.chunks, SessionStream::Stdout),
                    b"ran".to_vec(),
                    "the program the caller's PATH names is the one that ran"
                );
                assert_eq!(exit.code, Some(0), "{exit:?}");
            }
            Err(error) => {
                assert!(
                    !named,
                    "the caller's PATH names the program, so a bare argv must resolve: {error:?}"
                );
                assert_eq!(error.kind, ErrorKind::NotFound, "{error:?}");
                assert_eq!(error.field.as_deref(), Some("argv"));
            }
        }
    }

    #[tokio::test]
    async fn a_process_that_ends_while_a_grandchild_holds_its_pipes_ends_the_read() {
        // `&` backgrounds the grandchild, so this cannot run on a shell without it.
        // `sh` forks `sleep` and exits; the grandchild inherits both write ends, so the pipes never
        // close. Waiting for them would park the reader on a process that is already gone, which is
        // what `collect` did: it never returned. The tail is what stopping costs, and it is named.
        let manager = open().await;
        let session = manager
            .start(spec_argv(
                "orphan",
                shell(&format!("{} 2 & exit 0", program("sleep"))),
            ))
            .await
            .unwrap();

        let (exit, output) = session.collect().await.unwrap();
        assert_eq!(exit.reason, ExitReason::Exited, "{exit:?}");
        assert!(output.eof, "the read ends even though the pipes stay open");
        assert_eq!(
            output.tail_lost,
            Some(0),
            "the position the caller asked from is where the unreadable output starts: {output:?}"
        );
        assert_eq!(
            output.next_seq, 0,
            "a lost tail adds no output, so the cursor stays where it started: {output:?}"
        );
        // `dropped_before` names a prefix a backend discarded and this names a tail it abandoned; the
        // two are different ends of the same log and must not be confused for one another.
        assert_eq!(output.dropped_before, None, "{output:?}");

        // The grandchild is still running; ending the boundary must take the session with it rather
        // than leave it to the process table.
        manager.close().await.unwrap();
    }

    #[tokio::test]
    async fn a_tail_is_named_at_the_cursor_the_reader_had_reached() {
        // `&` keeps the grandchild alive past the shell, so this cannot run on a shell without it.
        // The failure this guards: the coordinate is the cursor the caller asked from, so a test
        // that only ever reads from zero cannot tell it apart from a constant zero.
        let manager = open().await;
        let session = manager
            .start(spec(
                "cursor",
                &[
                    "/bin/sh",
                    "-c",
                    &format!("read x; {} 2 & echo early", program("sleep")),
                ],
            ))
            .await
            .unwrap();

        // One byte and then the close: `read` returns what it got at end of input, which is what lets
        // the child reach its `echo`.
        session.write(b"x").await.unwrap();
        session.close_input().await.unwrap();

        let first = session.read(0, 4096).await.unwrap();
        assert_eq!(
            text(&first.chunks, SessionStream::Stdout),
            b"early\n".to_vec(),
            "the child writes this before it exits: {first:?}"
        );
        assert!(
            !first.eof,
            "the grandchild still holds the pipes: {first:?}"
        );
        let cursor = first.next_seq;
        assert!(cursor > 0, "the first page moved the cursor: {first:?}");

        let tail = session.read(cursor, 4096).await.unwrap();
        assert!(tail.chunks.is_empty(), "{tail:?}");
        assert!(tail.eof, "{tail:?}");
        assert_eq!(
            tail.tail_lost,
            Some(cursor),
            "the coordinate is where the reader stopped, not the start of the log: {tail:?}"
        );
        assert_ne!(
            tail.tail_lost,
            Some(0),
            "a tail at zero would be the coincidence this test exists to rule out"
        );
        manager.close().await.unwrap();
    }

    #[tokio::test]
    async fn closing_the_input_while_a_write_is_in_flight_answers_instead_of_waiting() {
        // A child that never reads fills its pipe, and the write that filled it parks while holding the
        // stdin handle. Waiting for that handle here would make `close_input` unavailable in exactly the
        // case a caller reaches for it — end the input so the child sees EOF — so it answers instead.
        let manager = open().await;
        let session: Arc<dyn Session> =
            Arc::from(manager.start(spec_argv("stuck", idle())).await.unwrap());

        let writer = {
            let session = Arc::clone(&session);
            tokio::spawn(async move { session.write(&vec![b'x'; 1 << 20]).await })
        };
        // Long enough for the pipe to fill and the write to park on it.
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            !writer.is_finished(),
            "the write should be parked on a full pipe"
        );

        let error = session.close_input().await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Conflict, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("stdin"), "{error:?}");

        session.terminate().await.unwrap();
        let _ = writer.await.unwrap();
        manager.close().await.unwrap();
    }

    #[tokio::test]
    async fn a_reader_that_keeps_up_is_unaffected_by_one_that_falls_behind() {
        // Two handles on one session, which is what two cursors on one log are. The writer is slow
        // (5 ms a line against a page that takes microseconds) so the reader that reads as it arrives
        // cannot lose ground: its whole run must be contiguous, while a reader that only looks at the
        // end sees where the output it can still read begins.
        let manager = Sandbox::new(Local::new())
            .open(&Confine {
                resources: Resources {
                    max_output_bytes: Some(4096),
                    ..Resources::default()
                },
                ..Confine::default()
            })
            .await
            .unwrap();
        // `echo` ends the line, so the payload is 120 bytes plus the newline the shell adds.
        let line = "0123456789".repeat(12);
        let pause = program("sleep");
        let session: Arc<dyn Session> = Arc::from(
            manager
                .start(spec(
                    "shared",
                    &[
                        "/bin/sh",
                        "-c",
                        &format!(
                            "i=0; while [ $i -lt 100 ]; do echo {line}; {pause} 0.005; i=$((i+1)); done"
                        ),
                    ],
                ))
                .await
                .unwrap(),
        );

        // The reader that keeps up: every sequence number, in order, with no gap reported.
        let mut cursor = 0;
        let mut seen = Vec::new();
        loop {
            let page = session.read(cursor, 1 << 20).await.unwrap();
            assert_eq!(
                page.dropped_before, None,
                "this reader never fell behind: {page:?}"
            );
            seen.extend(page.chunks.iter().map(|chunk| chunk.seq));
            cursor = page.next_seq;
            if page.eof {
                break;
            }
        }
        assert_eq!(
            seen,
            (0..cursor).collect::<Vec<u64>>(),
            "every chunk, in order"
        );

        // The reader that looked once, at the end: the beginning is gone, and the page says so.
        let behind = session.read(0, 1 << 20).await.unwrap();
        let Some(dropped) = behind.dropped_before else {
            panic!("the cap dropped the beginning: {behind:?}");
        };
        assert!(dropped > 0, "{behind:?}");
        assert_eq!(behind.chunks.first().map(|chunk| chunk.seq), Some(dropped));
        manager.close().await.unwrap();
    }

    #[tokio::test]
    async fn output_past_the_cap_is_dropped_and_the_page_names_what_it_missed() {
        // A command may print without limit, so the log keeps the newest output rather than all of it:
        // the room is the confine's cap, and the page says where the output a caller can still read
        // begins. A log that grew with its command would make the host's memory a property of whatever
        // it was asked to run.
        //
        // The cap is above one pump read on purpose. The newest chunk is kept even when it alone is over
        // the cap — a page has to carry something — so a cap below one read would hold a read's worth
        // instead of filling to the cap, and how much that is depends on how the pipes were scheduled.
        // Above one read, `held <= cap` is what the documented rules say rather than a number a load
        // decided. Eighty kilobytes through sixteen, so the drop is more than the boundary case.
        let manager = Sandbox::new(Local::new())
            .open(&Confine {
                resources: Resources {
                    max_output_bytes: Some(16 * 1024),
                    ..Resources::default()
                },
                ..Confine::default()
            })
            .await
            .unwrap();
        let session = manager
            .start(spec(
                "chatty",
                &[
                    "/bin/sh",
                    "-c",
                    "i=0; while [ $i -lt 2000 ]; do echo 0123456789012345678901234567890123456789; \
                     i=$((i+1)); done",
                ],
            ))
            .await
            .unwrap();

        let exit = session.wait().await.unwrap();
        assert_eq!(exit.reason, ExitReason::Exited, "{exit:?}");
        assert_eq!(exit.code, Some(0), "{exit:?}");

        // `eof` is the pipes' answer, so the log is only final once both pumps have ended: reading to
        // the end, from a cursor that is already past the gap, is what makes the page below the whole of
        // what the cap kept.
        let mut cursor = 0;
        loop {
            let page = session.read(cursor, 1 << 20).await.unwrap();
            cursor = page.next_seq;
            if page.eof {
                break;
            }
        }
        let page = session.read(0, 1 << 20).await.unwrap();
        assert!(page.eof, "{page:?}");
        let Some(dropped) = page.dropped_before else {
            panic!("the cap dropped the beginning: {page:?}");
        };
        assert!(dropped > 0, "{page:?}");
        assert_eq!(
            page.chunks.first().map(|chunk| chunk.seq),
            Some(dropped),
            "the page starts where it says the output was lost"
        );
        assert!(
            page.chunks.iter().all(|chunk| chunk.seq >= dropped),
            "nothing before the gap is handed over: {page:?}"
        );
        let held: usize = page.chunks.iter().map(|chunk| chunk.bytes.len()).sum();
        assert!(
            held <= 16 * 1024,
            "the log kept {held} bytes under a 16384-byte cap: {page:?}"
        );
        assert!(
            page.next_seq > dropped,
            "the drop is observable only if the cursor is past chunks that are gone: {page:?}"
        );
        manager.close().await.unwrap();
    }

    #[tokio::test]
    async fn a_session_cannot_raise_the_default_output_cap_to_unbounded() {
        // The failure this guards: a boundary that leaves `max_output_bytes` unset has the host's
        // one-mebibyte default, not an unlimited log; a session naming `u64::MAX` must be kept at the
        // default rather than turning the host's memory into a property of the session.
        let manager = open().await;
        let session = manager
            .start(SessionSpec {
                options: ExecOptions {
                    resources: Resources {
                        max_output_bytes: Some(u64::MAX),
                        ..Resources::default()
                    },
                    ..ExecOptions::default()
                },
                ..spec_argv(
                    "huge-cap",
                    vec![
                        "/bin/sh".to_owned(),
                        "-c".to_owned(),
                        "i=0; while [ $i -lt 30000 ]; do echo 0123456789012345678901234567890123456789; \
                         i=$((i+1)); done"
                            .to_owned(),
                    ],
                )
            })
            .await
            .unwrap();

        let exit = session.wait().await.unwrap();
        assert_eq!(exit.reason, ExitReason::Exited, "{exit:?}");
        assert_eq!(exit.code, Some(0), "{exit:?}");
        let mut cursor = 0;
        loop {
            let page = session.read(cursor, 1 << 20).await.unwrap();
            cursor = page.next_seq;
            if page.eof {
                break;
            }
        }
        let mut cursor = 0;
        let mut dropped_before = None;
        let mut held = 0usize;
        loop {
            let page = session.read(cursor, 1 << 20).await.unwrap();
            if dropped_before.is_none() {
                dropped_before = page.dropped_before;
            }
            held += page
                .chunks
                .iter()
                .map(|chunk| chunk.bytes.len())
                .sum::<usize>();
            cursor = page.next_seq;
            if page.eof {
                break;
            }
            assert!(cursor > 0, "a page that is not the end moves the cursor");
        }
        let Some(dropped) = dropped_before else {
            panic!("the default cap dropped nothing from more than a mebibyte");
        };
        assert!(dropped > 0, "{dropped}");
        assert!(
            held <= 1024 * 1024,
            "the log kept {held} bytes under the default one-mebibyte cap"
        );
        manager.close().await.unwrap();
    }

    #[tokio::test]
    async fn an_undeclared_cap_leaves_the_host_default_in_place() {
        // A cap nobody declared is not a cap of zero and not unlimited: the host keeps its own bound, so
        // a command that prints past it is still bounded by the host rather than by the caller's memory.
        //
        // `eof` is the pipes' answer rather than the child's: a child exits before its pumps have drained
        // what is already in the pipe, so one read taken the moment `wait` returns can still find both
        // streams open. Reading until `eof` is what makes the whole output what this test judges.
        let manager = open().await;
        let session = manager
            .start(spec_argv(
                "ordinary",
                vec![program("echo"), "hello".to_owned()],
            ))
            .await
            .unwrap();
        session.wait().await.unwrap();

        let mut chunks: Vec<OutputChunk> = Vec::new();
        let mut cursor = 0;
        loop {
            let page = session.read(cursor, 1 << 20).await.unwrap();
            // The default is one MiB, which nothing `echo` says can fill: a page that named a gap would
            // be a cap the caller never declared standing where the host's own bound does not.
            assert_eq!(
                page.dropped_before, None,
                "the host's default cap dropped output: {page:?}"
            );
            cursor = page.next_seq;
            chunks.extend(page.chunks);
            if page.eof {
                break;
            }
        }
        assert_eq!(
            text(&chunks, SessionStream::Stdout),
            b"hello\n".to_vec(),
            "the default cap lost nothing the child wrote"
        );
        manager.close().await.unwrap();
    }

    #[tokio::test]
    async fn an_abandoned_pipe_is_closed_rather_than_drained_into_a_discard() {
        // A grandchild that keeps writing keeps the pipes open. Once a reader has named the tail that
        // pipe has no consumer, so the pump must stop: reading on would consume whatever the writer
        // produces and throw it away, at the writer's rate and with no backpressure to slow it.
        //
        // The writer is observable rather than the pump: it writes one line to its own file and one to
        // the pipe per turn, so the moment the read end closes, the pipe write fails, the shell dies of
        // `SIGPIPE` and the file stops growing. Without the fix it runs to its full count.
        // A name the shell can take unquoted: no spaces, no colons.
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|since| since.as_millis())
            .unwrap_or_default();
        let tally = std::env::temp_dir().join(format!(
            "purr-kit-abandoned-{}-{nonce}.txt",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tally);
        // The writer is silent until the reader has named the tail: while it writes, the log always
        // has a page to hand over and the tail branch is never reached.
        let sleep = program("sleep");
        let shown = tally.display();
        let script = format!(
            "({sleep} 1; i=0; while [ $i -lt 200 ]; do echo spam; echo $i >> {shown}; i=$((i+1)); \
             {sleep} 0.02; done) & {sleep} 0.1; exit 0"
        );

        let manager = open().await;
        let session = manager
            .start(spec("chatty", &["/bin/sh", "-c", &script]))
            .await
            .unwrap();

        // The shell exits after 0.1s while the grandchild holds both pipes, so this reaches the tail.
        let mut cursor = 0;
        let tail = loop {
            let page = session.read(cursor, 4096).await.unwrap();
            cursor = page.next_seq;
            if page.eof {
                break page;
            }
        };
        assert!(tail.tail_lost.is_some(), "{tail:?}");

        // The writer starts a second after the shell, and turns every 20ms. Sample twice, a little
        // apart: if the pipe is still being drained the count keeps rising, and if it was closed the
        // writer is already dead of `SIGPIPE` and the count stands still.
        let lines_now = |tally: &std::path::Path| {
            std::fs::read_to_string(tally)
                .unwrap_or_default()
                .lines()
                .count()
        };
        tokio::time::sleep(Duration::from_millis(1200)).await;
        let first = lines_now(&tally);
        tokio::time::sleep(Duration::from_millis(400)).await;
        let second = lines_now(&tally);
        let _ = std::fs::remove_file(&tally);
        assert_eq!(
            second, first,
            "the writer was still writing after its reader stopped: {first} then {second} lines"
        );
        manager.close().await.unwrap();
    }

    #[tokio::test]
    async fn a_tail_that_was_called_lost_never_arrives_later() {
        // `&` schedules the write after the shell exits, so this cannot run on a shell without it.
        // The claim the field makes, tested the way a review broke it: a grandchild writes *after* the
        // page said the coordinate was unreadable. If the pumps kept it, a later read at that cursor
        // would hand back the very bytes the page called lost, and `eof` would go from true to false.
        let manager = open().await;
        let session = manager
            .start(spec(
                "late",
                &[
                    "/bin/sh",
                    "-c",
                    &format!("({} 1; echo late) & echo early", program("sleep")),
                ],
            ))
            .await
            .unwrap();

        let mut cursor = 0;
        let mut printed: Vec<u8> = Vec::new();
        let tail = loop {
            let page = session.read(cursor, 4096).await.unwrap();
            cursor = page.next_seq;
            printed.extend(page.chunks.iter().flat_map(|chunk| chunk.bytes.clone()));
            if page.eof {
                break page;
            }
        };
        assert_eq!(
            printed, b"early\n",
            "what the process wrote before it ended"
        );
        assert_eq!(tail.tail_lost, Some(1), "{tail:?}");

        // The grandchild writes a second later. The answer must stay what the page said.
        std::thread::sleep(Duration::from_millis(1500));
        let after = session.read(cursor, 4096).await.unwrap();
        assert!(
            after.chunks.is_empty(),
            "the lost tail arrived anyway: {after:?}"
        );
        assert!(after.eof, "{after:?}");
        assert_eq!(after.tail_lost, Some(cursor), "{after:?}");
        manager.close().await.unwrap();
    }
}
