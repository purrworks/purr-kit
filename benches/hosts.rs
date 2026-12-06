//! What opening a boundary and starting a session costs on each host.
//!
//! `benches/log.rs` measures replaying output and `benches/remote.rs` measures the wire. Neither
//! answers the question a deployment asks first: what does it cost to *open* one, and what does it
//! cost to *start* something in it. Those are the two rows here, once per host.
//!
//! A `main` that selects a host with `--host=local|bwrap|seatbelt` rather than three bench targets:
//! each host is compiled for one platform, and three `[[bench]]` entries would be three targets a
//! platform cannot build. This file names each host behind its own `cfg`, so a build carries the
//! hosts it can run and says so for the rest.
//!
//! What is in each row:
//!
//! - `open` is `Backend::open`, including the host's probe — bwrap runs `bwrap --version` and the
//!   namespace flags once, and a narrowed read list is checked against the runtime paths. The probe
//!   is part of the price a caller pays, so it is not cached away for the bench.
//! - `start to exit` is `SessionManager::start` plus `Session::wait` of a command that does nothing,
//!   which is the cost of a process under the boundary rather than of the boundary itself.
//!
//! Run with `cargo bench --features sandbox-local --bench hosts -- --host=local`, or
//! `cargo bench --features sandbox-bwrap --bench hosts -- --host=bwrap` on Linux.

#![expect(
    clippy::expect_used,
    reason = "a benchmark that cannot build its fixture has no number to report"
)]

/// Whether this build has a host whose `open` can run here.
fn platform_host() -> bool {
    cfg!(feature = "sandbox-local")
        || cfg!(all(feature = "sandbox-bwrap", target_os = "linux"))
        || cfg!(all(feature = "sandbox-seatbelt", target_os = "macos"))
}

fn main() {
    if !platform_host() {
        // A build with no host has nothing to measure, and the rows below would be dead code in it.
        eprintln!("no host to measure: enable sandbox-local, or the host this platform has");
        return;
    }
    let host = std::env::args()
        .find_map(|argument| argument.strip_prefix("--host=").map(str::to_owned))
        .unwrap_or_else(|| "local".to_owned());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let rows = match host.as_str() {
        "local" => local::rows(&runtime),
        "bwrap" => bwrap::rows(&runtime),
        "seatbelt" => seatbelt::rows(&runtime),
        other => {
            eprintln!("unknown host {other:?}: local, bwrap or seatbelt");
            std::process::exit(2);
        }
    };
    #[cfg(any(
        feature = "sandbox-local",
        all(feature = "sandbox-bwrap", target_os = "linux"),
        all(feature = "sandbox-seatbelt", target_os = "macos")
    ))]
    for (label, elapsed) in rows {
        report(&label, elapsed);
    }
    // Without a host there is nothing to print, and the rows are empty by construction.
    let _ = rows;
}

/// The two rows, over whatever backend this build's host module built.
#[cfg(any(
    feature = "sandbox-local",
    all(feature = "sandbox-bwrap", target_os = "linux"),
    all(feature = "sandbox-seatbelt", target_os = "macos")
))]
fn measure<B: purr_kit::sandbox::Backend + 'static>(
    runtime: &tokio::runtime::Runtime,
    name: &str,
    backend: B,
    confine: purr_kit::sandbox::Confine,
) -> Vec<(String, std::time::Duration)> {
    use purr_kit::sandbox::{Sandbox, SessionSpec};

    let sandbox = Sandbox::new(backend);
    let opened = time_rows(20, || {
        let manager = runtime
            .block_on(sandbox.open(std::hint::black_box(&confine)))
            .expect("a boundary");
        runtime.block_on(manager.close()).expect("a close");
    });

    // One boundary for the start rows: opening one per sample would measure `open` twice.
    let manager = runtime
        .block_on(sandbox.open(&confine))
        .expect("a boundary for the start rows");
    let spec = SessionSpec {
        argv: if cfg!(windows) {
            vec!["cmd".to_owned(), "/C".to_owned(), "exit 0".to_owned()]
        } else {
            vec!["/bin/sh".to_owned(), "-c".to_owned(), ":".to_owned()]
        },
        ..SessionSpec::default()
    };
    let started = time_rows(20, || {
        let session = runtime
            .block_on(manager.start(std::hint::black_box(spec.clone())))
            .expect("a session");
        runtime.block_on(session.wait()).expect("an exit");
        runtime.block_on(session.close()).expect("a close");
    });
    runtime.block_on(manager.close()).expect("a close");

    vec![
        (format!("{name}: open a boundary"), opened),
        (format!("{name}: start a session and see it exit"), started),
    ]
}

/// The median of a few runs: a single sample on a shared machine measures the machine.
#[cfg(any(
    feature = "sandbox-local",
    all(feature = "sandbox-bwrap", target_os = "linux"),
    all(feature = "sandbox-seatbelt", target_os = "macos")
))]
fn median(mut samples: Vec<std::time::Duration>) -> std::time::Duration {
    samples.sort();
    samples[samples.len() / 2]
}

#[cfg(any(
    feature = "sandbox-local",
    all(feature = "sandbox-bwrap", target_os = "linux"),
    all(feature = "sandbox-seatbelt", target_os = "macos")
))]
fn time_rows(runs: usize, mut work: impl FnMut()) -> std::time::Duration {
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = std::time::Instant::now();
        work();
        samples.push(start.elapsed());
    }
    median(samples)
}

#[cfg(any(
    feature = "sandbox-local",
    all(feature = "sandbox-bwrap", target_os = "linux"),
    all(feature = "sandbox-seatbelt", target_os = "macos")
))]
fn report(label: &str, elapsed: std::time::Duration) {
    println!("{label:<46} {:>10.1} µs", elapsed.as_secs_f64() * 1e6);
}

mod local {
    #[cfg(feature = "sandbox-local")]
    pub(super) fn rows(runtime: &tokio::runtime::Runtime) -> Vec<(String, std::time::Duration)> {
        super::measure(
            runtime,
            "local",
            purr_kit::sandbox::host::local::Local::new(),
            purr_kit::sandbox::Confine::default(),
        )
    }

    #[cfg(not(feature = "sandbox-local"))]
    pub(super) fn rows(_runtime: &tokio::runtime::Runtime) -> Vec<(String, std::time::Duration)> {
        eprintln!("the local host needs `--features sandbox-local`");
        Vec::new()
    }
}

mod bwrap {
    #[cfg(all(feature = "sandbox-bwrap", target_os = "linux"))]
    pub(super) fn rows(runtime: &tokio::runtime::Runtime) -> Vec<(String, std::time::Duration)> {
        super::measure(
            runtime,
            "bwrap",
            purr_kit::sandbox::host::bwrap::Bwrap::new(),
            purr_kit::sandbox::Confine::default(),
        )
    }

    #[cfg(not(all(feature = "sandbox-bwrap", target_os = "linux")))]
    pub(super) fn rows(_runtime: &tokio::runtime::Runtime) -> Vec<(String, std::time::Duration)> {
        eprintln!("the bwrap host needs `--features sandbox-bwrap` on Linux");
        Vec::new()
    }
}

mod seatbelt {
    #[cfg(all(feature = "sandbox-seatbelt", target_os = "macos"))]
    pub(super) fn rows(runtime: &tokio::runtime::Runtime) -> Vec<(String, std::time::Duration)> {
        super::measure(
            runtime,
            "seatbelt",
            purr_kit::sandbox::host::seatbelt::Seatbelt::new(),
            purr_kit::sandbox::Confine::default(),
        )
    }

    #[cfg(not(all(feature = "sandbox-seatbelt", target_os = "macos")))]
    pub(super) fn rows(_runtime: &tokio::runtime::Runtime) -> Vec<(String, std::time::Duration)> {
        eprintln!("the seatbelt host needs `--features sandbox-seatbelt` on macOS");
        Vec::new()
    }
}
