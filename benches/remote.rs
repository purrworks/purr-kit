//! What a boundary on the far side of a socket costs, per operation.
//!
//! A plain `main` rather than a criterion harness, for the reason `benches/skill.rs` gives: the rows
//! that matter are five, and a dependency to print them would be the largest thing in the crate.
//!
//! What is measured is the round trip and nothing else: an `Endpoint` over an `Arc`, a `UnixListener`
//! with an accept loop, and a `Remote` driving a real `local` host through it. A unix socket rather
//! than loopback TCP, because a TCP row would measure the machine's stack on top of the protocol. The
//! reader who wants to know what the wire costs compares these rows with `benches/log.rs`, which pays
//! the same calls in process.
//!
//! What the rows are:
//!
//! - `capabilities (connect)` is a whole connection: the client is built, `ring` is already installed,
//!   and one request names the boundary the far side enforces. Every later row starts after this.
//! - `open and close a boundary` is two requests, which is the protocol's own overhead with no output
//!   and no process in it.
//! - `a write` is one request carrying 64 bytes, against a shell that reads until its input closes.
//! - `one page (64 KiB)` is one request carrying a full page, which is the size `read` asks for.
//! - `start to exit` is a process: `start` waits for the far side's answer, `wait` polls the session's
//!   state with the backoff the client uses, so this row is where that backoff shows.
//!
//! Run with `cargo bench --features sandbox-local,sandbox-remote,sandbox-serve`.

#![expect(
    clippy::expect_used,
    reason = "a benchmark that cannot build its fixture has no number to report"
)]

fn main() {
    #[cfg(unix)]
    unix::run();

    #[cfg(not(unix))]
    println!("this benchmark drives a unix socket, which this platform does not have");
}

#[cfg(unix)]
mod unix {
    use std::hint::black_box;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use purr_kit::sandbox::host::local::Local;
    use purr_kit::sandbox::host::remote::{Remote, RemoteTarget};
    use purr_kit::sandbox::proto::Credential;
    use purr_kit::sandbox::serve::Endpoint;
    use purr_kit::sandbox::{Confine, Sandbox, SessionSpec};
    use tokio::net::UnixListener;

    /// Bytes one write row carries: long enough to be a line a caller would send.
    const LINE: &[u8] = b"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\n";

    /// The median of a few runs: a single sample on a shared machine measures the machine.
    fn median(mut samples: Vec<Duration>) -> Duration {
        samples.sort();
        samples[samples.len() / 2]
    }

    fn time_rows(runs: usize, mut work: impl FnMut()) -> Duration {
        let mut samples = Vec::with_capacity(runs);
        for _ in 0..runs {
            let start = Instant::now();
            work();
            samples.push(start.elapsed());
        }
        median(samples)
    }

    fn report(label: &str, elapsed: Duration) {
        println!("{label:<46} {:>10.1} µs", elapsed.as_secs_f64() * 1e6);
    }

    /// A command line that fills a page and exits, so the read row has output to ask for.
    fn printer() -> Vec<String> {
        vec![
            "sh".to_owned(),
            "-c".to_owned(),
            "i=0; while [ \"$i\" -lt 4096 ]; do printf '0123456789abcdef'; i=$((i+1)); done"
                .to_owned(),
        ]
    }

    /// A command line that reads its input until it closes, so the write row has somewhere to go.
    fn consumer() -> Vec<String> {
        vec![
            "sh".to_owned(),
            "-c".to_owned(),
            "while IFS= read -r line; do :; done".to_owned(),
        ]
    }

    fn session(id: &str, argv: Vec<String>) -> SessionSpec {
        SessionSpec {
            id: id.to_owned(),
            argv,
            ..SessionSpec::default()
        }
    }

    pub(super) fn run() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime");

        let socket: PathBuf =
            std::env::temp_dir().join(format!("purr-kit-bench-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&socket);

        // Setup is awaited once; every row below is a plain loop on this thread, which is why the
        // accept loop and the connections it serves make progress: `block_on` drives them all.
        let (sandbox, boundary, printer, consumer) = runtime.block_on(async {
            let endpoint = Arc::new(Endpoint::new(Sandbox::new(Local::new())));
            let listener = UnixListener::bind(&socket).expect("a socket");
            tokio::spawn(async move {
                while let Ok((stream, _)) = listener.accept().await {
                    let endpoint = Arc::clone(&endpoint);
                    tokio::spawn(async move {
                        let _ = endpoint.serve(stream).await;
                    });
                }
            });

            let remote = Remote::connect(RemoteTarget::uds(&socket), Credential::None)
                .await
                .expect("a connection");
            let sandbox = Sandbox::new(remote);
            let boundary = sandbox.open(&Confine::default()).await.expect("a boundary");

            let printer = boundary
                .start(session("printer", printer()))
                .await
                .expect("a session");
            printer.wait().await.expect("an exit");

            let consumer = boundary
                .start(SessionSpec {
                    stdin: true,
                    ..session("consumer", consumer())
                })
                .await
                .expect("a session");
            (sandbox, boundary, printer, consumer)
        });

        report(
            "capabilities (connect)",
            time_rows(50, || {
                black_box(
                    runtime
                        .block_on(Remote::connect(
                            RemoteTarget::uds(&socket),
                            Credential::None,
                        ))
                        .expect("a connection"),
                );
            }),
        );

        report(
            "open and close a boundary",
            time_rows(50, || {
                let boundary = runtime
                    .block_on(sandbox.open(&Confine::default()))
                    .expect("a boundary");
                runtime.block_on(boundary.close()).expect("a close");
            }),
        );

        report(
            "a write",
            time_rows(200, || {
                runtime.block_on(consumer.write(LINE)).expect("a write");
            }),
        );

        report(
            "one page (64 KiB)",
            time_rows(200, || {
                black_box(runtime.block_on(printer.read(0, 64 * 1024))).expect("a page");
            }),
        );

        report(
            "start to exit",
            time_rows(20, || {
                let started = runtime
                    .block_on(boundary.start(session(
                        "exit",
                        vec!["sh".to_owned(), "-c".to_owned(), "true".to_owned()],
                    )))
                    .expect("a session");
                runtime.block_on(started.wait()).expect("an exit");
            }),
        );

        let _ = std::fs::remove_file(&socket);
        runtime.shutdown_background();
    }
}
