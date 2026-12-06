//! What one request through the bwrap egress proxy costs.
//!
//! `benches/hosts.rs` measures opening a boundary and starting a session; this measures what a
//! session's own traffic pays once a boundary is open. The host-side proxy is
//! `pub(in crate::sandbox::host)`, so the only public way to reach it is the way a sandboxed process
//! does: a real `bwrap` boundary in `NetMode::AllowList`, the `socat` bridge the bwrap host starts,
//! and the proxy's loopback port.
//!
//! Each row is a set of whole sessions — a `bwrap` start plus the bridge's `socat` and shell —
//! running a shell loop of N requests. The row prints the median session's time divided by N, so
//! the fixed start is amortised rather than measured per sample:
//!
//! - `allowed` is N requests the policy permits: one `socat` per request inside the sandbox connects
//!   to the bridge, the bridge reaches the host proxy, and the proxy dials the upstream listener in
//!   this process and relays its answer.
//! - `denied` is the same loop against a port the policy does not name: the proxy answers `403`
//!   before it dials anything, so the difference between the two slopes is the dial and the relay,
//!   with the policy check and the sandbox-side client in both.
//!
//! N is 20 and 200, and the slope `(t200 - t20) / 180` is the per-request cost with the fixed start
//! removed. What every row includes: one `socat` process per request inside the sandbox, its
//! loopback TCP connection to the bridge, the bridge's own `socat`, the proxy's parsing and policy,
//! and the response travelling back. `allowed` also includes the proxy's dial to the upstream and
//! the origin's answer; `denied` includes neither. Opening the boundary is outside every row.
//!
//! The upstream is a listener in this process. It is part of `allowed` because the proxy dials it;
//! it is not part of `denied`, which never leaves the proxy. The rows are interleaved, one N=20 and
//! one N=200 session per row per sample, and each row is the median of seven sessions: a single
//! sample on a shared machine measures the machine, and the interleaving keeps the difference
//! between the rows from being a difference between two moments.
//!
//! The client is a plain `socat -`, which shuts down its write side once the request has been read
//! from the pipe. The proxy answers that half-close because `host::proxy` sets hyper's
//! `half_close`; before that it answered nothing at all, and `tests/bwrap_host.rs` only found it on
//! a machine with `socat` installed.
//!
//! Run with `cargo bench --features sandbox-bwrap --bench proxy`. `socat` has to be on `PATH` (or
//! in `/run/current-system/sw/bin`): the host probes for it at `open`, and a session's environment
//! is empty, so this benchmark names both `socat` and `sh` by absolute path.

fn main() {
    #[cfg(all(feature = "sandbox-bwrap", target_os = "linux"))]
    if let Err(message) = linux::run() {
        eprintln!("proxy benchmark: {message}");
        std::process::exit(1);
    }

    #[cfg(not(all(feature = "sandbox-bwrap", target_os = "linux")))]
    eprintln!("the egress proxy benchmark needs `sandbox-bwrap` on Linux");
}

#[cfg(all(feature = "sandbox-bwrap", target_os = "linux"))]
mod linux {
    use std::io::{Read, Write};
    use std::net::{Shutdown, TcpListener};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use purr_kit::sandbox::host::bwrap::Bwrap;
    use purr_kit::sandbox::{
        Confine, Files, NetMode, NetPolicy, Sandbox, SessionManager, SessionOutput, SessionSpec,
        SessionStream,
    };

    /// The request counts the rows report.
    const REQUESTS: [usize; 2] = [20, 200];

    /// Sessions per request count; the median is reported.
    ///
    /// Seven rather than the twenty `hosts.rs` uses: a session here runs up to two hundred
    /// processes, so twenty of them would measure the machine for longer than the number is worth.
    const SAMPLES: usize = 7;

    /// The most one session may take before it is a failed fixture rather than a slow row.
    const SESSION_LIMIT: Duration = Duration::from_secs(180);

    /// The loopback port the bwrap host's bridge listens on inside the sandbox.
    ///
    /// Fixed by the host rather than chosen here; `ProxyEndpoint` is private, so this is the one
    /// number the public side sees.
    const BRIDGE_PORT: u16 = 18_080;

    /// A port no policy in this bench allows, for the denied row.
    const DENIED_PORT: u16 = 1;

    /// One HTTP/1.1 answer with a two-byte body, which is what the proxy relays in `allowed`.
    const ANSWER: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";

    pub(super) fn run() -> Result<(), String> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| format!("no tokio runtime: {error}"))?;
        let upstream =
            Upstream::start().map_err(|error| format!("no upstream listener: {error}"))?;
        let manager = open(&runtime, upstream.port())?;
        let rows = measure_rows(&runtime, &manager, &upstream);
        let closed = runtime
            .block_on(manager.close())
            .map_err(|error| format!("the boundary did not close: {error}"));
        // `upstream` is dropped after `closed` is read, so the listener is stopped on both paths.
        rows?;
        closed
    }

    /// A boundary with one permitted destination, and a read list that covers what a shell and
    /// `socat` need to run in it.
    fn open(
        runtime: &tokio::runtime::Runtime,
        upstream_port: u16,
    ) -> Result<Arc<dyn SessionManager>, String> {
        let bwrap = Bwrap::new();
        // A narrowed boundary starts from an empty root, and the host refuses a read list that does
        // not cover its base paths. Those paths are taken from the host rather than hard-coded, and
        // the profile directory is added because this machine keeps `sh` and `socat` there before
        // their store paths are resolved.
        let mut read: Vec<String> = bwrap
            .base_paths()
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect();
        read.push("/run/current-system/sw/bin".to_owned());
        let confine = Confine {
            files: Files {
                read,
                write: Vec::new(),
                read_only: true,
            },
            net: NetPolicy {
                mode: NetMode::AllowList,
                allow_hosts: vec![format!("127.0.0.1:{upstream_port}")],
                ..NetPolicy::default()
            },
            ..Confine::default()
        };
        runtime
            .block_on(Sandbox::new(bwrap).open(&confine))
            .map_err(|error| format!("the boundary did not open: {error}"))
    }

    fn measure_rows(
        runtime: &tokio::runtime::Runtime,
        manager: &Arc<dyn SessionManager>,
        upstream: &Upstream,
    ) -> Result<(), String> {
        let socat = find_program("socat").ok_or_else(|| {
            "`socat` is not on PATH or in /run/current-system/sw/bin; the host probes for it and \
             the sandbox needs it, so there is no fixture to measure"
                .to_owned()
        })?;
        let shell = find_program("sh").ok_or_else(|| {
            "`sh` is not on PATH or in /run/current-system/sw/bin; a session's environment is \
             empty, so the benchmark cannot start its loop"
                .to_owned()
        })?;

        // One request before the first row: the first bwrap start on a cold page cache is slower
        // than every later one, and that difference would land in the N=20 measurement.
        let warm_up = SessionSpec {
            id: "warm-up".to_owned(),
            argv: vec![
                shell.to_string_lossy().into_owned(),
                "-c".to_owned(),
                script(&socat, 1, upstream.port()),
            ],
            ..SessionSpec::default()
        };
        let (_, output) = timed(runtime, manager, warm_up)?;
        if text(&output, SessionStream::Stdout)
            .matches("HTTP/1.1 200")
            .count()
            != 1
        {
            return Err("the warm-up request got no 200 answer".to_owned());
        }

        let allowed = Target {
            label: "allowed",
            port: upstream.port(),
            status: "HTTP/1.1 200",
        };
        let denied = Target {
            label: "denied",
            port: DENIED_PORT,
            status: "HTTP/1.1 403",
        };

        let mut allowed_small = Vec::with_capacity(SAMPLES);
        let mut allowed_large = Vec::with_capacity(SAMPLES);
        let mut denied_small = Vec::with_capacity(SAMPLES);
        let mut denied_large = Vec::with_capacity(SAMPLES);
        for sample in 0..SAMPLES {
            let heard = upstream.handled();
            let (small, large) = pair(runtime, manager, &shell, &socat, &allowed, sample)?;
            let dialled = upstream.handled() - heard;
            let expected = REQUESTS.iter().sum::<usize>();
            if dialled != expected {
                return Err(format!(
                    "allowed sample {sample}: the upstream heard {dialled} request(s), not {expected}"
                ));
            }
            allowed_small.push(small);
            allowed_large.push(large);

            // Interleaved with `allowed` so both rows meet the same machine, and checked here
            // rather than after the loop so a refusal that dialled is caught at the request that
            // did it rather than as a difference in a total.
            let heard = upstream.handled();
            let (small, large) = pair(runtime, manager, &shell, &socat, &denied, sample)?;
            if upstream.handled() != heard {
                return Err(format!(
                    "denied sample {sample}: the proxy dialled the upstream before refusing"
                ));
            }
            denied_small.push(small);
            denied_large.push(large);
        }

        let allowed = summarize(allowed_small, allowed_large);
        let denied = summarize(denied_small, denied_large);

        report_row(
            &format!("allowed: {} requests", REQUESTS[0]),
            allowed.small,
            REQUESTS[0],
        );
        report_row(
            &format!("allowed: {} requests", REQUESTS[1]),
            allowed.large,
            REQUESTS[1],
        );
        report_slope("allowed: slope (180 requests)", allowed.slope);
        report_row(
            &format!("denied: {} requests", REQUESTS[0]),
            denied.small,
            REQUESTS[0],
        );
        report_row(
            &format!("denied: {} requests", REQUESTS[1]),
            denied.large,
            REQUESTS[1],
        );
        report_slope("denied: slope (180 requests)", denied.slope);
        let relay = allowed.slope.as_secs_f64() - denied.slope.as_secs_f64();
        println!(
            "{:<46} {:>10.1} µs/request",
            "relay: allowed slope - denied slope",
            relay * 1e6
        );
        Ok(())
    }

    /// What a row targets and what answer it should produce.
    struct Target<'a> {
        label: &'a str,
        port: u16,
        status: &'a str,
    }

    /// The medians a row reports, and the per-pair slope that cancels a drifting machine.
    struct Timings {
        small: Duration,
        large: Duration,
        slope: Duration,
    }

    /// One N=20 session and one N=200 session, back to back.
    fn pair(
        runtime: &tokio::runtime::Runtime,
        manager: &Arc<dyn SessionManager>,
        shell: &Path,
        socat: &Path,
        target: &Target<'_>,
        sample: usize,
    ) -> Result<(Duration, Duration), String> {
        let small = session(runtime, manager, shell, socat, target, REQUESTS[0], sample)?;
        let large = session(runtime, manager, shell, socat, target, REQUESTS[1], sample)?;
        Ok((small, large))
    }

    /// The medians of each count, and the median of the per-pair slopes.
    fn summarize(small: Vec<Duration>, large: Vec<Duration>) -> Timings {
        let spread = (REQUESTS[1] - REQUESTS[0]) as u32;
        let slopes = small
            .iter()
            .zip(&large)
            .map(|(small, large)| (*large - *small) / spread)
            .collect();
        Timings {
            small: median(small),
            large: median(large),
            slope: median(slopes),
        }
    }

    /// One session of `requests` requests, timed and checked for the expected answer.
    fn session(
        runtime: &tokio::runtime::Runtime,
        manager: &Arc<dyn SessionManager>,
        shell: &Path,
        socat: &Path,
        target: &Target<'_>,
        requests: usize,
        sample: usize,
    ) -> Result<Duration, String> {
        let spec = SessionSpec {
            id: format!("{}-{requests}-{sample}", target.label),
            argv: vec![
                shell.to_string_lossy().into_owned(),
                "-c".to_owned(),
                script(socat, requests, target.port),
            ],
            ..SessionSpec::default()
        };
        let (elapsed, output) = timed(runtime, manager, spec)?;
        let stdout = text(&output, SessionStream::Stdout);
        let seen = stdout.matches(target.status).count();
        if seen != requests {
            let stderr = text(&output, SessionStream::Stderr);
            return Err(format!(
                "{}-{requests}-{sample}: expected {requests} {} answer(s), saw {seen}\n\
                 stdout: {stdout}\nstderr: {stderr}",
                target.label, target.status
            ));
        }
        Ok(elapsed)
    }

    /// The shell loop, spelled with absolute paths because the session has no `PATH`.
    ///
    /// `socat -` half-closes its write side when the `printf` ends, which is the case that used to
    /// lose the answer; the row now depends on the proxy answering it.
    fn script(socat: &Path, requests: usize, port: u16) -> String {
        let request = format!(
            "GET http://127.0.0.1:{port}/ HTTP/1.1\\r\\nHost: 127.0.0.1:{port}\\r\\n\
             Connection: close\\r\\n\\r\\n"
        );
        format!(
            "i=0; while [ \"$i\" -lt {requests} ]; do \
             printf '{request}' | {} - TCP:127.0.0.1:{BRIDGE_PORT}; i=$((i+1)); done",
            quote(socat)
        )
    }

    /// One session, timed from `start` to the collected end.
    ///
    /// A timeout ends the fixture rather than the row: the boundary is closed by the caller, which
    /// is what reaches a session that is still running.
    fn timed(
        runtime: &tokio::runtime::Runtime,
        manager: &Arc<dyn SessionManager>,
        spec: SessionSpec,
    ) -> Result<(Duration, SessionOutput), String> {
        let started = Instant::now();
        let session = runtime
            .block_on(manager.start(spec))
            .map_err(|error| format!("a session did not start: {error}"))?;
        let collected = runtime
            .block_on(async { tokio::time::timeout(SESSION_LIMIT, session.collect()).await });
        let elapsed = started.elapsed();
        match collected {
            Ok(Ok((exit, output))) => {
                if exit.code != Some(0) {
                    let stderr = text(&output, SessionStream::Stderr);
                    return Err(format!(
                        "a session ended with {:?} rather than 0: {stderr}",
                        exit.code
                    ));
                }
                Ok((elapsed, output))
            }
            Ok(Err(error)) => Err(format!("a session's output could not be read: {error}")),
            Err(_) => Err(format!(
                "a session did not end within {}s",
                SESSION_LIMIT.as_secs()
            )),
        }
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

    /// The median of a few runs: a single sample on a shared machine measures the machine.
    fn median(mut samples: Vec<Duration>) -> Duration {
        samples.sort();
        samples[samples.len() / 2]
    }

    fn report_row(label: &str, elapsed: Duration, requests: usize) {
        println!(
            "{label:<46} {:>10.1} µs total {:>10.1} µs/request",
            elapsed.as_secs_f64() * 1e6,
            elapsed.as_secs_f64() * 1e6 / requests as f64
        );
    }

    fn report_slope(label: &str, elapsed: Duration) {
        println!(
            "{label:<46} {:>10.1} µs/request",
            elapsed.as_secs_f64() * 1e6
        );
    }

    /// A path the shell reads back verbatim.
    fn quote(path: &Path) -> String {
        format!("'{}'", path.to_string_lossy().replace('\'', "'\\''"))
    }

    /// The absolute path of a program, searched the way the host's own probe searches for it.
    ///
    /// The environment a session sees is empty, so a program the benchmark starts is named by this
    /// path rather than by a bare name. `/run/current-system/sw/bin` is the Nix profile's bin
    /// directory; canonicalisation resolves a link there into the store the read list carries.
    fn find_program(name: &str) -> Option<PathBuf> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(path) = std::env::var_os("PATH") {
            candidates.extend(std::env::split_paths(&path).map(|dir| dir.join(name)));
        }
        for dir in [
            "/usr/bin",
            "/bin",
            "/usr/local/bin",
            "/run/current-system/sw/bin",
        ] {
            candidates.push(Path::new(dir).join(name));
        }
        candidates.into_iter().find_map(|candidate| {
            let candidate = std::fs::canonicalize(candidate).ok()?;
            candidate.is_file().then_some(candidate)
        })
    }

    /// A loopback origin that answers every request with [`ANSWER`].
    ///
    /// It runs in this process rather than in the sandbox, so the proxy's `dial` reaches a real
    /// socket and the row includes the dial. One connection per request is what the proxy opens.
    struct Upstream {
        port: u16,
        handled: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        thread: Option<thread::JoinHandle<()>>,
    }

    impl Upstream {
        fn start() -> std::io::Result<Self> {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let port = listener.local_addr()?.port();
            let handled = Arc::new(AtomicUsize::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let thread = {
                let handled = Arc::clone(&handled);
                let stop = Arc::clone(&stop);
                thread::spawn(move || accept(listener, handled, stop))
            };
            Ok(Self {
                port,
                handled,
                stop,
                thread: Some(thread),
            })
        }

        fn port(&self) -> u16 {
            self.port
        }

        /// How many connections the origin has accepted, which is one per permitted request.
        fn handled(&self) -> usize {
            self.handled.load(Ordering::Relaxed)
        }
    }

    impl Drop for Upstream {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            // One more connection wakes the accept that is parked on the listener; the loop reads
            // the flag before it answers it.
            let _ = std::net::TcpStream::connect(("127.0.0.1", self.port));
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    fn accept(listener: TcpListener, handled: Arc<AtomicUsize>, stop: Arc<AtomicBool>) {
        loop {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if stop.load(Ordering::Relaxed) {
                break;
            }
            handled.fetch_add(1, Ordering::Relaxed);
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
            read_head(&mut stream);
            let _ = stream.write_all(ANSWER);
            let _ = stream.flush();
            let _ = stream.shutdown(Shutdown::Write);
        }
    }

    fn read_head(stream: &mut std::net::TcpStream) {
        let mut head = Vec::new();
        let mut chunk = [0u8; 1024];
        while !head.windows(4).any(|window| window == b"\r\n\r\n") {
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(read) => head.extend_from_slice(&chunk[..read]),
            }
        }
    }
}
