//! What the wire vocabulary costs to encode and decode, at the size the wire allows.
//!
//! `benches/remote.rs` measures the round trip over a socket, which is the protocol plus the IPC.
//! These rows are the protocol alone: a `BoundaryRequest`, a `SessionRequest`, and one `OutputPage`
//! at the 64 KiB cap the encoder refuses to exceed. A change to the shapes — a new optional field,
//! a different chunk encoding — shows up here without a socket in the way.
//!
//! The page is the interesting one: base64 is the only encoding a chunk's bytes have on this wire,
//! and the cap is what keeps one answer from being unbounded. The `decode` row includes the cap
//! check, because that is the cost a caller pays, not the JSON parse alone.
//!
//! Run with `cargo bench --features sandbox-remote --bench proto`.

#![expect(
    clippy::expect_used,
    reason = "a benchmark that cannot build its fixture has no number to report"
)]

use std::hint::black_box;
use std::time::{Duration, Instant};

use purr_kit::sandbox::proto::{BoundaryRequest, OutputPage, SessionRequest};
use purr_kit::sandbox::{Confine, SessionSpec};

/// The most one page may carry, which is the encoder's own limit.
const PAGE: usize = 64 * 1024;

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

/// One full page, as the endpoint would encode it: one chunk, at the cap.
fn page() -> OutputPage {
    use base64::Engine as _;
    OutputPage {
        next_seq: 1,
        chunks: vec![purr_kit::sandbox::proto::WireChunk {
            seq: 0,
            stream: purr_kit::sandbox::proto::WireStream::Stdout,
            bytes: base64::engine::general_purpose::STANDARD.encode(vec![b'x'; PAGE]),
        }],
        eof: true,
        dropped_before: None,
        tail_lost: None,
    }
}

fn main() {
    let boundary = BoundaryRequest {
        confine: Confine::default(),
        id: Some("bench".to_owned()),
    };
    let session = SessionRequest {
        boundary: "bench".to_owned(),
        spec: SessionSpec {
            argv: vec!["sh".to_owned(), "-c".to_owned(), "true".to_owned()],
            ..SessionSpec::default()
        },
    };
    let page = page();
    let boundary_json = serde_json::to_vec(&boundary).expect("a boundary's bytes");
    let session_json = serde_json::to_vec(&session).expect("a session's bytes");
    let page_json = serde_json::to_vec(&page).expect("a page's bytes");
    println!(
        "sizes: boundary {} B, session {} B, page {} B",
        boundary_json.len(),
        session_json.len(),
        page_json.len()
    );

    report(
        "encode a boundary request",
        time_rows(200, || {
            black_box(serde_json::to_vec(black_box(&boundary)).expect("encoded"));
        }),
    );
    report(
        "decode a boundary request",
        time_rows(200, || {
            black_box(
                serde_json::from_slice::<BoundaryRequest>(black_box(&boundary_json))
                    .expect("decoded"),
            );
        }),
    );
    report(
        "encode a session request",
        time_rows(200, || {
            black_box(serde_json::to_vec(black_box(&session)).expect("encoded"));
        }),
    );
    report(
        "decode a session request",
        time_rows(200, || {
            black_box(
                serde_json::from_slice::<SessionRequest>(black_box(&session_json))
                    .expect("decoded"),
            );
        }),
    );
    report(
        "encode a full page (64 KiB)",
        time_rows(100, || {
            black_box(serde_json::to_vec(black_box(&page)).expect("encoded"));
        }),
    );
    report(
        "decode a full page, with its cap check",
        time_rows(100, || {
            let decoded: OutputPage =
                serde_json::from_slice(black_box(&page_json)).expect("decoded");
            black_box(decoded.decode().expect("a page within the cap"));
        }),
    );
}
