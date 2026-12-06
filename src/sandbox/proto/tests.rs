#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use serde::Serialize;
use serde::de::DeserializeOwned;

use super::*;
use crate::error::{Error, ErrorKind};
use crate::sandbox::backend::PAGE_BYTES;
use crate::sandbox::{
    ExecOptions, ExitReason, Resources, SessionExit, SessionOutput, SessionSpec, SessionStream,
};

fn round<T>(value: &T) -> T
where
    T: Serialize + DeserializeOwned,
{
    let bytes = serde_json::to_vec(value).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn output(bytes: &[&[u8]]) -> SessionOutput {
    SessionOutput {
        next_seq: 9,
        chunks: bytes
            .iter()
            .enumerate()
            .map(|(index, chunk)| crate::sandbox::OutputChunk {
                seq: index as u64,
                stream: if index % 2 == 0 {
                    SessionStream::Stdout
                } else {
                    SessionStream::Stderr
                },
                bytes: (*chunk).to_vec(),
            })
            .collect(),
        eof: true,
        dropped_before: Some(4),
        tail_lost: Some(7),
    }
}

#[test]
fn a_capability_report_round_trips() {
    let report = CapabilityReport {
        protocol: PROTOCOL_VERSION,
        host: "purr-kit/test".to_owned(),
        enforcement: crate::sandbox::Enforcement {
            env_allow_list: true,
            net_modes: vec![crate::sandbox::NetMode::DenyAll],
            max_output_bytes: true,
            ..crate::sandbox::Enforcement::default()
        },
        features: crate::sandbox::SessionFeatures {
            tty: false,
            signal: true,
            events: false,
        },
    };
    assert_eq!(round(&report), report);
}

#[test]
fn a_boundary_request_and_its_answer_round_trip() {
    let request = BoundaryRequest {
        confine: crate::sandbox::Confine {
            env: crate::sandbox::EnvPolicy {
                allow: vec!["PATH".to_owned()],
                ..crate::sandbox::EnvPolicy::default()
            },
            ..crate::sandbox::Confine::default()
        },
        id: Some("build".to_owned()),
    };
    assert_eq!(round(&request), request);
    let answer = BoundaryAnswer {
        id: "build".to_owned(),
    };
    assert_eq!(round(&answer), answer);
}

#[test]
fn a_session_request_answer_and_state_round_trip() {
    let request = SessionRequest {
        boundary: "build".to_owned(),
        spec: SessionSpec {
            id: "first".to_owned(),
            argv: vec!["sh".to_owned(), "-c".to_owned(), "echo hi".to_owned()],
            tty: false,
            rows: 0,
            cols: 0,
            stdin: true,
            options: ExecOptions {
                work_dir: Some("/tmp".to_owned()),
                stdin: Some(b"prelude".to_vec()),
                timeout_millis: Some(1_000),
                resources: Resources {
                    cpu_millicores: 500,
                    memory_bytes: Some(1 << 20),
                    disk_bytes: None,
                    max_output_bytes: Some(2048),
                },
            },
        },
    };
    assert_eq!(round(&request), request);
    let answer = SessionAnswer {
        id: "first".to_owned(),
        pid: Some(42),
    };
    assert_eq!(round(&answer), answer);
    let state = SessionState {
        id: "first".to_owned(),
        pid: Some(42),
        running: false,
        exit: Some(SessionExit {
            code: Some(3),
            signal: None,
            reason: ExitReason::Exited,
        }),
    };
    assert_eq!(round(&state), state);
}

#[test]
fn a_page_round_trips_with_its_cursor_and_losses() {
    let page = OutputPage::encode(output(&[b"hello", b" world"])).unwrap();
    assert_eq!(
        page.clone().decode().unwrap(),
        output(&[b"hello", b" world"])
    );
    // Through the wire, not only through the pair.
    let decoded = round(&page);
    assert_eq!(decoded, page);
    assert_eq!(decoded.decode().unwrap(), output(&[b"hello", b" world"]));
}

#[test]
fn every_failure_kind_round_trips() {
    let kinds = [
        ErrorKind::Invalid,
        ErrorKind::Denied,
        ErrorKind::NotFound,
        ErrorKind::Conflict,
        ErrorKind::Budget,
        ErrorKind::UnknownModel,
        ErrorKind::Unavailable,
        ErrorKind::Timeout,
        ErrorKind::Truncated,
        ErrorKind::Unusable,
        ErrorKind::Unsupported,
        ErrorKind::Cancelled,
        ErrorKind::Internal,
    ];
    for kind in kinds {
        let error = Error::new(kind, "a reason").at("field").retry_after(1500);
        let failure = Failure::from_error(&error);
        assert_eq!(Failure::kind_name(kind), failure.kind);
        assert_eq!(failure.into_error(), error);
    }
}

#[test]
fn an_unknown_failure_kind_is_refused() {
    let failure: Failure =
        serde_json::from_str(r#"{"kind":"quantum","message":"unheard of"}"#).unwrap();
    let error = failure.into_error();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("kind"));
    assert!(error.message.contains("quantum"), "{}", error.message);
}

#[test]
fn a_page_larger_than_one_answer_is_refused_at_encode() {
    let too_large = vec![b'x'; PAGE_BYTES + 1];
    let error = OutputPage::encode(output(&[&too_large[..]])).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Internal);
    assert_eq!(error.field.as_deref(), Some("max_bytes"));

    let exact = vec![b'x'; PAGE_BYTES];
    assert!(OutputPage::encode(output(&[&exact[..]])).is_ok());
}

#[test]
fn a_page_larger_than_one_answer_is_refused_while_it_is_decoded() {
    // An endpoint that answers with more than a page has either a bug or a caller to exhaust. The
    // count of chunks is the endpoint's to choose, so what is bounded is the bytes they decode to:
    // three bytes of padding per chunk mean a page of small chunks carries more than its characters
    // say, and a bound on the characters would let it through.
    let envelope: OutputPage = serde_json::from_value(serde_json::json!({
        "next_seq": 1,
        "chunks": [
            {"seq": 0, "stream": "stdout", "bytes": "eA".repeat(PAGE_BYTES)},
        ],
        "eof": false,
    }))
    .unwrap();
    let error = envelope.decode().unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("chunks"));

    let split: OutputPage = serde_json::from_value(serde_json::json!({
        "next_seq": 1,
        "chunks": (0..=PAGE_BYTES)
            .map(|seq| serde_json::json!({"seq": seq, "stream": "stdout", "bytes": "eA=="}))
            .collect::<Vec<_>>(),
        "eof": false,
    }))
    .unwrap();
    let error = split.decode().unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(
        error.field.as_deref(),
        Some("chunks"),
        "one byte a chunk still adds up to more than a page"
    );

    // A page that is exactly what may be sent still decodes.
    let exact: OutputPage = serde_json::from_value(serde_json::json!({
        "next_seq": 1,
        "chunks": [
            {"seq": 0, "stream": "stdout", "bytes": "eA=="},
        ],
        "eof": false,
    }))
    .unwrap();
    assert_eq!(exact.decode().unwrap().chunks.len(), 1);
}

#[test]
fn the_wire_names_are_the_contract_a_deployed_endpoint_has() {
    // Both halves of the protocol live in this crate, which is exactly why the constants need
    // pinning: a rename compiles, passes every round-trip test, and then fails against an endpoint
    // that is already running. Changing either value is a new protocol, not a refactor.
    assert_eq!(
        PROTOCOL_HEADER, "purr-sandbox-protocol",
        "the header is what a deployed endpoint matches on; renaming it is a protocol break"
    );
    assert_eq!(
        PROTOCOL_VERSION, 1,
        "a new version is a second protocol, not a corrected first one"
    );
}
