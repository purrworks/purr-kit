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
        },
    };
    assert_eq!(round(&report), report);
}

#[test]
fn a_capability_report_tolerates_legacy_events_and_absent_features() {
    let legacy: CapabilityReport = serde_json::from_value(serde_json::json!({
        "protocol": PROTOCOL_VERSION,
        "host": "legacy",
        "enforcement": {},
        "features": { "tty": true, "signal": true, "events": true }
    }))
    .unwrap();
    assert_eq!(
        legacy.features,
        crate::sandbox::SessionFeatures {
            tty: true,
            signal: true,
        }
    );

    let minimal: CapabilityReport = serde_json::from_value(serde_json::json!({
        "protocol": PROTOCOL_VERSION,
        "host": "minimal"
    }))
    .unwrap();
    assert_eq!(minimal.features, crate::sandbox::SessionFeatures::default());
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
        failure: None,
    };
    assert_eq!(round(&state), state);

    let failed = SessionState {
        id: "second".to_owned(),
        pid: None,
        running: false,
        exit: None,
        failure: Some(crate::sandbox::proto::Failure::from_error(
            &crate::Error::new(ErrorKind::Unavailable, "the exit could not be collected"),
        )),
    };
    assert_eq!(round(&failed), failed);
    assert_eq!(
        failed.failure.unwrap().into_error().kind,
        ErrorKind::Unavailable
    );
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
        (ErrorKind::Invalid, "invalid"),
        (ErrorKind::Denied, "denied"),
        (ErrorKind::NotFound, "not_found"),
        (ErrorKind::Conflict, "conflict"),
        (ErrorKind::Budget, "budget"),
        (ErrorKind::UnknownModel, "unknown_model"),
        (ErrorKind::Unavailable, "unavailable"),
        (ErrorKind::Timeout, "timeout"),
        (ErrorKind::Truncated, "truncated"),
        (ErrorKind::Unusable, "unusable"),
        (ErrorKind::Unsupported, "unsupported"),
        (ErrorKind::Cancelled, "cancelled"),
        (ErrorKind::Internal, "internal"),
    ];
    for (kind, name) in kinds {
        let error = Error::new(kind, "a reason").at("field").retry_after(1500);
        let failure = Failure::from_error(&error);
        assert_eq!(
            Failure::kind_name(kind),
            name,
            "the wire name of {kind:?} is a protocol contract"
        );
        assert_eq!(failure.kind, name);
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
fn a_page_of_many_tiny_chunks_fits_the_answer_bound_and_round_trips() {
    let tiny = vec![b'x'; 1];
    let many: Vec<&[u8]> = (0..64).map(|_| tiny.as_slice()).collect();
    let mut expected = output(&many);
    expected.next_seq = u64::MAX;
    for (index, chunk) in expected.chunks.iter_mut().enumerate() {
        chunk.seq = u64::MAX - index as u64;
    }
    expected.dropped_before = Some(u64::MAX);
    expected.tail_lost = Some(u64::MAX);
    let page = OutputPage::encode(expected.clone()).unwrap();
    let encoded = serde_json::to_vec(&page).unwrap();
    assert!(
        encoded.len() <= super::MAX_ENCODED_BYTES,
        "the largest legal page encoded to {} bytes, over the {} answer bound",
        encoded.len(),
        super::MAX_ENCODED_BYTES
    );
    assert_eq!(page.decode().unwrap(), expected);

    // One chunk past the cap is refused by both halves with the same field.
    let over: Vec<&[u8]> = (0..65).map(|_| tiny.as_slice()).collect();
    let error = OutputPage::encode(output(&over)).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Internal);
    assert_eq!(error.field.as_deref(), Some("chunks"));
    let mut page = OutputPage::encode(output(&many)).unwrap();
    let extra = page.chunks[0].clone();
    page.chunks.push(extra);
    let error = page.decode().unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("chunks"));
}

#[test]
fn a_chunk_whose_bytes_are_not_base64_is_unusable_at_its_coordinate() {
    let page: OutputPage = serde_json::from_value(serde_json::json!({
        "next_seq": 1,
        "chunks": [
            {"seq": 0, "stream": "stdout", "bytes": "not base64![]"},
        ],
        "eof": false,
    }))
    .unwrap();
    let error = page.decode().unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("chunks[0].bytes"));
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
        PROTOCOL_VERSION, 2,
        "a new version is a second protocol, not a corrected first one"
    );
}
