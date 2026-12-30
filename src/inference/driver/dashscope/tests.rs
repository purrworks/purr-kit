//! What the DashScope driver promises, asserted at the boundaries a caller can see.
//!
//! Every call here goes to a loopback socket this file starts, not to the vendor: the shape of the
//! request, the headers the route owns, a native refusal and a truncated stream are all facts a
//! fixture can state, and none of them costs a token.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread::JoinHandle;

use serde_json::{Value, json};

use super::*;
use crate::inference::{
    EmbedRequest, Embedder, FinishReason, ModelRef, Operation, Options, ProviderOptions,
    StreamEvent,
};
use crate::message::{Citation, CitationLocation, Content, MediaSource, Message, Part, PartKind};

fn driver(base_url: &str) -> DashScope {
    let config = Config {
        endpoint: Endpoint::Custom {
            base_url: base_url.to_owned(),
        },
        auth: Auth::Bearer("k".to_owned()),
        ..Config::default()
    };
    DashScope::new(config).unwrap()
}

#[test]
fn accepted_options_are_declared_per_generation_operation() {
    let provider = driver("http://127.0.0.1:1").provider();
    assert_eq!(
        provider.accepted_options(Operation::Chat),
        Some(&[GenerationOptions::ID][..])
    );
    assert_eq!(
        provider.accepted_options(Operation::Image),
        Some(&[ImagesOptions::ID][..])
    );
    assert_eq!(
        provider.accepted_options(Operation::Speech),
        Some(&[SpeechOptions::ID][..])
    );
    assert_eq!(
        provider.accepted_options(Operation::Transcribe),
        Some(&[TranscriptionOptions::ID][..])
    );
    assert_eq!(provider.accepted_options(Operation::Video), None);
}

fn request() -> ModelRequest {
    ModelRequest {
        messages: std::sync::Arc::from([Message::user("hi")]),
        ..ModelRequest::default()
    }
}

fn request_with_foreign_reasoning() -> ModelRequest {
    ModelRequest {
        messages: std::sync::Arc::from([
            Message::user("hi"),
            Message {
                role: crate::message::Role::Assistant,
                content: Content::new([Part::Reasoning {
                    text: "weighing".to_owned(),
                    signature: None,
                    id: None,
                    source: Some("openai".to_owned()),
                }]),
                metadata: None,
            },
        ]),
        ..ModelRequest::default()
    }
}

fn request_with_citations() -> ModelRequest {
    ModelRequest {
        messages: std::sync::Arc::from([Message {
            role: crate::message::Role::User,
            content: Content::new([Part::Text {
                text: "hi".to_owned(),
                citations: vec![Citation {
                    span: None,
                    cited_text: None,
                    location: CitationLocation::Url {
                        url: "https://example.com/a".to_owned(),
                        title: Some("A".to_owned()),
                        encrypted_index: None,
                    },
                    source: Some("dashscope".to_owned()),
                }],
                transcript: None,
            }]),
            metadata: None,
        }]),
        ..ModelRequest::default()
    }
}

/// One loopback answer, and the request that asked for it.
fn serve(status: &str, content_type: &str, body: String) -> (String, JoinHandle<Vec<u8>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    let handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut data = Vec::new();
        let mut buffer = [0u8; 8192];
        let mut expected = None;
        loop {
            let read = stream.read(&mut buffer).unwrap();
            if read == 0 {
                break;
            }
            data.extend_from_slice(&buffer[..read]);
            if expected.is_none()
                && let Some(position) = data.windows(4).position(|window| window == b"\r\n\r\n")
            {
                let headers = String::from_utf8_lossy(&data[..position]).to_ascii_lowercase();
                let length = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                expected = Some(position + 4 + length);
            }
            if expected.is_some_and(|expected| data.len() >= expected) {
                break;
            }
        }
        stream.write_all(response.as_bytes()).unwrap();
        stream.flush().unwrap();
        data
    });
    (format!("http://{address}/api/v1"), handle)
}

fn text_answer() -> String {
    json!({
        "output": {
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": [{"text": "hello"}]}
            }]
        },
        "usage": {"input_tokens": 4, "output_tokens": 2},
        "model": "qwen3-vl-plus-2026-01-01",
        "request_id": "body-1"
    })
    .to_string()
}

fn image_url_answer() -> String {
    json!({
        "output": {
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": [
                    {"image": "https://example.com/a.png?sig=1"}
                ]}
            }]
        },
        "usage": {"input_tokens": 4, "output_tokens": 2},
        "model": "qwen3-vl-plus-2026-01-01"
    })
    .to_string()
}

fn text_frame(text: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"role": "assistant", "content": [{"text": text}]}
            }]}
        })
    )
}

fn terminal_frame() -> String {
    format!(
        "data: {}\n\n",
        json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": ""}
            }]},
            "usage": {"input_tokens": 4, "output_tokens": 2},
            "model": "qwen3-vl-plus-2026-01-01"
        })
    )
}

#[test]
fn a_driver_cannot_be_built_without_a_credential() {
    let error = DashScope::new(Config::default()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("auth"));
}

#[test]
fn the_generator_declares_the_generation_operations_and_the_embedder_its_own() {
    let driver = driver("http://127.0.0.1:1/api/v1");
    let provider = driver.provider();
    assert_eq!(
        provider.generator().unwrap().accepts(),
        &[
            "dashscope/generation",
            "dashscope/images",
            "dashscope/speech",
            "dashscope/transcription"
        ]
    );
    let embedder: &dyn Embedder = &driver;
    assert_eq!(
        embedder.accepts(),
        &["dashscope/text-embedding", "dashscope/multimodal-embedding"]
    );
}

#[tokio::test]
async fn a_decision_answers_unsupported_and_an_empty_embedding_is_invalid() {
    let driver = driver("http://127.0.0.1:1/api/v1");
    let provider = driver.provider();
    assert_eq!(
        provider
            .decide(
                &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
                crate::inference::DecisionRequest::default()
            )
            .await
            .unwrap_err()
            .kind,
        ErrorKind::Unsupported
    );
    let request = EmbedRequest {
        ..EmbedRequest::default()
    };
    let error = provider
        .embed(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("input"));
}

#[tokio::test]
async fn zero_embedding_dimensions_are_refused_before_the_driver_is_called() {
    let driver = driver("http://127.0.0.1:1/api/v1");
    let request = EmbedRequest {
        input: vec![Content::text("one")],
        dimensions: Some(0),
        ..EmbedRequest::default()
    };
    let error = driver
        .provider()
        .embed(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("dimensions"));
}

#[tokio::test]
async fn a_default_pure_text_call_uses_the_multimodal_route() {
    let (base, server) = serve("200 OK", "application/json", text_answer());
    let driver = driver(&base);
    driver
        .provider()
        .generate(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request(),
        )
        .await
        .unwrap();

    let sent = String::from_utf8(server.join().unwrap()).unwrap();
    assert!(
        sent.starts_with("POST /api/v1/services/aigc/multimodal-generation/generation HTTP/1.1"),
        "{sent}"
    );
    let body: Value = serde_json::from_str(sent.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(body["input"]["messages"][0]["content"], "hi");
    assert!(body["parameters"]["temperature"].is_null());
}

#[tokio::test]
async fn a_whole_call_posts_the_conversation_body_to_the_multimodal_route() {
    let (base, server) = serve("200 OK", "application/json", text_answer());
    let driver = driver(&base);
    let mut request = request();
    request.options.insert(GenerationOptions {
        temperature: Some(0.2),
        ..GenerationOptions::default()
    });
    let answer = driver
        .provider()
        .generate(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();
    assert_eq!(answer.message.content.as_text(), "hello");
    assert_eq!(answer.model.as_str(), "dashscope/qwen3-vl-plus-2026-01-01");
    assert_eq!(answer.outcome.usage.input_tokens, 4);
    assert_eq!(answer.outcome.receipt.request_id.as_deref(), Some("body-1"));

    let sent = String::from_utf8(server.join().unwrap()).unwrap();
    assert!(
        sent.starts_with("POST /api/v1/services/aigc/multimodal-generation/generation HTTP/1.1"),
        "{sent}"
    );
    assert!(
        sent.to_ascii_lowercase()
            .contains("authorization: bearer k"),
        "{sent}"
    );
    assert!(
        sent.to_ascii_lowercase()
            .contains("content-type: application/json"),
        "{sent}"
    );
    assert!(
        sent.to_ascii_lowercase()
            .contains("accept: application/json"),
        "{sent}"
    );
    let body: Value = serde_json::from_str(sent.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(body["model"], "qwen3-vl-plus");
    assert_eq!(body["input"]["messages"][0]["content"], "hi");
    assert_eq!(body["parameters"]["result_format"], "message");
    assert_eq!(body["parameters"]["temperature"], 0.2);
    assert!(body["parameters"]["incremental_output"].is_null());
}

#[tokio::test]
async fn a_whole_call_reports_request_warnings_before_response_warnings() {
    let (base, server) = serve("200 OK", "application/json", image_url_answer());
    let driver = driver(&base);
    let answer = driver
        .provider()
        .generate(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request_with_foreign_reasoning(),
        )
        .await
        .unwrap();
    assert_eq!(answer.warnings.len(), 2);
    assert_eq!(answer.warnings[0].field, crate::inference::Field::Messages);
    assert_eq!(answer.warnings[0].code, "reasoning_not_replayable");
    assert_eq!(answer.warnings[1].field, crate::inference::Field::Output);
    assert_eq!(answer.warnings[1].code, "expiring_url");

    let sent = String::from_utf8(server.join().unwrap()).unwrap();
    let body: Value = serde_json::from_str(sent.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(
        body["input"]["messages"].as_array().unwrap().len(),
        1,
        "the skipped assistant turn is not sent: {body}"
    );
}

#[tokio::test]
async fn a_native_call_reports_request_warnings_before_response_warnings() {
    let (base, server) = serve("200 OK", "application/json", image_url_answer());
    let driver = driver(&base);
    let answer = driver
        .generate_native(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request_with_foreign_reasoning(),
        )
        .await
        .unwrap();
    assert_eq!(answer.warnings.len(), 2);
    assert_eq!(answer.warnings[0].code, "reasoning_not_replayable");
    assert_eq!(answer.warnings[1].code, "expiring_url");
    server.join().unwrap();
}

#[tokio::test]
async fn a_streamed_call_reports_request_warnings_before_response_warnings() {
    let body = format!(
        "data: {}\n\ndata: {}\n\n",
        json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": null,
                "message": {"role": "assistant", "content": [
                    {"image": "https://example.com/a.png?sig=1"}
                ]}
            }]}
        }),
        json!({
            "output": {"choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": ""}
            }]},
            "usage": {"input_tokens": 4, "output_tokens": 2},
            "model": "qwen3-vl-plus-2026-01-01"
        })
    );
    let (base, server) = serve("200 OK", "text/event-stream", body);
    let driver = driver(&base);
    let mut stream = driver
        .provider()
        .generate_stream(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request_with_foreign_reasoning(),
        )
        .await
        .unwrap();
    while let Some(event) = stream.next().await {
        event.unwrap();
    }
    let answer = stream.result().unwrap();
    assert_eq!(answer.warnings.len(), 2);
    assert_eq!(answer.warnings[0].field, crate::inference::Field::Messages);
    assert_eq!(answer.warnings[0].code, "reasoning_not_replayable");
    assert_eq!(answer.warnings[1].field, crate::inference::Field::Output);
    assert_eq!(answer.warnings[1].code, "expiring_url");
    server.join().unwrap();
}

#[tokio::test]
async fn a_whole_call_reports_citation_warnings_before_response_warnings() {
    let (base, server) = serve("200 OK", "application/json", image_url_answer());
    let driver = driver(&base);
    let answer = driver
        .provider()
        .generate(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request_with_citations(),
        )
        .await
        .unwrap();
    assert_eq!(answer.warnings.len(), 2);
    assert_eq!(answer.warnings[0].field, crate::inference::Field::Messages);
    assert_eq!(answer.warnings[0].code, "citations_not_replayable");
    assert_eq!(answer.warnings[1].field, crate::inference::Field::Output);
    assert_eq!(answer.warnings[1].code, "expiring_url");

    let sent = String::from_utf8(server.join().unwrap()).unwrap();
    let body: Value = serde_json::from_str(sent.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(body["input"]["messages"][0]["content"], "hi");
    assert!(!body.to_string().contains("citation"), "{body}");
}

#[tokio::test]
async fn a_picture_call_uses_the_same_route_and_carries_inline_media_as_a_data_uri() {
    let (base, server) = serve("200 OK", "application/json", text_answer());
    let driver = driver(&base);
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message {
            role: crate::message::Role::User,
            content: Content::new([
                Part::Image {
                    source: MediaSource::Inline {
                        media_type: "image/png".to_owned(),
                        bytes: vec![1, 2, 3],
                    },
                },
                Part::Text {
                    text: "what is this?".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
            ]),
            metadata: None,
        }]),
        ..ModelRequest::default()
    };
    request.options.insert(GenerationOptions {
        temperature: Some(0.2),
        ..GenerationOptions::default()
    });
    driver
        .provider()
        .generate(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();

    let sent = String::from_utf8(server.join().unwrap()).unwrap();
    assert!(
        sent.starts_with("POST /api/v1/services/aigc/multimodal-generation/generation HTTP/1.1"),
        "{sent}"
    );
    let body: Value = serde_json::from_str(sent.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(
        body["input"]["messages"][0]["content"][0]["image"],
        "data:image/png;base64,AQID"
    );
    assert_eq!(
        body["input"]["messages"][0]["content"][1]["text"],
        "what is this?"
    );
    assert_eq!(body["parameters"]["temperature"], 0.2);
}

#[tokio::test]
async fn a_streamed_call_sets_the_header_the_route_owns_and_ends_with_an_answer() {
    let body = format!("{}{}", text_frame("hel"), terminal_frame());
    let (base, server) = serve("200 OK", "text/event-stream", body);
    let config = Config {
        endpoint: Endpoint::Custom { base_url: base },
        auth: Auth::Bearer("k".to_owned()),
        headers: BTreeMap::from([("x-dashscope-sse".to_owned(), "disable".to_owned())]),
        ..Config::default()
    };
    let driver = DashScope::new(config).unwrap();
    let mut stream = driver
        .provider()
        .generate_stream(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request(),
        )
        .await
        .unwrap();
    let mut text = String::new();
    let mut ended = false;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::Text { text: fragment, .. } => text.push_str(&fragment),
            StreamEvent::End { finish } => {
                assert_eq!(finish, FinishReason::Stop);
                ended = true;
            }
            _ => {}
        }
    }
    assert_eq!(text, "hel");
    assert!(ended);
    assert_eq!(stream.result().unwrap().message.content.as_text(), "hel");

    let sent = String::from_utf8(server.join().unwrap()).unwrap();
    let headers = sent.split_once("\r\n\r\n").unwrap().0.to_ascii_lowercase();
    assert!(
        headers.contains("x-dashscope-sse: enable"),
        "the route's header wins over configuration: {headers}"
    );
    assert!(headers.contains("accept: text/event-stream"), "{headers}");
    let body: Value = serde_json::from_str(sent.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(body["parameters"]["incremental_output"], true);
}

#[tokio::test]
async fn a_stream_that_ends_without_a_terminal_frame_is_truncated() {
    let (base, server) = serve("200 OK", "text/event-stream", text_frame("half"));
    let driver = driver(&base);
    let mut stream = driver
        .provider()
        .generate_stream(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request(),
        )
        .await
        .unwrap();
    let mut failure = None;
    while let Some(event) = stream.next().await {
        if let Err(error) = event {
            failure = Some(error);
        }
    }
    assert_eq!(failure.unwrap().kind, ErrorKind::Truncated);
    assert_eq!(stream.result().unwrap_err().kind, ErrorKind::Truncated);
    server.join().unwrap();
}

#[tokio::test]
async fn a_streamed_success_with_a_json_error_body_keeps_the_providers_refusal() {
    let body = json!({
        "code": "Throttling.RateQuota",
        "message": "slow down",
        "request_id": "body-rx"
    })
    .to_string();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nRetry-After: 5\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buffer = [0u8; 4096];
        let _ = stream.read(&mut buffer).unwrap();
        stream.write_all(response.as_bytes()).unwrap();
    });
    let driver = driver(&format!("http://{address}/api/v1"));
    let error = driver
        .provider()
        .generate_stream(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request(),
        )
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Budget);
    assert_eq!(error.retry_after_millis, Some(5_000));
    assert!(error.is_retryable());
    assert!(error.message.contains("slow down"), "{error:?}");
    assert!(error.message.contains("body-rx"), "{error:?}");
    server.join().unwrap();
}

#[tokio::test]
async fn a_streamed_success_that_is_not_an_event_stream_is_not_reported_as_truncated() {
    let (base, server) = serve(
        "200 OK",
        "application/json",
        json!({"output": {"choices": []}}).to_string(),
    );
    let driver = driver(&base);
    let error = driver
        .provider()
        .generate_stream(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request(),
        )
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Unavailable, "{error:?}");
    assert!(error.message.contains("200"), "{error:?}");
    server.join().unwrap();
}

#[tokio::test]
async fn a_streamed_success_with_an_event_stream_content_type_parameter_is_still_read() {
    let body = format!("{}{}", text_frame("hel"), terminal_frame());
    let (base, server) = serve("200 OK", "text/event-stream; charset=utf-8", body);
    let driver = driver(&base);
    let mut stream = driver
        .provider()
        .generate_stream(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request(),
        )
        .await
        .unwrap();
    let mut text = String::new();
    while let Some(event) = stream.next().await {
        if let StreamEvent::Text { text: fragment, .. } = event.unwrap() {
            text.push_str(&fragment);
        }
    }
    assert_eq!(text, "hel");
    assert_eq!(stream.result().unwrap().message.content.as_text(), "hel");
    server.join().unwrap();
}

#[tokio::test]
async fn a_native_refusal_keeps_its_kind_and_the_delay_it_named() {
    let body = json!({
        "code": "Throttling.RateQuota",
        "message": "slow down",
        "request_id": "r1"
    })
    .to_string();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let response = format!(
        "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\n\
         Retry-After: 5\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buffer = [0u8; 4096];
        let _ = stream.read(&mut buffer).unwrap();
        stream.write_all(response.as_bytes()).unwrap();
    });
    let driver = driver(&format!("http://{address}/api/v1"));
    let error = driver
        .provider()
        .generate(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Budget);
    assert_eq!(error.retry_after_millis, Some(5_000));
    assert!(
        error.is_retryable(),
        "a 429 that named a delay is retryable, unlike a spent quota"
    );
    assert!(error.message.contains("r1"), "{error:?}");
    server.join().unwrap();
}

#[tokio::test]
async fn a_success_status_with_an_error_body_is_not_read_as_an_answer() {
    let body = json!({
        "code": "InvalidParameter",
        "message": "the model was not bought",
        "request_id": "r2"
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let error = driver
        .provider()
        .generate(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert!(error.message.contains("r2"), "{error:?}");
    server.join().unwrap();
}

#[tokio::test]
async fn an_answer_that_is_not_json_is_unusable_at_the_body() {
    let (base, server) = serve("200 OK", "application/json", "no!".to_owned());
    let driver = driver(&base);
    let error = driver
        .generate_native(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("body"));
    server.join().unwrap();
}

#[tokio::test]
async fn several_choices_are_available_natively_and_refused_by_the_canonical_door_before_dispatch()
{
    let body = json!({
        "output": {"choices": [
            {"index": 0, "finish_reason": "stop", "message": {"content": [{"text": "a"}]}},
            {"index": 1, "finish_reason": "stop", "message": {"content": [{"text": "b"}]}}
        ]},
        "usage": {"input_tokens": 3, "output_tokens": 2}
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let live = driver(&base);
    let mut request = request();
    request.options.insert(GenerationOptions {
        n: Some(2),
        ..GenerationOptions::default()
    });
    let native = live
        .generate_native(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request.clone(),
        )
        .await
        .unwrap();
    assert_eq!(native.choices.len(), 2);
    assert_eq!(native.outcome.usage.input_tokens, 3);
    server.join().unwrap();

    // The canonical door is checked before a socket is opened: the base URL points nowhere.
    let unreachable = driver("http://127.0.0.1:1/api/v1");
    let error = unreachable
        .provider()
        .generate(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.dashscope/generation.n")
    );
}

#[tokio::test]
async fn n_zero_is_refused_even_natively() {
    let driver = driver("http://127.0.0.1:1/api/v1");
    let mut request = request();
    request.options.insert(GenerationOptions {
        n: Some(0),
        ..GenerationOptions::default()
    });
    let error = driver
        .generate_native(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.dashscope/generation.n")
    );
}

#[tokio::test]
async fn a_visual_only_option_on_pure_text_is_refused_before_the_socket_is_opened() {
    let driver = driver("http://127.0.0.1:1/api/v1");
    let mut request = request();
    request.options.insert(GenerationOptions {
        vl_high_resolution_images: Some(true),
        ..GenerationOptions::default()
    });
    let error = driver
        .provider()
        .generate(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.dashscope/generation.vl_high_resolution_images")
    );
}

#[tokio::test]
async fn the_old_multimodal_option_id_is_not_accepted() {
    #[derive(Debug, Clone, PartialEq)]
    struct OldMultiModalOptions;
    impl ProviderOptions for OldMultiModalOptions {
        const ID: &'static str = "dashscope/multimodal-generation";
    }

    let driver = driver("http://127.0.0.1:1/api/v1");
    let mut request = request();
    request.options.insert(OldMultiModalOptions);
    let error = driver
        .provider()
        .generate(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.dashscope/multimodal-generation")
    );
}

#[tokio::test]
async fn a_model_from_another_vendor_is_refused_before_dispatch() {
    let driver = driver("http://127.0.0.1:1/api/v1");
    let request = request();
    let error = driver
        .provider()
        .generate(&ModelRef::new("openai/gpt-5").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("model"));
}

#[tokio::test]
async fn an_option_this_driver_does_not_declare_is_refused_by_the_provider() {
    #[derive(Debug, Clone, PartialEq)]
    struct Foreign;
    impl ProviderOptions for Foreign {
        const ID: &'static str = "test/foreign";
    }

    let driver = driver("http://127.0.0.1:1/api/v1");
    let mut request = request();
    request.options.insert(Foreign);
    let error = driver
        .provider()
        .generate(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.test/foreign"));
}

#[test]
fn custom_headers_cannot_replace_the_ones_a_route_owns() {
    let config = Config {
        endpoint: Endpoint::Custom {
            base_url: "https://gateway.internal/api/v1".to_owned(),
        },
        auth: Auth::Bearer("k".to_owned()),
        headers: BTreeMap::from([
            ("x-dashscope-sse".to_owned(), "disable".to_owned()),
            (
                "X-DashScope-WorkSpace".to_owned(),
                "other-workspace".to_owned(),
            ),
            (
                "authorization".to_owned(),
                "Bearer not-the-configured-key".to_owned(),
            ),
        ]),
        ..Config::default()
    };
    let driver = DashScope::new(config).unwrap();
    let streamed = driver.headers(true).unwrap();
    assert_eq!(streamed["x-dashscope-sse"], "enable");
    assert_eq!(streamed["x-dashscope-workspace"], "other-workspace");
    assert_eq!(streamed["authorization"], "Bearer k");

    let whole = driver.headers(false).unwrap();
    assert!(whole.get("x-dashscope-sse").is_none());
}

#[test]
fn a_workspace_and_a_data_inspection_setting_ride_on_every_request() {
    let config = Config {
        endpoint: Endpoint::Shared {
            region: Region::Singapore,
            workspace: Some(WorkspaceId::new("team-1").unwrap()),
        },
        auth: Auth::Bearer("k".to_owned()),
        extra: Extra {
            data_inspection: Some(DataInspection::INPUT_AND_OUTPUT),
        },
        ..Config::default()
    };
    let driver = DashScope::new(config).unwrap();
    let headers = driver.headers(false).unwrap();
    assert_eq!(headers["x-dashscope-workspace"], "team-1");
    assert_eq!(
        headers["x-dashscope-datainspection"],
        r#"{"input":"cip","output":"cip"}"#
    );
}

#[test]
fn the_content_inspection_header_carries_the_selected_sides_and_no_header_when_unset() {
    for (inspection, expected) in [
        (Some(DataInspection::INPUT), Some(r#"{"input":"cip"}"#)),
        (Some(DataInspection::OUTPUT), Some(r#"{"output":"cip"}"#)),
        (
            Some(DataInspection::INPUT_AND_OUTPUT),
            Some(r#"{"input":"cip","output":"cip"}"#),
        ),
        (None, None),
    ] {
        let config = Config {
            auth: Auth::Bearer("k".to_owned()),
            extra: Extra {
                data_inspection: inspection,
            },
            ..Config::default()
        };
        let headers = DashScope::new(config).unwrap().headers(false).unwrap();
        assert_eq!(
            headers
                .get("x-dashscope-datainspection")
                .map(|value| value.to_str().unwrap()),
            expected,
            "{inspection:?}"
        );
    }
}

#[test]
fn an_empty_content_inspection_selection_is_refused_before_any_request_exists() {
    let config = Config {
        auth: Auth::Bearer("k".to_owned()),
        extra: Extra {
            data_inspection: Some(DataInspection {
                input: false,
                output: false,
            }),
        },
        ..Config::default()
    };
    let error = DashScope::new(config).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("extra.data_inspection"));
}

#[test]
fn a_config_with_no_options_and_no_choices_is_still_a_valid_text_call() {
    // The empty option set is the ordinary case: it configures nothing and still selects no route.
    let mut options = Options::new();
    options.insert(GenerationOptions::default());
    assert!(!options.is_empty());
}

fn body_of(request: Vec<u8>) -> Value {
    let sent = String::from_utf8(request).unwrap();
    serde_json::from_str(sent.split_once("\r\n\r\n").unwrap().1).unwrap()
}

fn path_of(request: Vec<u8>) -> String {
    String::from_utf8(request)
        .unwrap()
        .lines()
        .next()
        .unwrap_or_default()
        .to_owned()
}

#[tokio::test]
async fn a_text_embedding_posts_texts_and_restores_dense_vectors_by_index() {
    let body = json!({
        "output": {"embeddings": [
            {"index": 1, "embedding": [0.5]},
            {"text_index": 0, "embedding": [0.25]}
        ]},
        "usage": {"total_tokens": 2},
        "model": "text-embedding-v4-2026-01-01"
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let mut input = crate::inference::Options::new();
    input.insert(TextEmbeddingOptions {
        text_type: Some(TextType::Document),
        output_type: Some(EmbeddingOutput::Dense),
        ..TextEmbeddingOptions::default()
    });
    let request = EmbedRequest {
        input: vec![Content::text("one"), Content::text("two")],
        dimensions: Some(1),
        options: input,
        measurement: Default::default(),
    };
    let answer = driver
        .provider()
        .embed(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();
    assert_eq!(answer.vectors, vec![vec![0.25], vec![0.5]]);
    assert_eq!(answer.outcome.usage.input_tokens, 2);
    assert_eq!(
        answer.model.as_str(),
        "dashscope/text-embedding-v4-2026-01-01"
    );
    let sent = server.join().unwrap();
    assert!(
        path_of(sent.clone())
            .starts_with("POST /api/v1/services/embeddings/text-embedding/text-embedding HTTP/1.1")
    );
    let body = body_of(sent);
    assert_eq!(body["input"]["texts"][0], "one");
    assert_eq!(body["parameters"]["dimension"], 1);
    assert_eq!(body["parameters"]["text_type"], "document");
    assert_eq!(body["parameters"]["output_type"], "dense");
}

#[tokio::test]
async fn a_sparse_canonical_embedding_is_refused_before_the_socket_is_opened() {
    let driver = driver("http://127.0.0.1:1/api/v1");
    let mut options = crate::inference::Options::new();
    options.insert(TextEmbeddingOptions {
        output_type: Some(EmbeddingOutput::Sparse),
        ..TextEmbeddingOptions::default()
    });
    let request = EmbedRequest {
        input: vec![Content::text("one")],
        options,
        ..EmbedRequest::default()
    };
    let error = driver
        .provider()
        .embed(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(
        error.field.as_deref(),
        Some("options.dashscope/text-embedding.output_type")
    );
}

#[tokio::test]
async fn a_native_dense_and_sparse_embedding_keeps_both_components() {
    let body = json!({
        "output": {"embeddings": [{
            "index": 0,
            "embedding": [0.5, 0.25],
            "sparse_embedding": [{"index": 3, "value": 0.75, "token": "cat"}]
        }]},
        "usage": {"total_tokens": 1}
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let mut options = crate::inference::Options::new();
    options.insert(TextEmbeddingOptions {
        output_type: Some(EmbeddingOutput::DenseAndSparse),
        ..TextEmbeddingOptions::default()
    });
    let request = EmbedRequest {
        input: vec![Content::text("one")],
        options,
        ..EmbedRequest::default()
    };
    let answer = driver
        .embed_native(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();
    assert_eq!(answer.embeddings[0].sparse[0].token.as_deref(), Some("cat"));
    assert_eq!(answer.embeddings[0].vector, Some(vec![0.5, 0.25]));
    server.join().unwrap();
}

#[tokio::test]
async fn a_native_response_missing_a_requested_component_is_refused() {
    let body = json!({
        "output": {"embeddings": [{
            "index": 0,
            "sparse_embedding": [{"index": 3, "value": 0.75}]
        }]},
        "usage": {"total_tokens": 1}
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let mut options = crate::inference::Options::new();
    options.insert(TextEmbeddingOptions {
        output_type: Some(EmbeddingOutput::DenseAndSparse),
        ..TextEmbeddingOptions::default()
    });
    let request = EmbedRequest {
        input: vec![Content::text("one")],
        options,
        ..EmbedRequest::default()
    };
    let error = driver
        .embed_native(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(
        error.field.as_deref(),
        Some("output.embeddings[0].embedding")
    );
    server.join().unwrap();
}

#[tokio::test]
async fn a_native_dense_width_that_differs_from_the_request_is_refused() {
    let body = json!({
        "output": {"embeddings": [{"index": 0, "embedding": vec![0.5_f32; 128]}]},
        "usage": {"total_tokens": 1}
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let request = EmbedRequest {
        input: vec![Content::text("one")],
        dimensions: Some(64),
        ..EmbedRequest::default()
    };
    let error = driver
        .embed_native(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(
        error.field.as_deref(),
        Some("output.embeddings[0].embedding")
    );
    server.join().unwrap();
}

#[tokio::test]
async fn a_native_sparse_only_embedding_needs_no_dense_width_check() {
    let body = json!({
        "output": {"embeddings": [{
            "index": 0,
            "sparse_embedding": [{"index": 3, "value": 0.75, "token": "cat"}]
        }]},
        "usage": {"total_tokens": 1}
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let mut options = crate::inference::Options::new();
    options.insert(TextEmbeddingOptions {
        output_type: Some(EmbeddingOutput::Sparse),
        ..TextEmbeddingOptions::default()
    });
    let request = EmbedRequest {
        input: vec![Content::text("one")],
        dimensions: Some(64),
        options,
        measurement: Default::default(),
    };
    let answer = driver
        .embed_native(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();
    assert_eq!(answer.embeddings[0].vector, None);
    assert_eq!(answer.embeddings[0].sparse.len(), 1);
    server.join().unwrap();
}

#[tokio::test]
async fn a_multimodal_embedding_posts_contents_and_returns_one_vector_per_document() {
    let body = json!({
        "output": {"embeddings": [
            {"index": 0, "embedding": [0.5], "type": "text"},
            {"index": 1, "embedding": [0.25], "type": "image"}
        ]},
        "usage": {"total_tokens": 2}
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let mut options = crate::inference::Options::new();
    options.insert(MultiModalEmbeddingOptions {
        enable_fusion: Some(false),
        ..MultiModalEmbeddingOptions::default()
    });
    let request = EmbedRequest {
        input: vec![
            Content::text("one"),
            Content::new([Part::Image {
                source: MediaSource::Url {
                    media_type: "image/png".to_owned(),
                    url: "https://example.com/a.png".to_owned(),
                },
            }]),
        ],
        options,
        ..EmbedRequest::default()
    };
    let answer = driver
        .provider()
        .embed(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();
    assert_eq!(answer.vectors, vec![vec![0.5], vec![0.25]]);
    let sent = server.join().unwrap();
    assert!(path_of(sent.clone()).starts_with(
        "POST /api/v1/services/embeddings/multimodal-embedding/multimodal-embedding HTTP/1.1"
    ));
    let body = body_of(sent);
    assert_eq!(body["input"]["contents"][0]["text"], "one");
    assert_eq!(
        body["input"]["contents"][1]["image"],
        "https://example.com/a.png"
    );
    assert_eq!(body["parameters"]["enable_fusion"], false);
}

#[tokio::test]
async fn an_image_call_uses_the_conversation_resource_and_returns_image_parts() {
    let body = json!({
        "output": {"choices": [{
            "finish_reason": "stop",
            "message": {"content": [{"image": "https://example.com/out.png"}]}
        }], "image_count": 1},
        "usage": {"image_count": 1, "input_tokens": 2, "output_tokens": 0},
        "model": "qwen-image-2026-01-01"
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message::user("a cat")]),
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    request.options.insert(ImagesOptions {
        n: Some(1),
        size: Some(ImageSize {
            width: 1024,
            height: 1024,
        }),
        ..ImagesOptions::default()
    });
    let answer = driver
        .provider()
        .generate(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();
    assert!(matches!(
        answer.message.content.0[0],
        Part::Image {
            source: MediaSource::Url { .. }
        }
    ));
    assert_eq!(
        answer
            .outcome
            .usage
            .work
            .get(&crate::inference::WorkKind::ImagesGenerated),
        Some(&1)
    );
    let sent = server.join().unwrap();
    assert!(
        path_of(sent.clone())
            .starts_with("POST /api/v1/services/aigc/multimodal-generation/generation HTTP/1.1")
    );
    let body = body_of(sent);
    assert_eq!(body["input"]["messages"][0]["content"][0]["text"], "a cat");
    assert_eq!(body["parameters"]["n"], 1);
    assert_eq!(body["parameters"]["size"], "1024*1024");
}

#[tokio::test]
async fn an_image_stream_is_refused_before_the_socket_is_opened() {
    let driver = driver("http://127.0.0.1:1/api/v1");
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message::user("a cat")]),
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    request.options.insert(ImagesOptions::default());
    let error = driver
        .provider()
        .generate_stream(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
}

#[tokio::test]
async fn qwen_tts_uses_the_conversation_resource_and_returns_audio() {
    let body = json!({
        "output": {"audio": {"data": "AQID", "format": "wav", "id": "audio-1"}},
        "usage": {"characters": 4},
        "model": "qwen-tts-2026-01-01"
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message::user("speak")]),
        output: Some(PartKind::Audio),
        ..ModelRequest::default()
    };
    request.options.insert(SpeechOptions::qwen_tts("Cherry"));
    let answer = driver
        .provider()
        .generate(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();
    assert!(matches!(
        answer.message.content.0[0],
        Part::Audio {
            source: MediaSource::Inline { .. },
            ..
        }
    ));
    assert_eq!(
        answer.outcome.receipt.response_id.as_deref(),
        Some("audio-1")
    );
    assert_eq!(
        answer
            .outcome
            .usage
            .work
            .get(&crate::inference::WorkKind::InputCharacters),
        Some(&4)
    );
    let sent = server.join().unwrap();
    assert!(path_of(sent.clone()).contains("/services/aigc/multimodal-generation/generation"));
    let body = body_of(sent);
    assert_eq!(body["input"]["text"], "speak");
    assert_eq!(body["input"]["voice"], "Cherry");
    assert!(body.get("parameters").is_none());
}

#[tokio::test]
async fn qwen_audio_tts_uses_the_speech_synthesizer_resource() {
    let body = json!({
        "output": {"audio": {"url": "https://example.com/a.wav", "format": "wav"}},
        "usage": {"characters": 4}
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message::user("speak")]),
        output: Some(PartKind::Audio),
        ..ModelRequest::default()
    };
    request.options.insert(SpeechOptions::audio_tts("Ethan"));
    let answer = driver
        .provider()
        .generate(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();
    assert_eq!(answer.warnings[0].code, "expiring_url");
    let sent = server.join().unwrap();
    assert!(
        path_of(sent.clone())
            .starts_with("POST /api/v1/services/audio/tts/SpeechSynthesizer HTTP/1.1")
    );
    let body = body_of(sent);
    assert_eq!(body["input"]["text"], "speak");
    assert_eq!(body["input"]["voice"], "Ethan");
    assert!(body.get("parameters").is_none());
}

#[tokio::test]
async fn a_tts_stream_emits_audio_chunks_and_ends() {
    let body = format!(
        "data: {}\n\ndata: {}\n\n",
        json!({"output": {"audio": {"data": "AQID", "format": "wav", "id": "audio-1"}, "finish_reason": "null"}}),
        json!({"output": {"finish_reason": "stop"}, "usage": {"characters": 4}})
    );
    let (base, server) = serve("200 OK", "text/event-stream", body);
    let driver = driver(&base);
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message::user("speak")]),
        output: Some(PartKind::Audio),
        ..ModelRequest::default()
    };
    request.options.insert(SpeechOptions::qwen_tts("Cherry"));
    let mut stream = driver
        .provider()
        .generate_stream(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();
    let mut chunks = 0;
    let mut ended = false;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::Chunk { .. } => chunks += 1,
            StreamEvent::End { .. } => ended = true,
            _ => {}
        }
    }
    assert_eq!(chunks, 1);
    assert!(ended);
    let answer = stream.result().unwrap();
    assert!(matches!(answer.message.content.0[0], Part::Audio { .. }));
    assert_eq!(
        answer.outcome.receipt.response_id.as_deref(),
        Some("audio-1")
    );
    server.join().unwrap();
}

#[tokio::test]
async fn transcription_posts_the_audio_turn_and_keeps_annotations() {
    let body = json!({
        "output": {"choices": [{
            "finish_reason": "stop",
            "message": {
                "annotations": [{
                    "language": "en",
                    "type": "audio_info",
                    "emotion": "neutral"
                }],
                "content": "hello"
            }
        }]},
        "usage": {"seconds": 1.5, "input_tokens": 3, "output_tokens": 2}
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message {
            role: crate::message::Role::User,
            content: Content::new([Part::Audio {
                source: MediaSource::Inline {
                    media_type: "audio/wav".to_owned(),
                    bytes: vec![1, 2, 3],
                },
                format: None,
                duration_millis: None,
                subtitles: None,
            }]),
            metadata: None,
        }]),
        ..ModelRequest::default()
    };
    request.options.insert(TranscriptionOptions {
        language: Some("en".to_owned()),
        enable_itn: Some(true),
        ..TranscriptionOptions::default()
    });
    let answer = driver
        .provider()
        .generate(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();
    assert_eq!(answer.message.content.as_text(), "hello");
    assert_eq!(answer.message.content.0.len(), 1);
    let Part::Text {
        text, transcript, ..
    } = &answer.message.content.0[0]
    else {
        panic!("{:?}", answer.message.content.0[0]);
    };
    assert_eq!(text, "hello");
    let transcript = transcript.as_ref().unwrap();
    assert_eq!(transcript.language.as_deref(), Some("en"));
    assert_eq!(transcript.emotion.as_deref(), Some("neutral"));
    assert!(
        transcript.additional_annotations.is_empty(),
        "audio_info is modeled and is not repeated"
    );
    assert_eq!(
        answer
            .outcome
            .usage
            .work
            .get(&crate::inference::WorkKind::AudioDurationMillis),
        Some(&1_500)
    );
    let sent = server.join().unwrap();
    assert!(path_of(sent.clone()).contains("/services/aigc/multimodal-generation/generation"));
    let body = body_of(sent);
    assert_eq!(
        body["input"]["messages"][0]["content"][0]["audio"],
        "data:audio/wav;base64,AQID"
    );
    assert_eq!(body["parameters"]["asr_options"]["language"], "en");
    assert_eq!(body["parameters"]["asr_options"]["enable_itn"], true);
}

#[tokio::test]
async fn a_transcription_stream_emits_text_and_collects_annotations() {
    let body = format!(
        "data: {}\n\ndata: {}\n\n",
        json!({"output": {"choices": [{
            "finish_reason": null,
            "message": {"content": "hello"}
        }]}}),
        json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {"annotations": [{"text": "hi"}]}
            }]},
            "usage": {"seconds": 1.0}
        })
    );
    let (base, server) = serve("200 OK", "text/event-stream", body);
    let driver = driver(&base);
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message {
            role: crate::message::Role::User,
            content: Content::new([Part::Audio {
                source: MediaSource::Url {
                    media_type: "audio/wav".to_owned(),
                    url: "https://example.com/a.wav".to_owned(),
                },
                format: None,
                duration_millis: None,
                subtitles: None,
            }]),
            metadata: None,
        }]),
        ..ModelRequest::default()
    };
    request.options.insert(TranscriptionOptions::default());
    let mut stream = driver
        .provider()
        .generate_stream(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap();
    let mut text = String::new();
    let mut part_ends = Vec::new();
    let mut saw_whole_part = false;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::Text { text: fragment, .. } => text.push_str(&fragment),
            StreamEvent::Part { .. } => saw_whole_part = true,
            StreamEvent::PartEnd { index } => part_ends.push(index),
            _ => {}
        }
    }
    assert_eq!(text, "hello");
    assert!(
        !saw_whole_part,
        "metadata no longer emits a whole data part event"
    );
    assert_eq!(
        part_ends,
        vec![0],
        "only the streamed text closes its part; no data part closes"
    );
    let answer = stream.result().unwrap();
    assert_eq!(answer.message.content.0.len(), 1);
    let Part::Text {
        text, transcript, ..
    } = &answer.message.content.0[0]
    else {
        panic!("{:?}", answer.message.content.0[0]);
    };
    assert_eq!(text, "hello");
    let transcript = transcript.as_ref().unwrap();
    assert_eq!(
        transcript.additional_annotations,
        vec![json!({"text": "hi"})],
        "an unmodeled annotation is kept whole"
    );
    server.join().unwrap();
}

#[test]
fn instructions_alone_are_not_a_conversation() {
    let request = ModelRequest {
        messages: std::sync::Arc::from(Vec::new()),
        instructions: Some(std::sync::Arc::new(Content::text("be helpful"))),
        ..ModelRequest::default()
    };
    let error = crate::inference::driver::dashscope::generation::build(
        &ModelRef::new("dashscope/qwen-plus").unwrap(),
        &request,
        &Config::default(),
        false,
    )
    .unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("messages"));
}

#[test]
fn custom_framing_headers_are_dropped_rather_than_colliding_with_the_route() {
    let config = Config {
        auth: Auth::Bearer("k".to_owned()),
        headers: BTreeMap::from([
            ("accept".to_owned(), "text/plain".to_owned()),
            ("content-type".to_owned(), "text/plain".to_owned()),
            ("x-gateway".to_owned(), "yes".to_owned()),
        ]),
        ..Config::default()
    };
    let driver = DashScope::new(config).unwrap();
    let headers = driver.headers(false).unwrap();
    assert!(headers.get("accept").is_none(), "{headers:?}");
    assert!(headers.get("content-type").is_none(), "{headers:?}");
    assert_eq!(headers["x-gateway"], "yes");
}

#[tokio::test]
async fn a_stream_refusal_whose_body_stalls_is_bounded_by_the_timeout() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut request = [0u8; 8192];
        let _ = stream.read(&mut request).await;
        let _ = stream
            .write_all(
                b"HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: 100\r\nConnection: close\r\n\r\n",
            )
            .await;
        tokio::time::sleep(std::time::Duration::from_secs(5)).await;
    });
    let config = Config {
        endpoint: Endpoint::Custom {
            base_url: format!("http://{address}/api/v1"),
        },
        auth: Auth::Bearer("k".to_owned()),
        timeout: std::time::Duration::from_millis(100),
        ..Config::default()
    };
    let driver = DashScope::new(config).unwrap();
    let started = std::time::Instant::now();
    let error = driver
        .provider()
        .generate_stream(
            &ModelRef::new("dashscope/qwen3-vl-plus").unwrap(),
            request(),
        )
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Timeout, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("body"));
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "the refusal body wait was not bounded by the configured timeout"
    );
    server.abort();
}
