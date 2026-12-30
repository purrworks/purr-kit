//! What the openai driver promises, asserted at the boundaries a caller can see.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use serde_json::json;

use super::*;
use crate::inference::{Options, ProviderOptions};
use crate::message::{Content, Message, Part, PartKind, Role};

fn driver(auth: Auth) -> Result<Driver> {
    Driver::new(Config::new(auth, Extra::default()))
}

fn driver_at(base_url: &str) -> Driver {
    Driver::new(Config {
        endpoint: Endpoint::Compatible {
            base_url: base_url.to_owned(),
            api_version: None,
        },
        auth: Auth::Bearer("sk-1".to_owned()),
        ..Config::default()
    })
    .unwrap()
}

fn request_with_foreign_reasoning() -> ModelRequest {
    ModelRequest {
        messages: std::sync::Arc::from([
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: Content::new([Part::Reasoning {
                    text: "weighing".to_owned(),
                    signature: None,
                    id: None,
                    source: Some("dashscope".to_owned()),
                }]),
                metadata: None,
            },
        ]),
        ..ModelRequest::default()
    }
}

async fn serve_once(
    content_type: &'static str,
    body: String,
) -> (String, tokio::task::JoinHandle<String>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut request = Vec::new();
        let mut buffer = [0_u8; 4096];
        let mut expected = None;
        loop {
            let read = stream.read(&mut buffer).await.unwrap();
            if read == 0 {
                break;
            }
            request.extend_from_slice(&buffer[..read]);
            if expected.is_none()
                && let Some(position) = request.windows(4).position(|window| window == b"\r\n\r\n")
            {
                let headers = String::from_utf8_lossy(&request[..position]).to_ascii_lowercase();
                let length = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                expected = Some(position + 4 + length);
            }
            if expected.is_some_and(|expected| request.len() >= expected) {
                break;
            }
        }
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
        String::from_utf8_lossy(&request).into_owned()
    });
    (format!("http://{address}"), handle)
}

#[tokio::test]
async fn a_whole_call_reports_request_warnings_before_response_warnings() {
    let body = json!({
        "id": "resp_1",
        "object": "response",
        "status": "completed",
        "model": "gpt-5",
        "output": [{
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "refusal", "refusal": "I cannot help with that."}]
        }],
        "usage": {"input_tokens": 1, "output_tokens": 1}
    })
    .to_string();
    let (base, server) = serve_once("application/json", body).await;
    let built = driver_at(&base);
    let answer = built
        .provider()
        .generate(
            &ModelRef::new("openai/gpt-5").unwrap(),
            request_with_foreign_reasoning(),
        )
        .await
        .unwrap();
    assert_eq!(answer.warnings.len(), 2);
    assert_eq!(answer.warnings[0].field, crate::inference::Field::Messages);
    assert_eq!(answer.warnings[0].code, "reasoning_not_replayable");
    assert_eq!(answer.warnings[1].field, crate::inference::Field::Output);
    assert_eq!(answer.warnings[1].code, "refused");
    let sent = server.await.unwrap();
    assert!(sent.starts_with("POST /responses HTTP/1.1"), "{sent}");
}

#[tokio::test]
async fn a_streamed_call_reports_request_warnings_before_response_warnings() {
    let body = format!(
        "data: {}\n\ndata: {}\n\n",
        json!({"type": "response.created", "response": {"id": "resp_1"}}),
        json!({
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "object": "response",
                "status": "completed",
                "model": "gpt-5",
                "output": [{
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "refusal", "refusal": "I cannot help with that."}]
                }],
                "usage": {"input_tokens": 1, "output_tokens": 1}
            }
        })
    );
    let (base, server) = serve_once("text/event-stream", body).await;
    let built = driver_at(&base);
    let mut stream = built
        .provider()
        .generate_stream(
            &ModelRef::new("openai/gpt-5").unwrap(),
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
    assert_eq!(answer.warnings[1].code, "refused");
    server.await.unwrap();
}

#[test]
fn a_driver_cannot_be_built_without_a_credential() {
    let error = driver(Auth::Bearer(String::new())).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("auth"));
}

#[test]
fn a_bearer_credential_arrives_with_its_scheme() {
    let built = driver(Auth::Bearer("sk-1".to_owned())).unwrap();
    let headers = built.header_map().unwrap();
    assert_eq!(headers["authorization"], "Bearer sk-1");
}

#[test]
fn the_organisation_and_project_ride_along_when_set() {
    let mut config = Config::new(Auth::Bearer("sk-1".to_owned()), Extra::default());
    config.extra.organization = Some("org-1".to_owned());
    config.extra.project = Some("proj-1".to_owned());
    config
        .headers
        .insert("x-gateway".to_owned(), "yes".to_owned());
    let built = Driver::new(config).unwrap();
    let headers = built.header_map().unwrap();
    assert_eq!(headers["openai-organization"], "org-1");
    assert_eq!(headers["openai-project"], "proj-1");
    assert_eq!(headers["x-gateway"], "yes");
}

#[test]
fn a_header_that_cannot_cross_the_wire_is_refused_where_the_driver_is_built() {
    // A dropped header is a request that reaches a gateway without the routing hint it needs, and
    // the failure would surface as a 404 rather than as the typing mistake it is.
    let mut config = Config::new(Auth::Bearer("sk-1".to_owned()), Extra::default());
    config.headers.insert("x key".to_owned(), "v".to_owned());
    let error = Driver::new(config).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("headers"));
}

#[test]
fn the_provider_reports_every_route_this_driver_declares() {
    // An option a driver refused here would fail before dispatch, so the list is what makes the
    // image and audio routes reachable at all.
    let built = driver(Auth::Bearer("sk-1".to_owned())).unwrap();
    let provider = built.provider();
    assert_eq!(
        provider.generator().unwrap().accepts(),
        &[
            ResponsesOptions::ID,
            ImagesOptions::ID,
            ImageEditOptions::ID,
            AudioSpeechOptions::ID,
            AudioTranscriptionOptions::ID
        ]
    );
    let embedder: &dyn Embedder = &built;
    assert_eq!(
        embedder.accepts(),
        &[EmbeddingsOptions::ID],
        "the embedder declares the one route it serves, and the generator does not claim it"
    );
    let decider: &dyn Decider = &built;
    assert_eq!(
        decider.accepts(),
        &[DecisionsOptions::ID],
        "the decider declares the one route it serves, and the generator does not claim it"
    );
    assert_eq!(
        provider.accepted_options(Operation::Chat),
        Some(&[ResponsesOptions::ID][..])
    );
    assert_eq!(
        provider.accepted_options(Operation::Transcribe),
        Some(&[AudioTranscriptionOptions::ID][..])
    );
    assert_eq!(
        provider.accepted_options(Operation::Speech),
        Some(&[AudioSpeechOptions::ID][..])
    );
    assert_eq!(
        provider.accepted_options(Operation::Image),
        Some(&[ImagesOptions::ID, ImageEditOptions::ID][..])
    );
    assert_eq!(provider.accepted_options(Operation::Video), None);
    let assembled = format!("{provider:?}");
    assert!(assembled.contains("decider: true"), "{assembled}");
}

#[test]
fn operation_routes_require_their_own_options_and_never_fall_back() {
    let chat = ModelRequest::default();
    assert_eq!(
        route_for(Operation::Chat, &chat).unwrap(),
        Route::Text,
        "chat requires no options"
    );

    let mut contradictory = chat.clone();
    contradictory
        .options
        .insert(AudioTranscriptionOptions::default());
    let error = route_for(Operation::Chat, &contradictory).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.openai/audio-transcription")
    );
    assert_eq!(route(&contradictory).unwrap(), Route::Transcription);

    let error = route_for(Operation::Transcribe, &chat).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.openai/audio-transcription")
    );
    let mut transcription = chat.clone();
    transcription
        .options
        .insert(AudioTranscriptionOptions::default());
    assert_eq!(
        route_for(Operation::Transcribe, &transcription).unwrap(),
        Route::Transcription
    );

    let mut speech = ModelRequest {
        output: Some(PartKind::Audio),
        ..chat.clone()
    };
    speech.options.insert(AudioSpeechOptions::new(Voice::Alloy));
    assert_eq!(
        route_for(Operation::Speech, &speech).unwrap(),
        Route::Speech
    );
    let error = route_for(
        Operation::Speech,
        &ModelRequest {
            output: Some(PartKind::Audio),
            ..chat.clone()
        },
    )
    .unwrap_err();
    assert_eq!(error.field.as_deref(), Some("options.openai/audio-speech"));

    let mut image = ModelRequest {
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    image.options.insert(ImagesOptions::default());
    assert_eq!(route_for(Operation::Image, &image).unwrap(), Route::Images);
    image.options = Options::new();
    image.options.insert(ImageEditOptions::default());
    assert_eq!(route_for(Operation::Image, &image).unwrap(), Route::Edits);
    let error = route_for(
        Operation::Image,
        &ModelRequest {
            output: Some(PartKind::Image),
            ..ModelRequest::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options"));

    let error = route_for(Operation::Video, &chat).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("operation"));
}

#[tokio::test]
async fn policy_selected_chat_and_transcription_reach_their_endpoints_and_contradictions_fail_before_network()
 {
    use std::sync::{Arc, Mutex};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use crate::error::{Error, Result};
    use crate::inference::{
        Capabilities, Lifecycle, Limits, Operation, RouteContext, RouteDecision, RouteTarget,
        Router, RoutingPolicy,
    };
    use crate::message::{Content, MediaSource, Message, Part, Role};

    struct SelectOperation(Operation);

    impl RoutingPolicy for SelectOperation {
        fn choose(&self, context: &RouteContext<'_>) -> Result<Option<RouteDecision>> {
            let candidate = context
                .candidates
                .first()
                .ok_or_else(|| Error::invalid("no candidate").at("model_hint"))?;
            Ok(Some(RouteDecision {
                provider: candidate.provider.clone(),
                model: candidate.model.clone(),
                operation: self.0,
            }))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let paths = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&paths);
    let server = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let mut request = Vec::new();
            let mut buffer = [0_u8; 4096];
            let header_end = loop {
                let Ok(read) = stream.read(&mut buffer).await else {
                    break None;
                };
                if read == 0 {
                    break None;
                }
                request.extend_from_slice(&buffer[..read]);
                if let Some(position) = request.windows(4).position(|window| window == b"\r\n\r\n")
                {
                    break Some(position);
                }
            };
            let Some(header_end) = header_end else {
                continue;
            };
            let head = String::from_utf8_lossy(&request[..header_end]);
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("")
                .to_owned();
            let body_len = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let total = header_end + 4 + body_len;
            while request.len() < total {
                let Ok(read) = stream.read(&mut buffer).await else {
                    break;
                };
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..read]);
            }
            seen.lock().unwrap().push(path.clone());
            let body = if path.ends_with("/responses") {
                r#"{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"hello"}]}],"model":"gpt-5","usage":{"input_tokens":1,"output_tokens":1}}"#
            } else if path.ends_with("/audio/transcriptions") {
                r#"{"text":"hello"}"#
            } else {
                r#"{"error":{"message":"unexpected route","type":"invalid_request_error"}}"#
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes()).await;
            let _ = stream.flush().await;
        }
    });

    let config = Config {
        endpoint: Endpoint::Compatible {
            base_url: format!("http://{address}"),
            api_version: None,
        },
        auth: Auth::Bearer("sk-1".to_owned()),
        ..Config::default()
    };
    let provider = Driver::new(config).unwrap().provider();
    let build_router = |operation: Operation| {
        let mut router = Router::new();
        router
            .register_provider("openai", Arc::new(provider.clone()))
            .unwrap();
        router
            .register_target(RouteTarget {
                provider: "openai".to_owned(),
                model: ModelRef::new("openai/gpt-5").unwrap(),
                name: "gpt".to_owned(),
                description: "policy-selected operation".to_owned(),
                capabilities: Capabilities {
                    inputs: vec![PartKind::Text, PartKind::Audio],
                    outputs: vec![PartKind::Text],
                    operations: vec![Operation::Chat, Operation::Transcribe],
                    embedding_dimensions: None,
                    hosted_web_search: false,
                },
                limits: Limits::default(),
                lifecycle: Lifecycle::default(),
            })
            .unwrap();
        router.with_policy(SelectOperation(operation))
    };

    let chat_request = ModelRequest {
        messages: vec![Message::user("hello")].into(),
        ..ModelRequest::default()
    };
    let answer = build_router(Operation::Chat)
        .generate("gpt", chat_request)
        .await
        .unwrap();
    assert_eq!(answer.model, ModelRef::new("openai/gpt-5").unwrap());

    let audio = Part::Audio {
        source: MediaSource::Inline {
            media_type: "audio/wav".to_owned(),
            bytes: vec![1, 2, 3],
        },
        format: None,
        duration_millis: None,
        subtitles: None,
    };
    let mut transcription = ModelRequest {
        messages: vec![Message {
            role: Role::User,
            content: Content::new([audio]),
            metadata: None,
        }]
        .into(),
        ..ModelRequest::default()
    };
    transcription
        .options
        .insert(AudioTranscriptionOptions::default());
    let transcript = build_router(Operation::Transcribe)
        .generate("gpt", transcription)
        .await
        .unwrap();
    assert_eq!(transcript.model, ModelRef::new("openai/gpt-5").unwrap());

    let mut contradictory = ModelRequest {
        messages: vec![Message::user("hello")].into(),
        ..ModelRequest::default()
    };
    contradictory
        .options
        .insert(AudioTranscriptionOptions::default());
    let error = build_router(Operation::Chat)
        .generate("gpt", contradictory)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.openai/audio-transcription")
    );

    let missing = ModelRequest {
        messages: vec![Message {
            role: Role::User,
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
        }]
        .into(),
        ..ModelRequest::default()
    };
    let error = build_router(Operation::Transcribe)
        .generate("gpt", missing)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.openai/audio-transcription")
    );

    assert_eq!(
        paths.lock().unwrap().as_slice(),
        ["/responses", "/audio/transcriptions"],
        "policy-selected Chat and Transcribe each reach their own endpoint; contradictions never reach the socket"
    );
    server.abort();
}

#[test]
fn an_image_output_without_image_options_is_refused_rather_than_guessed() {
    let request = ModelRequest {
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    let error = route(&request).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("output"));
}

#[test]
fn image_options_alone_name_the_route_because_output_silent_is_not_output_text() {
    let mut request = ModelRequest {
        ..ModelRequest::default()
    };
    request.options.insert(ImagesOptions::default());
    assert!(matches!(route(&request), Ok(Route::Images)));

    request.options.insert(ImageEditOptions::default());
    let error = route(&request).unwrap_err();
    assert_eq!(
        error.field.as_deref(),
        Some("options"),
        "two image routes at once"
    );
}

#[test]
fn text_options_and_image_options_in_one_call_are_refused() {
    let mut request = ModelRequest::default();
    request.options.insert(ResponsesOptions::default());
    request.options.insert(ImagesOptions::default());
    let error = route(&request).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options"));
}

#[test]
fn a_video_output_is_refused_with_the_reason_why() {
    // The endpoint exists in the vendor's spec and was retired; a driver that sent this call would
    // spend a request to learn that.
    let request = ModelRequest {
        output: Some(PartKind::Video),
        ..ModelRequest::default()
    };
    let error = route(&request).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("output"));
    assert!(error.message.contains("video"), "{error:?}");
}

#[test]
fn a_non_shape_part_kind_is_refused_as_an_output() {
    for kind in [
        PartKind::File,
        PartKind::Data,
        PartKind::ToolCall,
        PartKind::ToolResult,
        PartKind::Reasoning,
    ] {
        let request = ModelRequest {
            output: Some(kind),
            ..ModelRequest::default()
        };
        let error = route(&request).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid, "{kind:?}");
        assert_eq!(error.field.as_deref(), Some("output"), "{kind:?}");
    }
}

#[test]
fn an_audio_output_without_audio_options_is_refused_rather_than_guessed() {
    // There are two audio routes and they produce opposite shapes, so "give me audio" on its own
    // names neither. Picking a voice or a model for the caller is the driver's decision to not
    // take.
    let request = ModelRequest {
        output: Some(PartKind::Audio),
        ..ModelRequest::default()
    };
    let error = route(&request).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("output"));
}

#[test]
fn audio_options_alone_name_the_route_because_output_silent_is_not_output_text() {
    let mut speech = ModelRequest::default();
    speech.options.insert(AudioSpeechOptions::new(Voice::Alloy));
    assert_eq!(route(&speech).unwrap(), Route::Speech);

    let mut transcription = ModelRequest::default();
    transcription
        .options
        .insert(AudioTranscriptionOptions::default());
    assert_eq!(route(&transcription).unwrap(), Route::Transcription);
}

#[test]
fn audio_options_with_the_other_shape_are_refused_rather_than_answered_the_wrong_way() {
    // Asking for audio and naming the route that turns audio into text is a contradiction, and
    // so is the reverse: one of the two halves is a mistake, and the driver cannot tell which.
    let mut speech = ModelRequest {
        output: Some(PartKind::Text),
        ..ModelRequest::default()
    };
    speech.options.insert(AudioSpeechOptions::new(Voice::Alloy));
    let error = route(&speech).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("output"));

    let mut transcription = ModelRequest {
        output: Some(PartKind::Audio),
        ..ModelRequest::default()
    };
    transcription
        .options
        .insert(AudioTranscriptionOptions::default());
    let error = route(&transcription).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("output"));
}

#[test]
fn a_call_that_names_two_audio_routes_is_refused() {
    let mut request = ModelRequest::default();
    request
        .options
        .insert(AudioSpeechOptions::new(Voice::Alloy));
    request.options.insert(AudioTranscriptionOptions::default());
    let error = route(&request).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options"));
}

#[test]
fn two_routes_of_different_operations_in_one_call_are_refused() {
    // Every pair, not just the two that existed when the rule was written: the check counts the
    // option names a call carries, so a route added next year cannot slip past it.
    let mut text_and_speech = ModelRequest::default();
    text_and_speech.options.insert(ResponsesOptions::default());
    text_and_speech
        .options
        .insert(AudioSpeechOptions::new(Voice::Alloy));
    let error = route(&text_and_speech).unwrap_err();
    assert_eq!(error.field.as_deref(), Some("options"));

    let mut image_and_transcription = ModelRequest::default();
    image_and_transcription
        .options
        .insert(ImagesOptions::default());
    image_and_transcription
        .options
        .insert(AudioTranscriptionOptions::default());
    let error = route(&image_and_transcription).unwrap_err();
    assert_eq!(error.field.as_deref(), Some("options"));
}

#[tokio::test]
async fn zero_embedding_dimensions_are_refused_before_the_socket_is_opened() {
    let config = Config {
        endpoint: Endpoint::Compatible {
            base_url: "http://127.0.0.1:1".to_owned(),
            api_version: None,
        },
        auth: Auth::Bearer("sk-1".to_owned()),
        ..Config::default()
    };
    let built = Driver::new(config).unwrap();
    let request = crate::inference::EmbedRequest {
        input: vec![crate::message::Content::text("a document")],
        dimensions: Some(0),
        ..crate::inference::EmbedRequest::default()
    };
    let error = built
        .provider()
        .embed(
            &crate::inference::ModelRef::new("openai/text-embedding-3-small").unwrap(),
            request,
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("dimensions"));
}

#[tokio::test]
async fn a_stream_refusal_whose_body_stalls_is_bounded_by_the_timeout() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut request = [0u8; 4096];
        let _ = stream.read(&mut request).await;
        let _ = stream
            .write_all(
                b"HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: 100\r\nConnection: close\r\n\r\n",
            )
            .await;
        tokio::time::sleep(std::time::Duration::from_secs(5)).await;
    });
    let config = Config {
        endpoint: Endpoint::Compatible {
            base_url: format!("http://{address}"),
            api_version: None,
        },
        auth: Auth::Bearer("sk-1".to_owned()),
        timeout: std::time::Duration::from_millis(100),
        ..Config::default()
    };
    let built = Driver::new(config).unwrap();
    let request = ModelRequest {
        messages: std::sync::Arc::from([crate::message::Message::user("hi")]),
        ..ModelRequest::default()
    };
    let started = std::time::Instant::now();
    let error = built
        .generate_stream(
            &crate::inference::ModelRef::new("openai/gpt-5").unwrap(),
            request,
        )
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Timeout, "{error}");
    assert_eq!(error.field.as_deref(), Some("body"));
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "the refusal body wait was not bounded by the configured timeout"
    );
    server.abort();
}

#[tokio::test]
async fn a_stream_of_an_audio_route_says_that_it_does_not_stream() {
    // Two more dialects to parse — `sse` for speech, fragments for a transcript — and neither is
    // shipped, so the refusal names streaming rather than quietly answering whole.
    let built = driver(Auth::Bearer("sk-1".to_owned())).unwrap();
    let mut speech = ModelRequest {
        messages: std::sync::Arc::from([crate::message::Message::user("hi")]),
        ..ModelRequest::default()
    };
    speech.options.insert(AudioSpeechOptions::new(Voice::Alloy));
    let error = built
        .generate_stream(
            &crate::inference::ModelRef::new("openai/gpt-4o-mini-tts").unwrap(),
            speech,
        )
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert!(error.message.contains("stream"), "{error:?}");

    let mut transcription = ModelRequest {
        messages: std::sync::Arc::from([crate::message::Message::user("hi")]),
        ..ModelRequest::default()
    };
    transcription
        .options
        .insert(AudioTranscriptionOptions::default());
    let error = built
        .generate_stream(
            &crate::inference::ModelRef::new("openai/whisper-1").unwrap(),
            transcription,
        )
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert!(error.message.contains("stream"), "{error:?}");
}

#[test]
fn a_config_debug_form_still_hides_the_key_after_a_driver_was_built() {
    let built = driver(Auth::Bearer("sk-never-print".to_owned())).unwrap();
    let printed = format!("{:?}", built.config());
    assert!(!printed.contains("sk-never-print"), "{printed}");
    let printed = format!("{built:?}");
    assert!(!printed.contains("sk-never-print"), "{printed}");
}

#[test]
fn a_custom_header_cannot_replace_the_credential_or_attribution() {
    let mut config = Config::new(Auth::Bearer("sk-1".to_owned()), Extra::default());
    config.extra.organization = Some("org-1".to_owned());
    config
        .headers
        .insert("authorization".to_owned(), "Bearer wrong".to_owned());
    config
        .headers
        .insert("openai-organization".to_owned(), "org-wrong".to_owned());
    config
        .headers
        .insert("accept".to_owned(), "text/plain".to_owned());
    let headers = Driver::new(config).unwrap().header_map().unwrap();
    assert_eq!(headers["authorization"], "Bearer sk-1");
    assert_eq!(headers["openai-organization"], "org-1");
    assert!(headers.get("accept").is_none(), "{headers:?}");
}
