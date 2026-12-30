//! What the MiniMax media driver promises, asserted at the boundaries a caller can see.
//!
//! Every call here goes to a loopback socket this file starts, not to the vendor: the path, the
//! headers the request builder owns, a native refusal, a partially successful image answer and a
//! streamed frame are facts a fixture can state, and none of them costs a token.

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
use crate::inference::{DecisionRequest, EmbedRequest, ModelRef, Operation, StreamEvent, WorkKind};
use crate::message::{Content, MediaSource, Message, Part, PartKind};

fn model() -> ModelRef {
    ModelRef::new("minimax/MiniMax-H3-Image").unwrap()
}

fn speech_model() -> ModelRef {
    ModelRef::new("minimax/speech-2.8-hd").unwrap()
}

#[test]
fn operation_routes_and_declared_options_are_truthful() {
    let provider = driver("http://127.0.0.1:1").provider();
    assert_eq!(
        provider.accepted_options(Operation::Image),
        Some(&[ImagesOptions::ID][..])
    );
    assert_eq!(
        provider.accepted_options(Operation::Speech),
        Some(&[SpeechOptions::ID][..])
    );
    for operation in [
        Operation::Chat,
        Operation::Transcribe,
        Operation::Video,
        Operation::Embed,
        Operation::Decide,
    ] {
        assert_eq!(provider.accepted_options(operation), None, "{operation:?}");
    }

    let image = ModelRequest {
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    let error = route_for(Operation::Image, &image).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.minimax/images"));
    let mut with_images = image;
    with_images.options.insert(ImagesOptions::default());
    assert_eq!(
        route_for(Operation::Image, &with_images).unwrap(),
        Route::Images
    );

    let speech = ModelRequest {
        output: Some(PartKind::Audio),
        ..ModelRequest::default()
    };
    let error = route_for(Operation::Speech, &speech).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.minimax/speech"));
    let mut with_speech = speech;
    with_speech.options.insert(SpeechOptions::new("voice"));
    assert_eq!(
        route_for(Operation::Speech, &with_speech).unwrap(),
        Route::Speech
    );

    for operation in [
        Operation::Chat,
        Operation::Transcribe,
        Operation::Video,
        Operation::Embed,
        Operation::Decide,
    ] {
        let error = route_for(operation, &ModelRequest::default()).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{operation:?}");
        assert_eq!(error.field.as_deref(), Some("operation"), "{operation:?}");
    }
}

fn driver(base_url: &str) -> MiniMax {
    let config = Config {
        endpoint: Endpoint::Custom {
            base_url: base_url.to_owned(),
        },
        auth: Auth::Bearer("k".to_owned()),
        ..Config::default()
    };
    MiniMax::new(config).unwrap()
}

fn image_request() -> ModelRequest {
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message::user("an orange cat")]),
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    request.options.insert(ImagesOptions {
        n: Some(1),
        size: Some(ImageSize::Dimensions {
            width: 1024,
            height: 1024,
        }),
        output_format: Some(ImageOutputFormat::Jpeg),
        response_format: Some(ImageResponseFormat::Url),
        ..ImagesOptions::default()
    });
    request
}

fn speech_request() -> ModelRequest {
    let mut options = SpeechOptions::new("English_Graceful_Lady");
    options.audio_setting = Some(AudioSetting {
        sample_rate: Some(32_000),
        bitrate: Some(128_000),
        format: Some(AudioFormat::Mp3),
        channel: Some(1),
    });
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message::user("say this")]),
        output: Some(PartKind::Audio),
        ..ModelRequest::default()
    };
    request.options.insert(options);
    request
}

/// One loopback answer, and the request that asked for it.
fn serve(status: &str, content_type: &str, body: String) -> (String, JoinHandle<Vec<u8>>) {
    serve_with(status, content_type, body, None)
}

fn serve_with(
    status: &str,
    content_type: &str,
    body: String,
    retry_after: Option<&str>,
) -> (String, JoinHandle<Vec<u8>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let retry = retry_after
        .map(|value| format!("Retry-After: {value}\r\n"))
        .unwrap_or_default();
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
         request-id: header-1\r\n{retry}Connection: close\r\n\r\n{body}",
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
    (format!("http://{address}"), handle)
}

fn path_of(request: &[u8]) -> String {
    String::from_utf8_lossy(request)
        .lines()
        .next()
        .unwrap_or_default()
        .to_owned()
}

fn body_of(request: &[u8]) -> Value {
    let sent = String::from_utf8_lossy(request);
    serde_json::from_str(sent.split_once("\r\n\r\n").unwrap().1).unwrap()
}

fn headers_of(request: &[u8]) -> String {
    let sent = String::from_utf8_lossy(request);
    sent.split_once("\r\n\r\n").unwrap().0.to_ascii_lowercase()
}

fn image_answer() -> String {
    json!({
        "created": 1792308678,
        "data": [
            {
                "url": "https://example.com/output-0.jpg",
                "size": "1024x1024",
                "revised_prompt": "a better orange cat"
            },
            {"error": {"code": "1027", "message": "output image failed content safety check"}}
        ],
        "output_format": "jpeg",
        "usage": {
            "generated_images": 1,
            "total_tokens": 7254,
            "input_tokens": 3174,
            "output_tokens": 4080,
            "input_tokens_details": {"text_tokens": 3174, "image_tokens": 0},
            "output_tokens_details": {"image_tokens": 4080}
        },
        "request_id": "021792308678142a2c883cf675b9804d",
        "base_resp": {"status_code": 0, "status_msg": "success"},
        "trace_id": "t1"
    })
    .to_string()
}

fn speech_answer() -> String {
    json!({
        "data": {
            "audio": "000102",
            "subtitle_file": "https://example.com/subtitles.json",
            "status": 2
        },
        "extra_info": {
            "audio_length": 11124,
            "audio_sample_rate": 32000,
            "audio_size": 179926,
            "bitrate": 128000,
            "word_count": 8,
            "invisible_character_ratio": 0,
            "usage_characters": 8,
            "audio_format": "mp3",
            "audio_channel": 1
        },
        "trace_id": "01b8bf9bb7433cc75c18eee6cfa8fe21",
        "base_resp": {"status_code": 0, "status_msg": "success"}
    })
    .to_string()
}

#[test]
fn a_driver_cannot_be_built_without_a_credential() {
    let error = MiniMax::new(Config::default()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("auth"));
}

#[tokio::test]
async fn the_generator_declares_images_and_speech_and_no_other_door() {
    let driver = driver("http://127.0.0.1:1");
    let provider = driver.provider();
    assert_eq!(
        provider.generator().unwrap().accepts(),
        &["minimax/images", "minimax/speech"]
    );
    assert_eq!(
        provider
            .embed(&model(), EmbedRequest::default())
            .await
            .unwrap_err()
            .kind,
        ErrorKind::Unsupported
    );
    assert_eq!(
        provider
            .decide(&model(), DecisionRequest::default())
            .await
            .unwrap_err()
            .kind,
        ErrorKind::Unsupported
    );
}

#[tokio::test]
async fn no_default_route_and_the_two_media_shapes_this_driver_cannot_answer() {
    let driver = driver("http://127.0.0.1:1");

    let error = driver
        .provider()
        .generate(
            &model(),
            ModelRequest {
                messages: std::sync::Arc::from([Message::user("hello")]),
                ..ModelRequest::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("options"));

    let mut text = image_request();
    text.output = Some(PartKind::Text);
    let error = driver
        .provider()
        .generate(&model(), text)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("output"));

    let mut video = image_request();
    video.output = Some(PartKind::Video);
    let error = driver
        .provider()
        .generate(&model(), video)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("output"));

    let mut video_speech = speech_request();
    video_speech.output = Some(PartKind::Video);
    assert_eq!(
        driver
            .provider()
            .generate(&speech_model(), video_speech)
            .await
            .unwrap_err()
            .kind,
        ErrorKind::Unsupported
    );

    let image_without_options = ModelRequest {
        messages: std::sync::Arc::from([Message::user("a cat")]),
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    assert_eq!(
        driver
            .provider()
            .generate(&model(), image_without_options.clone())
            .await
            .unwrap_err()
            .kind,
        ErrorKind::Unsupported
    );

    let mut both = image_request();
    both.options.insert(SpeechOptions::new("voice"));
    let error = driver
        .provider()
        .generate(&model(), both)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options"));

    let mut image_as_audio = image_request();
    image_as_audio.output = Some(PartKind::Audio);
    let error = driver
        .provider()
        .generate(&model(), image_as_audio)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("output"));

    let mut speech_as_image = speech_request();
    speech_as_image.output = Some(PartKind::Image);
    let error = driver
        .provider()
        .generate(&speech_model(), speech_as_image)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("output"));

    for kind in [
        PartKind::File,
        PartKind::Data,
        PartKind::ToolCall,
        PartKind::ToolResult,
        PartKind::Reasoning,
    ] {
        let mut request = image_without_options.clone();
        request.output = Some(kind);
        let error = route(&request).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid, "{kind:?}");
        assert_eq!(error.field.as_deref(), Some("output"), "{kind:?}");
    }

    let wrong_vendor = image_request();
    let error = driver
        .provider()
        .generate(&ModelRef::new("openai/gpt-5").unwrap(), wrong_vendor)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("model"));
}

#[tokio::test]
async fn text_to_image_posts_to_generations_and_reads_a_partial_success() {
    let (base, server) = serve("200 OK", "application/json", image_answer());
    let driver = driver(&base);
    let mut request = image_request();
    request.options.insert(ImagesOptions {
        n: Some(2),
        size: Some(ImageSize::Dimensions {
            width: 1024,
            height: 1024,
        }),
        output_format: Some(ImageOutputFormat::Jpeg),
        response_format: Some(ImageResponseFormat::Url),
        additional_parameters: BTreeMap::from([("output_compression".to_owned(), json!(80))]),
        ..ImagesOptions::default()
    });
    let answer = driver.provider().generate(&model(), request).await.unwrap();
    assert!(matches!(
        &answer.message.content.0[0],
        Part::Image {
            source: MediaSource::Url { .. }
        }
    ));
    assert_eq!(
        answer.outcome.usage.work.get(&WorkKind::ImagesGenerated),
        Some(&1)
    );
    assert_eq!(
        answer.outcome.receipt.request_id.as_deref(),
        Some("021792308678142a2c883cf675b9804d")
    );
    assert!(
        answer
            .warnings
            .iter()
            .any(|warning| warning.code == "image_failed")
    );
    assert!(
        answer
            .warnings
            .iter()
            .any(|warning| warning.code == "prompt_revised")
    );

    let sent = server.join().unwrap();
    assert!(
        path_of(&sent).starts_with("POST /v1/images/generations HTTP/1.1"),
        "{}",
        path_of(&sent)
    );
    let headers = headers_of(&sent);
    assert!(headers.contains("authorization: bearer k"), "{headers}");
    assert!(headers.contains("accept: application/json"), "{headers}");
    assert!(
        headers.contains("content-type: application/json"),
        "{headers}"
    );
    let body = body_of(&sent);
    assert_eq!(body["model"], "MiniMax-H3-Image");
    assert_eq!(body["prompt"], "an orange cat");
    assert_eq!(body["n"], 2);
    assert_eq!(body["size"], "1024x1024");
    assert_eq!(body["output_format"], "jpeg");
    assert_eq!(body["response_format"], "url");
    assert_eq!(body["output_compression"], 80);
}

#[tokio::test]
async fn a_revised_prompt_equal_to_the_trimmed_request_is_not_a_warning() {
    let body = json!({
        "data": [{
            "url": "https://example.com/output-0.jpg",
            "revised_prompt": "an orange cat"
        }],
        "usage": {"generated_images": 1}
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let mut request = image_request();
    request.messages = std::sync::Arc::from([Message::user("an orange cat\n")]);
    let answer = driver.provider().generate(&model(), request).await.unwrap();
    assert!(
        !answer
            .warnings
            .iter()
            .any(|warning| warning.code == "prompt_revised"),
        "the vendor echoed the trimmed prompt, not a different one"
    );
    assert!(
        answer
            .warnings
            .iter()
            .any(|warning| warning.code == "expiring_url")
    );
    let sent = server.join().unwrap();
    assert_eq!(
        body_of(&sent)["prompt"],
        "an orange cat\n",
        "the request body still carries the caller's prompt unchanged"
    );
}

#[tokio::test]
async fn an_edit_posts_reference_data_uris_to_the_edits_resource() {
    let body = json!({
        "created": 1,
        "data": [{"b64_json": "AQID", "size": "1024x1024"}],
        "output_format": "png",
        "usage": {"generated_images": 1},
        "request_id": "r1"
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message {
            role: crate::Role::User,
            content: Content::new([
                Part::Text {
                    text: "make it blue".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                Part::Image {
                    source: MediaSource::Inline {
                        media_type: "image/png".to_owned(),
                        bytes: vec![1, 2, 3],
                    },
                },
            ]),
            metadata: None,
        }]),
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    request.options.insert(ImagesOptions {
        output_format: Some(ImageOutputFormat::Png),
        response_format: Some(ImageResponseFormat::B64Json),
        ..ImagesOptions::default()
    });
    let answer = driver.provider().generate(&model(), request).await.unwrap();
    assert!(matches!(
        &answer.message.content.0[0],
        Part::Image {
            source: MediaSource::Inline { media_type, bytes }
        } if media_type == "image/png" && bytes == &[1, 2, 3]
    ));

    let sent = server.join().unwrap();
    assert!(
        path_of(&sent).starts_with("POST /v1/images/edits HTTP/1.1"),
        "{}",
        path_of(&sent)
    );
    let body = body_of(&sent);
    assert_eq!(body["images"][0]["image_url"], "data:image/png;base64,AQID");
    assert_eq!(body["response_format"], "b64_json");
    assert_eq!(body["output_format"], "png");
}

#[tokio::test]
async fn an_image_refusal_keeps_its_kind_and_the_delay_it_named() {
    let body = json!({
        "type": "error",
        "error": {
            "type": "unprocessable_entity_error",
            "message": "output image failed content safety check (1027)",
            "http_code": "422"
        },
        "request_id": "r2"
    })
    .to_string();
    let (base, server) = serve_with(
        "422 Unprocessable Entity",
        "application/json",
        body,
        Some("5"),
    );
    let driver = driver(&base);
    let error = driver
        .provider()
        .generate(&model(), image_request())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Denied);
    assert_eq!(error.retry_after_millis, Some(5_000));
    assert!(error.message.contains("1027"), "{error:?}");
    server.join().unwrap();
}

#[tokio::test]
async fn speech_whole_posts_the_typed_body_and_decodes_hex() {
    let (base, server) = serve("200 OK", "application/json", speech_answer());
    let driver = driver(&base);
    let mut request = speech_request();
    let mut options = SpeechOptions::new("English_Graceful_Lady");
    options.audio_setting = Some(AudioSetting {
        sample_rate: Some(32_000),
        bitrate: Some(128_000),
        format: Some(AudioFormat::Mp3),
        channel: Some(1),
    });
    options.language_boost = Some(LanguageBoost::auto());
    options.subtitle_enable = Some(true);
    options.subtitle_type = Some(SubtitleType::Sentence);
    options.output_format = Some(SpeechOutputFormat::Hex);
    request.options.insert(options);
    let answer = driver
        .provider()
        .generate(&speech_model(), request)
        .await
        .unwrap();
    assert!(matches!(
        &answer.message.content.0[0],
        Part::Audio {
            source: MediaSource::Inline { media_type, bytes },
            duration_millis: Some(11124),
            subtitles: None,
            ..
        } if media_type == "audio/mpeg" && bytes == &[0, 1, 2]
    ));
    assert!(matches!(
        &answer.message.content.0[1],
        Part::File {
            source: MediaSource::Url { media_type, .. },
            ..
        } if media_type == "application/json"
    ));
    assert_eq!(
        answer.outcome.usage.work.get(&WorkKind::InputCharacters),
        Some(&8)
    );
    assert_eq!(
        answer.outcome.receipt.response_id.as_deref(),
        Some("01b8bf9bb7433cc75c18eee6cfa8fe21")
    );
    assert_eq!(
        answer.outcome.receipt.request_id.as_deref(),
        Some("header-1")
    );

    let sent = server.join().unwrap();
    assert!(
        path_of(&sent).starts_with("POST /v1/t2a_v2 HTTP/1.1"),
        "{}",
        path_of(&sent)
    );
    let body = body_of(&sent);
    assert_eq!(body["model"], "speech-2.8-hd");
    assert_eq!(body["text"], "say this");
    assert_eq!(body["voice_setting"]["voice_id"], "English_Graceful_Lady");
    assert_eq!(body["audio_setting"]["sample_rate"], 32_000);
    assert_eq!(body["audio_setting"]["format"], "mp3");
    assert_eq!(body["language_boost"], "auto");
    assert_eq!(body["subtitle_enable"], true);
    assert_eq!(body["subtitle_type"], "sentence");
    assert_eq!(body["output_format"], "hex");
    assert!(body.get("stream").is_none());
}

#[tokio::test]
async fn a_speech_refusal_can_arrive_under_http_200() {
    let body = json!({
        "base_resp": {"status_code": 1002, "status_msg": "rate limit exceeded"},
        "trace_id": "t1"
    })
    .to_string();
    let (base, server) = serve("200 OK", "application/json", body);
    let driver = driver(&base);
    let error = driver
        .provider()
        .generate(&speech_model(), speech_request())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Budget);
    assert!(error.message.contains("1002"), "{error:?}");
    server.join().unwrap();
}

#[tokio::test]
async fn streaming_combinations_are_refused_before_the_socket_is_opened() {
    let driver = driver("http://127.0.0.1:1");

    let mut url = speech_request();
    let mut options = SpeechOptions::new("voice");
    options.output_format = Some(SpeechOutputFormat::Url);
    url.options.insert(options);
    let error = driver
        .provider()
        .generate_stream(&speech_model(), url)
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert!(error.field.as_deref().unwrap().ends_with("output_format"));

    let mut word_streaming = speech_request();
    let mut options = SpeechOptions::new("voice");
    options.subtitle_enable = Some(true);
    options.subtitle_type = Some(SubtitleType::WordStreaming);
    word_streaming.options.insert(options);
    let error = driver
        .provider()
        .generate(&speech_model(), word_streaming)
        .await
        .unwrap_err();
    assert!(error.field.as_deref().unwrap().ends_with("subtitle_type"));

    let mut base64_images = image_request();
    base64_images.options.insert(ImagesOptions {
        response_format: Some(ImageResponseFormat::B64Json),
        ..ImagesOptions::default()
    });
    let error = driver
        .provider()
        .generate_stream(&model(), base64_images)
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert!(error.field.as_deref().unwrap().ends_with("response_format"));
}

#[tokio::test]
async fn streamed_image_events_reach_the_caller_and_assemble_in_order() {
    let body = [
        json!({
            "type": "image_generation.partial_succeeded",
            "image_index": 1,
            "url": "https://example.com/1.jpg"
        }),
        json!({
            "type": "image_generation.partial_failed",
            "image_index": 2,
            "code": "1027",
            "message": "withheld",
            "base_resp": {"status_code": 0, "status_msg": "success"},
            "trace_id": "t1"
        }),
        json!({
            "type": "image_generation.partial_succeeded",
            "image_index": 0,
            "url": "https://example.com/0.jpg"
        }),
        json!({
            "type": "image_generation.completed",
            "usage": {"generated_images": 2},
            "request_id": "body-1",
            "base_resp": {"status_code": 0, "status_msg": "success"},
            "trace_id": "t1"
        }),
    ]
    .iter()
    .map(|frame| format!("data: {frame}\n\n"))
    .collect::<String>();
    let (base, server) = serve("200 OK", "text/event-stream", body);
    let driver = driver(&base);
    let mut request = image_request();
    request.options.insert(ImagesOptions {
        n: Some(3),
        ..ImagesOptions::default()
    });
    let mut stream = driver
        .provider()
        .generate_stream(&model(), request)
        .await
        .unwrap();
    let mut indices = Vec::new();
    let mut ended = false;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::Part { index, .. } => indices.push(index),
            StreamEvent::End { .. } => ended = true,
            _ => {}
        }
    }
    assert_eq!(
        indices,
        vec![0, 1],
        "streamed image parts use their final content positions, not completion order"
    );
    assert!(ended);
    let answer = stream.result().unwrap();
    assert_eq!(
        answer.outcome.usage.work.get(&WorkKind::ImagesGenerated),
        Some(&2)
    );
    assert!(
        answer
            .warnings
            .iter()
            .any(|warning| warning.code == "expiring_url"),
        "a streamed successful image is still a URL that expires"
    );
    let sent = server.join().unwrap();
    assert!(
        path_of(&sent).starts_with("POST /v1/images/generations HTTP/1.1"),
        "{}",
        path_of(&sent)
    );
    assert!(headers_of(&sent).contains("accept: text/event-stream"));
    assert_eq!(body_of(&sent)["stream"], true);
}

#[tokio::test]
async fn a_streamed_edit_posts_references_and_uses_image_edit_events() {
    let body = [
        json!({
            "type": "image_edit.partial_succeeded",
            "image_index": 0,
            "url": "https://example.com/edited.png"
        }),
        json!({
            "type": "image_edit.completed",
            "usage": {"generated_images": 1},
            "request_id": "body-2"
        }),
    ]
    .iter()
    .map(|frame| format!("data: {frame}\n\n"))
    .collect::<String>();
    let (base, server) = serve("200 OK", "text/event-stream", body);
    let driver = driver(&base);
    let mut request = ModelRequest {
        messages: std::sync::Arc::from([Message {
            role: crate::Role::User,
            content: Content::new([
                Part::Text {
                    text: "make it blue".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                Part::Image {
                    source: MediaSource::Inline {
                        media_type: "image/png".to_owned(),
                        bytes: vec![1, 2, 3],
                    },
                },
            ]),
            metadata: None,
        }]),
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    request.options.insert(ImagesOptions {
        n: Some(1),
        output_format: Some(ImageOutputFormat::Png),
        ..ImagesOptions::default()
    });
    let mut stream = driver
        .provider()
        .generate_stream(&model(), request)
        .await
        .unwrap();
    let mut parts = 0;
    let mut ended = false;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::Part { .. } => parts += 1,
            StreamEvent::End { .. } => ended = true,
            _ => {}
        }
    }
    assert_eq!(parts, 1);
    assert!(ended);
    let answer = stream.result().unwrap();
    assert!(
        answer
            .warnings
            .iter()
            .any(|warning| warning.code == "expiring_url")
    );
    assert_eq!(answer.outcome.receipt.request_id.as_deref(), Some("body-2"));

    let sent = server.join().unwrap();
    assert!(
        path_of(&sent).starts_with("POST /v1/images/edits HTTP/1.1"),
        "{}",
        path_of(&sent)
    );
    let body = body_of(&sent);
    assert_eq!(body["stream"], true);
    assert_eq!(body["response_format"], "url");
    assert_eq!(body["images"][0]["image_url"], "data:image/png;base64,AQID");
}

#[tokio::test]
async fn generate_stream_refuses_text_video_and_no_options_before_the_socket() {
    let driver = driver("http://127.0.0.1:1");

    let no_options = ModelRequest {
        messages: std::sync::Arc::from([Message::user("a cat")]),
        ..ModelRequest::default()
    };
    let error = driver
        .provider()
        .generate_stream(&model(), no_options)
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("options"));

    for output in [PartKind::Text, PartKind::Video] {
        let mut request = image_request();
        request.output = Some(output);
        let error = driver
            .provider()
            .generate_stream(&model(), request)
            .await
            .err()
            .unwrap();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{output:?}");
        assert_eq!(error.field.as_deref(), Some("output"), "{output:?}");
    }

    let mut speech_video = speech_request();
    speech_video.output = Some(PartKind::Video);
    let error = driver
        .provider()
        .generate_stream(&speech_model(), speech_video)
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
}

#[tokio::test]
async fn streamed_speech_reaches_the_caller_and_assembles_the_final_payload() {
    let body = [
        json!({
            "data": {"audio": "0001", "status": 1},
            "extra_info": {"audio_format": "mp3", "usage_characters": 1},
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {
                "audio": "000102",
                "status": 2,
                "subtitles": [{"text": "say this", "text_begin": 0}]
            },
            "extra_info": {"audio_format": "mp3", "audio_length": 10, "usage_characters": 8},
            "trace_id": "t1",
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }),
    ]
    .iter()
    .map(|frame| format!("data: {frame}\n\n"))
    .collect::<String>();
    let (base, server) = serve("200 OK", "text/event-stream", body);
    let driver = driver(&base);
    let mut stream = driver
        .provider()
        .generate_stream(&speech_model(), speech_request())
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
    assert!(matches!(
        &answer.message.content.0[0],
        Part::Audio {
            source: MediaSource::Inline { bytes, .. },
            duration_millis: Some(10),
            subtitles: Some(subtitles),
            ..
        } if bytes == &[0, 1, 2]
            && subtitles.len() == 1
            && subtitles[0].text == "say this"
    ));
    let sent = server.join().unwrap();
    assert!(
        path_of(&sent).starts_with("POST /v1/t2a_v2 HTTP/1.1"),
        "{}",
        path_of(&sent)
    );
    assert!(headers_of(&sent).contains("accept: text/event-stream"));
    assert_eq!(body_of(&sent)["stream"], true);
    assert_eq!(body_of(&sent)["output_format"], "hex");
}

#[tokio::test]
async fn a_streamed_http_refusal_is_an_error_before_sse_parsing() {
    let body = json!({"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}})
        .to_string();
    let (base, server) = serve_with(
        "429 Too Many Requests",
        "text/event-stream",
        body,
        Some("3"),
    );
    let driver = driver(&base);
    let error = driver
        .provider()
        .generate_stream(&speech_model(), speech_request())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Budget);
    assert_eq!(error.retry_after_millis, Some(3_000));
    assert!(
        error.is_retryable(),
        "a rate limit with a Retry-After delay is retryable"
    );
    server.join().unwrap();
}

#[test]
fn custom_headers_cannot_replace_the_credential_or_the_accept_header() {
    let config = Config {
        endpoint: Endpoint::Custom {
            base_url: "https://gateway.internal/minimax".to_owned(),
        },
        auth: Auth::Bearer("k".to_owned()),
        headers: BTreeMap::from([
            (
                "authorization".to_owned(),
                "Bearer not-the-configured-key".to_owned(),
            ),
            ("accept".to_owned(), "text/plain".to_owned()),
            ("x-gateway-hint".to_owned(), "prod".to_owned()),
        ]),
        ..Config::default()
    };
    let driver = MiniMax::new(config).unwrap();
    let headers = driver.headers().unwrap();
    assert_eq!(headers["authorization"], "Bearer k");
    assert!(headers.get("accept").is_none());
    assert_eq!(headers["x-gateway-hint"], "prod");
}

#[tokio::test]
async fn an_oversized_response_body_is_refused_with_a_readable_error() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = [0u8; 8192];
        let _ = stream.read(&mut request).unwrap();
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 999999999\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        stream.flush().unwrap();
    });
    let driver = driver(&format!("http://{address}"));
    let error = driver
        .provider()
        .generate(&model(), image_request())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("body"));
    assert!(
        error.message.contains("limit") && error.message.contains("bytes"),
        "{error:?}"
    );
    server.join().unwrap();
}

#[tokio::test]
async fn an_option_this_driver_does_not_declare_is_refused_before_dispatch() {
    #[derive(Debug, Clone, PartialEq)]
    struct Foreign;
    impl ProviderOptions for Foreign {
        const ID: &'static str = "test/foreign";
    }

    let driver = driver("http://127.0.0.1:1");
    let mut request = image_request();
    request.options.insert(Foreign);
    let error = driver
        .provider()
        .generate(&model(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.test/foreign"));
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
            base_url: format!("http://{address}"),
        },
        auth: Auth::Bearer("k".to_owned()),
        timeout: std::time::Duration::from_millis(100),
        ..Config::default()
    };
    let driver = MiniMax::new(config).unwrap();
    let started = std::time::Instant::now();
    let error = driver
        .provider()
        .generate_stream(&speech_model(), speech_request())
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
