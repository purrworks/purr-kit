//! What the openai driver promises, asserted at the boundaries a caller can see.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use super::*;
use crate::inference::ProviderOptions;
use crate::message::PartKind;

fn driver(auth: Auth) -> Result<Driver> {
    Driver::new(Config::new(auth, Extra::default()))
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
        provider.generator().accepts(),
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
    let assembled = format!("{provider:?}");
    assert!(assembled.contains("decider: true"), "{assembled}");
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
