//! What the two audio routes promise, asserted at the boundaries a caller can see.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use serde_json::{Value, json};

use super::request::recording_of;
use super::*;
use crate::error::ErrorKind;
use crate::inference::driver::Auth;
use crate::inference::driver::openai::Config;
use crate::inference::{
    FinishReason, InputTokenUsage, ModelRef, ModelRequest, ProviderOptions, Usage, WorkKind,
};
use crate::message::{Content, MediaSource, Message, Part, Role};

fn config() -> Config {
    Config::new(Auth::Bearer("k".to_owned()), Default::default())
}

fn request(messages: Vec<Message>) -> ModelRequest {
    ModelRequest {
        messages: messages.into(),
        ..ModelRequest::default()
    }
}

fn model() -> ModelRef {
    ModelRef::new("openai/gpt-4o-mini-tts").unwrap()
}

fn recording(media_type: &str, bytes: &[u8]) -> Part {
    Part::Audio {
        source: MediaSource::Inline {
            media_type: media_type.to_owned(),
            bytes: bytes.to_vec(),
        },
        format: None,
        duration_millis: None,
    }
}

#[test]
fn the_ids_name_the_two_routes() {
    assert_eq!(AudioSpeechOptions::ID, "openai/audio-speech");
    assert_eq!(AudioTranscriptionOptions::ID, "openai/audio-transcription");
}

#[test]
fn a_speech_body_is_the_sentence_the_voice_and_only_the_knobs_that_were_set() {
    let prepared = speech_request(
        &model(),
        &request(vec![Message::user("a quiet harbour")]),
        &config(),
        &AudioSpeechOptions {
            speed: Some(1.5),
            ..AudioSpeechOptions::new(Voice::Coral)
        },
    )
    .unwrap();
    assert_eq!(prepared.body["input"], "a quiet harbour");
    assert_eq!(
        prepared.body["model"], "gpt-4o-mini-tts",
        "the vendor half is not sent"
    );
    assert_eq!(prepared.body["voice"], "coral");
    assert_eq!(prepared.body["speed"], 1.5);
    assert_eq!(
        prepared.body["stream_format"], "audio",
        "the driver reads the bytes, so it never asks for the envelope"
    );
    assert!(
        prepared.body["instructions"].is_null() && prepared.body["response_format"].is_null(),
        "unset knobs stay unset"
    );
    assert_eq!(
        prepared.prompt, "a quiet harbour",
        "the count comes from what was sent"
    );
}

#[test]
fn a_custom_voice_travels_as_an_id_rather_than_as_a_name() {
    let prepared = speech_request(
        &model(),
        &request(vec![Message::user("hello")]),
        &config(),
        &AudioSpeechOptions::new(Voice::Custom("voice_1234".to_owned())),
    )
    .unwrap();
    assert_eq!(prepared.body["voice"], json!({"id": "voice_1234"}));
}

#[test]
fn every_built_in_voice_is_sent_as_a_name_and_only_a_custom_one_as_an_id() {
    // Iterating the list rather than naming three of it is what makes a voice the wire carries and
    // this enum forgot fail here instead of in a request the provider refuses.
    let all = Voice::all();
    assert_eq!(all.len(), 13, "a voice was added without listing it");
    for voice in all {
        let prepared = speech_request(
            &model(),
            &request(vec![Message::user("hello")]),
            &config(),
            &AudioSpeechOptions::new(voice.clone()),
        )
        .unwrap();
        let sent = &prepared.body["voice"];
        assert!(sent.is_string(), "{voice:?} was sent as {sent}");
    }
    let custom = speech_request(
        &model(),
        &request(vec![Message::user("hello")]),
        &config(),
        &AudioSpeechOptions::new(Voice::Custom("voice_1234".to_owned())),
    )
    .unwrap();
    assert!(
        custom.body["voice"].is_object(),
        "a custom voice is an id, which the wire reads as a voice made from samples"
    );
}

#[test]
fn timestamps_without_the_verbose_shape_are_refused_before_the_request_is_spent() {
    // The provider refuses this pair, and the driver can see it: only `verbose_json` reports
    // timestamps, so the alternative to refusing is a paid round trip that names the field anyway.
    for format in [None, Some(TranscriptionResponseFormat::Json)] {
        let error = transcription_request(
            &model(),
            &request(vec![Message {
                role: Role::User,
                content: Content::new([recording("audio/wav", &[1, 2, 3])]),
                metadata: None,
            }]),
            &config(),
            &AudioTranscriptionOptions {
                response_format: format,
                timestamp_granularities: vec![Granularity::Word],
                ..AudioTranscriptionOptions::default()
            },
        )
        .err()
        .unwrap();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(
            error.field.as_deref(),
            Some("options.openai/audio-transcription.timestamp_granularities")
        );
        assert!(error.message.contains("verbose_json"), "{error:?}");
    }
}

#[test]
fn a_speech_call_that_is_not_one_sentence_is_refused_by_field() {
    // This wire has a `string` where a conversation would be, so the alternative to refusing is a
    // flattening rule the caller cannot see in the request they wrote.
    let error = speech_request(
        &model(),
        &request(vec![Message::user("a"), Message::user("b")]),
        &config(),
        &AudioSpeechOptions::new(Voice::Alloy),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("messages"));
}

#[test]
fn an_audio_part_in_a_speech_prompt_is_refused_where_it_was_written() {
    // Either source: speech synthesizes text, and an audio part is a shape this wire has no field
    // for — so it is refused rather than dropped, whether it arrives as bytes or as a URL.
    for source in [
        MediaSource::Inline {
            media_type: "audio/wav".to_owned(),
            bytes: vec![1, 2, 3],
        },
        MediaSource::Url {
            media_type: "audio/wav".to_owned(),
            url: "https://example.com/a.wav".to_owned(),
        },
    ] {
        let error = speech_request(
            &model(),
            &request(vec![Message {
                role: Role::User,
                content: Content::new([Part::Audio {
                    source,
                    format: None,
                    duration_millis: None,
                }]),
                metadata: None,
            }]),
            &config(),
            &AudioSpeechOptions::new(Voice::Alloy),
        )
        .err()
        .unwrap();
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
    }
}

#[test]
fn a_speech_call_with_nothing_to_say_is_refused() {
    let error = speech_request(
        &model(),
        &request(vec![Message::user("")]),
        &config(),
        &AudioSpeechOptions::new(Voice::Alloy),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("messages[0]"));
}

#[test]
fn a_recording_is_borrowed_from_the_message_rather_than_copied_per_route() {
    // The payload is a slice of the caller's buffer, so a route does not clone a recording to look
    // at it: `reqwest` takes one owned copy when the form is built, not one per mapping step.
    let message = Message {
        role: Role::User,
        content: Content::new([recording("audio/wav", &[1, 2, 3])]),
        metadata: None,
    };
    let extracted = recording_of(std::slice::from_ref(&message)).unwrap();
    assert_eq!(extracted.bytes, &[1, 2, 3]);
    // The same address, not merely the same bytes: a clone would be a different allocation.
    let original = match &message.content.0[0] {
        Part::Audio {
            source: MediaSource::Inline { bytes, .. },
            ..
        } => bytes.as_ptr(),
        _ => unreachable!("the fixture is one audio part"),
    };
    assert_eq!(extracted.bytes.as_ptr(), original);
}

#[test]
fn a_transcription_uploads_one_inline_recording_under_the_name_its_container_implies() {
    let messages = vec![Message {
        role: Role::User,
        content: Content::new([recording("audio/wav", &[1, 2, 3])]),
        metadata: None,
    }];
    let extracted = recording_of(&messages).unwrap();
    assert_eq!(extracted.bytes, vec![1, 2, 3]);
    assert_eq!(extracted.media_type, "audio/wav");
    assert_eq!(extracted.file_name, "audio.wav");

    // The multipart body is opaque once built, so what this asserts is that a form with a real file
    // part, a model and every knob was accepted — the place a bad media type or a missing field shows.
    let prepared = transcription_request(
        &model(),
        &request(messages),
        &config(),
        &AudioTranscriptionOptions {
            language: Some("en".to_owned()),
            languages: vec!["en".to_owned(), "fr".to_owned()],
            keywords: vec!["purr".to_owned()],
            prompt: Some("so far:".to_owned()),
            response_format: Some(TranscriptionResponseFormat::VerboseJson),
            temperature: Some(0.0),
            timestamp_granularities: vec![Granularity::Word],
        },
    )
    .unwrap();
    assert_eq!(prepared.model, model(), "the vendor half is not sent");
}

#[test]
fn a_transcription_whose_media_type_is_not_one_the_wire_takes_is_refused_rather_than_named() {
    // The wire reads the container from the file name, so an invented extension would be a request
    // the provider rejects with a 400 that names nothing.
    let error = recording_of(&[Message {
        role: Role::User,
        content: Content::new([recording("application/octet-stream", &[1])]),
        metadata: None,
    }])
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
}

#[test]
fn a_media_type_with_parameters_is_still_its_own_container() {
    let message = Message {
        role: Role::User,
        content: Content::new([recording("audio/WAV; codecs=1", &[1])]),
        metadata: None,
    };
    let extracted = recording_of(std::slice::from_ref(&message)).unwrap();
    assert_eq!(extracted.file_name, "audio.wav");
}

#[test]
fn a_transcription_without_a_recording_is_refused() {
    let error = recording_of(&[Message {
        role: Role::User,
        content: Content::default(),
        metadata: None,
    }])
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("messages[0]"));
}

#[test]
fn a_text_part_in_a_transcription_is_refused_where_it_was_written() {
    // This wire's prompt is a field of the options, so a text part would be a request the caller
    // meant differently from the one they wrote.
    let error = recording_of(&[Message::user("transcribe this")])
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
}

#[test]
fn a_transcription_with_two_recordings_is_refused_at_the_second() {
    let error = recording_of(&[Message {
        role: Role::User,
        content: Content::new([recording("audio/wav", &[1]), recording("audio/wav", &[2])]),
        metadata: None,
    }])
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[1]"));
}

#[test]
fn a_recording_whose_source_is_a_url_is_refused_rather_than_fetched() {
    // Fetching it here would be a second network door, and this crate opens one.
    let error = recording_of(&[Message {
        role: Role::User,
        content: Content::new([Part::Audio {
            source: MediaSource::Url {
                media_type: "audio/wav".to_owned(),
                url: "https://example.com/a.wav".to_owned(),
            },
            format: None,
            duration_millis: None,
        }]),
        metadata: None,
    }])
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
}

#[test]
fn a_clip_becomes_one_audio_part_in_the_container_that_was_asked_for() {
    let response = speech(
        vec![1, 2, 3],
        AudioResponseFormat::Wav,
        &model(),
        Some("req_1".to_owned()),
        "héllo",
    )
    .unwrap();
    match &response.message.content.0[0] {
        Part::Audio {
            source: MediaSource::Inline { media_type, bytes },
            format,
            duration_millis,
        } => {
            assert_eq!(media_type, "audio/wav");
            assert_eq!(bytes, &vec![1, 2, 3]);
            assert_eq!(format.as_deref(), Some("wav"));
            assert_eq!(*duration_millis, None);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(response.finish, FinishReason::Stop);
    assert_eq!(
        response.model,
        model(),
        "the answer names no model, so the call's is it"
    );
    assert_eq!(
        response.outcome.receipt.request_id.as_deref(),
        Some("req_1")
    );
    assert_eq!(response.outcome.receipt.response_id, None);
}

#[test]
fn a_speech_answer_counts_characters_rather_than_bytes_and_nothing_else() {
    // The endpoint reports no usage, so the only meter is the one the driver can count exactly: the
    // text it sent, in characters. Anything else in `Usage` would be a number nobody measured.
    let usage = speech(vec![0], AudioResponseFormat::Mp3, &model(), None, "héllo")
        .unwrap()
        .outcome
        .usage;
    assert_eq!(usage.work_value(WorkKind::InputCharacters), Some(5));
    assert_eq!(usage.input_tokens, 0);
    assert_eq!(usage.output_tokens, 0);
    assert_eq!(usage.work.len(), 1, "one meter, and it is the counted one");
    assert_eq!(usage.input, InputTokenUsage::default());
    assert_eq!(usage.billing, None);
}

#[test]
fn a_clip_whose_length_was_not_measured_carries_no_duration() {
    // A WAV header carries a length and an MP3 needs a decoder; a duration this crate did not read
    // is not a duration it writes down, and zero would be a measurement nobody made.
    let response = speech(vec![0], AudioResponseFormat::Pcm, &model(), None, "hi").unwrap();
    match &response.message.content.0[0] {
        Part::Audio {
            duration_millis, ..
        } => assert_eq!(*duration_millis, None),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_speech_answer_with_no_bytes_is_refused_rather_than_reported_as_an_empty_clip() {
    let error = speech(Vec::new(), AudioResponseFormat::Mp3, &model(), None, "hi")
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("body"));
}

#[test]
fn a_transcript_is_the_prose_and_nothing_else_when_it_carries_no_timestamps() {
    let response = transcription(json!({"text": "hello there"}), &model(), None).unwrap();
    assert_eq!(response.message.content.0.len(), 1);
    match &response.message.content.0[0] {
        Part::Text { text } => assert_eq!(text, "hello there"),
        other => panic!("{other:?}"),
    }
    assert_eq!(response.finish, FinishReason::Stop);

    let error = transcription(json!({"usage": null}), &model(), None)
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("text"));
}

#[test]
fn a_verbose_transcript_keeps_its_timestamps_as_one_json_part() {
    // Prose is the one thing timestamps are not: flattening them into the text would throw away
    // exactly what `verbose_json` was asked for.
    let body = json!({
        "text": "hello there",
        "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "hello there"}],
        "words": [{"word": "hello", "start": 0.0, "end": 0.5}]
    });
    let response = transcription(body, &model(), None).unwrap();
    assert_eq!(response.message.content.0.len(), 2);
    match &response.message.content.0[1] {
        Part::Data { media_type, value } => {
            assert_eq!(media_type.as_deref(), Some("application/json"));
            assert_eq!(value["segments"][0]["id"], 0);
            assert_eq!(value["words"][0]["word"], "hello");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_token_accounting_transcript_counts_tokens() {
    let usage = transcription(
        json!({
            "text": "hi",
            "usage": {"type": "tokens", "input_tokens": 12, "output_tokens": 2}
        }),
        &model(),
        None,
    )
    .unwrap()
    .outcome
    .usage;
    assert_eq!(usage.input_tokens, 12);
    assert_eq!(usage.output_tokens, 2);
    assert_eq!(
        usage.work_value(WorkKind::AudioDurationMillis),
        None,
        "no length was reported"
    );
}

#[test]
fn a_duration_accounting_transcript_counts_milliseconds_rounded() {
    // The wire bills by the minute, in seconds; this vocabulary's meter is milliseconds, so the
    // conversion happens once, here, and rounds rather than truncating a part-second away.
    let usage = transcription(
        json!({"text": "hi", "usage": {"type": "duration", "seconds": 1.5}}),
        &model(),
        None,
    )
    .unwrap()
    .outcome
    .usage;
    assert_eq!(usage.work_value(WorkKind::AudioDurationMillis), Some(1_500));
    assert_eq!(usage.input_tokens, 0, "a duration is not a token count");

    let rounded = transcription(
        json!({"text": "hi", "usage": {"type": "duration", "seconds": 0.1234}}),
        &model(),
        None,
    )
    .unwrap()
    .outcome
    .usage;
    assert_eq!(rounded.work_value(WorkKind::AudioDurationMillis), Some(123));
}

#[test]
fn an_unreported_account_stays_unreported_rather_than_zero() {
    // Absence is not zero: a transcript that reported no usage is not one that cost nothing.
    let response = transcription(json!({"text": "hi"}), &model(), None).unwrap();
    assert_eq!(response.outcome.usage, Usage::default());
    assert!(response.outcome.usage.work.is_empty());
}

#[test]
fn an_accounting_shape_this_driver_does_not_read_is_refused_rather_than_dropped() {
    let error = transcription(
        json!({"text": "hi", "usage": {"type": "credits", "credits": 3}}),
        &model(),
        None,
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("usage"));
}

#[test]
fn naming_both_audio_routes_is_refused_rather_than_guessed() {
    let mut request = request(vec![Message::user("hi")]);
    request
        .options
        .insert(AudioSpeechOptions::new(Voice::Alloy));
    request.options.insert(AudioTranscriptionOptions::default());
    let error = named(&request).err().unwrap();
    assert_eq!(error.field.as_deref(), Some("options"));
}

#[test]
fn a_call_that_names_one_audio_route_gets_it() {
    let mut speech_request_options = request(vec![Message::user("hi")]);
    speech_request_options
        .options
        .insert(AudioSpeechOptions::new(Voice::Alloy));
    assert_eq!(named(&speech_request_options).unwrap(), Some(Named::Speech));

    let mut transcription_request_options = request(vec![Message::user("hi")]);
    transcription_request_options
        .options
        .insert(AudioTranscriptionOptions::default());
    assert_eq!(
        named(&transcription_request_options).unwrap(),
        Some(Named::Transcription)
    );
}

/// An empty timestamps list is a report of no timestamps, which is not the same as not reporting one.
#[test]
fn an_empty_timestamp_list_is_still_a_report() {
    let body: Value = json!({"text": "hi", "segments": []});
    let response = transcription(body, &model(), None).unwrap();
    assert!(matches!(response.message.content.0[1], Part::Data { .. }));
}

#[test]
fn a_timestamp_field_that_is_not_a_list_is_refused_at_its_name() {
    for key in ["segments", "words"] {
        let mut body = json!({"text": "hi"});
        body[key] = json!("not a list");
        let error = transcription(body, &model(), None).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some(key));
        assert!(error.message.contains("not a list"), "{error:?}");
    }
}

#[test]
fn a_model_from_another_vendor_is_refused_by_both_audio_routes() {
    let wrong = ModelRef::new("azure/gpt-4o-mini-tts").unwrap();
    let error = speech_request(
        &wrong,
        &request(vec![Message::user("hello")]),
        &config(),
        &AudioSpeechOptions::new(Voice::Alloy),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("model"));

    let error = transcription_request(
        &wrong,
        &request(vec![Message::user("hello")]),
        &config(),
        &AudioTranscriptionOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("model"));
}

#[test]
fn audio_options_are_range_and_finiteness_checked_before_the_wire() {
    let request = ModelRequest {
        messages: vec![Message::user("hello")].into(),
        ..ModelRequest::default()
    };
    for speed in [0.2, 4.1, f32::NAN, f32::INFINITY] {
        let options = AudioSpeechOptions {
            speed: Some(speed),
            ..AudioSpeechOptions::new(Voice::Alloy)
        };
        let error = speech_request(&model(), &request, &config(), &options)
            .err()
            .unwrap();
        assert_eq!(error.kind, ErrorKind::Invalid, "{speed}");
        assert_eq!(
            error.field.as_deref(),
            Some("options.openai/audio-speech.speed")
        );
    }
    let options = AudioSpeechOptions::new(Voice::Custom(String::new()));
    let error = speech_request(&model(), &request, &config(), &options)
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(
        error.field.as_deref(),
        Some("options.openai/audio-speech.voice")
    );

    for temperature in [-0.1, 1.1, f32::NAN] {
        let request = ModelRequest {
            messages: vec![Message {
                role: crate::message::Role::User,
                content: crate::message::Content::new([crate::message::Part::Audio {
                    source: crate::message::MediaSource::Inline {
                        media_type: "audio/wav".to_owned(),
                        bytes: vec![1, 2, 3],
                    },
                    format: None,
                    duration_millis: None,
                }]),
                metadata: None,
            }]
            .into(),
            ..ModelRequest::default()
        };
        let options = AudioTranscriptionOptions {
            temperature: Some(temperature),
            ..AudioTranscriptionOptions::default()
        };
        let error = transcription_request(&model(), &request, &config(), &options)
            .err()
            .unwrap();
        assert_eq!(error.kind, ErrorKind::Invalid, "{temperature}");
        assert_eq!(
            error.field.as_deref(),
            Some("options.openai/audio-transcription.temperature")
        );
    }
}

#[test]
fn a_transcription_with_empty_inline_bytes_is_refused_by_coordinate() {
    let request = ModelRequest {
        messages: vec![Message {
            role: crate::message::Role::User,
            content: crate::message::Content::new([crate::message::Part::Audio {
                source: crate::message::MediaSource::Inline {
                    media_type: "audio/wav".to_owned(),
                    bytes: Vec::new(),
                },
                format: None,
                duration_millis: None,
            }]),
            metadata: None,
        }]
        .into(),
        ..ModelRequest::default()
    };
    let error = transcription_request(
        &model(),
        &request,
        &config(),
        &AudioTranscriptionOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
}
