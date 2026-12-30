//! What the T2A stream promises: hex chunks, a final payload that is the whole clip, and subtitles
//! that replace a segment rather than multiplying it.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::time::Duration;

use serde_json::{Value, json};

use super::stream::Assembler;
use crate::inference::driver::frames::{Event, List, Never, ResponseStream};
use crate::inference::{FinishReason, ModelRef, Stream as _, StreamEvent, WorkKind};
use crate::message::{MediaSource, Part, TimedSpan};

fn requested() -> ModelRef {
    ModelRef::new("minimax/speech-2.8-hd").unwrap()
}

fn stream(frames: Vec<Value>) -> Box<ResponseStream<Assembler, List>> {
    Box::new(ResponseStream::new(
        Assembler::new(
            requested(),
            Some("header-1".to_owned()),
            Some("mp3".to_owned()),
        ),
        List::new(
            frames
                .into_iter()
                .map(|value| Event {
                    data: value.to_string(),
                })
                .collect(),
        ),
        Duration::from_secs(1),
    ))
}

#[tokio::test]
async fn chunks_carry_one_template_and_the_final_payload_replaces_them() {
    let frames = vec![
        json!({
            "data": {"audio": "0001", "status": 1},
            "extra_info": {"audio_format": "mp3", "usage_characters": 2},
            "trace_id": "t1",
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {"audio": "0203", "status": 1},
            "trace_id": "t1",
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {
                "audio": "0001020304",
                "status": 2,
                "subtitles": [{"text": "hi", "text_begin": 0, "time_end": 10}]
            },
            "extra_info": {"audio_format": "mp3", "audio_length": 100, "usage_characters": 5},
            "trace_id": "t1",
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }),
    ];
    let mut stream = stream(frames);
    let mut chunks = Vec::new();
    let mut part_ends = Vec::new();
    let mut usage = None;
    let mut ended = false;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::Chunk {
                bytes, template, ..
            } => chunks.push((bytes, template)),
            StreamEvent::PartEnd { index } => part_ends.push(index),
            StreamEvent::Usage { usage: measured } => usage = Some(measured),
            StreamEvent::End { finish } => {
                assert_eq!(finish, FinishReason::Stop);
                ended = true;
            }
            _ => {}
        }
    }
    assert_eq!(chunks.len(), 2);
    assert_eq!(part_ends, vec![0], "one closed media part");
    assert!(
        chunks[0].1.is_some(),
        "the first chunk carries the template"
    );
    assert!(chunks[1].1.is_none(), "later chunks only append bytes");
    assert!(matches!(
        &chunks[0].1,
        Some(Part::Audio {
            source: MediaSource::Inline { media_type, .. },
            format: Some(format),
            subtitles: None,
            ..
        }) if media_type == "audio/mpeg" && format == "mp3"
    ));
    assert!(ended);
    assert_eq!(
        usage
            .as_ref()
            .and_then(|usage| usage.work.get(&WorkKind::InputCharacters)),
        Some(&5)
    );
    let answer = stream.result().unwrap();
    assert!(matches!(
        &answer.message.content.0[0],
        Part::Audio {
            source: MediaSource::Inline { bytes, .. },
            duration_millis: Some(100),
            ..
        } if bytes == &[0, 1, 2, 3, 4]
    ));
    let Part::Audio { subtitles, .. } = &answer.message.content.0[0] else {
        panic!("expected an audio part");
    };
    assert_eq!(
        subtitles.as_deref(),
        Some(
            &[TimedSpan {
                text: "hi".to_owned(),
                start_millis: None,
                end_millis: Some(10.0),
                text_start: Some(0),
                text_end: None,
                words: None,
                additional_fields: std::collections::BTreeMap::new(),
            }][..]
        )
    );
    assert!(matches!(
        &answer.message.content.0[1],
        Part::Data { value, .. }
            if value["extra_info"]["usage_characters"] == 5
                && value.get("subtitles").is_none()
    ));
    assert_eq!(answer.outcome.receipt.response_id.as_deref(), Some("t1"));
    assert_eq!(
        answer.outcome.usage.work.get(&WorkKind::InputCharacters),
        Some(&5)
    );
}

#[tokio::test]
async fn an_empty_final_payload_keeps_the_chunks_that_arrived() {
    let frames = vec![
        json!({
            "data": {"audio": "0001", "status": 1},
            "extra_info": {"audio_format": "mp3"},
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {"audio": "", "status": 2},
            "extra_info": {"audio_format": "mp3"},
            "trace_id": "t2",
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }),
    ];
    let mut stream = stream(frames);
    while stream.next().await.is_some() {}
    let answer = stream.result().unwrap();
    assert!(matches!(
        &answer.message.content.0[0],
        Part::Audio {
            source: MediaSource::Inline { bytes, .. },
            ..
        } if bytes == &[0, 1]
    ));
}

#[tokio::test]
async fn word_streaming_updates_replace_a_segment_and_text_begin_starts_the_next() {
    let frames = vec![
        json!({
            "data": {
                "audio": "00",
                "status": 1,
                "subtitle": {"text": "He", "text_begin": 0, "time_end": 10}
            },
            "extra_info": {"audio_format": "mp3"},
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {
                "audio": "01",
                "status": 1,
                "subtitle": {"text": "Hello", "text_begin": 0, "time_end": 20}
            },
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {
                "audio": "02",
                "status": 1,
                "subtitle": {"text": "world", "text_begin": 6, "time_end": 30}
            },
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {"audio": "000102", "status": 2},
            "extra_info": {"audio_format": "mp3"},
            "trace_id": "t3",
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }),
    ];
    let mut stream = stream(frames);
    while stream.next().await.is_some() {}
    let answer = stream.result().unwrap();
    let Part::Audio { subtitles, .. } = &answer.message.content.0[0] else {
        panic!("expected an audio part");
    };
    let subtitles = subtitles.as_ref().unwrap();
    assert_eq!(subtitles.len(), 2, "one entry per segment");
    assert_eq!(subtitles[0].text, "Hello", "the later update replaces");
    assert_eq!(subtitles[0].text_start, Some(0));
    assert_eq!(subtitles[0].text_end, None);
    assert_eq!(subtitles[0].end_millis, Some(20.0));
    assert_eq!(subtitles[1].text, "world");
    assert_eq!(subtitles[1].text_start, Some(6));
    assert_eq!(subtitles[1].end_millis, Some(30.0));
    assert!(
        answer.message.content.0.iter().all(
            |part| !matches!(part, Part::Data { value, .. } if value.get("subtitles").is_some())
        ),
        "the data part never duplicates subtitles"
    );
}

#[tokio::test]
async fn the_final_summary_replaces_accumulated_segments() {
    let frames = vec![
        json!({
            "data": {
                "audio": "00",
                "status": 1,
                "subtitle": {"text": "partial", "text_begin": 0}
            },
            "extra_info": {"audio_format": "mp3"},
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {
                "audio": "0001",
                "status": 2,
                "subtitles": [{"text": "final", "text_begin": 0, "text_end": 5}]
            },
            "extra_info": {"audio_format": "mp3"},
            "trace_id": "t4",
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }),
    ];
    let mut stream = stream(frames);
    while stream.next().await.is_some() {}
    let answer = stream.result().unwrap();
    let Part::Audio { subtitles, .. } = &answer.message.content.0[0] else {
        panic!("expected an audio part");
    };
    let subtitles = subtitles.as_ref().unwrap();
    assert_eq!(subtitles.len(), 1);
    assert_eq!(subtitles[0].text, "final");
    assert_eq!(subtitles[0].text_start, Some(0));
    assert_eq!(subtitles[0].text_end, Some(5));
    assert!(
        answer.message.content.0.iter().all(
            |part| !matches!(part, Part::Data { value, .. } if value.get("subtitles").is_some())
        ),
        "the data part never duplicates subtitles"
    );
}

#[tokio::test]
async fn a_stream_without_embedded_subtitles_leaves_subtitles_none() {
    let frames = vec![
        json!({
            "data": {"audio": "0001", "status": 1},
            "extra_info": {"audio_format": "mp3"},
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {"audio": "000102", "status": 2},
            "extra_info": {"audio_format": "mp3"},
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }),
    ];
    let mut stream = stream(frames);
    while stream.next().await.is_some() {}
    let answer = stream.result().unwrap();
    assert!(matches!(
        &answer.message.content.0[0],
        Part::Audio {
            subtitles: None,
            ..
        }
    ));
}

#[tokio::test]
async fn an_explicit_empty_final_subtitle_list_is_some_empty() {
    let frames = vec![
        json!({
            "data": {
                "audio": "0001",
                "status": 1,
                "subtitle": {"text": "partial", "text_begin": 0}
            },
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {"audio": "000102", "status": 2, "subtitles": []},
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }),
    ];
    let mut stream = stream(frames);
    while stream.next().await.is_some() {}
    let answer = stream.result().unwrap();
    let Part::Audio { subtitles, .. } = &answer.message.content.0[0] else {
        panic!("expected an audio part");
    };
    assert_eq!(subtitles.as_deref(), Some(&[][..]));
    assert_eq!(
        answer.message.content.0.len(),
        1,
        "an answer with no extra_info carries no data part"
    );
}

#[tokio::test]
async fn a_start_only_streamed_subtitle_keeps_its_start_and_nested_words() {
    let frames = vec![
        json!({
            "data": {
                "audio": "0001",
                "status": 1,
                "subtitle": {
                    "text": "Hello",
                    "text_begin": 0,
                    "time_begin": 0,
                    "timestamped_words": [{
                        "word": "Hello",
                        "word_begin": 0,
                        "word_end": 5,
                        "time_begin": 0,
                        "time_end": 5
                    }]
                }
            },
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {"audio": "000102", "status": 2},
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }),
    ];
    let mut stream = stream(frames);
    while stream.next().await.is_some() {}
    let answer = stream.result().unwrap();
    let Part::Audio { subtitles, .. } = &answer.message.content.0[0] else {
        panic!("expected an audio part");
    };
    assert_eq!(
        subtitles.as_deref(),
        Some(
            &[TimedSpan {
                text: "Hello".to_owned(),
                start_millis: Some(0.0),
                end_millis: None,
                text_start: Some(0),
                text_end: None,
                words: Some(vec![TimedSpan {
                    text: "Hello".to_owned(),
                    start_millis: Some(0.0),
                    end_millis: Some(5.0),
                    text_start: Some(0),
                    text_end: Some(5),
                    words: None,
                    additional_fields: std::collections::BTreeMap::new(),
                }]),
                additional_fields: std::collections::BTreeMap::new(),
            }][..]
        )
    );
}

#[tokio::test]
async fn an_invalid_streamed_subtitle_is_unusable_with_its_coordinate() {
    for (frame, field) in [
        (
            json!({
                "data": {
                    "audio": "0001",
                    "status": 1,
                    "subtitle": {"text": "hi", "text_begin": 0, "time_end": -1}
                },
                "base_resp": {"status_code": 0, "status_msg": ""}
            }),
            "event.data.subtitle.time_end",
        ),
        (
            json!({
                "data": {
                    "audio": "0001",
                    "status": 2,
                    "subtitles": [{"text": "hi", "text_begin": 0, "extra": 1}]
                },
                "base_resp": {"status_code": 0, "status_msg": "success"}
            }),
            "event.data.subtitles[0].extra",
        ),
    ] {
        let mut stream = stream(vec![frame]);
        let mut failure = None;
        while let Some(event) = stream.next().await {
            if let Err(error) = event {
                failure = Some(error);
            }
        }
        let error = failure.unwrap();
        assert_eq!(error.kind, crate::ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some(field));
    }
}

#[tokio::test]
async fn streamed_subtitles_round_trip_through_serde_on_the_audio_part() {
    let frames = vec![
        json!({
            "data": {
                "audio": "0001",
                "status": 1,
                "subtitle": {
                    "text": "Hello",
                    "text_begin": 0,
                    "text_end": 5,
                    "time_begin": 0,
                    "time_end": 10,
                    "timestamped_words": [{
                        "word": "Hello",
                        "word_begin": 0,
                        "word_end": 5,
                        "time_begin": 0,
                        "time_end": 10
                    }]
                }
            },
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {"audio": "000102", "status": 2},
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }),
    ];
    let mut stream = stream(frames);
    while stream.next().await.is_some() {}
    let answer = stream.result().unwrap();
    let audio = answer.message.content.0[0].clone();
    let json = serde_json::to_value(&audio).unwrap();
    assert_eq!(json["kind"], "audio");
    assert_eq!(json["subtitles"][0]["text"], "Hello");
    assert_eq!(json["subtitles"][0]["text_start"], 0);
    assert_eq!(json["subtitles"][0]["text_end"], 5);
    assert_eq!(json["subtitles"][0]["words"][0]["text"], "Hello");
    assert!(json["subtitles"][0].get("additional_fields").is_none());
    assert_eq!(serde_json::from_value::<Part>(json).unwrap(), audio);
}

#[tokio::test]
async fn a_stream_without_status_two_is_truncated() {
    let frames = vec![json!({
        "data": {"audio": "00", "status": 1},
        "extra_info": {"audio_format": "mp3"},
        "base_resp": {"status_code": 0, "status_msg": ""}
    })];
    let mut stream = stream(frames);
    let mut failure = None;
    while let Some(event) = stream.next().await {
        if let Err(error) = event {
            failure = Some(error);
        }
    }
    assert_eq!(failure.unwrap().kind, crate::ErrorKind::Truncated);
    assert_eq!(
        stream.result().unwrap_err().kind,
        crate::ErrorKind::Truncated
    );
}

#[tokio::test]
async fn a_nonzero_base_resp_under_200_stops_the_stream() {
    let frames = vec![json!({
        "data": {"audio": "00", "status": 1},
        "base_resp": {"status_code": 1002, "status_msg": "rate limit exceeded"},
        "trace_id": "t5"
    })];
    let mut stream = stream(frames);
    let error = stream.next().await.unwrap().unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Budget);
    assert!(error.message.contains("1002"), "{error:?}");
}

#[tokio::test]
async fn an_unknown_status_or_a_whole_only_field_is_refused() {
    for frame in [
        json!({
            "data": {"audio": "00", "status": 3},
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {"audio": "00", "status": 1, "subtitle_file": "https://example.com/s.json"},
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
    ] {
        let mut stream = stream(vec![frame]);
        let mut failed = false;
        while let Some(event) = stream.next().await {
            if let Err(error) = event {
                assert_eq!(error.kind, crate::ErrorKind::Unusable);
                failed = true;
            }
        }
        assert!(failed);
    }
}

#[tokio::test]
async fn a_streamed_speech_part_ends_once_after_its_chunks_and_before_end() {
    let frames = vec![
        json!({
            "data": {"audio": "0001", "status": 1},
            "extra_info": {"audio_format": "mp3"},
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {"audio": "000102", "status": 2},
            "extra_info": {"audio_format": "mp3"},
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }),
    ];
    let mut stream = stream(frames);
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.unwrap());
    }
    let last_chunk = events
        .iter()
        .rposition(|event| matches!(event, StreamEvent::Chunk { index: 0, .. }))
        .unwrap();
    let end_at = events
        .iter()
        .rposition(|event| matches!(event, StreamEvent::End { .. }))
        .unwrap();
    let part_ends: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(at, event)| match event {
            StreamEvent::PartEnd { index: 0 } => Some(at),
            _ => None,
        })
        .collect();
    assert_eq!(part_ends.len(), 1, "exactly one PartEnd: {events:?}");
    assert!(
        last_chunk < part_ends[0] && part_ends[0] < end_at,
        "PartEnd follows the last chunk and precedes End: {events:?}"
    );
    assert!(matches!(
        events[end_at],
        StreamEvent::End {
            finish: FinishReason::Stop
        }
    ));
}

#[tokio::test]
async fn a_failed_stream_does_not_emit_part_end_for_a_streamed_chunk() {
    let frames = vec![
        json!({
            "data": {"audio": "0001", "status": 1},
            "extra_info": {"audio_format": "mp3"},
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
        json!({
            "data": {"audio": "00", "status": 3},
            "base_resp": {"status_code": 0, "status_msg": ""}
        }),
    ];
    let mut stream = stream(frames);
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        if let Ok(event) = event {
            events.push(event);
        }
    }
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, StreamEvent::PartEnd { .. })),
        "{events:?}"
    );
}

#[tokio::test]
async fn a_completed_stream_with_no_audio_is_unusable() {
    let frames = vec![json!({
        "data": {"audio": "", "status": 2},
        "extra_info": {"audio_format": "mp3"},
        "base_resp": {"status_code": 0, "status_msg": "success"}
    })];
    let mut stream = stream(frames);
    let mut failure = None;
    while let Some(event) = stream.next().await {
        if let Err(error) = event {
            failure = Some(error);
        }
    }
    assert_eq!(failure.unwrap().kind, crate::ErrorKind::Unusable);
    assert_eq!(
        stream.result().unwrap_err().kind,
        crate::ErrorKind::Unusable
    );
}

#[tokio::test]
async fn a_silent_speech_stream_is_a_timeout() {
    let mut stream = Box::new(ResponseStream::new(
        Assembler::new(
            requested(),
            Some("header-1".to_owned()),
            Some("mp3".to_owned()),
        ),
        Never,
        Duration::from_millis(10),
    ));
    let error = stream.next().await.unwrap().unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Timeout);
    assert_eq!(error.field.as_deref(), Some("stream"));
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn a_frame_with_a_malformed_envelope_is_refused() {
    let mut stream = stream(vec![json!({
        "data": {"audio": "0001", "status": 1},
        "base_resp": {"status_code": "0", "status_msg": ""}
    })]);
    let error = stream.next().await.unwrap().unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("event.base_resp.status_code"));
}
