//! What the H3 image stream promises, asserted against frames rather than a live socket.
//!
//! The interesting facts are all local: completion order is not image order, a failed image is a
//! warning rather than a fabricated part, and a stream that ends without `completed` is truncated.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::time::Duration;

use eventsource_stream::Event;
use serde_json::{Value, json};

use super::stream::Assembler;
use crate::inference::driver::frames::{List, Never, ResponseStream};
use crate::inference::{FinishReason, ModelRef, Stream as _, StreamEvent, WorkKind};
use crate::message::{MediaSource, Part};

fn requested() -> ModelRef {
    ModelRef::new("minimax/MiniMax-H3-Image").unwrap()
}

fn assembler(expected: Option<u32>, edit: bool) -> Assembler {
    Assembler::new(
        "minimax",
        requested(),
        Some("header-1".to_owned()),
        "a cat".to_owned(),
        None,
        expected,
        edit,
    )
}

fn frame(value: Value) -> Event {
    Event {
        data: value.to_string(),
        ..Event::default()
    }
}

fn stream(
    frames: Vec<Value>,
    expected: Option<u32>,
    edit: bool,
) -> Box<ResponseStream<Assembler, List>> {
    Box::new(ResponseStream::new(
        assembler(expected, edit),
        List::new(frames.into_iter().map(frame).collect()),
        Duration::from_secs(1),
    ))
}

#[tokio::test]
async fn images_are_reordered_by_index_and_a_failure_is_a_warning() {
    let frames = vec![
        json!({
            "type": "image_generation.partial_succeeded",
            "image_index": 1,
            "url": "https://example.com/1.jpg",
            "size": "2720x1536",
            "revised_prompt": "a better cat"
        }),
        json!({
            "type": "image_generation.partial_failed",
            "image_index": 2,
            "code": "1027",
            "message": "output image failed content safety check"
        }),
        json!({
            "type": "image_generation.partial_succeeded",
            "image_index": 0,
            "url": "https://example.com/0.jpg",
            "size": "2720x1536"
        }),
        json!({
            "type": "image_generation.completed",
            "usage": {"generated_images": 2},
            "request_id": "body-1"
        }),
    ];
    let mut stream = stream(frames, Some(3), false);
    let mut part_indices = Vec::new();
    let mut part_ends = Vec::new();
    let mut ended = false;
    let mut usage_seen = false;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::Part { index, .. } => part_indices.push(index),
            StreamEvent::PartEnd { index } => part_ends.push(index),
            StreamEvent::Usage { usage } => {
                usage_seen = true;
                assert_eq!(usage.work.get(&WorkKind::ImagesGenerated), Some(&2));
            }
            StreamEvent::End { finish } => {
                assert_eq!(finish, FinishReason::Stop);
                ended = true;
            }
            _ => {}
        }
    }
    assert_eq!(
        part_indices,
        vec![0, 1],
        "image parts use their positions in the final content, not completion order"
    );
    assert_eq!(
        part_ends,
        vec![0, 1],
        "each successful image closes once, and none closes for the failed image"
    );
    assert!(usage_seen);
    assert!(ended);
    let answer = stream.result().unwrap();
    assert_eq!(answer.message.content.0.len(), 3);
    let urls: Vec<&str> = answer
        .message
        .content
        .0
        .iter()
        .filter_map(|part| match part {
            Part::Image {
                source: MediaSource::Url { url, .. },
            } => Some(url.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        urls,
        vec!["https://example.com/0.jpg", "https://example.com/1.jpg"],
        "the final turn is in image order"
    );
    assert!(matches!(
        &answer.message.content.0[2],
        Part::Data { value, .. }
            if value["images"][1]["size"] == "2720x1536"
                && value["usage"]["generated_images"] == 2
    ));
    let codes: Vec<&str> = answer
        .warnings
        .iter()
        .map(|warning| warning.code.as_str())
        .collect();
    assert!(codes.contains(&"image_failed"), "{codes:?}");
    assert!(codes.contains(&"prompt_revised"), "{codes:?}");
    assert_eq!(answer.outcome.receipt.request_id.as_deref(), Some("body-1"));
    assert_eq!(
        answer.outcome.usage.work.get(&WorkKind::ImagesGenerated),
        Some(&2)
    );
}

#[tokio::test]
async fn a_final_payload_that_repeats_the_count_is_not_double_counted() {
    let frames = vec![json!({
        "type": "image_generation.completed",
        "usage": {"generated_images": 0}
    })];
    let mut stream = stream(frames, None, false);
    assert!(stream.next().await.unwrap().is_err());
    assert_eq!(
        stream.result().unwrap_err().kind,
        crate::ErrorKind::Unusable
    );
}

#[tokio::test]
async fn a_stream_without_completed_is_truncated() {
    let frames = vec![json!({
        "type": "image_generation.partial_succeeded",
        "image_index": 0,
        "url": "https://example.com/0.jpg"
    })];
    let mut stream = stream(frames, Some(1), false);
    assert!(matches!(
        stream.next().await.unwrap().unwrap(),
        StreamEvent::Start { .. }
    ));
    assert_eq!(
        stream.next().await.unwrap().unwrap_err().kind,
        crate::ErrorKind::Truncated
    );
    assert_eq!(
        stream.result().unwrap_err().kind,
        crate::ErrorKind::Truncated
    );
}

#[tokio::test]
async fn an_error_event_is_the_native_refusal() {
    let frames = vec![json!({
        "type": "error",
        "error": {
            "type": "unprocessable_entity_error",
            "message": "all images were withheld (1027)",
            "http_code": "422"
        },
        "request_id": "body-2"
    })];
    let mut stream = stream(frames, None, false);
    let mut failure = None;
    while let Some(event) = stream.next().await {
        if let Err(error) = event {
            failure = Some(error);
        }
    }
    let failure = failure.unwrap();
    assert_eq!(failure.kind, crate::ErrorKind::Denied);
    assert!(failure.message.contains("1027"), "{failure:?}");
}

#[tokio::test]
async fn an_event_for_another_endpoint_or_an_unknown_index_is_refused() {
    for (frames, expected, edit) in [
        (
            vec![json!({
                "type": "image_edit.partial_succeeded",
                "image_index": 0,
                "url": "https://example.com/0.jpg"
            })],
            Some(1),
            false,
        ),
        (
            vec![json!({
                "type": "image_generation.partial_succeeded",
                "image_index": 2,
                "url": "https://example.com/2.jpg"
            })],
            Some(2),
            false,
        ),
        (
            vec![
                json!({
                    "type": "image_generation.partial_succeeded",
                    "image_index": 0,
                    "url": "https://example.com/0.jpg"
                }),
                json!({
                    "type": "image_generation.partial_succeeded",
                    "image_index": 0,
                    "url": "https://example.com/again.jpg"
                }),
            ],
            Some(1),
            false,
        ),
    ] {
        let mut stream = stream(frames, expected, edit);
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
async fn a_field_this_driver_does_not_read_is_refused_rather_than_dropped() {
    let frames = vec![json!({
        "type": "image_generation.partial_succeeded",
        "image_index": 0,
        "url": "https://example.com/0.jpg",
        "alt": "a cat"
    })];
    let mut stream = stream(frames, Some(1), false);
    let mut failed = false;
    while let Some(event) = stream.next().await {
        if let Err(error) = event {
            assert_eq!(error.kind, crate::ErrorKind::Unusable);
            failed = true;
        }
    }
    assert!(failed);
}

#[tokio::test]
async fn a_completed_event_without_a_success_is_the_failure_it_reported() {
    let frames = vec![
        json!({
            "type": "image_generation.partial_failed",
            "image_index": 0,
            "code": "1027",
            "message": "withheld"
        }),
        json!({
            "type": "image_generation.completed",
            "usage": {"generated_images": 0}
        }),
    ];
    let mut stream = stream(frames, Some(1), false);
    let mut failure = None;
    while let Some(event) = stream.next().await {
        if let Err(error) = event {
            failure = Some(error);
        }
    }
    assert_eq!(failure.unwrap().kind, crate::ErrorKind::Denied);
}

#[tokio::test]
async fn image_parts_and_ends_use_final_content_indices_with_a_failed_image() {
    let frames = vec![
        json!({
            "type": "image_generation.partial_succeeded",
            "image_index": 2,
            "url": "https://example.com/2.jpg"
        }),
        json!({
            "type": "image_generation.partial_failed",
            "image_index": 1,
            "code": "1027",
            "message": "withheld"
        }),
        json!({
            "type": "image_generation.partial_succeeded",
            "image_index": 0,
            "url": "https://example.com/0.jpg"
        }),
        json!({
            "type": "image_generation.completed",
            "usage": {"generated_images": 2}
        }),
    ];
    let mut stream = stream(frames, Some(3), false);
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.unwrap());
    }
    for (at, event) in events.iter().enumerate() {
        if let StreamEvent::Part { index, .. } = event {
            assert_eq!(
                events.get(at + 1),
                Some(&StreamEvent::PartEnd { index: *index }),
                "Part({index}) closes immediately at its own index: {events:?}"
            );
        }
    }
    let parts: Vec<u32> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::Part { index, .. } => Some(*index),
            _ => None,
        })
        .collect();
    assert_eq!(parts, vec![0, 1], "{events:?}");
    let ends: Vec<u32> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::PartEnd { index } => Some(*index),
            _ => None,
        })
        .collect();
    assert_eq!(ends, vec![0, 1], "{events:?}");
    assert!(matches!(
        events.last(),
        Some(StreamEvent::End {
            finish: FinishReason::Stop
        })
    ));
    let answer = stream.result().unwrap();
    assert_eq!(
        answer.message.content.0.len(),
        3,
        "two images followed by the native record"
    );
    for index in ends {
        assert!(
            matches!(answer.message.content.0[index as usize], Part::Image { .. }),
            "PartEnd({index}) names the image at that final content position"
        );
    }
}

#[tokio::test]
async fn a_completed_frame_tolerates_a_zero_base_resp_and_a_trace_id() {
    let frames = vec![
        json!({
            "type": "image_generation.partial_succeeded",
            "image_index": 0,
            "url": "https://example.com/0.jpg",
            "base_resp": {"status_code": 0, "status_msg": "success"},
            "trace_id": "t1"
        }),
        json!({
            "type": "image_generation.completed",
            "base_resp": {"status_code": 0, "status_msg": "success"},
            "trace_id": "t1",
            "usage": {"generated_images": 1}
        }),
    ];
    let mut stream = stream(frames, Some(1), false);
    let mut ended = false;
    while let Some(event) = stream.next().await {
        if matches!(event.unwrap(), StreamEvent::End { .. }) {
            ended = true;
        }
    }
    assert!(ended);
    let answer = stream.result().unwrap();
    assert!(matches!(
        &answer.message.content.0[0],
        Part::Image {
            source: MediaSource::Url { .. }
        }
    ));
}

#[tokio::test]
async fn a_silent_image_stream_is_a_timeout() {
    let mut stream = Box::new(ResponseStream::new(
        assembler(Some(1), false),
        Never,
        Duration::from_millis(10),
    ));
    let error = stream.next().await.unwrap().unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Timeout);
    assert_eq!(error.field.as_deref(), Some("stream"));
    assert!(stream.next().await.is_none());
}
