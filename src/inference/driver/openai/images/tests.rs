//! What the two image routes promise, asserted at the boundaries a caller can see.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::sync::Arc;

use serde_json::{Value, json};

use super::*;
use crate::error::ErrorKind;
use crate::inference::driver::openai::config::Config;
use crate::inference::{FinishReason, ModelRef, ModelRequest, ProviderOptions, WorkKind};
use crate::message::PartKind;
use crate::message::{Content, MediaSource, Message, Part, Role};

use crate::message::ToolArguments;

fn config() -> Config {
    Config::new(
        crate::inference::driver::Auth::Bearer("k".to_owned()),
        Default::default(),
    )
}

fn model() -> ModelRef {
    ModelRef::new("openai/gpt-image-1").unwrap()
}

fn request(messages: Vec<Message>) -> ModelRequest {
    ModelRequest {
        messages: Arc::from(messages),
        ..ModelRequest::default()
    }
}

fn one_image() -> Message {
    Message {
        role: Role::User,
        content: Content::new([Part::Image {
            source: MediaSource::Inline {
                media_type: "image/png".to_owned(),
                bytes: vec![1, 2, 3],
            },
        }]),
        metadata: None,
    }
}

fn inline_image_message(media_type: &str) -> Message {
    Message {
        role: Role::User,
        content: Content::new([
            Part::Image {
                source: MediaSource::Inline {
                    media_type: media_type.to_owned(),
                    bytes: vec![1, 2, 3],
                },
            },
            Part::Text {
                text: "colour it".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
        ]),
        metadata: None,
    }
}

#[test]
fn the_ids_name_the_two_routes() {
    assert_eq!(ImagesOptions::ID, "openai/images");
    assert_eq!(ImageEditOptions::ID, "openai/image-edit");
}

#[test]
fn a_generation_is_a_prompt_and_the_knobs_that_were_set() {
    let prepared = generations(
        &model(),
        &request(vec![Message::user("a quiet harbour")]),
        &config(),
        &ImagesOptions {
            n: Some(2),
            size: Some("1024x1024".to_owned()),
            output_format: Some(ImageOutputFormat::Webp),
            ..ImagesOptions::default()
        },
    )
    .unwrap();
    let body = prepared.body.unwrap();
    assert_eq!(body["prompt"], "a quiet harbour");
    assert_eq!(body["model"], "gpt-image-1", "the vendor half is not sent");
    assert_eq!(body["n"], 2);
    assert_eq!(body["output_format"], "webp");
    assert!(body["quality"].is_null(), "unset knobs stay unset");
}

#[test]
fn a_conversation_that_is_not_one_sentence_is_refused_by_field() {
    // This wire has no field for a conversation, and inventing a flattening rule would be a
    // request the caller cannot see afterwards.
    let error = generations(
        &model(),
        &request(vec![Message::user("a"), Message::user("b")]),
        &config(),
        &ImagesOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("messages"));
}

#[test]
fn a_tool_call_in_an_image_prompt_is_refused_where_it_was_written() {
    let error = generations(
        &model(),
        &request(vec![Message {
            role: Role::User,
            content: Content::new([Part::ToolCall {
                call: crate::message::ToolCall {
                    id: "call_1".to_owned(),
                    name: crate::message::ToolName::new("read").unwrap(),
                    arguments: ToolArguments::empty(),
                },
            }]),
            metadata: None,
        }]),
        &config(),
        &ImagesOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
}

#[test]
fn an_edit_carries_its_images_a_prompt_and_a_mask() {
    let mut message = one_image();
    message.content.0.push(Part::Text {
        text: "make it winter".to_owned(),
        citations: Vec::new(),
        transcript: None,
    });
    let prepared = edits(
        &model(),
        &request(vec![message]),
        &config(),
        &ImageEditOptions {
            mask: Some(MediaSource::Inline {
                media_type: "image/png".to_owned(),
                bytes: vec![9],
            }),
            input_fidelity: Some(InputFidelity::High),
            ..ImageEditOptions::default()
        },
    )
    .unwrap();
    // A multipart form is opaque once built; what this asserts is that building it succeeded with
    // an image, a mask and the knobs, which is where a missing field or a bad media type shows up.
    assert!(prepared.form.is_some());
    assert!(prepared.body.is_none());
}

#[test]
fn an_edit_without_an_image_is_refused() {
    let error = edits(
        &model(),
        &request(vec![Message::user("make it winter")]),
        &config(),
        &ImageEditOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("messages[0]"));
}

#[test]
fn an_edit_whose_image_is_a_url_is_refused_rather_than_fetched() {
    let error = edits(
        &model(),
        &request(vec![Message {
            role: Role::User,
            content: Content::new([
                Part::Image {
                    source: MediaSource::Url {
                        media_type: "image/png".to_owned(),
                        url: "https://example.com/a.png".to_owned(),
                    },
                },
                Part::Text {
                    text: "colour it".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
            ]),
            metadata: None,
        }]),
        &config(),
        &ImageEditOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
}

fn answer() -> Value {
    json!({
        "created": 1_713_833_628,
        "data": [{"b64_json": "AQID"}],
        "output_format": "png",
        "usage": {
            "input_tokens": 12,
            "input_tokens_details": {"text_tokens": 12, "image_tokens": 0},
            "output_tokens": 4160,
            "output_tokens_details": {"text_tokens": 0, "image_tokens": 4160},
            "total_tokens": 4172
        }
    })
}

#[test]
fn an_image_comes_back_as_bytes_in_the_container_it_was_asked_for() {
    let response = parse(
        &answer(),
        &ModelRef::new("openai/gpt-image-1").unwrap(),
        None,
        Some(ImageOutputFormat::Webp),
    )
    .unwrap();
    match &response.message.content.0[0] {
        Part::Image {
            source: MediaSource::Inline { media_type, bytes },
        } => {
            assert_eq!(media_type, "image/webp");
            assert_eq!(bytes, &vec![1, 2, 3]);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(response.finish, FinishReason::Stop);
    assert_eq!(
        response.outcome.usage.work_value(WorkKind::ImagesGenerated),
        Some(1)
    );
}

#[test]
fn the_breakdown_is_filled_in_because_this_endpoint_reports_one() {
    let usage = parse(
        &answer(),
        &ModelRef::new("openai/gpt-image-1").unwrap(),
        None,
        None,
    )
    .unwrap()
    .outcome
    .usage;
    assert_eq!(usage.details.input_kinds.get(&PartKind::Text), Some(&12));
    assert_eq!(usage.details.input_kinds.get(&PartKind::Image), Some(&0));
    assert_eq!(
        usage.details.output_kinds.get(&PartKind::Image),
        Some(&4160)
    );
    assert_eq!(usage.input_tokens, 12);
    assert_eq!(usage.output_tokens, 4160);
    usage.validate().unwrap();
}

#[test]
fn a_bucket_that_was_not_reported_is_absent_rather_than_zero() {
    let mut body = answer();
    body["usage"]["input_tokens_details"] = json!({"text_tokens": 12});
    let usage = parse(&body, &ModelRef::new("openai/x").unwrap(), None, None)
        .unwrap()
        .outcome
        .usage;
    assert_eq!(usage.details.input_kinds.get(&PartKind::Image), None);
}

#[test]
fn a_url_result_is_marked_as_expiring_rather_than_downloaded() {
    let mut body = answer();
    body["data"] = json!([{"url": "https://example.com/a.png"}]);
    let response = parse(&body, &ModelRef::new("openai/x").unwrap(), None, None).unwrap();
    assert!(matches!(
        response.message.content.0[0],
        Part::Image {
            source: MediaSource::Url { .. }
        }
    ));
    assert_eq!(response.warnings[0].code, "expiring_url");
}

#[test]
fn a_revised_prompt_is_reported_because_what_was_drawn_is_not_what_was_asked() {
    let mut body = answer();
    body["data"][0]["revised_prompt"] = json!("a quiet harbour at dawn");
    let response = parse(&body, &ModelRef::new("openai/x").unwrap(), None, None).unwrap();
    assert_eq!(response.warnings[0].code, "prompt_revised");
    assert!(response.warnings[0].message.contains("dawn"));
}

#[test]
fn bytes_that_are_not_base64_are_refused_by_their_index() {
    let mut body = answer();
    body["data"][0]["b64_json"] = json!("not base64!");
    let error = parse(&body, &ModelRef::new("openai/x").unwrap(), None, None)
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("data[0]"));
}

#[test]
fn naming_both_image_routes_is_refused_rather_than_guessed() {
    let mut request = request(vec![Message::user("a")]);
    request.options.insert(ImagesOptions::default());
    request.options.insert(ImageEditOptions::default());
    let error = named(&request).err().unwrap();
    assert_eq!(error.field.as_deref(), Some("options"));
}

#[test]
fn a_call_that_names_one_image_route_gets_it() {
    let mut generate = request(vec![Message::user("a")]);
    generate.options.insert(ImagesOptions::default());
    assert_eq!(named(&generate).unwrap(), Some(Named::Generate));

    let mut edit = request(vec![Message::user("a")]);
    edit.options.insert(ImageEditOptions::default());
    assert_eq!(named(&edit).unwrap(), Some(Named::Edit));
}

#[test]
fn a_model_from_another_vendor_is_refused_by_both_image_routes() {
    let wrong = ModelRef::new("azure/gpt-image-1").unwrap();
    let error = generations(
        &wrong,
        &request(vec![Message::user("a cat")]),
        &config(),
        &ImagesOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("model"));

    let error = edits(
        &wrong,
        &request(vec![Message::user("a cat")]),
        &config(),
        &ImageEditOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("model"));
}

#[test]
fn image_option_ranges_are_checked_before_the_wire() {
    for (options, field) in [
        (
            ImagesOptions {
                n: Some(0),
                ..ImagesOptions::default()
            },
            "n",
        ),
        (
            ImagesOptions {
                n: Some(11),
                ..ImagesOptions::default()
            },
            "n",
        ),
        (
            ImagesOptions {
                output_compression: Some(101),
                ..ImagesOptions::default()
            },
            "output_compression",
        ),
        (
            ImagesOptions {
                partial_images: Some(4),
                ..ImagesOptions::default()
            },
            "partial_images",
        ),
    ] {
        let error = generations(
            &model(),
            &request(vec![Message::user("a cat")]),
            &config(),
            &options,
        )
        .err()
        .unwrap();
        assert_eq!(error.kind, ErrorKind::Invalid, "{field}");
        let expected = format!("options.openai/images.{field}");
        assert_eq!(error.field.as_deref(), Some(expected.as_str()));
    }

    for (options, field) in [
        (
            ImageEditOptions {
                n: Some(11),
                ..ImageEditOptions::default()
            },
            "n",
        ),
        (
            ImageEditOptions {
                output_compression: Some(101),
                ..ImageEditOptions::default()
            },
            "output_compression",
        ),
        (
            ImageEditOptions {
                partial_images: Some(4),
                ..ImageEditOptions::default()
            },
            "partial_images",
        ),
    ] {
        let mut message = one_image();
        message.content.0.push(Part::Text {
            text: "make it winter".to_owned(),
            citations: Vec::new(),
            transcript: None,
        });
        let error = edits(&model(), &request(vec![message]), &config(), &options)
            .err()
            .unwrap();
        assert_eq!(error.kind, ErrorKind::Invalid, "{field}");
        let expected = format!("options.openai/image-edit.{field}");
        assert_eq!(error.field.as_deref(), Some(expected.as_str()));
    }
}

#[test]
fn a_mask_url_is_refused_at_the_mask_field() {
    let mut message = one_image();
    message.content.0.push(Part::Text {
        text: "make it winter".to_owned(),
        citations: Vec::new(),
        transcript: None,
    });
    let error = edits(
        &model(),
        &request(vec![message]),
        &config(),
        &ImageEditOptions {
            mask: Some(MediaSource::Url {
                media_type: "image/png".to_owned(),
                url: "https://example.com/mask.png".to_owned(),
            }),
            ..ImageEditOptions::default()
        },
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("options.mask"));
}

#[test]
fn an_edit_image_error_names_its_content_coordinate_not_its_image_ordinal() {
    let error = edits(
        &model(),
        &request(vec![Message {
            role: Role::User,
            content: Content::new([
                Part::Text {
                    text: "make it winter".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                Part::Image {
                    source: MediaSource::Url {
                        media_type: "image/png".to_owned(),
                        url: "https://example.com/a.png".to_owned(),
                    },
                },
            ]),
            metadata: None,
        }]),
        &config(),
        &ImageEditOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[1]"));
}

#[test]
fn an_edit_with_an_empty_or_invalid_media_type_is_refused_by_coordinate() {
    for media_type in [
        "",
        "not a media type",
        "image",
        "image/",
        "image/p ng",
        "image/png/extra",
    ] {
        let error = edits(
            &model(),
            &request(vec![Message {
                role: Role::User,
                content: Content::new([
                    Part::Image {
                        source: MediaSource::Inline {
                            media_type: media_type.to_owned(),
                            bytes: vec![1, 2, 3],
                        },
                    },
                    Part::Text {
                        text: "colour it".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                ]),
                metadata: None,
            }]),
            &config(),
            &ImageEditOptions::default(),
        )
        .err()
        .unwrap();
        assert_eq!(error.kind, ErrorKind::Invalid, "{media_type:?}");
        assert_eq!(
            error.field.as_deref(),
            Some("messages[0].content[0]"),
            "{media_type:?}"
        );
    }
}

#[test]
fn a_non_image_or_wildcard_media_type_is_refused_by_coordinate() {
    for media_type in [
        "text/plain",
        "TEXT/PLAIN; charset=utf-8",
        "image/*",
        "IMAGE/*; quality=90",
    ] {
        let error = edits(
            &model(),
            &request(vec![inline_image_message(media_type)]),
            &config(),
            &ImageEditOptions::default(),
        )
        .err()
        .unwrap();
        assert_eq!(error.kind, ErrorKind::Invalid, "{media_type:?}");
        assert_eq!(
            error.field.as_deref(),
            Some("messages[0].content[0]"),
            "{media_type:?}"
        );
    }
}

#[test]
fn a_known_image_type_is_accepted_with_case_and_parameters() {
    for media_type in [
        "image/png",
        "IMAGE/PNG",
        "Image/Jpeg; charset=binary",
        "image/webp; quality=0.9",
        "image/gif; charset=utf-8",
        "IMAGE/SVG+XML",
    ] {
        let prepared = edits(
            &model(),
            &request(vec![inline_image_message(media_type)]),
            &config(),
            &ImageEditOptions {
                mask: Some(MediaSource::Inline {
                    media_type: media_type.to_owned(),
                    bytes: vec![9],
                }),
                ..ImageEditOptions::default()
            },
        )
        .unwrap_or_else(|error| panic!("{media_type:?} was refused: {error:?}"));
        assert!(prepared.form.is_some(), "{media_type:?}");
    }
}

#[test]
fn a_valid_image_subtype_without_a_supported_extension_is_refused_by_coordinate() {
    for media_type in ["image/tiff", "image/bmp", "IMAGE/AVIF; quality=90"] {
        let error = edits(
            &model(),
            &request(vec![inline_image_message(media_type)]),
            &config(),
            &ImageEditOptions::default(),
        )
        .err()
        .unwrap();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{media_type:?}");
        assert_eq!(
            error.field.as_deref(),
            Some("messages[0].content[0]"),
            "{media_type:?}"
        );
    }

    let error = edits(
        &model(),
        &request(vec![Message {
            role: Role::User,
            content: Content::new([
                Part::Text {
                    text: "colour it".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                Part::Image {
                    source: MediaSource::Inline {
                        media_type: "image/png".to_owned(),
                        bytes: vec![1, 2, 3],
                    },
                },
                Part::Image {
                    source: MediaSource::Inline {
                        media_type: "image/tiff".to_owned(),
                        bytes: vec![4, 5, 6],
                    },
                },
            ]),
            metadata: None,
        }]),
        &config(),
        &ImageEditOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[2]"));
}

#[test]
fn a_mask_follows_the_same_media_type_rules() {
    for (media_type, kind) in [
        ("text/plain", ErrorKind::Invalid),
        ("image/*", ErrorKind::Invalid),
        ("image/", ErrorKind::Invalid),
        ("not a media type", ErrorKind::Invalid),
        ("image/tiff", ErrorKind::Unsupported),
    ] {
        let error = edits(
            &model(),
            &request(vec![inline_image_message("image/png")]),
            &config(),
            &ImageEditOptions {
                mask: Some(MediaSource::Inline {
                    media_type: media_type.to_owned(),
                    bytes: vec![9],
                }),
                ..ImageEditOptions::default()
            },
        )
        .err()
        .unwrap();
        assert_eq!(error.kind, kind, "{media_type:?}");
        assert_eq!(
            error.field.as_deref(),
            Some("options.mask"),
            "{media_type:?}"
        );
    }
}

#[test]
fn empty_inline_mask_bytes_are_refused_at_the_mask_field() {
    let error = edits(
        &model(),
        &request(vec![inline_image_message("image/png")]),
        &config(),
        &ImageEditOptions {
            mask: Some(MediaSource::Inline {
                media_type: "image/png".to_owned(),
                bytes: Vec::new(),
            }),
            ..ImageEditOptions::default()
        },
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("options.mask"));
}

#[test]
fn empty_inline_image_bytes_are_refused() {
    let error = edits(
        &model(),
        &request(vec![Message {
            role: Role::User,
            content: Content::new([
                Part::Image {
                    source: MediaSource::Inline {
                        media_type: "image/png".to_owned(),
                        bytes: Vec::new(),
                    },
                },
                Part::Text {
                    text: "colour it".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
            ]),
            metadata: None,
        }]),
        &config(),
        &ImageEditOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
}

#[test]
fn a_single_empty_base64_or_url_answer_is_unusable() {
    for data in [json!([{"b64_json": ""}]), json!([{"url": ""}])] {
        let mut body = answer();
        body["data"] = data;
        let error = parse(&body, &ModelRef::new("openai/x").unwrap(), None, None)
            .err()
            .unwrap();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("data[0]"));
    }
}
