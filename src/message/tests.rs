#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use super::*;

use serde::Deserialize;

#[test]
fn arguments_round_trip_as_an_object() {
    let call = ToolCall {
        id: "c1".to_owned(),
        name: ToolName::new("read").unwrap(),
        arguments: ToolArguments::new(r#"{"path":"/a"}"#).unwrap(),
    };
    let json = serde_json::to_string(&call).unwrap();
    assert!(json.contains(r#""arguments":{"path":"/a"}"#), "{json}");
    let back: ToolCall = serde_json::from_str(&json).unwrap();
    assert_eq!(back, call);
}

#[test]
fn arguments_decode_into_a_type() {
    #[derive(Deserialize)]
    struct Read {
        path: String,
    }
    let arguments = ToolArguments::new(r#"{"path":"/a"}"#).unwrap();
    let read: Read = arguments.decode().unwrap();
    assert_eq!(read.path, "/a");
}

#[test]
fn an_absent_argument_object_is_empty_not_null() {
    let call: ToolCall = serde_json::from_str(r#"{"id":"c1","name":"ping"}"#).unwrap();
    assert_eq!(call.arguments.raw(), "{}");
}

#[test]
fn a_failed_result_still_carries_content() {
    let result = ToolResult::failed("c1", "no such file");
    assert!(result.is_error);
    assert_eq!(result.content.as_text(), "no such file");
}

#[test]
fn as_text_concatenates_only_prose() {
    let content = Content::new([
        Part::Text {
            text: "hello ".to_owned(),
            citations: Vec::new(),
            transcript: None,
        },
        Part::Reasoning {
            text: "thinking".to_owned(),
            signature: None,
            id: None,
            source: None,
        },
        Part::Text {
            text: "world".to_owned(),
            citations: Vec::new(),
            transcript: None,
        },
    ]);
    assert_eq!(content.as_text(), "hello world");
}

#[test]
fn as_text_excludes_media_data_and_tool_parts() {
    let content = Content::new([
        Part::Text {
            text: "before".to_owned(),
            citations: Vec::new(),
            transcript: None,
        },
        Part::Image {
            source: crate::MediaSource::Url {
                media_type: "image/png".to_owned(),
                url: "https://example.com/a.png".to_owned(),
            },
        },
        Part::Audio {
            source: crate::MediaSource::Inline {
                media_type: "audio/wav".to_owned(),
                bytes: vec![1, 2, 3],
            },
            format: None,
            duration_millis: None,
            subtitles: None,
        },
        Part::Data {
            media_type: Some("application/json".to_owned()),
            value: serde_json::json!({"ignored": true}),
        },
        call("c1", "read"),
        result("c1"),
        Part::Text {
            text: "after".to_owned(),
            citations: Vec::new(),
            transcript: None,
        },
    ]);
    assert_eq!(content.as_text(), "beforeafter");
}

#[test]
fn inline_media_bytes_round_trip_as_a_compact_base64_string() {
    for (bytes, encoded) in [
        (&b""[..], ""),
        (&b"f"[..], "Zg=="),
        (&b"fo"[..], "Zm8="),
        (&b"foo"[..], "Zm9v"),
        (&b"foob"[..], "Zm9vYg=="),
        (&b"fooba"[..], "Zm9vYmE="),
        (&b"foobar"[..], "Zm9vYmFy"),
        (&[0xfb, 0xff, 0xbf][..], "+/+/"),
    ] {
        let source = crate::MediaSource::Inline {
            media_type: "application/octet-stream".to_owned(),
            bytes: bytes.to_vec(),
        };
        let value = serde_json::to_value(&source).unwrap();
        assert_eq!(
            value,
            serde_json::json!({
                "at": "inline",
                "media_type": "application/octet-stream",
                "bytes": encoded,
            })
        );
        let back: crate::MediaSource = serde_json::from_value(value).unwrap();
        assert_eq!(back, source);
    }

    let all_bytes: Vec<u8> = (0..=255).collect();
    let source = crate::MediaSource::Inline {
        media_type: "image/png".to_owned(),
        bytes: all_bytes.clone(),
    };
    let json = serde_json::to_string(&source).unwrap();
    assert!(json.contains("\"bytes\":\""), "{json}");
    assert!(
        !json.contains('['),
        "the payload is not a byte array: {json}"
    );
    let back: crate::MediaSource = serde_json::from_str(&json).unwrap();
    assert_eq!(back, source);
}

#[test]
fn an_inline_media_part_keeps_its_kind_tag_around_the_base64_payload() {
    let part = Part::Image {
        source: crate::MediaSource::Inline {
            media_type: "image/png".to_owned(),
            bytes: vec![1, 2, 3],
        },
    };
    let value = serde_json::to_value(&part).unwrap();
    assert_eq!(
        value,
        serde_json::json!({
            "kind": "image",
            "source": {"at": "inline", "media_type": "image/png", "bytes": "AQID"},
        })
    );
    assert_eq!(serde_json::from_value::<Part>(value).unwrap(), part);

    let remote = crate::MediaSource::Url {
        media_type: "image/png".to_owned(),
        url: "https://example.com/a.png".to_owned(),
    };
    let value = serde_json::to_value(&remote).unwrap();
    assert_eq!(
        value,
        serde_json::json!({
            "at": "url",
            "media_type": "image/png",
            "url": "https://example.com/a.png",
        })
    );
    assert_eq!(
        serde_json::from_value::<crate::MediaSource>(value).unwrap(),
        remote
    );
}

#[test]
fn invalid_inline_media_base64_is_refused_at_its_field_coordinate() {
    for (encoded, offset) in [
        ("AQI", 3),
        ("AQI!", 3),
        ("AQ=A", 2),
        ("A===", 1),
        ("====", 0),
        ("AR==", 1),
        ("AQJ=", 2),
        ("AQ I", 2),
    ] {
        let value = serde_json::json!({
            "at": "inline",
            "media_type": "image/png",
            "bytes": encoded,
        });
        let error = serde_json::from_value::<crate::MediaSource>(value).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("MediaSource::Inline.bytes"),
            "{encoded:?}: {message}"
        );
        assert!(
            message.contains(&format!("byte {offset}")),
            "{encoded:?}: {message}"
        );
    }

    let legacy = serde_json::json!({
        "at": "inline",
        "media_type": "image/png",
        "bytes": [1, 2, 3],
    });
    let error = serde_json::from_value::<crate::MediaSource>(legacy).unwrap_err();
    assert!(error.to_string().contains("bytes"), "{error}");
    assert!(error.to_string().contains("base64 string"), "{error}");
}

#[test]
fn a_message_round_trips_with_its_kind_tag() {
    let message = Message::user("hi");
    let json = serde_json::to_string(&message).unwrap();
    assert!(json.contains("\"kind\":\"text\""), "{json}");
    let back: Message = serde_json::from_str(&json).unwrap();
    assert_eq!(back, message);
}

#[test]
fn a_system_message_is_a_transcript_entry() {
    let message = Message::system("be terse");
    assert_eq!(message.role, Role::System);
    assert!(message.validate().is_ok());
}

#[test]
fn an_empty_message_is_refused() {
    let message = Message {
        role: Role::User,
        content: Content::default(),
        metadata: None,
    };
    let error = message.validate().unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("content"));
}

#[test]
fn a_part_must_appear_under_the_role_that_can_say_it() {
    let call = Message {
        role: Role::User,
        content: Content::new([Part::ToolCall {
            call: crate::ToolCall {
                id: "c1".to_owned(),
                name: ToolName::new("read").unwrap(),
                arguments: ToolArguments::empty(),
            },
        }]),
        metadata: None,
    };
    let error = call.validate().unwrap_err();
    assert_eq!(error.field.as_deref(), Some("content[0]"));

    let result = Message {
        role: Role::User,
        content: Content::new([Part::ToolResult {
            result: crate::ToolResult::ok("c1", Content::text("ok")),
        }]),
        metadata: None,
    };
    let error = result.validate().unwrap_err();
    assert_eq!(error.field.as_deref(), Some("content[0]"));
}

#[test]
fn a_reasoning_part_belongs_only_in_an_assistant_message() {
    let message = Message {
        role: Role::User,
        content: Content::new([Part::Reasoning {
            text: "thinking".to_owned(),
            signature: None,
            id: None,
            source: None,
        }]),
        metadata: None,
    };
    let error = message.validate().unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("content[0]"));
}

#[test]
fn a_tool_call_or_result_needs_a_non_empty_id() {
    let call = Message {
        role: Role::Assistant,
        content: Content::new([Part::ToolCall {
            call: crate::ToolCall {
                id: String::new(),
                name: ToolName::new("read").unwrap(),
                arguments: ToolArguments::empty(),
            },
        }]),
        metadata: None,
    };
    let error = call.validate().unwrap_err();
    assert_eq!(error.field.as_deref(), Some("content[0].id"));

    let result = Message {
        role: Role::Tool,
        content: Content::new([Part::ToolResult {
            result: crate::ToolResult::ok("", Content::text("ok")),
        }]),
        metadata: None,
    };
    let error = result.validate().unwrap_err();
    assert_eq!(error.field.as_deref(), Some("content[0].call_id"));
}

#[test]
fn two_calls_in_one_message_cannot_share_an_id() {
    let message = Message {
        role: Role::Assistant,
        content: Content::new([call("c1", "read"), call("c1", "read")]),
        metadata: None,
    };
    let error = message.validate().unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("content[1].id"));

    // The same id used again after the earlier call was answered is allowed.
    let messages = vec![
        Message {
            role: Role::Assistant,
            content: Content::new([call("c1", "read")]),
            metadata: None,
        },
        Message {
            role: Role::Tool,
            content: Content::new([result("c1")]),
            metadata: None,
        },
        Message {
            role: Role::Assistant,
            content: Content::new([call("c1", "read")]),
            metadata: None,
        },
        Message {
            role: Role::Tool,
            content: Content::new([result("c1")]),
            metadata: None,
        },
    ];
    assert!(validate_well_formed(&messages).is_ok());
}

#[test]
fn a_tool_message_carries_results_and_not_prose() {
    let message = Message {
        role: Role::Tool,
        content: Content::new([
            Part::ToolResult {
                result: crate::ToolResult::ok("c1", Content::text("ok")),
            },
            Part::Text {
                text: "extra prose".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
        ]),
        metadata: None,
    };
    let error = message.validate().unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("content[1]"));
}

#[test]
fn a_tool_message_needs_a_result() {
    let message = Message {
        role: Role::Tool,
        content: Content::text("just prose"),
        metadata: None,
    };
    let error = message.validate().unwrap_err();
    assert_eq!(error.field.as_deref(), Some("content[0]"));
}

#[test]
fn metadata_round_trips_and_stays_out_of_the_payload_when_empty() {
    let plain = Message::user("hi");
    let json = serde_json::to_string(&plain).unwrap();
    assert!(!json.contains("metadata"), "{json}");

    // `Some(Metadata::default())` says exactly what `None` says, so it is not written either.
    let empty = Message {
        metadata: Some(Metadata::default()),
        ..Message::user("hi")
    };
    let json = serde_json::to_string(&empty).unwrap();
    assert!(!json.contains("metadata"), "{json}");
    let back: Message = serde_json::from_str(&json).unwrap();
    assert_eq!(back, plain, "round trip agrees with the absent form");
    assert_eq!(plain, empty, "empty metadata is the same message as none");

    let annotated = Message {
        metadata: Some(Metadata {
            reference_tasks: vec!["task-1".to_owned()],
            extensions: vec![],
            attributes: [("lang".to_owned(), serde_json::json!("zh"))]
                .into_iter()
                .collect(),
        }),
        ..Message::user("hi")
    };
    assert_ne!(
        annotated, plain,
        "non-empty metadata still distinguishes two messages"
    );
    let json = serde_json::to_string(&annotated).unwrap();
    let back: Message = serde_json::from_str(&json).unwrap();
    assert_eq!(back, annotated);
}

fn call(id: &str, name: &str) -> Part {
    Part::ToolCall {
        call: crate::ToolCall {
            id: id.to_owned(),
            name: ToolName::new(name).unwrap(),
            arguments: ToolArguments::empty(),
        },
    }
}

fn result(id: &str) -> Part {
    Part::ToolResult {
        result: crate::ToolResult::ok(id, Content::text("ok")),
    }
}

#[test]
fn a_conversation_whose_calls_are_answered_is_well_formed() {
    let messages = vec![
        Message::user("read /a"),
        Message {
            role: Role::Assistant,
            content: Content::new([call("c1", "read")]),
            metadata: None,
        },
        Message {
            role: Role::Tool,
            content: Content::new([result("c1")]),
            metadata: None,
        },
    ];
    assert!(validate_well_formed(&messages).is_ok());
}

#[test]
fn an_unanswered_call_is_refused_with_its_id() {
    let messages = vec![
        Message::user("read /a"),
        Message {
            role: Role::Assistant,
            content: Content::new([call("c1", "read")]),
            metadata: None,
        },
    ];
    let error = validate_well_formed(&messages).unwrap_err();
    assert!(error.message.contains("c1"), "{error:?}");
    assert_eq!(error.field.as_deref(), Some("messages[1]"));
}

#[test]
fn a_result_for_a_call_that_never_happened_is_refused() {
    let messages = vec![
        Message::user("hi"),
        Message {
            role: Role::Tool,
            content: Content::new([result("ghost")]),
            metadata: None,
        },
    ];
    let error = validate_well_formed(&messages).unwrap_err();
    assert!(error.message.contains("ghost"), "{error:?}");
    assert_eq!(error.field.as_deref(), Some("messages[1].content[0]"));
}

#[test]
fn a_user_turn_before_the_answers_is_refused() {
    let messages = vec![
        Message::user("read /a"),
        Message {
            role: Role::Assistant,
            content: Content::new([call("c1", "read")]),
            metadata: None,
        },
        Message::user("never mind"),
    ];
    let error = validate_well_formed(&messages).unwrap_err();
    assert_eq!(error.field.as_deref(), Some("messages[2]"));
}

#[test]
fn a_second_assistant_turn_cannot_open_while_calls_are_pending() {
    let messages = vec![
        Message {
            role: Role::Assistant,
            content: Content::new([call("c1", "read")]),
            metadata: None,
        },
        Message {
            role: Role::Assistant,
            content: Content::new([call("c2", "read")]),
            metadata: None,
        },
    ];
    let error = validate_well_formed(&messages).unwrap_err();
    assert_eq!(error.field.as_deref(), Some("messages[1]"));
}

#[test]
fn assistant_prose_or_reasoning_cannot_open_while_calls_are_pending() {
    for content in [
        Content::text("waiting"),
        Content::new([Part::Reasoning {
            text: "thinking about the call".to_owned(),
            signature: None,
            id: None,
            source: None,
        }]),
    ] {
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: Content::new([call("c1", "read")]),
                metadata: None,
            },
            Message {
                role: Role::Assistant,
                content,
                metadata: None,
            },
        ];
        let error = validate_well_formed(&messages).unwrap_err();
        assert!(
            error.message.contains("unanswered"),
            "an assistant turn opened while c1 was unanswered: {error:?}"
        );
        assert_eq!(error.field.as_deref(), Some("messages[1]"));
    }
}

#[test]
fn a_tool_the_caller_does_not_offer_is_refused_by_name() {
    let messages = vec![
        Message::user("do it"),
        Message {
            role: Role::Assistant,
            content: Content::new([call("c1", "shell")]),
            metadata: None,
        },
    ];
    let error = validate_callable(&messages, |name| name == "read").unwrap_err();
    assert!(error.message.contains("shell"), "{error:?}");
    assert_eq!(error.field.as_deref(), Some("messages[1].content[0]"));
    assert!(validate_callable(&messages, |_| true).is_ok());
}

#[test]
fn every_kind_is_listed_exactly_once() {
    let mut seen = Vec::new();
    for kind in PartKind::all() {
        assert!(!seen.contains(kind), "{kind:?} listed twice");
        seen.push(*kind);
    }
    assert_eq!(seen.len(), 9);

    // `all()` is documented as declaration order, and so is the `Ord` this type derives for its
    // `BTreeMap` keys. If the two disagree, a serialized breakdown gains a key order nobody declared.
    let mut sorted = seen.clone();
    sorted.sort();
    assert_eq!(seen, sorted, "all() and the derived order disagree");
}

#[test]
fn arguments_keep_the_bytes_they_arrived_with() {
    // The point of keeping raw JSON: a remote executor is asked to run exactly these bytes.
    let spaced = ToolArguments::new(r#"{"path": "/a", "mode": "read"}"#).unwrap();
    let compact = ToolArguments::new(r#"{"path":"/a","mode":"read"}"#).unwrap();
    assert_eq!(spaced.raw(), r#"{"path": "/a", "mode": "read"}"#);
    assert_eq!(compact.raw(), r#"{"path":"/a","mode":"read"}"#);
    assert_ne!(
        spaced, compact,
        "same object, different bytes, so different values"
    );

    let json = serde_json::to_string(&spaced).unwrap();
    assert_eq!(
        json, r#"{"path": "/a", "mode": "read"}"#,
        "serialising forwards the bytes instead of re-encoding them"
    );
}

#[test]
fn a_decode_that_does_not_fit_the_target_names_arguments() {
    let arguments = ToolArguments::new(r#"{"path":"/a"}"#).unwrap();
    let error = arguments
        .decode::<std::collections::BTreeMap<String, u64>>()
        .unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("arguments"));
}

#[test]
fn arguments_must_be_a_json_object() {
    let error = ToolArguments::new("not json").unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("arguments"));
    let error = ToolArguments::new("[1, 2]").unwrap_err();
    assert_eq!(error.field.as_deref(), Some("arguments"));
    assert_eq!(ToolArguments::default().raw(), "{}");
}

#[test]
fn an_object_check_accepts_whitespace_and_numbers_outside_f64_range() {
    for json in [r#"{"x":1e400}"#, "  {\"x\":1e400}", "\n\t{\"x\":1e400}\r\n"] {
        let arguments =
            ToolArguments::new(json).unwrap_or_else(|error| panic!("{json:?}: {error}"));
        assert!(
            arguments.raw().starts_with('{') && arguments.raw().contains("1e400"),
            "{json:?} was kept as {:?}",
            arguments.raw()
        );
    }
    for json in ["[1,2]", "\"text\"", " 3", "null", " true "] {
        let error = ToolArguments::new(json).unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid, "{json:?}");
        assert_eq!(error.field.as_deref(), Some("arguments"), "{json:?}");
    }
}

#[test]
fn a_decode_failure_keeps_the_coordinate_but_not_the_unexpected_value() {
    const SECRET: &str = "sk-test-DO-NOT-LEAK";
    const VALUE: &str = "not-a-number";
    for (json, leaked) in [
        (format!(r#"{{"token":"{SECRET}"}}"#), SECRET),
        (format!(r#"{{"count":"{VALUE}"}}"#), VALUE),
    ] {
        let arguments = ToolArguments::new(&json).unwrap();
        let error = arguments
            .decode::<std::collections::BTreeMap<String, u64>>()
            .unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("arguments"));
        assert!(!error.message.contains(leaked), "{error:?}");
        assert!(
            error.message.contains("expected shape"),
            "the refusal names the kind of failure: {error:?}"
        );
        assert!(
            error.message.contains("line") && error.message.contains("column"),
            "the refusal keeps the coordinate: {error:?}"
        );
    }
}

#[test]
fn a_missing_field_keeps_its_name_without_echoing_values() {
    #[derive(Debug, Deserialize)]
    struct Read {
        path: String,
    }
    const SECRET: &str = "sk-missing-DO-NOT-LEAK";
    let valid = ToolArguments::new(r#"{"path":"/a"}"#).unwrap();
    assert_eq!(valid.decode::<Read>().unwrap().path, "/a");
    let arguments = ToolArguments::new(&format!(r#"{{"token":"{SECRET}"}}"#)).unwrap();
    let error = arguments.decode::<Read>().unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("arguments"));
    assert!(
        error.message.contains("missing field `path`"),
        "the missing field name is the recovery information: {error:?}"
    );
    assert!(!error.message.contains(SECRET), "{error:?}");
}

#[test]
fn a_custom_deserialize_error_is_readable_without_leaking_the_value() {
    const SECRET: &str = "sk-custom-DO-NOT-LEAK";

    #[derive(Debug, Deserialize)]
    #[serde(try_from = "String")]
    struct AbsolutePath;
    impl TryFrom<String> for AbsolutePath {
        type Error = String;
        fn try_from(value: String) -> std::result::Result<Self, Self::Error> {
            if value.starts_with('/') {
                Ok(Self)
            } else {
                Err("path must be absolute".to_owned())
            }
        }
    }
    let arguments = ToolArguments::new(&format!(r#"{{"path":"{SECRET}"}}"#)).unwrap();
    let error = arguments
        .decode::<std::collections::BTreeMap<String, AbsolutePath>>()
        .unwrap_err();
    assert!(
        error.message.contains("path must be absolute"),
        "the validation sentence stays readable: {error:?}"
    );
    assert!(!error.message.contains(SECRET), "{error:?}");

    // A validation that passes the offending value to serde's `invalid_value` still keeps the
    // expected description and the safe category, without the value itself.
    #[derive(Debug)]
    struct Allowed;
    impl<'de> Deserialize<'de> for Allowed {
        fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            let value = String::deserialize(deserializer)?;
            if value == "ok" {
                Ok(Self)
            } else {
                Err(serde::de::Error::invalid_value(
                    serde::de::Unexpected::Str(&value),
                    &"an allowed word",
                ))
            }
        }
    }
    let arguments = ToolArguments::new(&format!(r#"{{"mode":"{SECRET}"}}"#)).unwrap();
    let error = arguments
        .decode::<std::collections::BTreeMap<String, Allowed>>()
        .unwrap_err();
    assert!(
        error.message.contains("expected an allowed word"),
        "the validation description stays readable: {error:?}"
    );
    assert!(
        error.message.contains("string"),
        "the safe category stays: {error:?}"
    );
    assert!(!error.message.contains(SECRET), "{error:?}");
}

#[test]
fn a_decode_failure_reports_the_category_not_numbers_or_nested_content() {
    const SECRET: &str = "sk-nested-DO-NOT-LEAK";
    let number = ToolArguments::new(r#"{"count":424242424242}"#).unwrap();
    let error = number
        .decode::<std::collections::BTreeMap<String, String>>()
        .unwrap_err();
    assert!(
        error.message.contains("integer") && error.message.contains("expected a string"),
        "{error:?}"
    );
    assert!(!error.message.contains("424242424242"), "{error:?}");

    let nested = ToolArguments::new(&format!(r#"{{"count":{{"inner":"{SECRET}"}}}}"#)).unwrap();
    let error = nested
        .decode::<std::collections::BTreeMap<String, String>>()
        .unwrap_err();
    assert!(error.message.contains("map"), "{error:?}");
    assert!(!error.message.contains(SECRET), "{error:?}");
}

#[test]
fn deserializing_arguments_requires_a_json_object() {
    for json in ["[1, 2]", r#""text""#, "3", "null", "true"] {
        let error = serde_json::from_str::<ToolArguments>(json).unwrap_err();
        assert!(
            error.to_string().contains("arguments"),
            "the refusal names the field: {error}"
        );
    }
    let parsed: ToolArguments = serde_json::from_str(r#"{"path":"/a"}"#).unwrap();
    assert_eq!(parsed.raw(), r#"{"path":"/a"}"#);
}

#[test]
fn a_tool_call_with_non_object_arguments_does_not_deserialize() {
    let error = serde_json::from_str::<ToolCall>(r#"{"id":"c1","name":"read","arguments":[1,2]}"#)
        .unwrap_err();
    assert!(
        error.to_string().contains("arguments"),
        "the refusal names the field: {error}"
    );
    let parsed: ToolCall =
        serde_json::from_str(r#"{"id":"c1","name":"ping","arguments":{}}"#).unwrap();
    assert_eq!(parsed.arguments.raw(), "{}");
}

#[test]
fn tool_name_accepts_the_provider_alphabet_and_refuses_the_rest() {
    let boundary = "a".repeat(128);
    assert_eq!(ToolName::new(&boundary).unwrap().as_str(), boundary);
    for accepted in ["read", "read_file", "read-file", "Read2"] {
        assert_eq!(ToolName::new(accepted).unwrap().as_str(), accepted);
    }
    for refused in [
        "",
        &"a".repeat(129),
        "read file",
        "read\tfile",
        "read\nfile",
        "read.file",
        "read/file",
        "read:file",
        "read?",
        "工具",
    ] {
        let error = ToolName::new(refused).unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid, "{refused:?}");
        assert_eq!(error.field.as_deref(), Some("name"), "{refused:?}");
    }
}

#[test]
fn a_tool_definition_defaults_to_an_object_schema_and_refuses_another() {
    let parsed: ToolDefinition =
        serde_json::from_str(r#"{"name":"read","description":"reads a file"}"#).unwrap();
    assert_eq!(parsed.input_schema, serde_json::json!({}));
    assert!(parsed.validate().is_ok());

    let mut definition = parsed;
    definition.input_schema = serde_json::json!(["not", "an", "object"]);
    let error = definition.validate().unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("input_schema"));
}

#[test]
fn content_reports_its_tool_calls_in_order_and_whether_it_is_empty() {
    let empty = Content::default();
    assert!(empty.is_empty());
    assert!(empty.tool_calls().is_empty());

    let content = Content::new([
        Part::Text {
            text: "first".to_owned(),
            citations: Vec::new(),
            transcript: None,
        },
        call("c1", "read"),
        call("c2", "write"),
    ]);
    assert!(!content.is_empty());
    let ids: Vec<&str> = content
        .tool_calls()
        .into_iter()
        .map(|call| call.id.as_str())
        .collect();
    assert_eq!(ids, ["c1", "c2"]);
}

#[test]
fn old_text_and_audio_json_deserialize_to_defaults_and_reserialize_unchanged() {
    let old_text = r#"{"kind":"text","text":"hi"}"#;
    let text: Part = serde_json::from_str(old_text).unwrap();
    assert_eq!(
        text,
        Part::Text {
            text: "hi".to_owned(),
            citations: Vec::new(),
            transcript: None,
        }
    );
    assert_eq!(serde_json::to_string(&text).unwrap(), old_text);

    let old_audio = r#"{"kind":"audio","source":{"at":"url","media_type":"audio/wav","url":"https://example.com/a.wav"},"format":"wav","duration_millis":300}"#;
    let audio: Part = serde_json::from_str(old_audio).unwrap();
    assert_eq!(
        audio,
        Part::Audio {
            source: MediaSource::Url {
                media_type: "audio/wav".to_owned(),
                url: "https://example.com/a.wav".to_owned(),
            },
            format: Some("wav".to_owned()),
            duration_millis: Some(300),
            subtitles: None,
        }
    );
    assert_eq!(serde_json::to_string(&audio).unwrap(), old_audio);

    let old_minimal_audio = r#"{"kind":"audio","source":{"at":"url","media_type":"audio/wav","url":"https://example.com/b.wav"}}"#;
    let minimal: Part = serde_json::from_str(old_minimal_audio).unwrap();
    assert_eq!(
        minimal,
        Part::Audio {
            source: MediaSource::Url {
                media_type: "audio/wav".to_owned(),
                url: "https://example.com/b.wav".to_owned(),
            },
            format: None,
            duration_millis: None,
            subtitles: None,
        }
    );
    assert_eq!(serde_json::to_string(&minimal).unwrap(), old_minimal_audio);
}

#[test]
fn part_kind_all_keeps_nine_kinds_in_declaration_order() {
    let expected = [
        PartKind::Text,
        PartKind::Image,
        PartKind::Audio,
        PartKind::Video,
        PartKind::File,
        PartKind::Data,
        PartKind::ToolCall,
        PartKind::ToolResult,
        PartKind::Reasoning,
    ];
    assert_eq!(PartKind::all(), expected.as_slice());
    assert_eq!(PartKind::all().len(), 9);

    let names: Vec<String> = PartKind::all()
        .iter()
        .map(|kind| {
            serde_json::to_value(kind)
                .unwrap()
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(
        names,
        [
            "text",
            "image",
            "audio",
            "video",
            "file",
            "data",
            "tool_call",
            "tool_result",
            "reasoning",
        ]
    );
}

#[test]
fn audio_subtitles_distinguish_none_from_an_explicit_empty_list() {
    let source = MediaSource::Url {
        media_type: "audio/wav".to_owned(),
        url: "https://example.com/a.wav".to_owned(),
    };
    let audio = |subtitles| Part::Audio {
        source: source.clone(),
        format: None,
        duration_millis: None,
        subtitles,
    };
    let span = TimedSpan {
        text: "hello".to_owned(),
        start_millis: Some(0.0),
        end_millis: Some(250.5),
        text_start: Some(0),
        text_end: Some(5),
        words: None,
        additional_fields: std::collections::BTreeMap::new(),
    };
    let absent = audio(None);
    let empty = audio(Some(Vec::new()));
    let populated = audio(Some(vec![span]));

    assert_ne!(absent, empty);
    let absent_json = serde_json::to_value(&absent).unwrap();
    assert!(absent_json.get("subtitles").is_none(), "{absent_json}");
    let empty_json = serde_json::to_value(&empty).unwrap();
    assert_eq!(empty_json["subtitles"], serde_json::json!([]));
    assert_eq!(serde_json::from_value::<Part>(absent_json).unwrap(), absent);
    assert_eq!(serde_json::from_value::<Part>(empty_json).unwrap(), empty);
    let populated_json = serde_json::to_value(&populated).unwrap();
    assert_eq!(populated_json["subtitles"][0]["text"], "hello");
    assert_eq!(
        serde_json::from_value::<Part>(populated_json).unwrap(),
        populated
    );
}

#[test]
fn some_default_transcript_is_preserved_distinct_from_none() {
    let absent = Part::Text {
        text: "hi".to_owned(),
        citations: Vec::new(),
        transcript: None,
    };
    let empty = Part::Text {
        text: "hi".to_owned(),
        citations: Vec::new(),
        transcript: Some(TranscriptMeta::default()),
    };
    assert_ne!(absent, empty);
    assert_eq!(
        serde_json::to_value(&absent).unwrap(),
        serde_json::json!({"kind": "text", "text": "hi"})
    );
    let json = serde_json::to_value(&empty).unwrap();
    assert_eq!(
        json,
        serde_json::json!({"kind": "text", "text": "hi", "transcript": {}})
    );
    assert_eq!(serde_json::from_value::<Part>(json).unwrap(), empty);
}

#[test]
fn an_annotated_text_part_round_trips_and_keeps_its_kind() {
    let part = Part::Text {
        text: "answer".to_owned(),
        citations: vec![Citation {
            span: Some(TextRange { start: 0, end: 6 }),
            cited_text: Some("source text".to_owned()),
            location: CitationLocation::Url {
                url: "https://example.com/source".to_owned(),
                title: Some("Source".to_owned()),
                encrypted_index: None,
            },
            source: Some("openai".to_owned()),
        }],
        transcript: Some(TranscriptMeta {
            language: Some("en".to_owned()),
            emotion: Some("calm".to_owned()),
            segments: Some(vec![TimedSpan {
                text: "answer".to_owned(),
                start_millis: Some(0.0),
                end_millis: Some(100.0),
                text_start: Some(0),
                text_end: Some(6),
                words: Some(Vec::new()),
                additional_fields: std::collections::BTreeMap::from([(
                    "id".to_owned(),
                    serde_json::json!(1),
                )]),
            }]),
            words: None,
            additional_annotations: vec![serde_json::json!({"type": "custom"})],
            additional_fields: std::collections::BTreeMap::from([(
                "task".to_owned(),
                serde_json::json!("transcribe"),
            )]),
        }),
    };
    assert_eq!(part.kind(), PartKind::Text);
    let json = serde_json::to_value(&part).unwrap();
    assert_eq!(json["kind"], "text");
    assert_eq!(json["citations"][0]["location"]["at"], "url");
    assert_eq!(json["transcript"]["language"], "en");
    assert_eq!(serde_json::from_value::<Part>(json).unwrap(), part);
}

#[test]
fn content_text_defaults_and_as_text_excludes_annotations() {
    let plain = Content::text("plain");
    assert_eq!(
        plain.0,
        [Part::Text {
            text: "plain".to_owned(),
            citations: Vec::new(),
            transcript: None,
        }]
    );
    assert_eq!(
        serde_json::to_value(&plain).unwrap(),
        serde_json::json!([{"kind": "text", "text": "plain"}])
    );

    let annotated = Part::Text {
        text: "visible".to_owned(),
        citations: vec![Citation {
            span: None,
            cited_text: Some("cited".to_owned()),
            location: CitationLocation::DocumentChars {
                document_index: 0,
                document_title: None,
                file_id: None,
                start_char_index: 0,
                end_char_index: 5,
            },
            source: None,
        }],
        transcript: Some(TranscriptMeta {
            language: Some("zh".to_owned()),
            ..TranscriptMeta::default()
        }),
    };
    let audio = Part::Audio {
        source: MediaSource::Url {
            media_type: "audio/wav".to_owned(),
            url: "https://example.com/a.wav".to_owned(),
        },
        format: None,
        duration_millis: None,
        subtitles: Some(vec![TimedSpan {
            text: "subtitle text".to_owned(),
            start_millis: None,
            end_millis: None,
            text_start: None,
            text_end: None,
            words: None,
            additional_fields: std::collections::BTreeMap::new(),
        }]),
    };
    let content = Content::new([annotated, audio]);
    assert_eq!(content.as_text(), "visible");
    assert!(!content.as_text().contains("subtitle text"));
    assert_eq!(content.0[0].kind(), PartKind::Text);
    assert_eq!(content.0[1].kind(), PartKind::Audio);
}

#[test]
fn text_and_audio_parts_destructure_with_explicit_fields_or_rest() {
    let span = TimedSpan {
        text: "hi".to_owned(),
        start_millis: Some(0.0),
        end_millis: Some(10.0),
        text_start: Some(0),
        text_end: Some(2),
        words: None,
        additional_fields: std::collections::BTreeMap::new(),
    };
    let text_part = Part::Text {
        text: "hi".to_owned(),
        citations: vec![Citation {
            span: Some(TextRange { start: 0, end: 2 }),
            cited_text: None,
            location: CitationLocation::Unknown {
                wire_type: None,
                raw: serde_json::json!({"mystery": true}),
            },
            source: None,
        }],
        transcript: Some(TranscriptMeta {
            segments: Some(vec![span.clone()]),
            ..TranscriptMeta::default()
        }),
    };
    let Part::Text {
        text,
        citations,
        transcript,
    } = &text_part
    else {
        panic!("expected a text part");
    };
    assert_eq!(text, "hi");
    assert_eq!(citations.len(), 1);
    assert!(transcript.is_some());
    let Part::Text { text, .. } = &text_part else {
        panic!("expected a text part");
    };
    assert_eq!(text, "hi");

    let audio_part = Part::Audio {
        source: MediaSource::Url {
            media_type: "audio/wav".to_owned(),
            url: "https://example.com/a.wav".to_owned(),
        },
        format: Some("wav".to_owned()),
        duration_millis: Some(10),
        subtitles: Some(vec![span]),
    };
    let Part::Audio {
        source,
        format,
        duration_millis,
        subtitles,
    } = &audio_part
    else {
        panic!("expected an audio part");
    };
    assert_eq!(source.media_type(), "audio/wav");
    assert_eq!(format.as_deref(), Some("wav"));
    assert_eq!(*duration_millis, Some(10));
    assert_eq!(subtitles.as_ref().map(Vec::len), Some(1));
    let Part::Audio { subtitles, .. } = &audio_part else {
        panic!("expected an audio part");
    };
    assert_eq!(subtitles.as_ref().map(Vec::len), Some(1));
}
