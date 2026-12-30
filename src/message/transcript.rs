use serde::{Deserialize, Serialize};

/// A timestamped text span, optionally carrying character offsets and nested word timings.
///
/// `additional_fields` holds only provider keys not consumed by the typed fields, keyed by the
/// original wire key; consumed keys are never repeated there.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimedSpan {
    /// The span text.
    pub text: String,
    /// The start time in milliseconds; unreported is `None`, a reported zero is `Some(0.0)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_millis: Option<f64>,
    /// The end time in milliseconds; unreported is `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_millis: Option<f64>,
    /// The inclusive start character offset; kept raw with no encoding assumption.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_start: Option<u64>,
    /// The exclusive end character offset; an intermediate streaming entry may omit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_end: Option<u64>,
    /// Nested word timings; `None` is unreported and `Some(vec![])` is an explicit empty list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<TimedSpan>>,
    /// Unmodeled provider fields on this span, keyed by the original wire key.
    ///
    /// Keys consumed by the typed fields are never repeated here.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub additional_fields: std::collections::BTreeMap<String, serde_json::Value>,
}

/// Metadata attached to a transcript.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TranscriptMeta {
    /// The detected language; `None` when unreported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// The detected emotion; `None` when unreported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emotion: Option<String>,
    /// Segment-level timed spans; `None` is unreported and `Some(vec![])` is an explicit empty
    /// list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segments: Option<Vec<TimedSpan>>,
    /// Word-level timed spans; `None` is unreported and `Some(vec![])` is an explicit empty list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<TimedSpan>>,
    /// Unmodeled provider annotation objects, kept whole and in arrival order.
    ///
    /// DashScope's modeled `audio_info` annotation is consumed into [`Self::language`] and
    /// [`Self::emotion`] and never repeated here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub additional_annotations: Vec<serde_json::Value>,
    /// Unmodeled provider fields on the transcript, keyed by the original wire key.
    ///
    /// Keys consumed by the typed fields are never repeated here.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub additional_fields: std::collections::BTreeMap<String, serde_json::Value>,
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[test]
    fn a_timed_span_distinguishes_an_unreported_time_from_zero() {
        let unreported = TimedSpan {
            text: "hi".to_owned(),
            start_millis: None,
            end_millis: None,
            text_start: None,
            text_end: None,
            words: None,
            additional_fields: std::collections::BTreeMap::new(),
        };
        let zero = TimedSpan {
            start_millis: Some(0.0),
            end_millis: Some(0.0),
            ..unreported.clone()
        };
        assert_ne!(unreported, zero);

        let json = serde_json::to_value(&unreported).unwrap();
        assert_eq!(json, serde_json::json!({"text": "hi"}));
        let zero_json = serde_json::to_value(&zero).unwrap();
        assert_eq!(
            zero_json,
            serde_json::json!({"text": "hi", "start_millis": 0.0, "end_millis": 0.0})
        );
        assert_eq!(
            serde_json::from_value::<TimedSpan>(zero_json).unwrap(),
            zero
        );
    }

    #[test]
    fn a_timed_span_keeps_a_text_start_without_an_end() {
        let span = TimedSpan {
            text: "partial".to_owned(),
            start_millis: None,
            end_millis: None,
            text_start: Some(0),
            text_end: None,
            words: None,
            additional_fields: std::collections::BTreeMap::new(),
        };
        let json = serde_json::to_value(&span).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"text": "partial", "text_start": 0})
        );
        assert_eq!(
            serde_json::from_value::<TimedSpan>(json).unwrap(),
            span,
            "an omitted start is kept, not replaced with a synthetic range"
        );
    }

    #[test]
    fn timed_span_words_distinguish_none_from_an_explicit_empty_list_and_nest() {
        let base = TimedSpan {
            text: "a sentence".to_owned(),
            start_millis: None,
            end_millis: None,
            text_start: None,
            text_end: None,
            words: None,
            additional_fields: std::collections::BTreeMap::new(),
        };
        let empty = TimedSpan {
            words: Some(Vec::new()),
            ..base.clone()
        };
        let word = TimedSpan {
            text: "a".to_owned(),
            start_millis: Some(0.0),
            end_millis: Some(100.0),
            text_start: Some(0),
            text_end: Some(1),
            words: None,
            additional_fields: std::collections::BTreeMap::new(),
        };
        let nested = TimedSpan {
            words: Some(vec![word]),
            ..base.clone()
        };

        assert_ne!(base, empty);
        for span in [&base, &empty, &nested] {
            let json = serde_json::to_string(span).unwrap();
            let back: TimedSpan = serde_json::from_str(&json).unwrap();
            assert_eq!(&back, span);
        }
        let empty_json = serde_json::to_value(&empty).unwrap();
        assert_eq!(
            empty_json,
            serde_json::json!({"text": "a sentence", "words": []})
        );
        let nested_json = serde_json::to_value(&nested).unwrap();
        assert_eq!(nested_json["words"][0]["text"], "a");
    }

    #[test]
    fn timed_span_additional_fields_round_trip_and_omit_when_empty() {
        let plain = TimedSpan {
            text: "hi".to_owned(),
            start_millis: None,
            end_millis: None,
            text_start: None,
            text_end: None,
            words: None,
            additional_fields: std::collections::BTreeMap::new(),
        };
        assert_eq!(
            serde_json::to_value(&plain).unwrap(),
            serde_json::json!({"text": "hi"})
        );

        let fields = TimedSpan {
            additional_fields: std::collections::BTreeMap::from([
                ("id".to_owned(), serde_json::json!(7)),
                ("tokens".to_owned(), serde_json::json!([1, 2])),
            ]),
            ..plain
        };
        let json = serde_json::to_value(&fields).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"text": "hi", "additional_fields": {"id": 7, "tokens": [1, 2]}})
        );
        assert_eq!(serde_json::from_value::<TimedSpan>(json).unwrap(), fields);
    }

    #[test]
    fn transcript_meta_distinguishes_absent_lists_from_explicit_empty_lists() {
        let absent = TranscriptMeta::default();
        let empty = TranscriptMeta {
            segments: Some(Vec::new()),
            words: Some(Vec::new()),
            ..TranscriptMeta::default()
        };
        assert_ne!(absent, empty);
        assert_eq!(
            serde_json::to_value(&absent).unwrap(),
            serde_json::json!({})
        );

        let empty_json = serde_json::to_value(&empty).unwrap();
        assert_eq!(empty_json, serde_json::json!({"segments": [], "words": []}));
        assert_eq!(
            serde_json::from_value::<TranscriptMeta>(empty_json).unwrap(),
            empty
        );
    }

    #[test]
    fn transcript_meta_keeps_additional_annotations_in_order() {
        let meta = TranscriptMeta {
            additional_annotations: vec![
                serde_json::json!({"type": "second", "n": 2}),
                serde_json::json!({"type": "first", "n": 1}),
                serde_json::json!({"type": "second", "n": 2}),
            ],
            ..TranscriptMeta::default()
        };
        let json = serde_json::to_value(&meta).unwrap();
        assert_eq!(
            json["additional_annotations"],
            serde_json::json!([
                {"type": "second", "n": 2},
                {"type": "first", "n": 1},
                {"type": "second", "n": 2}
            ])
        );
        assert_eq!(
            serde_json::from_value::<TranscriptMeta>(json).unwrap(),
            meta
        );
    }

    #[test]
    fn transcript_meta_additional_fields_round_trip_and_omit_when_empty() {
        let meta = TranscriptMeta {
            language: Some("en".to_owned()),
            additional_fields: std::collections::BTreeMap::from([
                ("duration".to_owned(), serde_json::json!(1.5)),
                ("task".to_owned(), serde_json::json!("transcribe")),
            ]),
            ..TranscriptMeta::default()
        };
        let json = serde_json::to_value(&meta).unwrap();
        assert_eq!(
            json,
            serde_json::json!({
                "language": "en",
                "additional_fields": {"duration": 1.5, "task": "transcribe"}
            })
        );
        assert_eq!(
            serde_json::from_value::<TranscriptMeta>(json).unwrap(),
            meta
        );

        let plain = TranscriptMeta {
            language: Some("en".to_owned()),
            ..TranscriptMeta::default()
        };
        assert!(
            !serde_json::to_value(&plain)
                .unwrap()
                .to_string()
                .contains("additional")
        );
    }
}
