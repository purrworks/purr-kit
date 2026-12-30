//! A short-audio transcription answer, shared by the whole and streamed paths.
//!
//! Prose is the transcript, and language, emotion and unmodeled annotations ride on its text part's
//! transcript rather than a second data part. The billed audio duration is a meter, not the clip's
//! measured length, and a duration that is not finite or does not fit a millisecond count is refused
//! rather than converted silently.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    Details, FinishReason, GenerateResponse, ModelRef, Outcome, Receipt, Usage, WorkKind,
};
use crate::message::{Content, Message, Part, Role, TranscriptMeta};

/// The fields one transcription has accumulated.
#[derive(Debug, Default)]
pub(crate) struct TranscriptionParts {
    /// The recognized text.
    pub(crate) text: String,
    /// Language, when reported.
    pub(crate) language: Option<String>,
    /// Emotion, when reported.
    pub(crate) emotion: Option<String>,
    /// Annotations, in arrival order.
    pub(crate) annotations: Vec<Value>,
    /// The usage object as it arrived; the last one replaces the previous.
    pub(crate) usage: Value,
    /// The output-level annotations array already read, so repeated streamed frames do not repeat it.
    output_annotations: Option<Value>,
}

/// Read one whole transcription answer.
pub(crate) fn parse(
    body: &Value,
    vendor: &str,
    requested: &ModelRef,
    request_id: Option<String>,
) -> Result<GenerateResponse> {
    let choices = body["output"]["choices"].as_array().ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "the transcription answer carries no choices",
        )
        .at("output.choices")
    })?;
    if choices.len() != 1 {
        return Err(Error::new(
            ErrorKind::Unusable,
            "a transcription answer carries one message",
        )
        .at("output.choices"));
    }
    let message = &choices[0]["message"];
    let mut parts = TranscriptionParts {
        usage: body["usage"].clone(),
        ..TranscriptionParts::default()
    };
    message_parts(message, &mut parts)?;
    output_parts(&body["output"], &mut parts)?;
    let finish = finish_reason(&choices[0]["finish_reason"])?;
    let request_id = body["request_id"]
        .as_str()
        .map(str::to_owned)
        .or(request_id);
    assemble(
        parts,
        finish,
        vendor,
        requested,
        request_id,
        body["model"].as_str(),
    )
}

/// Build the one answer shape both paths share.
pub(crate) fn assemble(
    parts: TranscriptionParts,
    finish: FinishReason,
    vendor: &str,
    requested: &ModelRef,
    request_id: Option<String>,
    model_name: Option<&str>,
) -> Result<GenerateResponse> {
    let TranscriptionParts {
        text,
        language,
        emotion,
        annotations,
        usage: usage_value,
        output_annotations: _,
    } = parts;
    let transcript = if language.is_some() || emotion.is_some() || !annotations.is_empty() {
        Some(TranscriptMeta {
            language,
            emotion,
            segments: None,
            words: None,
            additional_annotations: annotations,
            additional_fields: BTreeMap::new(),
        })
    } else {
        None
    };
    let mut content = Vec::new();
    if !text.is_empty() || transcript.is_some() {
        content.push(Part::Text {
            text,
            citations: Vec::new(),
            transcript,
        });
    }
    if content.is_empty() {
        return Err(Error::new(
            ErrorKind::Unusable,
            "the transcription carries neither text nor annotations",
        )
        .at("output.choices[0].message"));
    }
    let model = match model_name {
        Some(name) if !name.is_empty() => {
            crate::inference::driver::model::answering_model(vendor, name).map_err(|_| {
                Error::new(
                    ErrorKind::Unusable,
                    "the answering model name is not one this crate can carry",
                )
                .at("model")
            })?
        }
        _ => requested.clone(),
    };
    Ok(GenerateResponse {
        model,
        message: Message {
            role: Role::Assistant,
            content: Content::new(content),
            metadata: None,
        },
        finish,
        outcome: Outcome {
            receipt: Receipt {
                request_id,
                response_id: None,
            },
            usage: usage(&usage_value)?,
        },
        warnings: Vec::new(),
    })
}

/// Append one message's transcript and annotations.
pub(crate) fn message_parts(message: &Value, parts: &mut TranscriptionParts) -> Result<()> {
    match message.get("content") {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) if !text.is_empty() => parts.text.push_str(text),
        Some(Value::String(_)) => {}
        Some(Value::Array(items)) => {
            for (index, item) in items.iter().enumerate() {
                let at = format!("output.choices[0].message.content[{index}]");
                let object = item.as_object().ok_or_else(|| {
                    Error::new(ErrorKind::Unusable, "a transcript item is not an object").at(&at)
                })?;
                if let Some(text) = object.get("text") {
                    let text = text.as_str().ok_or_else(|| {
                        Error::new(ErrorKind::Unusable, "a transcript text is not a string").at(&at)
                    })?;
                    parts.text.push_str(text);
                }
                if let Some(annotations) = object.get("annotations") {
                    push_annotations(annotations, parts, &at)?;
                }
                for (key, target) in [
                    ("language", &mut parts.language),
                    ("emotion", &mut parts.emotion),
                ] {
                    if let Some(value) = object.get(key) {
                        *target = Some(
                            value
                                .as_str()
                                .ok_or_else(|| {
                                    Error::new(
                                        ErrorKind::Unusable,
                                        format!("a transcript item's {key} is not a string"),
                                    )
                                    .at(&at)
                                })?
                                .to_owned(),
                        );
                    }
                }
                for key in object.keys() {
                    if !matches!(
                        key.as_str(),
                        "text" | "annotations" | "language" | "emotion"
                    ) {
                        return Err(Error::new(
                            ErrorKind::Unusable,
                            format!("a transcript item carries a {key:?} field this driver does not read"),
                        )
                        .at(&at));
                    }
                }
            }
        }
        Some(_) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a transcript's content is not a string or an array",
            )
            .at("output.choices[0].message.content"));
        }
    }
    if let Some(annotations) = message.get("annotations") {
        push_annotations(annotations, parts, "output.choices[0].message.annotations")?;
    }
    if let Some(language) = message.get("language") {
        parts.language = Some(
            language
                .as_str()
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        "the transcript's language is not a string",
                    )
                    .at("output.choices[0].message.language")
                })?
                .to_owned(),
        );
    }
    if let Some(emotion) = message.get("emotion") {
        parts.emotion = Some(
            emotion
                .as_str()
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        "the transcript's emotion is not a string",
                    )
                    .at("output.choices[0].message.emotion")
                })?
                .to_owned(),
        );
    }
    Ok(())
}

/// Read the language, emotion and annotations an answer's `output` object carries.
///
/// The whole answer and each streamed frame share this; a frame may repeat the same annotations
/// array, so only entries past the prefix already accepted are added.
pub(crate) fn output_parts(output: &Value, parts: &mut TranscriptionParts) -> Result<()> {
    if let Some(language) = output.get("language") {
        let language = language.as_str().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "the transcript's language is not a string",
            )
            .at("output.language")
        })?;
        if parts.language.is_none() {
            parts.language = Some(language.to_owned());
        }
    }
    if let Some(emotion) = output.get("emotion") {
        let emotion = emotion.as_str().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "the transcript's emotion is not a string",
            )
            .at("output.emotion")
        })?;
        if parts.emotion.is_none() {
            parts.emotion = Some(emotion.to_owned());
        }
    }
    if let Some(value) = output.get("annotations") {
        let annotations = value.as_array().ok_or_else(|| {
            Error::new(ErrorKind::Unusable, "annotations are not an array").at("output.annotations")
        })?;
        let start = parts
            .output_annotations
            .as_ref()
            .and_then(Value::as_array)
            .map_or(0, |previous| {
                previous
                    .iter()
                    .zip(annotations)
                    .take_while(|(previous, current)| previous == current)
                    .count()
            });
        for (index, annotation) in annotations.iter().enumerate().skip(start) {
            push_annotation(annotation, parts, &format!("output.annotations[{index}]"))?;
        }
        parts.output_annotations = Some(value.clone());
    }
    Ok(())
}

/// One annotations array: audio-info is modeled, and every other entry is kept in arrival order.
pub(crate) fn push_annotations(
    value: &Value,
    parts: &mut TranscriptionParts,
    at: &str,
) -> Result<()> {
    let annotations = value
        .as_array()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "annotations are not an array").at(at))?;
    for (index, annotation) in annotations.iter().enumerate() {
        push_annotation(annotation, parts, &format!("{at}[{index}]"))?;
    }
    Ok(())
}

/// One annotation: audio-info is modeled, and any other object is kept in arrival order.
fn push_annotation(annotation: &Value, parts: &mut TranscriptionParts, at: &str) -> Result<()> {
    if !annotation.is_object() {
        return Err(Error::new(ErrorKind::Unusable, "an annotation is not an object").at(at));
    }
    if annotation["type"].as_str() == Some("audio_info") {
        if parts.language.is_none()
            && let Some(language) = annotation["language"].as_str()
        {
            parts.language = Some(language.to_owned());
        }
        if parts.emotion.is_none()
            && let Some(emotion) = annotation["emotion"].as_str()
        {
            parts.emotion = Some(emotion.to_owned());
        }
        return Ok(());
    }
    parts.annotations.push(annotation.clone());
    Ok(())
}

/// Why the transcript stopped.
pub(crate) fn finish_reason(value: &Value) -> Result<FinishReason> {
    match value.as_str() {
        None | Some("stop") => Ok(FinishReason::Stop),
        Some("length") => Ok(FinishReason::Length),
        Some("content_filter") => Ok(FinishReason::ContentFilter),
        Some(other) => Err(Error::new(
            ErrorKind::Unusable,
            format!("the transcription stopped for a reason this crate cannot carry: {other:?}"),
        )
        .at("output.choices[0].finish_reason")),
    }
}

/// Transcription usage: tokens where reported and the billed audio duration as a meter.
pub(crate) fn usage(value: &Value) -> Result<Usage> {
    if value.is_null() {
        return Ok(Usage::default());
    }
    let object = value
        .as_object()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "usage is not an object").at("usage"))?;
    let count = |key: &str| -> Result<Option<u64>> {
        match object.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value.as_u64().map(Some).ok_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    format!("the usage object's {key} is not an integer"),
                )
                .at("usage")
            }),
        }
    };
    let mut usage = Usage {
        input_tokens: count("input_tokens")?
            .or(count("prompt_tokens")?)
            .or(count("total_tokens")?)
            .unwrap_or(0),
        output_tokens: count("output_tokens")?.unwrap_or(0),
        details: Details::default(),
        ..Usage::default()
    };
    let duration = |value: &Value, at: &str| -> Result<Option<f64>> {
        match value.get("seconds") {
            None | Some(Value::Null) => Ok(None),
            Some(seconds) => seconds.as_f64().map(Some).ok_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    format!("the usage object's {at}.seconds is not a number"),
                )
                .at("usage")
            }),
        }
    };
    let seconds = duration(value, "usage")?
        .or(duration(
            &value["output_tokens_details"],
            "output_tokens_details",
        )?)
        .or(duration(
            &value["prompt_tokens_details"],
            "prompt_tokens_details",
        )?);
    if let Some(seconds) = seconds {
        if !seconds.is_finite() || seconds < 0.0 || seconds * 1_000.0 > u64::MAX as f64 {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the billed audio duration is not a non-negative millisecond count",
            )
            .at("usage"));
        }
        let millis = (seconds * 1_000.0).round() as u64;
        usage.work.insert(WorkKind::AudioDurationMillis, millis);
    }
    if let Err(error) = usage.validate() {
        return Err(Error::new(ErrorKind::Unusable, error.message).at("usage"));
    }
    Ok(usage)
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use serde_json::json;

    use super::*;

    fn requested() -> ModelRef {
        ModelRef::new("dashscope/qwen3-asr-flash").unwrap()
    }

    fn parse_body(body: Value) -> Result<GenerateResponse> {
        parse(&body, "dashscope", &requested(), Some("req-1".to_owned()))
    }

    fn only_text(answer: &GenerateResponse) -> (&str, Option<&TranscriptMeta>) {
        assert!(
            !answer
                .message
                .content
                .0
                .iter()
                .any(|part| matches!(part, Part::Data { .. })),
            "transcription metadata no longer becomes a data sidecar"
        );
        assert_eq!(answer.message.content.0.len(), 1);
        match &answer.message.content.0[0] {
            Part::Text {
                text, transcript, ..
            } => (text, transcript.as_ref()),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn text_language_emotion_and_audio_info_become_one_text_part_and_meters() {
        let body = json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "annotations": [{
                        "language": "en",
                        "type": "audio_info",
                        "emotion": "neutral"
                    }],
                    "content": [{"text": "hello "}, {"text": "world"}]
                }
            }]},
            "usage": {"input_tokens": 4, "output_tokens": 2, "seconds": 1.25},
            "model": "qwen3-asr-flash-2026-01-01",
            "request_id": "body-1"
        });
        let answer = parse_body(body).unwrap();
        assert_eq!(answer.message.content.as_text(), "hello world");
        let (text, transcript) = only_text(&answer);
        assert_eq!(text, "hello world");
        let transcript = transcript.unwrap();
        assert_eq!(transcript.language.as_deref(), Some("en"));
        assert_eq!(transcript.emotion.as_deref(), Some("neutral"));
        assert!(
            transcript.additional_annotations.is_empty(),
            "audio_info is modeled and is never repeated"
        );
        assert!(transcript.segments.is_none());
        assert!(transcript.words.is_none());
        assert!(transcript.additional_fields.is_empty());
        assert_eq!(
            answer
                .outcome
                .usage
                .work
                .get(&WorkKind::AudioDurationMillis),
            Some(&1_250)
        );
        assert_eq!(answer.outcome.usage.input_tokens, 4);
        assert_eq!(answer.outcome.usage.output_tokens, 2);
        assert_eq!(
            answer.model.as_str(),
            "dashscope/qwen3-asr-flash-2026-01-01"
        );
    }

    #[test]
    fn annotations_inside_a_content_item_are_kept_and_unknown_fields_are_refused() {
        let body = json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {"content": [{
                    "text": "hello",
                    "annotations": [{
                        "type": "audio_info",
                        "language": "en",
                        "emotion": "happy"
                    }]
                }]}
            }]},
            "usage": {"seconds": 0.5}
        });
        let answer = parse_body(body).unwrap();
        let (text, transcript) = only_text(&answer);
        assert_eq!(text, "hello");
        let transcript = transcript.unwrap();
        assert_eq!(transcript.language.as_deref(), Some("en"));
        assert_eq!(transcript.emotion.as_deref(), Some("happy"));
        assert!(transcript.additional_annotations.is_empty());

        let unknown = json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {"content": [{"text": "hello", "confidence": 0.9}]}
            }]},
            "usage": {"seconds": 0.5}
        });
        let error = parse_body(unknown).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(
            error.field.as_deref(),
            Some("output.choices[0].message.content[0]")
        );
    }

    #[test]
    fn audio_info_is_never_repeated_and_unmodeled_annotations_keep_arrival_order() {
        let body = json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": [{"text": "hi"}],
                    "language": "zh",
                    "emotion": "calm",
                    "annotations": [
                        {"type": "audio_info", "language": "en", "emotion": "neutral"},
                        {"type": "prosody", "value": 1},
                        {"note": "missing type"},
                        {"type": "audio_info", "language": "ja", "emotion": "sad"},
                        {"type": "prosody", "value": 2}
                    ]
                }
            }]},
            "usage": {"seconds": 1.0}
        });
        let answer = parse_body(body).unwrap();
        let (text, transcript) = only_text(&answer);
        assert_eq!(text, "hi");
        let transcript = transcript.unwrap();
        assert_eq!(
            transcript.language.as_deref(),
            Some("zh"),
            "the message's language outranks audio_info"
        );
        assert_eq!(transcript.emotion.as_deref(), Some("calm"));
        assert_eq!(
            transcript.additional_annotations,
            vec![
                json!({"type": "prosody", "value": 1}),
                json!({"note": "missing type"}),
                json!({"type": "prosody", "value": 2}),
            ],
            "only non-audio_info annotations are kept, in arrival order"
        );
    }

    #[test]
    fn text_without_metadata_leaves_transcript_absent() {
        for body in [
            json!({
                "output": {"choices": [{
                    "finish_reason": "stop",
                    "message": {"content": "hi"}
                }]},
                "usage": {"seconds": 0.5}
            }),
            json!({
                "output": {"choices": [{
                    "finish_reason": "stop",
                    "message": {"content": [{"text": "hi"}]}
                }]},
                "usage": {"seconds": 0.5}
            }),
        ] {
            let answer = parse_body(body).unwrap();
            let (text, transcript) = only_text(&answer);
            assert_eq!(text, "hi");
            assert!(transcript.is_none(), "prose alone reports no transcript");
        }
    }

    #[test]
    fn metadata_without_text_still_lands_on_an_empty_text_host() {
        let annotation_only = json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {"annotations": [{"type": "prosody", "value": 1}]}
            }]},
            "usage": {"seconds": 0.5}
        });
        let answer = parse_body(annotation_only).unwrap();
        let (text, transcript) = only_text(&answer);
        assert_eq!(text, "");
        let transcript = transcript.unwrap();
        assert_eq!(
            transcript.additional_annotations,
            vec![json!({"type": "prosody", "value": 1})]
        );

        let language_only = json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {"content": "", "language": "en"}
            }]},
            "usage": {"seconds": 0.5}
        });
        let answer = parse_body(language_only).unwrap();
        let (text, transcript) = only_text(&answer);
        assert_eq!(text, "");
        assert_eq!(transcript.unwrap().language.as_deref(), Some("en"));

        let output_language_only = json!({
            "output": {
                "language": "zh",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": ""}
                }]
            },
            "usage": {"seconds": 0.5}
        });
        let answer = parse_body(output_language_only).unwrap();
        let (text, transcript) = only_text(&answer);
        assert_eq!(text, "");
        assert_eq!(transcript.unwrap().language.as_deref(), Some("zh"));

        let audio_info_emotion_only = json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": [{"text": ""}],
                    "annotations": [{"type": "audio_info", "emotion": "sad"}]
                }
            }]},
            "usage": {"seconds": 0.5}
        });
        let answer = parse_body(audio_info_emotion_only).unwrap();
        let (text, transcript) = only_text(&answer);
        assert_eq!(text, "");
        let transcript = transcript.unwrap();
        assert_eq!(transcript.emotion.as_deref(), Some("sad"));
        assert!(transcript.additional_annotations.is_empty());
    }

    #[test]
    fn a_non_object_or_non_array_annotation_is_refused_at_its_field() {
        for (annotations, field) in [
            (
                json!(["not an object"]),
                "output.choices[0].message.annotations[0]",
            ),
            (
                json!({"not": "an array"}),
                "output.choices[0].message.annotations",
            ),
        ] {
            let body = json!({
                "output": {"choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": [{"text": "hi"}],
                        "annotations": annotations
                    }
                }]},
                "usage": {"seconds": 0.5}
            });
            let error = parse_body(body).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable);
            assert_eq!(error.field.as_deref(), Some(field));
        }
    }

    #[test]
    fn a_non_finite_or_negative_duration_is_refused() {
        for value in [json!(-1.0), json!("NaN")] {
            let body = json!({
                "output": {"choices": [{
                    "finish_reason": "stop",
                    "message": {"content": [{"text": "hello"}]}
                }]},
                "usage": {"seconds": value}
            });
            let error = parse_body(body).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable);
            assert_eq!(error.field.as_deref(), Some("usage"));
        }
    }

    #[test]
    fn detail_second_shapes_are_tolerated() {
        for usage in [
            json!({"output_tokens_details": {"seconds": 0.75}}),
            json!({"prompt_tokens_details": {"seconds": 0.75}}),
        ] {
            let body = json!({
                "output": {"choices": [{
                    "finish_reason": "stop",
                    "message": {"content": [{"text": "hello"}]}
                }]},
                "usage": usage
            });
            let answer = parse_body(body).unwrap();
            assert_eq!(
                answer
                    .outcome
                    .usage
                    .work
                    .get(&WorkKind::AudioDurationMillis),
                Some(&750)
            );
        }
    }

    #[test]
    fn a_non_string_output_language_or_emotion_is_unusable_at_its_coordinate() {
        for (key, value) in [("language", json!(5)), ("emotion", json!([]))] {
            let mut output = json!({
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": [{"text": "hi"}]}
                }]
            });
            output[key] = value;
            let error = parse_body(json!({
                "output": output,
                "usage": {"seconds": 0.5}
            }))
            .unwrap_err();
            let expected = format!("output.{key}");
            assert_eq!(error.kind, ErrorKind::Unusable);
            assert_eq!(error.field.as_deref(), Some(expected.as_str()));
        }
    }

    #[test]
    fn an_empty_transcript_with_no_metadata_is_unusable() {
        for message in [
            json!({"content": ""}),
            json!({}),
            json!({"content": "", "annotations": []}),
        ] {
            let body = json!({
                "output": {"choices": [{
                    "finish_reason": "stop",
                    "message": message
                }]},
                "usage": {"seconds": 1.0}
            });
            let error = parse_body(body).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable);
            assert_eq!(error.field.as_deref(), Some("output.choices[0].message"));
        }
    }
}
