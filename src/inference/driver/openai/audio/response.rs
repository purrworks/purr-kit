//! What the two endpoints answer with.
//!
//! Two shapes that share nothing: speech answers the clip's own bytes — no JSON, no id, no model
//! name, no usage — and a transcription answers a small JSON object. Neither is a conversation, so
//! both are assembled into the one assistant turn a [`GenerateResponse`] carries, and neither
//! invents a fact the wire did not send.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use super::options::AudioResponseFormat;
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    FinishReason, GenerateResponse, ModelRef, Outcome, Receipt, Usage, WorkKind,
};
use crate::message::{Content, MediaSource, Message, Part, Role, TimedSpan, TranscriptMeta};

/// Read a synthesized clip.
///
/// The body is the audio itself, so everything a JSON answer would have said is taken from what was
/// asked for or measured here: the answering model is the one the call named, and the meter is the
/// character count of the text that was sent, because this endpoint reports none. The buffer is
/// taken whole so the clip moves into the part instead of being copied.
pub(crate) fn speech(
    bytes: Vec<u8>,
    format: AudioResponseFormat,
    requested: &ModelRef,
    request_id: Option<String>,
    prompt: &str,
) -> Result<GenerateResponse> {
    if bytes.is_empty() {
        // A 200 with no payload is not a silent clip; it is an answer this driver cannot read.
        return Err(
            Error::new(ErrorKind::Unusable, "the speech answer carries no audio").at("body"),
        );
    }
    let mut usage = Usage::default();
    // Counted here rather than reported, which is exactly what `InputCharacters` is for: characters,
    // not bytes, because that is what the price is per.
    usage.work.insert(
        WorkKind::InputCharacters,
        u64::try_from(prompt.chars().count()).unwrap_or(u64::MAX),
    );
    Ok(GenerateResponse {
        model: requested.clone(),
        message: Message {
            role: Role::Assistant,
            content: Content::new([Part::Audio {
                source: MediaSource::Inline {
                    media_type: format.media_type().to_owned(),
                    bytes,
                },
                format: Some(format.wire().to_owned()),
                // A WAV header carries a length and an MP3 needs a decoder; a duration this crate
                // did not measure is not a duration it writes down.
                duration_millis: None,
                subtitles: None,
            }]),
            metadata: None,
        },
        finish: FinishReason::Stop,
        outcome: Outcome {
            receipt: Receipt {
                request_id,
                // This wire names no response object, so there is no id to report.
                response_id: None,
            },
            usage,
        },
        warnings: Vec::new(),
    })
}

/// Read a transcript.
///
/// `json` and `verbose_json` differ only in whether the metadata is reported, so this reads the
/// prose and keeps the language, timestamps and unconsumed provider fields when they arrived rather
/// than asking which shape was requested. All of it travels on the one text part's `transcript`, so
/// nothing is split into a second data part. A body carrying only prose and usage leaves
/// `transcript` absent.
pub(crate) fn transcription(
    body: Value,
    requested: &ModelRef,
    request_id: Option<String>,
) -> Result<GenerateResponse> {
    let Value::Object(mut fields) = body else {
        return Err(Error::new(ErrorKind::Unusable, "the transcript carries no text").at("text"));
    };
    let text = match fields.remove("text") {
        Some(Value::String(text)) => text,
        _ => {
            return Err(
                Error::new(ErrorKind::Unusable, "the transcript carries no text").at("text"),
            );
        }
    };
    // `usage` is consumed into the outcome rather than the transcript's extra fields.
    let usage_value = fields.remove("usage").unwrap_or(Value::Null);
    let transcript = transcript_meta(&mut fields)?;
    let parts = vec![Part::Text {
        text,
        citations: Vec::new(),
        transcript,
    }];
    Ok(GenerateResponse {
        model: requested.clone(),
        message: Message {
            role: Role::Assistant,
            content: Content::new(parts),
            metadata: None,
        },
        finish: FinishReason::Stop,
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

/// Read the transcript metadata, taking every consumed key out of the top-level object.
fn transcript_meta(fields: &mut Map<String, Value>) -> Result<Option<TranscriptMeta>> {
    let language = match fields.remove("language") {
        None | Some(Value::Null) => None,
        Some(Value::String(language)) => Some(language),
        Some(_) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the transcript's language is not a string",
            )
            .at("language"));
        }
    };
    let segments = spans(fields.remove("segments"), "segments", "text")?;
    let words = spans(fields.remove("words"), "words", "word")?;
    // Whatever is left was reported by the wire and is not modeled above, including `task`,
    // `duration` and any key a future provider version adds.
    let additional_fields: BTreeMap<String, Value> = std::mem::take(fields).into_iter().collect();
    let transcript = TranscriptMeta {
        language,
        emotion: None,
        segments,
        words,
        additional_annotations: Vec::new(),
        additional_fields,
    };
    let reported = transcript.language.is_some()
        || transcript.segments.is_some()
        || transcript.words.is_some()
        || !transcript.additional_fields.is_empty();
    Ok(reported.then_some(transcript))
}

/// Read one `segments` or `words` list, returning `None` when the field was not reported.
fn spans(value: Option<Value>, list: &str, text_key: &str) -> Result<Option<Vec<TimedSpan>>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(entries)) => entries
            .into_iter()
            .enumerate()
            .map(|(index, entry)| {
                let at = format!("{list}[{index}]");
                let Value::Object(mut object) = entry else {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        format!("a transcript {list} entry is not an object"),
                    )
                    .at(at));
                };
                let text = match object.remove(text_key) {
                    Some(Value::String(text)) => text,
                    _ => {
                        return Err(Error::new(
                            ErrorKind::Unusable,
                            format!("the transcript {list} entry's {text_key} is not a string"),
                        )
                        .at(format!("{at}.{text_key}")));
                    }
                };
                let start = seconds_to_millis(object.remove("start"), &format!("{at}.start"))?;
                let end = seconds_to_millis(object.remove("end"), &format!("{at}.end"))?;
                if let (Some(start), Some(end)) = (start, end)
                    && start > end
                {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        format!("the transcript {list} entry's start is after its end"),
                    )
                    .at(format!("{at}.end")));
                }
                Ok(TimedSpan {
                    text,
                    start_millis: start,
                    end_millis: end,
                    // OpenAI reports no character offsets and a word carries no nested timing.
                    text_start: None,
                    text_end: None,
                    words: None,
                    additional_fields: object.into_iter().collect(),
                })
            })
            .collect::<Result<Vec<_>>>()
            .map(Some),
        Some(_) => Err(Error::new(
            ErrorKind::Unusable,
            format!("the transcript's {list} is not a list"),
        )
        .at(list)),
    }
}

/// Convert a reported seconds timestamp to milliseconds without rounding.
fn seconds_to_millis(value: Option<Value>, at: &str) -> Result<Option<f64>> {
    let seconds = match value {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Number(number)) => number.as_f64().ok_or_else(|| {
            Error::new(ErrorKind::Unusable, "the timestamp is not a number").at(at)
        })?,
        Some(_) => {
            return Err(Error::new(ErrorKind::Unusable, "the timestamp is not a number").at(at));
        }
    };
    let millis = seconds * 1_000.0;
    if !millis.is_finite() || millis < 0.0 {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("a timestamp of {seconds} seconds is not a non-negative length"),
        )
        .at(at));
    }
    Ok(Some(millis))
}

/// What a transcription spent, in whichever of the two shapes the endpoint reports.
///
/// A missing usage is not a zero one: an endpoint that reported nothing leaves the answer
/// unreported rather than free. A usage this driver cannot read is refused instead of being
/// dropped, because a dropped account reads as a call that cost nothing.
///
/// The duration shape is what the provider *billed*, not how long the recording is: a 0.3s clip
/// comes back as one second. `AudioDurationMillis` is documented that way for exactly this reason,
/// so the number is never restated as the audio's own length.
fn usage(value: &Value) -> Result<Usage> {
    if value.is_null() {
        return Ok(Usage::default());
    }
    match value["type"].as_str() {
        Some("tokens") => {
            let count = |key: &str| -> Result<u64> {
                value[key].as_u64().ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        format!("the usage object has no {key}"),
                    )
                    .at("usage")
                })
            };
            Ok(Usage {
                input_tokens: count("input_tokens")?,
                output_tokens: count("output_tokens")?,
                ..Usage::default()
            })
        }
        Some("duration") => {
            let seconds = value["seconds"].as_f64().ok_or_else(|| {
                Error::new(ErrorKind::Unusable, "the usage object has no seconds").at("usage")
            })?;
            let millis = seconds * 1_000.0;
            if !millis.is_finite() || millis < 0.0 || millis > u64::MAX as f64 {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("a recording of {seconds} seconds is not a length"),
                )
                .at("usage"));
            }
            let mut usage = Usage::default();
            usage
                .work
                .insert(WorkKind::AudioDurationMillis, millis.round() as u64);
            Ok(usage)
        }
        other => Err(Error::new(
            ErrorKind::Unusable,
            format!("the usage is not a shape this driver reads: {other:?}"),
        )
        .at("usage")),
    }
}
