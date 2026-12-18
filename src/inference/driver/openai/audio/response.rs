//! What the two endpoints answer with.
//!
//! Two shapes that share nothing: speech answers the clip's own bytes — no JSON, no id, no model
//! name, no usage — and a transcription answers a small JSON object. Neither is a conversation, so
//! both are assembled into the one assistant turn a [`GenerateResponse`] carries, and neither
//! invents a fact the wire did not send.

use serde_json::{Map, Value};

use super::options::AudioResponseFormat;
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    FinishReason, GenerateResponse, ModelRef, Outcome, Receipt, Usage, WorkKind,
};
use crate::message::{Content, MediaSource, Message, Part, Role};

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
/// `json` and `verbose_json` differ only in whether the timestamps are there, so this reads the
/// prose and keeps the timestamps when they arrived rather than asking which shape was requested.
/// The body is consumed so the timestamp lists move into the part instead of being copied.
pub(crate) fn transcription(
    mut body: Value,
    requested: &ModelRef,
    request_id: Option<String>,
) -> Result<GenerateResponse> {
    let text = match body.get_mut("text").map(Value::take) {
        Some(Value::String(text)) => text,
        _ => {
            return Err(
                Error::new(ErrorKind::Unusable, "the transcript carries no text").at("text"),
            );
        }
    };
    let mut parts = vec![Part::Text { text }];
    let mut timestamps = Map::new();
    for key in ["segments", "words"] {
        let Some(slot) = body.get_mut(key) else {
            continue;
        };
        let value = slot.take();
        if value.is_null() {
            continue;
        }
        let Value::Array(entries) = value else {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("the transcript's {key} is not a list"),
            )
            .at(key));
        };
        // The timestamps are structure, and prose is the one thing they are not: one JSON part
        // keeps what the caller asked `verbose_json` for.
        timestamps.insert(key.to_owned(), Value::Array(entries));
    }
    if !timestamps.is_empty() {
        parts.push(Part::Data {
            media_type: Some("application/json".to_owned()),
            value: Value::Object(timestamps),
        });
    }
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
            usage: usage(&body["usage"])?,
        },
        warnings: Vec::new(),
    })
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
