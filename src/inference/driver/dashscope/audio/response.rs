//! A speech answer, assembled from the same parts whether it arrived whole or as frames.
//!
//! Bytes win over a URL when both are present: the URL is another way to reach the same clip, not a
//! second clip. A URL alone is returned as a URL and warned about, because the signed link expires.

use serde_json::{Map, Value};

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::dashscope::media::{self, MediaKind};
use crate::inference::{
    Details, Field, FinishReason, GenerateResponse, InputTokenUsage, ModelRef, Outcome, Receipt,
    Usage, Warning, WorkKind,
};
use crate::message::{Content, MediaSource, Message, Part, Role};

/// The parts one speech answer has accumulated.
#[derive(Debug)]
pub(crate) struct AudioParts {
    /// Decoded audio bytes.
    pub(crate) bytes: Vec<u8>,
    /// The media type the bytes claim.
    pub(crate) media_type: Option<String>,
    /// The container the wire named.
    pub(crate) format: Option<String>,
    /// A URL, used only when no bytes arrived.
    pub(crate) url: Option<String>,
    /// The host's audio id.
    pub(crate) id: Option<String>,
    /// Word timestamps or other requested data.
    pub(crate) data: Vec<Value>,
    /// The usage object as it arrived; the last one replaces the previous.
    pub(crate) usage: Value,
}

impl AudioParts {
    /// Empty parts, with the usage object the caller has so far.
    pub(crate) fn new(usage: Value) -> Self {
        Self {
            bytes: Vec::new(),
            media_type: None,
            format: None,
            url: None,
            id: None,
            data: Vec::new(),
            usage,
        }
    }
}

/// One speech audio value, after the speech wire's own string rules are applied.
#[derive(Debug)]
pub(crate) enum SpeechAudio {
    /// No audio in this value, which is a valid no-op for an empty terminal payload.
    None,
    /// Decoded inline bytes.
    Inline {
        /// The media type the bytes claim.
        media_type: String,
        /// The bytes.
        bytes: Vec<u8>,
        /// The container, when the wire named one.
        format: Option<String>,
    },
    /// A URL the caller fetches.
    Url {
        /// Where it lives.
        url: String,
        /// The container, when the wire named one.
        format: Option<String>,
    },
}

/// Read a speech audio value.
///
/// The speech wire has one shape the generic media parser must not adopt: a bare string is base64
/// bytes, not a URL. A data URI and an HTTP URL still travel as themselves; an empty string or an
/// object with empty data is a zero-length no-op, which is how a terminal frame says "no more audio".
pub(crate) fn read_audio(
    value: &Value,
    default_format: Option<&str>,
    at: &str,
) -> Result<SpeechAudio> {
    match value {
        Value::String(text) if text.is_empty() => Ok(SpeechAudio::None),
        Value::String(text)
            if text.starts_with("data:")
                || text.starts_with("http://")
                || text.starts_with("https://")
                || text.starts_with("fileid://") =>
        {
            let media = media::read(value, MediaKind::Audio, at)?;
            Ok(match media.source {
                MediaSource::Inline { media_type, bytes } => SpeechAudio::Inline {
                    media_type,
                    bytes,
                    format: media.format,
                },
                MediaSource::Url { url, .. } => SpeechAudio::Url {
                    url,
                    format: media.format,
                },
            })
        }
        Value::String(text) => {
            let bytes = media::decode_base64(text, at)?;
            let format = default_format.map(str::to_owned);
            Ok(SpeechAudio::Inline {
                media_type: media_type_for_format(format.as_deref()).to_owned(),
                bytes,
                format,
            })
        }
        Value::Object(object) => {
            validate_audio_object(object, at)?;
            let data = object
                .get("data")
                .or_else(|| object.get("b64_json"))
                .and_then(Value::as_str);
            let url = object.get("url").and_then(Value::as_str);
            if data.is_some_and(str::is_empty) {
                if let Some(url) = url {
                    if url.is_empty() {
                        return Err(Error::new(
                            ErrorKind::Unusable,
                            "a speech audio value carries an empty URL",
                        )
                        .at(at));
                    }
                    return Ok(SpeechAudio::Url {
                        url: url.to_owned(),
                        format: object
                            .get("format")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                            .or_else(|| default_format.map(str::to_owned)),
                    });
                }
                return Ok(SpeechAudio::None);
            }
            if data.is_none() && url.is_none() {
                return Ok(SpeechAudio::None);
            }
            let media = media::read_object(object, MediaKind::Audio, at)?;
            Ok(match media.source {
                MediaSource::Inline { media_type, bytes } => SpeechAudio::Inline {
                    media_type,
                    bytes,
                    format: media.format.or_else(|| default_format.map(str::to_owned)),
                },
                MediaSource::Url { url, .. } => SpeechAudio::Url {
                    url,
                    format: media.format.or_else(|| default_format.map(str::to_owned)),
                },
            })
        }
        _ => Err(Error::new(
            ErrorKind::Unusable,
            "a speech audio value is not a string or an object",
        )
        .at(at)),
    }
}

/// Read one whole speech answer.
pub(crate) fn parse(
    body: &Value,
    vendor: &str,
    requested: &ModelRef,
    request_id: Option<String>,
    word_timestamps: bool,
) -> Result<GenerateResponse> {
    let (audio, at) = audio_value(body).ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "the speech answer carries no audio").at("output")
    })?;
    let speech = read_audio(audio, audio["format"].as_str(), &at)?;
    let mut parts = AudioParts::new(body["usage"].clone());
    parts.id = audio["id"]
        .as_str()
        .or_else(|| body["output"]["audio_id"].as_str())
        .map(str::to_owned);
    match speech {
        SpeechAudio::None => {}
        SpeechAudio::Inline {
            media_type,
            bytes,
            format,
        } => {
            parts.bytes = bytes;
            parts.media_type = Some(media_type);
            parts.format = format;
        }
        SpeechAudio::Url { url, format } => {
            parts.url = Some(url);
            parts.format = format;
        }
    }
    if parts.format.is_none() {
        parts.format = audio["format"].as_str().map(str::to_owned);
    }
    if word_timestamps {
        collect_words(audio, &mut parts.data);
        collect_words(&body["output"], &mut parts.data);
    }
    let request_id = body["request_id"]
        .as_str()
        .map(str::to_owned)
        .or(request_id);
    assemble(parts, vendor, requested, request_id, body["model"].as_str())
}

/// Build the one answer shape both paths share.
pub(crate) fn assemble(
    parts: AudioParts,
    vendor: &str,
    requested: &ModelRef,
    request_id: Option<String>,
    model_name: Option<&str>,
) -> Result<GenerateResponse> {
    let mut warnings = Vec::new();
    let audio = if !parts.bytes.is_empty() {
        let media_type = match parts.media_type.clone() {
            Some(media_type) if media_type != "audio/*" => media_type,
            _ => media_type_for_format(parts.format.as_deref()).to_owned(),
        };
        Part::Audio {
            source: MediaSource::Inline {
                media_type,
                bytes: parts.bytes,
            },
            format: parts.format,
            duration_millis: None,
            subtitles: None,
        }
    } else if let Some(url) = parts.url {
        warnings.push(Warning {
            field: Field::Output,
            code: "expiring_url".to_owned(),
            message: "the speech URL may expire; save the audio if the conversation needs it"
                .to_owned(),
        });
        Part::Audio {
            source: MediaSource::Url {
                media_type: media_type_for_format(parts.format.as_deref()).to_owned(),
                url,
            },
            format: parts.format,
            duration_millis: None,
            subtitles: None,
        }
    } else {
        return Err(Error::new(
            ErrorKind::Unusable,
            "the speech answer carries neither audio bytes nor a URL",
        )
        .at("output.audio"));
    };
    let mut content = vec![audio];
    if !parts.data.is_empty() {
        content.push(Part::Data {
            media_type: Some("application/json".to_owned()),
            value: Value::Array(parts.data),
        });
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
        finish: FinishReason::Stop,
        outcome: Outcome {
            receipt: Receipt {
                request_id,
                response_id: parts.id,
            },
            usage: usage(&parts.usage)?,
        },
        warnings,
    })
}

/// Reject an audio object field this driver does not read, before its media is decoded.
fn validate_audio_object(object: &Map<String, Value>, at: &str) -> Result<()> {
    for key in object.keys() {
        match key.as_str() {
            "url" | "data" | "b64_json" | "format" | "media_type" | "id" | "expires_at"
            | "words" | "word_timestamps" | "sample_rate" | "bit_rate" | "duration" => {}
            other => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("an audio object carries a {other:?} field this driver does not read"),
                )
                .at(at));
            }
        }
    }
    Ok(())
}

/// The audio object and where it was found.
fn audio_value(body: &Value) -> Option<(&Value, String)> {
    if body["output"]["audio"].is_object() || body["output"]["audio"].is_string() {
        return Some((&body["output"]["audio"], "output.audio".to_owned()));
    }
    let content = body["output"]["choices"][0]["message"]["content"].as_array()?;
    for (index, item) in content.iter().enumerate() {
        if item["audio"].is_object() || item["audio"].is_string() {
            return Some((
                &item["audio"],
                format!("output.choices[0].message.content[{index}].audio"),
            ));
        }
    }
    None
}

/// Collect word timestamps from one object, when it reports them.
fn collect_words(value: &Value, data: &mut Vec<Value>) {
    for key in ["words", "word_timestamps"] {
        if let Some(words) = value[key].as_array() {
            data.extend(words.iter().cloned());
        }
    }
}

/// Speech usage: characters are the meter this surface bills, tokens only when reported.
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
    let characters = count("characters")?.or(count("input_characters")?);
    let mut usage = Usage {
        input_tokens: count("input_tokens")?.unwrap_or(0),
        output_tokens: count("output_tokens")?.unwrap_or(0),
        input: InputTokenUsage::default(),
        details: Details::default(),
        ..Usage::default()
    };
    if let Some(characters) = characters {
        usage.work.insert(WorkKind::InputCharacters, characters);
    }
    if let Err(error) = usage.validate() {
        return Err(Error::new(ErrorKind::Unusable, error.message).at("usage"));
    }
    Ok(usage)
}

/// The media type for one audio container.
pub(crate) fn media_type_for_format(format: Option<&str>) -> &'static str {
    match format {
        Some("mp3") => "audio/mpeg",
        Some("wav") => "audio/wav",
        Some("pcm") => "audio/pcm",
        Some("opus") => "audio/ogg",
        _ => "audio/*",
    }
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
        ModelRef::new("dashscope/qwen-tts").unwrap()
    }

    #[test]
    fn inline_audio_becomes_a_part_with_its_id_and_character_meter() {
        let body = json!({
            "output": {"audio": {
                "data": "AQID",
                "format": "wav",
                "id": "audio-1",
                "words": [{"word": "hi", "start": 0, "end": 10}]
            }},
            "usage": {"characters": 2},
            "model": "qwen-tts-2026-01-01",
            "request_id": "req-1"
        });
        let answer = parse(&body, "dashscope", &requested(), None, true).unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { bytes, media_type },
                format: Some(format),
                ..
            } if bytes == &[1, 2, 3] && media_type == "audio/wav" && format == "wav"
        ));
        assert!(matches!(
            &answer.message.content.0[1],
            Part::Data { value, .. } if value.as_array().is_some_and(|words| words.len() == 1)
        ));
        assert_eq!(
            answer.outcome.receipt.response_id.as_deref(),
            Some("audio-1")
        );
        assert_eq!(answer.outcome.receipt.request_id.as_deref(), Some("req-1"));
        assert_eq!(
            answer.outcome.usage.work.get(&WorkKind::InputCharacters),
            Some(&2)
        );
        assert_eq!(answer.model.as_str(), "dashscope/qwen-tts-2026-01-01");
    }

    #[test]
    fn a_bare_base64_whole_audio_value_is_inline_bytes() {
        let body = json!({
            "output": {"audio": "AQID"},
            "usage": {"characters": 2}
        });
        let answer = parse(&body, "dashscope", &requested(), None, false).unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { bytes, .. },
                ..
            } if bytes == &[1, 2, 3]
        ));
        assert!(answer.warnings.is_empty());
    }

    #[test]
    fn a_url_is_a_part_with_an_expiry_warning_and_bytes_win_over_it() {
        let url_body = json!({
            "output": {"audio": {"url": "https://example.com/a.mp3", "format": "mp3"}},
            "usage": {"characters": 2}
        });
        let answer = parse(&url_body, "dashscope", &requested(), None, false).unwrap();
        assert!(matches!(
            answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Url { .. },
                ..
            }
        ));
        assert_eq!(answer.warnings.len(), 1);
        assert_eq!(answer.warnings[0].code, "expiring_url");

        let both = json!({
            "output": {"audio": {
                "data": "AQID",
                "url": "https://example.com/a.wav",
                "format": "wav"
            }},
            "usage": {"characters": 2}
        });
        let answer = parse(&both, "dashscope", &requested(), None, false).unwrap();
        assert!(matches!(
            answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { .. },
                ..
            }
        ));
        assert!(answer.warnings.is_empty());
    }

    #[test]
    fn an_empty_url_in_any_object_shape_is_unusable() {
        for audio in [
            json!({"url": ""}),
            json!({"data": "", "url": ""}),
            json!({"b64_json": "", "url": ""}),
            json!({"data": "AQID", "url": ""}),
        ] {
            let body = json!({"output": {"audio": audio}, "usage": {"characters": 2}});
            let error = parse(&body, "dashscope", &requested(), None, false).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{audio}");
            assert_eq!(error.field.as_deref(), Some("output.audio"));
        }
    }

    #[test]
    fn an_audio_object_field_this_driver_does_not_read_is_refused_rather_than_dropped() {
        let body = json!({
            "output": {"audio": {"data": "AQID", "format": "wav", "alt": "a cat"}},
            "usage": {"characters": 2}
        });
        let error = parse(&body, "dashscope", &requested(), None, false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output.audio"));
        assert!(error.message.contains("alt"), "{error:?}");
    }

    #[test]
    fn known_audio_metadata_stays_outside_the_decoded_media() {
        let body = json!({
            "output": {"audio": {
                "b64_json": "AQID",
                "format": "wav",
                "id": "audio-1",
                "expires_at": 1_700_000_000,
                "words": [{"word": "hi", "start": 0, "end": 10}],
                "sample_rate": 24_000,
                "bit_rate": 128_000,
                "duration": 1
            }},
            "usage": {"characters": 2}
        });
        let answer = parse(&body, "dashscope", &requested(), None, true).unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { bytes, media_type },
                format: Some(format),
                ..
            } if bytes == &[1, 2, 3] && media_type == "audio/wav" && format == "wav"
        ));
        assert!(matches!(
            &answer.message.content.0[1],
            Part::Data { value, .. } if value.as_array().is_some_and(|words| words.len() == 1)
        ));
        assert_eq!(
            answer.outcome.receipt.response_id.as_deref(),
            Some("audio-1")
        );
    }

    #[test]
    fn an_answer_without_audio_is_unusable() {
        let body = json!({"output": {}, "usage": {"characters": 2}});
        let error = parse(&body, "dashscope", &requested(), None, false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output"));
    }

    #[test]
    fn words_are_collected_only_when_they_were_requested() {
        let body = json!({
            "output": {"audio": {
                "data": "AQID",
                "format": "pcm",
                "words": [{"word": "hi", "start": 0, "end": 1}]
            }},
            "usage": {"characters": 2}
        });
        let answer = parse(&body, "dashscope", &requested(), None, false).unwrap();
        assert_eq!(answer.message.content.0.len(), 1);
    }
}
