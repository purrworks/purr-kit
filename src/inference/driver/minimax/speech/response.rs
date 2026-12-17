//! A T2A answer, assembled from the same parts whether it arrived whole or as frames.
//!
//! The payload is hexadecimal, not base64: the request asked for `output_format = hex`, and reading
//! that string as anything else would produce audio from the wrong decoder. A URL is returned only
//! when the request asked for `url`, and it is never fetched here.

use serde_json::{Map, Value};

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::minimax::error::{body_error, validate_envelope};
use crate::inference::driver::minimax::media;
use crate::inference::{
    Field, FinishReason, GenerateResponse, ModelRef, Outcome, Receipt, Usage, Warning, WorkKind,
};
use crate::message::{Content, MediaSource, Message, Part, Role};

use super::options::SpeechOutputFormat;

/// The parts one speech answer has accumulated.
#[derive(Debug)]
pub(crate) struct SpeechAnswer {
    /// Decoded audio bytes.
    pub(crate) bytes: Vec<u8>,
    /// A URL, used only when no bytes arrived.
    pub(crate) url: Option<String>,
    /// The container the wire named.
    pub(crate) format: Option<String>,
    /// How long the clip is, when the host reported it.
    pub(crate) duration_millis: Option<u64>,
    /// The non-streaming subtitle file, when the host returned one.
    pub(crate) subtitle_file: Option<String>,
    /// The host's additional audio information, kept whole.
    pub(crate) extra_info: Value,
    /// Sentence or word subtitles collected from a stream.
    pub(crate) subtitles: Vec<Value>,
}

/// Read one whole speech answer.
pub(crate) fn parse(
    body: &Value,
    requested: &ModelRef,
    request_id: Option<String>,
    format: Option<&str>,
    output_format: SpeechOutputFormat,
) -> Result<GenerateResponse> {
    validate_envelope(body, "body")?;
    if let Some(error) = body_error(body) {
        return Err(error);
    }
    let object = body.as_object().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "the speech answer is not an object").at("body")
    })?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "data" | "trace_id" | "extra_info" | "base_resp"
        ) {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("the speech answer carries a {key:?} field this driver does not read"),
            )
            .at("body"));
        }
    }
    let data = body["data"].as_object().ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "the speech answer carries no data object",
        )
        .at("data")
    })?;
    for key in data.keys() {
        if !matches!(key.as_str(), "audio" | "status" | "subtitle_file") {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("the speech data carries a {key:?} field this driver does not read"),
            )
            .at("data"));
        }
    }
    let status = data["status"].as_i64().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "the speech answer carries no status").at("data.status")
    })?;
    if status != 2 {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("a whole speech answer must be complete, and this one reports status {status}"),
        )
        .at("data.status"));
    }
    let extra_info = match body.get("extra_info") {
        None | Some(Value::Null) => Value::Null,
        Some(value) if value.is_object() => value.clone(),
        Some(_) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the speech answer's extra_info is not an object",
            )
            .at("extra_info"));
        }
    };
    let format = audio_format(&extra_info, format)?;
    let duration_millis = match extra_info
        .get("audio_length")
        .filter(|value| !value.is_null())
    {
        None => None,
        Some(value) => Some(value.as_u64().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "the speech answer's audio_length is not an integer",
            )
            .at("extra_info.audio_length")
        })?),
    };
    let audio = data["audio"].as_str().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "the speech answer carries no audio").at("data.audio")
    })?;
    let (bytes, url) = match output_format {
        SpeechOutputFormat::Url => (
            Vec::new(),
            Some(media::read_url(audio, "data.audio")?.to_owned()),
        ),
        SpeechOutputFormat::Hex => (media::decode_hex(audio, "data.audio")?, None),
    };
    if bytes.is_empty() && url.is_none() {
        return Err(Error::new(
            ErrorKind::Unusable,
            "the speech answer carries no usable audio",
        )
        .at("data.audio"));
    }
    let subtitle_file = match data.get("subtitle_file") {
        None | Some(Value::Null) => None,
        Some(Value::String(file)) if file.is_empty() => None,
        Some(Value::String(file)) => Some(media::read_url(file, "data.subtitle_file")?.to_owned()),
        Some(_) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the speech answer's subtitle_file is not a string",
            )
            .at("data.subtitle_file"));
        }
    };
    let trace_id = trace_id(body)?;
    assemble(
        SpeechAnswer {
            bytes,
            url,
            format: Some(format),
            duration_millis,
            subtitle_file,
            extra_info,
            subtitles: Vec::new(),
        },
        requested,
        request_id,
        trace_id,
    )
}

/// Build the one answer shape both paths share.
pub(crate) fn assemble(
    answer: SpeechAnswer,
    requested: &ModelRef,
    request_id: Option<String>,
    trace_id: Option<String>,
) -> Result<GenerateResponse> {
    let mut warnings = Vec::new();
    let format = answer.format.unwrap_or_else(|| "mp3".to_owned());
    let media_type = media::audio_media_type(&format, "output")?;
    let audio = if !answer.bytes.is_empty() {
        Part::Audio {
            source: MediaSource::Inline {
                media_type: media_type.to_owned(),
                bytes: answer.bytes,
            },
            format: Some(format),
            duration_millis: answer.duration_millis,
        }
    } else if let Some(url) = answer.url {
        warnings.push(Warning {
            field: Field::Output,
            code: "expiring_url".to_owned(),
            message: "the speech URL may expire; save the audio if the conversation needs it"
                .to_owned(),
        });
        Part::Audio {
            source: MediaSource::Url {
                media_type: media_type.to_owned(),
                url,
            },
            format: Some(format),
            duration_millis: answer.duration_millis,
        }
    } else {
        return Err(Error::new(
            ErrorKind::Unusable,
            "the speech answer carries neither audio bytes nor a URL",
        )
        .at("data.audio"));
    };
    let mut content = vec![audio];
    if let Some(file) = answer.subtitle_file {
        warnings.push(Warning {
            field: Field::Output,
            code: "expiring_url".to_owned(),
            message:
                "the subtitle file is a URL that may expire; save it if the conversation needs \
                      it"
                .to_owned(),
        });
        content.push(Part::File {
            source: MediaSource::Url {
                media_type: "application/json".to_owned(),
                url: file,
            },
            name: None,
        });
    }
    let measured = usage(&answer.extra_info)?;
    let mut native = Map::new();
    if !answer.subtitles.is_empty() {
        native.insert("subtitles".to_owned(), Value::Array(answer.subtitles));
    }
    if answer.extra_info.is_object()
        && answer
            .extra_info
            .as_object()
            .is_some_and(|object| !object.is_empty())
    {
        native.insert("extra_info".to_owned(), answer.extra_info);
    }
    if !native.is_empty() {
        content.push(Part::Data {
            media_type: Some("application/json".to_owned()),
            value: Value::Object(native),
        });
    }
    Ok(GenerateResponse {
        model: requested.clone(),
        message: Message {
            role: Role::Assistant,
            content: Content::new(content),
            metadata: None,
        },
        finish: FinishReason::Stop,
        outcome: Outcome {
            receipt: Receipt {
                request_id,
                response_id: trace_id,
            },
            usage: measured,
        },
        warnings,
    })
}

/// The container the answer reports, falling back to the one the request asked for.
pub(crate) fn audio_format(extra_info: &Value, requested: Option<&str>) -> Result<String> {
    let reported = match extra_info
        .get("audio_format")
        .filter(|value| !value.is_null())
    {
        None => None,
        Some(Value::String(format)) => Some(format.clone()),
        Some(_) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the speech answer's audio_format is not a string",
            )
            .at("extra_info.audio_format"));
        }
    };
    let format = reported
        .or_else(|| requested.map(str::to_owned))
        .unwrap_or_else(|| "mp3".to_owned());
    media::audio_media_type(&format, "extra_info.audio_format")?;
    Ok(format)
}

/// The trace id carried by one whole answer.
pub(crate) fn trace_id(body: &Value) -> Result<Option<String>> {
    match body.get("trace_id") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(trace)) if trace.is_empty() => Ok(None),
        Some(Value::String(trace)) => Ok(Some(trace.clone())),
        Some(_) => Err(Error::new(
            ErrorKind::Unusable,
            "the speech answer's trace_id is not a string",
        )
        .at("trace_id")),
    }
}

/// One subtitle entry, with the timestamp that identifies its segment.
///
/// `text_begin` is the key a streaming update replaces: the vendor sends the whole segment so far,
/// so treating each frame as new text would multiply the same sentence.
pub(crate) fn read_subtitle(value: &Value, at: &str) -> Result<(i64, Value)> {
    let object = value.as_object().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "a subtitle entry is not an object").at(at)
    })?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "text" | "text_begin" | "text_end" | "time_begin" | "time_end" | "timestamped_words"
        ) {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("a subtitle entry carries a {key:?} field this driver does not read"),
            )
            .at(at));
        }
    }
    if object.get("text").and_then(Value::as_str).is_none() {
        return Err(Error::new(ErrorKind::Unusable, "a subtitle entry carries no text").at(at));
    }
    let begin = object
        .get("text_begin")
        .and_then(Value::as_i64)
        .filter(|begin| *begin >= 0)
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "a subtitle entry carries no non-negative text_begin",
            )
            .at(at)
        })?;
    if let Some(value) = object.get("text_end").filter(|value| !value.is_null())
        && value.as_i64().is_none()
    {
        return Err(Error::new(
            ErrorKind::Unusable,
            "a subtitle entry's text_end is not an integer",
        )
        .at(at));
    }
    for key in ["time_begin", "time_end"] {
        if let Some(value) = object.get(key).filter(|value| !value.is_null())
            && value.as_f64().is_none()
        {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("a subtitle entry's {key} is not a number"),
            )
            .at(at));
        }
    }
    if let Some(words) = object
        .get("timestamped_words")
        .filter(|value| !value.is_null())
        && !words.is_array()
    {
        return Err(Error::new(
            ErrorKind::Unusable,
            "a subtitle entry's timestamped_words is not an array",
        )
        .at(at));
    }
    Ok((begin, value.clone()))
}

/// Speech usage: characters are the meter this surface bills.
pub(crate) fn usage(extra_info: &Value) -> Result<Usage> {
    let mut usage = Usage::default();
    if extra_info.is_null() {
        return Ok(usage);
    }
    let object = extra_info.as_object().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "extra_info is not an object").at("extra_info")
    })?;
    if let Some(value) = object
        .get("usage_characters")
        .filter(|value| !value.is_null())
    {
        let characters = value.as_u64().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "the speech answer's usage_characters is not an integer",
            )
            .at("extra_info.usage_characters")
        })?;
        usage.work.insert(WorkKind::InputCharacters, characters);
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
    use crate::message::Part;

    fn requested() -> ModelRef {
        ModelRef::new("minimax/speech-2.8-hd").unwrap()
    }

    fn parse_body(body: Value, output_format: SpeechOutputFormat) -> Result<GenerateResponse> {
        parse(
            &body,
            &requested(),
            Some("req-1".to_owned()),
            Some("mp3"),
            output_format,
        )
    }

    #[test]
    fn a_whole_hex_answer_is_inline_audio_with_its_duration_and_character_meter() {
        let body = json!({
            "data": {
                "audio": "000102",
                "subtitle_file": "https://example.com/subtitles.json",
                "status": 2
            },
            "extra_info": {
                "audio_length": 11124,
                "audio_sample_rate": 32000,
                "audio_size": 179926,
                "bitrate": 128000,
                "word_count": 163,
                "invisible_character_ratio": 0,
                "usage_characters": 163,
                "audio_format": "mp3",
                "audio_channel": 1
            },
            "trace_id": "t1",
            "base_resp": {"status_code": 0, "status_msg": "success"}
        });
        let answer = parse_body(body, SpeechOutputFormat::Hex).unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Inline { media_type, bytes },
                format: Some(format),
                duration_millis: Some(11124),
            } if media_type == "audio/mpeg" && bytes == &[0, 1, 2] && format == "mp3"
        ));
        assert!(matches!(
            &answer.message.content.0[1],
            Part::File {
                source: MediaSource::Url { media_type, .. },
                ..
            } if media_type == "application/json"
        ));
        assert!(matches!(
            &answer.message.content.0[2],
            Part::Data { value, .. }
                if value["extra_info"]["audio_sample_rate"] == 32000
                    && value["extra_info"]["usage_characters"] == 163
        ));
        assert_eq!(
            answer.outcome.usage.work.get(&WorkKind::InputCharacters),
            Some(&163)
        );
        assert_eq!(answer.outcome.receipt.request_id.as_deref(), Some("req-1"));
        assert_eq!(answer.outcome.receipt.response_id.as_deref(), Some("t1"));
        assert_eq!(answer.warnings.len(), 1);
        assert_eq!(answer.warnings[0].code, "expiring_url");
    }

    #[test]
    fn a_url_answer_is_a_url_part_and_is_never_decoded_as_hex() {
        let body = json!({
            "data": {"audio": "https://example.com/a.mp3", "status": 2},
            "extra_info": {"audio_format": "mp3", "audio_length": 10},
            "trace_id": "t2",
            "base_resp": {"status_code": 0, "status_msg": "success"}
        });
        let answer = parse_body(body, SpeechOutputFormat::Url).unwrap();
        assert!(matches!(
            answer.message.content.0[0],
            Part::Audio {
                source: MediaSource::Url { .. },
                ..
            }
        ));
        assert_eq!(answer.warnings[0].code, "expiring_url");
    }

    #[test]
    fn an_empty_odd_or_invalid_hex_payload_is_not_success() {
        for audio in ["", "0", "zz"] {
            let body = json!({
                "data": {"audio": audio, "status": 2},
                "base_resp": {"status_code": 0, "status_msg": "success"}
            });
            let error = parse_body(body, SpeechOutputFormat::Hex).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{audio:?}");
        }
    }

    #[test]
    fn a_nonzero_base_resp_is_an_error_even_when_the_status_is_two() {
        let body = json!({
            "data": {"audio": "00", "status": 2},
            "base_resp": {"status_code": 1002, "status_msg": "rate limit exceeded"},
            "trace_id": "t3"
        });
        let error = parse_body(body, SpeechOutputFormat::Hex).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Budget);
    }

    #[test]
    fn an_incomplete_status_or_a_stream_only_field_is_refused() {
        let synthesizing = json!({
            "data": {"audio": "00", "status": 1},
            "base_resp": {"status_code": 0, "status_msg": ""}
        });
        assert_eq!(
            parse_body(synthesizing, SpeechOutputFormat::Hex)
                .unwrap_err()
                .kind,
            ErrorKind::Unusable
        );

        let stream_only = json!({
            "data": {"audio": "00", "status": 2, "subtitle": {"text": "hi", "text_begin": 0}},
            "base_resp": {"status_code": 0, "status_msg": ""}
        });
        assert_eq!(
            parse_body(stream_only, SpeechOutputFormat::Hex)
                .unwrap_err()
                .kind,
            ErrorKind::Unusable
        );
    }

    #[test]
    fn a_subtitle_entry_needs_its_text_and_a_non_negative_segment_start() {
        let (begin, value) = read_subtitle(
            &json!({"text": "hello", "text_begin": 0, "timestamped_words": []}),
            "at",
        )
        .unwrap();
        assert_eq!(begin, 0);
        assert_eq!(value["text"], "hello");

        for value in [
            json!({"text": "hello"}),
            json!({"text_begin": 0}),
            json!({"text": "hello", "text_begin": -1}),
            json!({"text": "hello", "text_begin": 0, "extra": 1}),
        ] {
            assert_eq!(
                read_subtitle(&value, "at").unwrap_err().kind,
                ErrorKind::Unusable,
                "{value}"
            );
        }
    }

    #[test]
    fn a_non_integer_base_resp_status_is_unusable() {
        let body = json!({
            "data": {"audio": "0001", "status": 2},
            "base_resp": {"status_code": "0", "status_msg": "success"}
        });
        let error = parse(
            &body,
            &ModelRef::new("minimax/speech-2.8-hd").unwrap(),
            None,
            None,
            SpeechOutputFormat::Hex,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("body.base_resp.status_code"));
    }
}
