//! Media as this wire spells it, in both directions.
//!
//! A conversation, image, embedding or speech request turns a [`MediaSource`] into the URL or data URI
//! the native item carries; an answer turns one back. The operations share the type table so a file
//! extension read on the way out is read the same way on the way in. Bytes are never fetched: an
//! inline payload is decoded, a URL is passed through, and downloading either one is the
//! application's decision.

use base64::Engine;
use serde_json::{Map, Value};

use crate::error::{Error, ErrorKind, Result};
use crate::message::MediaSource;

/// The media kinds a content item can name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MediaKind {
    Image,
    Audio,
    Video,
    File,
}

impl MediaKind {
    /// The key this kind uses in a content item.
    pub(crate) const fn wire_key(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::File => "file",
        }
    }

    /// The media type an answer's URL carries when nothing better is known.
    pub(crate) const fn default_media_type(self) -> &'static str {
        match self {
            Self::Image => "image/*",
            Self::Audio => "audio/*",
            Self::Video => "video/*",
            Self::File => "application/octet-stream",
        }
    }
}

/// One media value as an answer carried it.
#[derive(Debug)]
pub(crate) struct ReadMedia {
    /// Where it lives.
    pub(crate) source: MediaSource,
    /// The container the wire named, when it named one.
    pub(crate) format: Option<String>,
}

/// A request's media as the string this wire takes.
///
/// Inline bytes become a data URI because that is the only spelling of bytes this wire has; a URL is
/// passed through, and its media type is not appended, because the host reads the type from what it
/// fetches.
pub(crate) fn wire_string(source: &MediaSource) -> String {
    match source {
        MediaSource::Inline { media_type, bytes } => {
            let mut uri = String::with_capacity(
                "data:;base64,".len() + media_type.len() + bytes.len().div_ceil(3) * 4,
            );
            uri.push_str("data:");
            uri.push_str(media_type);
            uri.push_str(";base64,");
            base64::engine::general_purpose::STANDARD.encode_string(bytes, &mut uri);
            uri
        }
        MediaSource::Url { url, .. } => url.clone(),
    }
}

/// One answer's media value, read into a source.
///
/// A data URI's bytes are decoded, a URL is kept, and an object that carries both prefers the bytes:
/// the two describe the same media, and returning both would make one answer look like two.
pub(crate) fn read(value: &Value, kind: MediaKind, at: &str) -> Result<ReadMedia> {
    match value {
        Value::String(text) => from_string(text, kind, None, at),
        Value::Object(object) => from_object(object, kind, at),
        _ => Err(Error::new(
            ErrorKind::Unusable,
            format!("a {kind:?} content item is not a string or an object"),
        )
        .at(at)),
    }
}

/// A string form: a data URI or a URL.
fn from_string(text: &str, kind: MediaKind, format: Option<&str>, at: &str) -> Result<ReadMedia> {
    if let Some(rest) = text.strip_prefix("data:") {
        let (media_type, bytes) = decode_data_uri(rest, at)?;
        let format = format
            .map(str::to_owned)
            .or_else(|| format_of_media_type(&media_type));
        return Ok(ReadMedia {
            source: MediaSource::Inline { media_type, bytes },
            format,
        });
    }
    if text.is_empty() {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("a {kind:?} content item is empty"),
        )
        .at(at));
    }
    let media_type = infer_media_type(kind, text);
    let format = format
        .map(str::to_owned)
        .or_else(|| format_of_media_type(&media_type));
    Ok(ReadMedia {
        source: MediaSource::Url {
            media_type,
            url: text.to_owned(),
        },
        format,
    })
}

/// The object form: `{ "url": … }`, `{ "data": … }`, and the fields around them.
fn from_object(object: &Map<String, Value>, kind: MediaKind, at: &str) -> Result<ReadMedia> {
    // An object a caller could fill with a field nobody reads is a field that silently did nothing;
    // the four names below are the whole shape this driver knows.
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "url" | "data" | "b64_json" | "format" | "media_type"
        ) {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "a {kind:?} content item carries a {key:?} field this driver does not read"
                ),
            )
            .at(at));
        }
    }
    read_object(object, kind, at)
}

/// One object's media fields, with the caller having already checked its other keys.
///
/// The speech wire carries metadata beside its media fields and refuses unknown keys itself, so it
/// validates the whole object once and decodes these fields without copying a large payload into a
/// filtered object first.
pub(crate) fn read_object(
    object: &Map<String, Value>,
    kind: MediaKind,
    at: &str,
) -> Result<ReadMedia> {
    if let Some(Value::String(url)) = object.get("url")
        && url.is_empty()
    {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("a {kind:?} content item carries an empty URL"),
        )
        .at(at));
    }
    let format = object.get("format").and_then(Value::as_str);
    let encoded = object
        .get("data")
        .or_else(|| object.get("b64_json"))
        .and_then(Value::as_str);
    if let Some(data) = encoded {
        if data.is_empty() {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("a {kind:?} content item carries empty data"),
            )
            .at(at));
        }
        let (media_type, bytes) = if let Some(rest) = data.strip_prefix("data:") {
            decode_data_uri(rest, at)?
        } else {
            let media_type = object
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or_else(|| kind.default_media_type())
                .to_owned();
            (media_type, decode_base64(data, at)?)
        };
        let format = format
            .map(str::to_owned)
            .or_else(|| format_of_media_type(&media_type));
        return Ok(ReadMedia {
            source: MediaSource::Inline { media_type, bytes },
            format,
        });
    }
    if let Some(url) = object.get("url").and_then(Value::as_str) {
        let media_type = object
            .get("media_type")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| infer_media_type(kind, url));
        let format = format
            .map(str::to_owned)
            .or_else(|| format_of_media_type(&media_type));
        return Ok(ReadMedia {
            source: MediaSource::Url {
                media_type,
                url: url.to_owned(),
            },
            format,
        });
    }
    Err(Error::new(
        ErrorKind::Unusable,
        format!("a {kind:?} content item carries neither data nor a URL"),
    )
    .at(at))
}

/// A data URI's metadata and bytes.
fn decode_data_uri(rest: &str, at: &str) -> Result<(String, Vec<u8>)> {
    let (metadata, payload) = rest
        .split_once(',')
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "a data URI has no payload").at(at))?;
    let media_type = metadata.strip_suffix(";base64").ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "a data URI is not base64, and this wire carries bytes no other way",
        )
        .at(at)
    })?;
    if media_type.is_empty() {
        return Err(Error::new(ErrorKind::Unusable, "a data URI names no media type").at(at));
    }
    Ok((media_type.to_owned(), decode_base64(payload, at)?))
}

/// Bytes as base64, with the failure named where it happened.
pub(crate) fn decode_base64(payload: &str, at: &str) -> Result<Vec<u8>> {
    base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("media bytes are not base64: {error}"),
            )
            .at(at)
        })
}

/// A URL's media type, from the part of it a type is usually named in.
fn infer_media_type(kind: MediaKind, url: &str) -> String {
    let path = url
        .split(['?', '#'])
        .next()
        .unwrap_or(url)
        .rsplit('/')
        .next()
        .unwrap_or_default();
    let extension = path
        .rsplit_once('.')
        .map(|(_, extension)| extension.to_ascii_lowercase());
    match extension.as_deref() {
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("bmp") => "image/bmp",
        Some("mp3") => "audio/mpeg",
        Some("wav") => "audio/wav",
        Some("pcm") => "audio/pcm",
        Some("ogg") => "audio/ogg",
        Some("m4a") => "audio/mp4",
        Some("mp4") => "video/mp4",
        Some("mov") => "video/quicktime",
        Some("webm") => "video/webm",
        Some("pdf") => "application/pdf",
        Some("txt") => "text/plain",
        _ => return kind.default_media_type().to_owned(),
    }
    .to_owned()
}

/// The container name for a media type, when the two spellings differ.
fn format_of_media_type(media_type: &str) -> Option<String> {
    Some(
        match media_type {
            "audio/mpeg" | "audio/mp3" => "mp3",
            "audio/wav" | "audio/x-wav" => "wav",
            "audio/pcm" => "pcm",
            "audio/ogg" => "ogg",
            "audio/mp4" => "m4a",
            _ => return None,
        }
        .to_owned(),
    )
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use serde_json::json;

    use super::*;

    #[test]
    fn inline_bytes_travel_as_a_data_uri_and_a_url_travels_unchanged() {
        let inline = MediaSource::Inline {
            media_type: "image/png".to_owned(),
            bytes: vec![1, 2, 3],
        };
        assert_eq!(wire_string(&inline), "data:image/png;base64,AQID");

        let url = MediaSource::Url {
            media_type: "image/png".to_owned(),
            url: "https://example.com/a.png".to_owned(),
        };
        assert_eq!(wire_string(&url), "https://example.com/a.png");
    }

    #[test]
    fn an_inline_data_uri_keeps_its_padding_for_every_byte_remainder() {
        for (bytes, encoded) in [
            (Vec::new(), ""),
            (vec![0x66], "Zg=="),
            (vec![0x66, 0x6f], "Zm8="),
            (vec![0x66, 0x6f, 0x6f], "Zm9v"),
            (vec![0xfb, 0xff, 0xbf], "+/+/"),
        ] {
            let inline = MediaSource::Inline {
                media_type: "image/png".to_owned(),
                bytes,
            };
            assert_eq!(
                wire_string(&inline),
                format!("data:image/png;base64,{encoded}")
            );
        }
    }

    #[test]
    fn a_validated_object_decodes_its_media_fields_without_a_filtered_copy() {
        let value = json!({
            "data": "AQID",
            "format": "wav",
            "id": "audio-1",
            "words": [{"word": "hi"}],
        });
        let media =
            read_object(value.as_object().unwrap(), MediaKind::Audio, "output.audio").unwrap();
        assert_eq!(
            media.source,
            MediaSource::Inline {
                media_type: "audio/*".to_owned(),
                bytes: vec![1, 2, 3],
            }
        );
        assert_eq!(media.format.as_deref(), Some("wav"));
    }

    #[test]
    fn an_answer_data_uri_is_decoded_and_its_type_kept() {
        let media = read(&json!("data:image/png;base64,AQID"), MediaKind::Image, "at").unwrap();
        assert_eq!(
            media.source,
            MediaSource::Inline {
                media_type: "image/png".to_owned(),
                bytes: vec![1, 2, 3],
            }
        );
    }

    #[test]
    fn an_answer_url_keeps_its_url_and_infers_a_known_type() {
        let media = read(
            &json!("https://example.com/clip.mp3?token=1"),
            MediaKind::Audio,
            "at",
        )
        .unwrap();
        assert_eq!(
            media.source,
            MediaSource::Url {
                media_type: "audio/mpeg".to_owned(),
                url: "https://example.com/clip.mp3?token=1".to_owned(),
            }
        );
        assert_eq!(media.format.as_deref(), Some("mp3"));
    }

    #[test]
    fn an_audio_object_with_both_halves_prefers_the_bytes() {
        let media = read(
            &json!({"data": "AQID", "url": "https://example.com/a.wav", "format": "wav"}),
            MediaKind::Audio,
            "at",
        )
        .unwrap();
        assert!(
            matches!(media.source, MediaSource::Inline { ref media_type, ref bytes }
                if media_type == "audio/*" && bytes == &[1, 2, 3]),
            "{media:?}"
        );
        assert_eq!(media.format.as_deref(), Some("wav"));
    }

    #[test]
    fn an_object_with_an_empty_url_is_unusable_like_the_string_form() {
        for value in [
            json!({"url": ""}),
            json!({"data": "AQID", "url": ""}),
            json!({"b64_json": "AQID", "url": ""}),
        ] {
            let error = read(&value, MediaKind::Image, "output[0]").unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{value}");
            assert_eq!(error.field.as_deref(), Some("output[0]"));
        }
        let error = read(&json!(""), MediaKind::Image, "output[0]").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output[0]"));
    }

    #[test]
    fn an_object_field_this_driver_does_not_read_is_refused_rather_than_dropped() {
        let error = read(
            &json!({"url": "https://example.com/a.png", "alt": "a cat"}),
            MediaKind::Image,
            "output[0]",
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output[0]"));
        assert!(error.message.contains("alt"), "{error:?}");
    }

    #[test]
    fn invalid_base64_and_a_non_base64_data_uri_are_unusable() {
        for value in [
            json!("data:image/png;base64,not base64!"),
            json!("data:image/png,plain"),
            json!({"data": "not base64!"}),
        ] {
            let error = read(&value, MediaKind::Image, "at").unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{value}");
        }
    }

    #[test]
    fn a_video_returned_as_several_urls_is_refused_rather_than_truncated() {
        let error = read(
            &json!(["https://example.com/1.mp4", "https://example.com/2.mp4"]),
            MediaKind::Video,
            "at",
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
    }
}
