//! Media as this vendor's media surface spells it, in both directions.
//!
//! Three encodings share this file because confusing them is the failure this driver must not have:
//! an image reference is an `http(s)` URL or a `data:image/...;base64,` URI, an image answer is a
//! URL or base64 in a named field, and a speech payload is hex. A bare string is therefore read by
//! the field that carried it, never sniffed for a prefix.
//!
//! Nothing here fetches a URL. Bytes are decoded from the answer, a URL is passed through, and
//! downloading either one is the application's decision.

use base64::Engine;

use crate::error::{Error, ErrorKind, Result};
use crate::message::MediaSource;

/// A reference image as the edit endpoint takes it.
pub(crate) fn wire_image(source: &MediaSource, at: &str) -> Result<String> {
    match source {
        MediaSource::Inline { media_type, bytes } => {
            if bytes.is_empty() {
                return Err(Error::invalid("a reference image cannot be empty").at(at));
            }
            if !media_type.starts_with("image/") || media_type.len() == "image/".len() {
                return Err(
                    Error::invalid(format!("{media_type:?} is not an image media type")).at(at),
                );
            }
            Ok(format!(
                "data:{media_type};base64,{}",
                base64::engine::general_purpose::STANDARD.encode(bytes)
            ))
        }
        MediaSource::Url { url, .. } => {
            if url.starts_with("https://") || url.starts_with("http://") {
                Ok(url.clone())
            } else {
                Err(Error::invalid(
                    "a reference image is a public http(s) URL or inline bytes; mm_file:// belongs \
                     to the Files API",
                )
                .at(at))
            }
        }
    }
}

/// One URL an answer returned, checked as a URL rather than mistaken for bytes.
pub(crate) fn read_url<'a>(url: &'a str, at: &str) -> Result<&'a str> {
    if url.is_empty() {
        return Err(Error::new(ErrorKind::Unusable, "the answer's URL is empty").at(at));
    }
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("{url:?} is not an http(s) URL"),
        )
        .at(at));
    }
    Ok(url)
}

/// Bytes as base64, with the failure named where it happened.
pub(crate) fn decode_base64(payload: &str, at: &str) -> Result<Vec<u8>> {
    base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("the answer's image bytes are not base64: {error}"),
            )
            .at(at)
        })
}

/// MiniMax's speech payload: two hexadecimal characters per byte.
///
/// An empty payload decodes to no bytes, which is a chunk that carries no audio rather than evidence
/// of an error; whether that is usable is the caller's question, and the answer assembly refuses a
/// final answer with no audio at all.
pub(crate) fn decode_hex(payload: &str, at: &str) -> Result<Vec<u8>> {
    if !payload.len().is_multiple_of(2) {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!(
                "the speech payload has an odd number of hexadecimal characters ({})",
                payload.len()
            ),
        )
        .at(at));
    }
    let bytes = payload.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let high = hex_digit(pair[0]);
        let low = hex_digit(pair[1]);
        match (high, low) {
            (Some(high), Some(low)) => decoded.push(high << 4 | low),
            _ => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "the speech payload is not hexadecimal",
                )
                .at(at));
            }
        }
    }
    Ok(decoded)
}

fn hex_digit(character: u8) -> Option<u8> {
    match character {
        b'0'..=b'9' => Some(character - b'0'),
        b'a'..=b'f' => Some(character - b'a' + 10),
        b'A'..=b'F' => Some(character - b'A' + 10),
        _ => None,
    }
}

/// The media type one image output format is.
pub(crate) fn image_media_type(format: Option<&str>, at: &str) -> Result<&'static str> {
    match format {
        None | Some("jpeg" | "jpg") => Ok("image/jpeg"),
        Some("png") => Ok("image/png"),
        Some("webp") => Ok("image/webp"),
        Some(other) => Err(Error::new(
            ErrorKind::Unusable,
            format!("the image answer names an output format this driver does not read: {other:?}"),
        )
        .at(at)),
    }
}

/// The media type one speech container is.
pub(crate) fn audio_media_type(format: &str, at: &str) -> Result<&'static str> {
    match format {
        "mp3" => Ok("audio/mpeg"),
        "wav" => Ok("audio/wav"),
        "pcm" => Ok("audio/pcm"),
        "flac" => Ok("audio/flac"),
        "opus" => Ok("audio/ogg"),
        "pcmu_raw" => Ok("audio/basic"),
        "pcmu_wav" => Ok("audio/wav"),
        other => Err(Error::new(
            ErrorKind::Unusable,
            format!("the speech answer names a format this driver does not read: {other:?}"),
        )
        .at(at)),
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[test]
    fn inline_image_bytes_travel_as_the_data_uri_the_edit_endpoint_takes() {
        let source = MediaSource::Inline {
            media_type: "image/png".to_owned(),
            bytes: vec![1, 2, 3],
        };
        assert_eq!(
            wire_image(&source, "at").unwrap(),
            "data:image/png;base64,AQID"
        );
    }

    #[test]
    fn a_reference_image_is_a_url_or_bytes_and_nothing_else() {
        let url = MediaSource::Url {
            media_type: "image/png".to_owned(),
            url: "https://example.com/a.png".to_owned(),
        };
        assert_eq!(wire_image(&url, "at").unwrap(), "https://example.com/a.png");

        for source in [
            MediaSource::Url {
                media_type: "image/png".to_owned(),
                url: "mm_file://file-1".to_owned(),
            },
            MediaSource::Url {
                media_type: "image/png".to_owned(),
                url: String::new(),
            },
            MediaSource::Inline {
                media_type: "image/png".to_owned(),
                bytes: Vec::new(),
            },
            MediaSource::Inline {
                media_type: "audio/mpeg".to_owned(),
                bytes: vec![1],
            },
        ] {
            let error = wire_image(&source, "at").unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid, "{source:?}");
        }
    }

    #[test]
    fn hex_is_two_characters_per_byte_in_either_case() {
        assert_eq!(decode_hex("", "at").unwrap(), Vec::<u8>::new());
        assert_eq!(decode_hex("00ff10", "at").unwrap(), vec![0, 255, 16]);
        assert_eq!(decode_hex("aBcD", "at").unwrap(), vec![0xab, 0xcd]);
    }

    #[test]
    fn an_odd_length_or_non_hex_payload_is_unusable() {
        for payload in ["abc", "gg", "0x10", "12 34"] {
            let error = decode_hex(payload, "data.audio").unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{payload:?}");
            assert_eq!(error.field.as_deref(), Some("data.audio"));
        }
    }

    #[test]
    fn image_and_audio_formats_have_named_media_types() {
        assert_eq!(image_media_type(None, "at").unwrap(), "image/jpeg");
        assert_eq!(image_media_type(Some("png"), "at").unwrap(), "image/png");
        assert_eq!(image_media_type(Some("webp"), "at").unwrap(), "image/webp");
        assert_eq!(audio_media_type("mp3", "at").unwrap(), "audio/mpeg");
        assert_eq!(audio_media_type("flac", "at").unwrap(), "audio/flac");
        assert_eq!(audio_media_type("opus", "at").unwrap(), "audio/ogg");
    }

    #[test]
    fn an_unknown_format_is_refused_rather_than_written_as_octets() {
        assert_eq!(
            image_media_type(Some("avif"), "at").unwrap_err().kind,
            ErrorKind::Unusable
        );
        assert_eq!(
            audio_media_type("midi", "at").unwrap_err().kind,
            ErrorKind::Unusable
        );
    }

    #[test]
    fn a_url_answer_must_be_http_and_an_empty_one_is_not_absent() {
        assert_eq!(
            read_url("https://example.com/a", "at").unwrap(),
            "https://example.com/a"
        );
        for url in ["", "data:image/png;base64,AQID", "AQID"] {
            let error = read_url(url, "at").unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unusable, "{url:?}");
        }
    }

    #[test]
    fn invalid_base64_names_the_field_it_came_from() {
        let error = decode_base64("not base64!", "data[0].b64_json").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("data[0].b64_json"));
    }
}
