use super::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Where a payload lives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "at", rename_all = "snake_case")]
pub enum MediaSource {
    /// The bytes themselves.
    Inline {
        /// The media type the bytes claim to be.
        media_type: String,
        /// The payload, encoded as padded RFC 4648 base64 on the wire.
        ///
        /// A JSON array of byte values costs three or four characters per byte, and the core has no
        /// base64 dependency, so this one field carries its own small codec.
        #[serde(
            serialize_with = "serialize_inline_bytes",
            deserialize_with = "deserialize_inline_bytes"
        )]
        bytes: Vec<u8>,
    },
    /// A URL the consumer fetches.
    Url {
        /// The media type to assume for the payload.
        ///
        /// Required because a consumer decides what to do with the URL before fetching it; a wire
        /// that names no type for a link uses `application/octet-stream`, the statement that these
        /// are bytes and nothing more specific is known.
        media_type: String,
        /// Where it lives.
        url: String,
    },
}

impl MediaSource {
    /// The declared media type.
    #[must_use]
    pub fn media_type(&self) -> &str {
        match self {
            Self::Inline { media_type, .. } | Self::Url { media_type, .. } => media_type,
        }
    }
}

struct Base64<'a>(&'a [u8]);

impl std::fmt::Display for Base64<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for chunk in self.0.chunks(3) {
            let second = chunk.get(1).copied().map_or(0, u32::from);
            let third = chunk.get(2).copied().map_or(0, u32::from);
            let packed = (u32::from(chunk[0]) << 16) | (second << 8) | third;
            let mut block = [b'='; 4];
            for (index, slot) in block.iter_mut().enumerate() {
                if index <= chunk.len() {
                    let shift = 18 - index * 6;
                    *slot = BASE64_ALPHABET[((packed >> shift) & 0x3f) as usize];
                }
            }
            let encoded = std::str::from_utf8(&block).map_err(|_| std::fmt::Error)?;
            formatter.write_str(encoded)?;
        }
        Ok(())
    }
}

fn serialize_inline_bytes<S>(bytes: &[u8], serializer: S) -> std::result::Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serializer.collect_str(&Base64(bytes))
}

struct Base64Error {
    offset: usize,
    reason: &'static str,
}

fn decode_symbol(byte: u8, offset: usize) -> std::result::Result<u32, Base64Error> {
    if byte == b'=' {
        return Err(Base64Error {
            offset,
            reason: "padding must be at the end of the input",
        });
    }
    let index = match byte {
        b'A'..=b'Z' => byte - b'A',
        b'a'..=b'z' => byte - b'a' + 26,
        b'0'..=b'9' => byte - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => {
            return Err(Base64Error {
                offset,
                reason: "invalid base64 character",
            });
        }
    };
    Ok(u32::from(index))
}

fn decode_base64(encoded: &str) -> std::result::Result<Vec<u8>, Base64Error> {
    let bytes = encoded.as_bytes();
    let (blocks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(Base64Error {
            offset: bytes.len(),
            reason: "base64 length is not a multiple of four",
        });
    }
    let mut decoded = Vec::with_capacity(bytes.len() / 4 * 3);
    for (block_index, block) in blocks.iter().enumerate() {
        let base = block_index * 4;
        let first = decode_symbol(block[0], base)?;
        let second = decode_symbol(block[1], base + 1)?;
        if block_index + 1 < blocks.len() {
            let third = decode_symbol(block[2], base + 2)?;
            let fourth = decode_symbol(block[3], base + 3)?;
            decoded.push(((first << 2) | (second >> 4)) as u8);
            decoded.push((((second & 0x0f) << 4) | (third >> 2)) as u8);
            decoded.push((((third & 0x03) << 6) | fourth) as u8);
            continue;
        }
        match (block[2], block[3]) {
            (b'=', b'=') => {
                if second & 0x0f != 0 {
                    return Err(Base64Error {
                        offset: base + 1,
                        reason: "base64 trailing bits are not zero",
                    });
                }
                decoded.push(((first << 2) | (second >> 4)) as u8);
            }
            (b'=', _) => {
                return Err(Base64Error {
                    offset: base + 2,
                    reason: "padding must be at the end of the input",
                });
            }
            (_, b'=') => {
                let third = decode_symbol(block[2], base + 2)?;
                if third & 0x03 != 0 {
                    return Err(Base64Error {
                        offset: base + 2,
                        reason: "base64 trailing bits are not zero",
                    });
                }
                decoded.push(((first << 2) | (second >> 4)) as u8);
                decoded.push((((second & 0x0f) << 4) | (third >> 2)) as u8);
            }
            (_, _) => {
                let third = decode_symbol(block[2], base + 2)?;
                let fourth = decode_symbol(block[3], base + 3)?;
                decoded.push(((first << 2) | (second >> 4)) as u8);
                decoded.push((((second & 0x0f) << 4) | (third >> 2)) as u8);
                decoded.push((((third & 0x03) << 6) | fourth) as u8);
            }
        }
    }
    Ok(decoded)
}

fn deserialize_inline_bytes<'de, D>(deserializer: D) -> std::result::Result<Vec<u8>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BytesVisitor;

    impl<'de> serde::de::Visitor<'de> for BytesVisitor {
        type Value = Vec<u8>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a base64 string for MediaSource::Inline.bytes")
        }

        fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            decode_base64(value).map_err(|error| {
                <E as serde::de::Error>::custom(format!(
                    "MediaSource::Inline.bytes at byte {}: {}",
                    error.offset, error.reason
                ))
            })
        }
    }

    deserializer.deserialize_str(BytesVisitor)
}

/// One piece of a message.
///
/// Tagged by `kind` so a reader that ignores the vocabulary, a JSON logger or a program in another
/// language, still round-trips a payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Part {
    /// Prose.
    Text {
        /// The text.
        text: String,
        /// Sources the text cites, in provider order; empty when none are reported.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        citations: Vec<Citation>,
        /// Transcription metadata; carried by transcribed text, `None` for ordinary prose.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transcript: Option<TranscriptMeta>,
    },
    /// An image, inline or by URL.
    Image {
        /// Where it lives.
        source: MediaSource,
    },
    /// Audio.
    Audio {
        /// Where it lives.
        source: MediaSource,
        /// Container format, when the provider names one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        format: Option<String>,
        /// Duration, when known.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_millis: Option<u64>,
        /// Inline subtitles; `None` when not provided, `Some(vec![])` for an explicit empty list.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        subtitles: Option<Vec<TimedSpan>>,
    },
    /// Video.
    Video {
        /// Where it lives.
        source: MediaSource,
    },
    /// A file that is not media.
    File {
        /// Where it lives.
        source: MediaSource,
        /// The name to show a human.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// Structured data: a JSON object a tool returned.
    Data {
        /// The media type, `application/json` when the value is an object.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        media_type: Option<String>,
        /// The value.
        value: serde_json::Value,
    },
    /// A call the model wants made. It is not the result of one: the caller records the call and
    /// dispatches it, then sends the result back in a later request.
    ToolCall {
        /// The call.
        call: ToolCall,
    },
    /// A tool's answer.
    ToolResult {
        /// The result, including its `is_error` flag.
        result: ToolResult,
    },
    /// The model's own reasoning trace.
    ///
    /// A part rather than a marker inside the text, because a caller may want to
    /// store or hide it without parsing. `signature` and `id` are what a
    /// provider expects to be replayed verbatim.
    Reasoning {
        /// The trace.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        text: String,
        /// The provider's signature, for verbatim replay.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
        /// The provider's id for this block.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Which provider produced it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
    },
}

impl Part {
    /// Which kind this is, without the payload.
    #[must_use]
    pub fn kind(&self) -> PartKind {
        match self {
            Self::Text { .. } => PartKind::Text,
            Self::Image { .. } => PartKind::Image,
            Self::Audio { .. } => PartKind::Audio,
            Self::Video { .. } => PartKind::Video,
            Self::File { .. } => PartKind::File,
            Self::Data { .. } => PartKind::Data,
            Self::ToolCall { .. } => PartKind::ToolCall,
            Self::ToolResult { .. } => PartKind::ToolResult,
            Self::Reasoning { .. } => PartKind::Reasoning,
        }
    }
}

/// The part vocabulary, without payloads.
///
/// One enumeration so tables that map kinds to behaviour can be pinned against
/// it: a new kind cannot be added without deciding what it means everywhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartKind {
    /// Prose.
    Text,
    /// An image.
    Image,
    /// Audio.
    Audio,
    /// Video.
    Video,
    /// A non-media file.
    File,
    /// Structured data.
    Data,
    /// A call the model wants made.
    ToolCall,
    /// A tool's answer.
    ToolResult,
    /// A reasoning trace.
    Reasoning,
}

impl PartKind {
    /// Every kind, in declaration order.
    ///
    /// The derived [`Ord`] is declaration order too, which is what a `BTreeMap` keyed by this type
    /// serializes in. That order is an implementation detail, not a wire contract: reordering the
    /// variants changes the bytes of a serialized map without changing what it says. A caller that
    /// hashes or signs serialized output should sort the keys itself.
    #[must_use]
    pub fn all() -> &'static [Self] {
        &[
            Self::Text,
            Self::Image,
            Self::Audio,
            Self::Video,
            Self::File,
            Self::Data,
            Self::ToolCall,
            Self::ToolResult,
            Self::Reasoning,
        ]
    }
}
