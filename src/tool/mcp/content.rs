//! A `tools/call` result, as this crate's [`Content`].
//!
//! The protocol has five block kinds and this crate has nine part kinds, so the mapping is a choice
//! per block and each one is written here with the reason it went the way it did. What is not a choice
//! is coverage: every block becomes a part or the call fails. A block this adapter skipped would read
//! to a model as a tool that returned nothing, and "nothing" is an answer — one the server did not
//! give.
//!
//! Only a `ResourceContents::BlobResourceContents` is classified by media type, using its MIME
//! essence — the substring before `;`, trimmed and compared ASCII-case-insensitively. A concrete
//! `image/*` becomes `Part::Image`, a concrete `audio/*` becomes `Part::Audio` with `format: None`
//! and `duration_millis: None`, and a concrete `video/*` becomes `Part::Video`; the `MediaSource`
//! keeps the server's original `media_type` string. `application/pdf`, text bytes (including
//! `text/*`), an unknown or missing type, and a wildcard or incomplete type stay `Part::File`, with a
//! missing type still `application/octet-stream`; a text blob is never guessed as UTF-8 into
//! `Part::Text`, and invalid base64 is still an explicit error rather than an empty `File`. Media
//! parts have no `name` field, so the resource URI is not kept, following `TextResourceContents`; a
//! non-media file still uses the URI as `name`. Retaining a URI on media would need a separate public
//! type change. `TextResourceContents`, `ResourceLink`, direct `ContentBlock::Image`/`Audio` blocks
//! and `structuredContent` keep their existing mappings. The resulting `Part::Image` is what the
//! OpenAI Responses tool output's `input_image` and the Anthropic `tool_result` image block already
//! carry; DashScope's tool result still refuses image parts as `Unsupported`, so this contract does
//! not claim every driver carries it.

use base64::Engine;
use rmcp::model::{CallToolResult, ContentBlock, ResourceContents};

use crate::error::{Error, ErrorKind, Result};
use crate::message::{Content, MediaSource, Part};

/// The media type of bytes whose own type the server did not name.
///
/// `application/octet-stream` is not a guess, it is the statement "these are bytes and nothing more
/// specific is known", which is exactly the fact available. `MediaSource::Inline` has no way to say
/// nothing.
const UNKNOWN_MEDIA_TYPE: &str = "application/octet-stream";

/// The most bytes one summarized error message may carry.
const SUMMARY_LIMIT: usize = 1024;

/// The suffix that marks a summary shortened to fit the budget.
const ELLIPSIS: &str = "...";

/// The content budget, leaving room for [`ELLIPSIS`] inside [`SUMMARY_LIMIT`].
const SUMMARY_CONTENT_LIMIT: usize = SUMMARY_LIMIT - ELLIPSIS.len();

/// Every block of one result, in the order the server wrote them.
///
/// `structured_content` is appended rather than ignored: it is a second answer to the same call, and a
/// server that sends only that one would otherwise arrive here as an empty result. It travels as a
/// [`Part::Data`], because a JSON value is what it is.
pub(super) fn parts(result: &CallToolResult) -> Result<Content> {
    let mut parts = Vec::with_capacity(result.content.len() + 1);
    for block in &result.content {
        parts.push(part(block)?);
    }
    if let Some(value) = &result.structured_content {
        parts.push(Part::Data {
            media_type: Some("application/json".to_owned()),
            value: value.clone(),
        });
    }
    Ok(Content::new(parts))
}

/// A result's whole content as one message, for the error a failed tool returns.
///
/// Text alone stays the prose the server wrote; once a non-text block or structured value is
/// present, every part is serialized so an image-only or structured-only failure says what it
/// carried instead of reading as silence.
pub(super) fn summary(content: &Content) -> String {
    let mut summary = Summary::new();
    if content
        .0
        .iter()
        .all(|part| matches!(part, Part::Text { .. }))
    {
        for part in &content.0 {
            if let Part::Text { text, .. } = part {
                summary.push_text(text);
            }
        }
        return summary.finish();
    }
    for (index, part) in content.0.iter().enumerate() {
        if index > 0 {
            summary.push_text("\n");
        }
        match part {
            Part::Text { text, .. } => summary.push_text(text),
            Part::Data { value, .. } => summary.push_json(value),
            Part::Image { source } => summary.push_text(&describe_media("image", source)),
            Part::Audio { source, .. } => summary.push_text(&describe_media("audio", source)),
            Part::Video { source } => summary.push_text(&describe_media("video", source)),
            Part::File { source, name } => match name {
                Some(name) => {
                    summary.push_text(&format!("{name}: {}", describe_media("file", source)));
                }
                None => summary.push_text(&describe_media("file", source)),
            },
            other => summary.push_text(&format!("{:?}", other.kind())),
        }
    }
    summary.finish()
}

/// A bounded builder for one failed result's prose.
struct Summary {
    text: String,
    truncated: bool,
}

impl Summary {
    fn new() -> Self {
        Self {
            text: String::new(),
            truncated: false,
        }
    }

    fn finish(self) -> String {
        self.text
    }

    fn push_text(&mut self, text: &str) {
        if self.truncated {
            return;
        }
        if self.text.len().saturating_add(text.len()) <= SUMMARY_CONTENT_LIMIT {
            self.text.push_str(text);
            return;
        }
        let room = SUMMARY_CONTENT_LIMIT.saturating_sub(self.text.len());
        let end = char_boundary(text, room);
        self.text.push_str(&text[..end]);
        self.text.push_str(ELLIPSIS);
        self.truncated = true;
    }

    fn push_json(&mut self, value: &serde_json::Value) {
        if self.truncated {
            return;
        }
        let remaining = SUMMARY_CONTENT_LIMIT.saturating_sub(self.text.len());
        if remaining == 0 {
            self.text.push_str(ELLIPSIS);
            self.truncated = true;
            return;
        }
        let mut writer = BoundedJson::new(remaining);
        let result = serde_json::to_writer(&mut writer, value);
        if result.is_ok()
            && !writer.truncated
            && let Ok(text) = std::str::from_utf8(&writer.bytes)
        {
            self.text.push_str(text);
            return;
        }
        let prefix = String::from_utf8_lossy(&writer.bytes);
        let room = remaining.saturating_sub(ELLIPSIS.len());
        let end = char_boundary(&prefix, room);
        self.text.push_str(&prefix[..end]);
        self.text.push_str(ELLIPSIS);
        self.truncated = true;
    }
}

/// The largest UTF-8 boundary no greater than `max`.
fn char_boundary(text: &str, max: usize) -> usize {
    let mut end = max.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// A JSON writer that stops at a byte budget instead of allocating the whole value.
struct BoundedJson {
    bytes: Vec<u8>,
    limit: usize,
    truncated: bool,
}

impl BoundedJson {
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
            truncated: false,
        }
    }
}

impl std::io::Write for BoundedJson {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let room = self.limit.saturating_sub(self.bytes.len());
        if room == 0 {
            self.truncated = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "the summary budget was reached",
            ));
        }
        let take = room.min(buf.len());
        self.bytes.extend_from_slice(&buf[..take]);
        if take < buf.len() {
            self.truncated = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "the summary budget was reached",
            ));
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// One media part as metadata rather than as its inline bytes.
fn describe_media(kind: &str, source: &MediaSource) -> String {
    match source {
        MediaSource::Inline { media_type, bytes } => {
            format!("{kind} ({media_type}, {} bytes)", bytes.len())
        }
        MediaSource::Url { media_type, url } => format!("{kind} ({media_type}, {url})"),
    }
}

/// One block as one part.
fn part(block: &ContentBlock) -> Result<Part> {
    match block {
        ContentBlock::Text(text) => Ok(Part::Text {
            text: text.text.clone(),
            citations: Vec::new(),
            transcript: None,
        }),
        ContentBlock::Image(image) => Ok(Part::Image {
            source: inline(&image.mime_type, &image.data, "image")?,
        }),
        // The block names a media type and not a container format, and a format derived from the
        // subtype would be a claim the server did not make.
        ContentBlock::Audio(audio) => Ok(Part::Audio {
            source: inline(&audio.mime_type, &audio.data, "audio")?,
            format: None,
            duration_millis: None,
            subtitles: None,
        }),
        ContentBlock::Resource(resource) => contents(&resource.resource),
        // A link is a place rather than a payload, so it travels as a URI the consumer fetches —
        // downloading it here would be a second network door, and the URI is the whole of what the
        // server sent.
        ContentBlock::ResourceLink(link) => Ok(Part::File {
            source: MediaSource::Url {
                media_type: link
                    .mime_type
                    .clone()
                    .unwrap_or_else(|| UNKNOWN_MEDIA_TYPE.to_owned()),
                url: link.uri.clone(),
            },
            name: Some(link.name.clone()),
        }),
        // Unreachable through the SDK today: an unknown `type` tag fails the result's own decoding
        // before a block exists to map. The arm is here because the enum is `non_exhaustive`, and it
        // is the place a block kind added to the protocol lands with an answer instead of a drop.
        other => Err(Error::new(
            ErrorKind::Unsupported,
            format!("an MCP content block this adapter does not map: {other:?}"),
        )
        .at("content")),
    }
}

/// The concrete media kinds a blob can become without reinterpreting its bytes.
enum BlobKind {
    Image,
    Audio,
    Video,
}

/// The concrete media kind a MIME type names, if it names one.
///
/// Only the essence is compared — the substring before `;`, trimmed and ASCII-lowercased — so MIME
/// parameters do not change the kind. A wildcard or incomplete type names no concrete kind.
fn blob_kind(media_type: &str) -> Option<BlobKind> {
    let essence = media_type
        .split_once(';')
        .map_or(media_type, |(essence, _)| essence)
        .trim()
        .to_ascii_lowercase();
    let (kind, subtype) = essence.split_once('/')?;
    if subtype.is_empty() || subtype.contains('*') || subtype.contains('/') {
        return None;
    }
    match kind {
        "image" => Some(BlobKind::Image),
        "audio" => Some(BlobKind::Audio),
        "video" => Some(BlobKind::Video),
        _ => None,
    }
}

/// A resource embedded in a result.
fn contents(resource: &ResourceContents) -> Result<Part> {
    match resource {
        // The text is the answer a model reads; the URI is where it came from, and a part that
        // carried both would be a file a provider has no field for.
        ResourceContents::TextResourceContents { text, .. } => Ok(Part::Text {
            text: text.clone(),
            citations: Vec::new(),
            transcript: None,
        }),
        // A blob is decoded before its type is read, so invalid base64 is refused the same way
        // whatever the media type claims. Only a concrete media kind becomes a media part; the
        // bytes are not reinterpreted as text, and every other type stays a file named by its URI.
        ResourceContents::BlobResourceContents {
            uri,
            mime_type,
            blob,
            ..
        } => {
            let media_type = mime_type.as_deref().unwrap_or(UNKNOWN_MEDIA_TYPE);
            let source = inline(media_type, blob, "resource")?;
            Ok(match blob_kind(media_type) {
                Some(BlobKind::Image) => Part::Image { source },
                Some(BlobKind::Audio) => Part::Audio {
                    source,
                    format: None,
                    duration_millis: None,
                    subtitles: None,
                },
                Some(BlobKind::Video) => Part::Video { source },
                None => Part::File {
                    source,
                    name: Some(uri.clone()),
                },
            })
        }
        other => Err(Error::new(
            ErrorKind::Unsupported,
            format!("an MCP resource this adapter does not map: {other:?}"),
        )
        .at("content")),
    }
}

/// Bytes the wire carried base64-encoded, decoded or refused.
fn inline(media_type: &str, data: &str, block: &str) -> Result<MediaSource> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|error| {
            Error::new(
                ErrorKind::Unusable,
                format!("an MCP {block} block is not base64: {error}"),
            )
            .at("content")
        })?;
    Ok(MediaSource::Inline {
        media_type: media_type.to_owned(),
        bytes,
    })
}
