use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};

use super::super::backend::PAGE_BYTES;
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::{OutputChunk, SessionOutput, SessionStream};

/// The most chunks one page may carry.
///
/// A page's byte cap alone does not bound its encoded size: every chunk adds a JSON object around
/// its bytes, so a page of many tiny chunks could exceed what the remote client reads in one
/// answer. Sixty-four chunks keep the worst-case encoded page, with every seq and envelope field
/// at its widest, inside [`MAX_ENCODED_BYTES`], and the remote wire's answer cap is the same
/// number.
pub(crate) const MAX_CHUNKS: usize = 64;

/// The most bytes one encoded page or answer may occupy.
///
/// The base64 form of a page's `PAGE_BYTES` bytes, plus 8 KiB for the JSON envelope, sequence
/// numbers, chunk headers and chunk padding. `MAX_CHUNKS` and a `PAGE_BYTES` total were chosen so
/// the largest legal page stays inside this bound.
#[cfg(any(feature = "sandbox-remote", test))]
pub(crate) const MAX_ENCODED_BYTES: usize = (PAGE_BYTES / 3 + 1) * 4 + 8 * 1024;

/// Which stream a chunk came from, named for the wire.
///
/// Separate from [`SessionStream`] so the protocol's spelling is its own decision: a variant added to
/// the session type is a compile error here, where the wire would otherwise change silently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireStream {
    /// Standard output.
    Stdout,
    /// Standard error.
    Stderr,
    /// The pseudo-terminal, when there is one.
    Tty,
}

impl From<SessionStream> for WireStream {
    fn from(stream: SessionStream) -> Self {
        match stream {
            SessionStream::Stdout => Self::Stdout,
            SessionStream::Stderr => Self::Stderr,
            SessionStream::Tty => Self::Tty,
        }
    }
}

impl From<WireStream> for SessionStream {
    fn from(stream: WireStream) -> Self {
        match stream {
            WireStream::Stdout => Self::Stdout,
            WireStream::Stderr => Self::Stderr,
            WireStream::Tty => Self::Tty,
        }
    }
}

/// One chunk as it travels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireChunk {
    /// The sequence number the cursor reads from.
    pub seq: u64,
    /// Which stream wrote it.
    pub stream: WireStream,
    /// Its bytes, base64-encoded: JSON has no byte string, and a lossy text conversion would corrupt
    /// output a caller asked to receive exactly.
    pub bytes: String,
}

/// One answer to `GET /v1/sessions/{id}/output`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputPage {
    /// The cursor to ask from next.
    pub next_seq: u64,
    /// The chunks in this page.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chunks: Vec<WireChunk>,
    /// Whether the output ended.
    #[serde(default)]
    pub eof: bool,
    /// The first sequence number that is no longer available, when output was dropped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dropped_before: Option<u64>,
    /// How many tail bytes the session ended without producing, when that is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_lost: Option<u64>,
}

impl OutputPage {
    /// A page carrying `output`, refusing a page larger than one answer may hold.
    ///
    /// The refusal is at encode rather than truncation at decode: a page silently cut would report a
    /// `next_seq` that skips output, and the cursor is what makes output replayable.
    pub fn encode(output: SessionOutput) -> Result<Self> {
        let total: usize = output.chunks.iter().map(|chunk| chunk.bytes.len()).sum();
        if total > PAGE_BYTES {
            return Err(Error::new(
                ErrorKind::Internal,
                format!("a session page carried {total} bytes, more than the {PAGE_BYTES} one answer may hold"),
            )
            .at("max_bytes"));
        }
        if output.chunks.len() > MAX_CHUNKS {
            return Err(Error::new(
                ErrorKind::Internal,
                format!(
                    "a session page carried {} chunks, more than the {MAX_CHUNKS} one answer may hold",
                    output.chunks.len()
                ),
            )
            .at("chunks"));
        }
        Ok(Self {
            next_seq: output.next_seq,
            chunks: output
                .chunks
                .into_iter()
                .map(|chunk| WireChunk {
                    seq: chunk.seq,
                    stream: chunk.stream.into(),
                    bytes: STANDARD.encode(&chunk.bytes),
                })
                .collect(),
            eof: output.eof,
            dropped_before: output.dropped_before,
            tail_lost: output.tail_lost,
        })
    }

    /// The output this page names, with every invariant it carried.
    ///
    /// Bounded as it is decoded: a page is refused on the way out when it holds more than one answer
    /// may carry, so a page that arrives larger is the endpoint's fault, and the count of chunks it is
    /// split into is the endpoint's to choose. So the running total is what is checked — a bound on the
    /// base64 characters alone would be arithmetic about padding rather than about bytes, and a page of
    /// many small chunks would pass it while carrying more than a page.
    pub fn decode(self) -> Result<SessionOutput> {
        if self.chunks.len() > MAX_CHUNKS {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "a session page carried {} chunks, more than the {MAX_CHUNKS} one answer may hold",
                    self.chunks.len()
                ),
            )
            .at("chunks"));
        }
        let mut chunks = Vec::new();
        let mut total: usize = 0;
        for (index, chunk) in self.chunks.into_iter().enumerate() {
            let bytes = STANDARD.decode(&chunk.bytes).map_err(|_| {
                Error::new(ErrorKind::Unusable, "a chunk's bytes are not base64")
                    .at(format!("chunks[{index}].bytes"))
            })?;
            total = total.saturating_add(bytes.len());
            if total > PAGE_BYTES {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("a session page carried {total} bytes, more than the {PAGE_BYTES} one answer may hold"),
                )
                .at("chunks"));
            }
            chunks.push(OutputChunk {
                seq: chunk.seq,
                stream: chunk.stream.into(),
                bytes,
            });
        }
        Ok(SessionOutput {
            next_seq: self.next_seq,
            chunks,
            eof: self.eof,
            dropped_before: self.dropped_before,
            tail_lost: self.tail_lost,
        })
    }
}
