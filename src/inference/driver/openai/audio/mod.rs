//! The audio endpoints: `POST /audio/speech` and `POST /audio/transcriptions`.
//!
//! Two routes that share a namespace and nothing else. Speech turns one sentence into a clip and
//! answers the bytes themselves; transcription turns one recording into prose and answers JSON.
//! Both take a single input where a [`ModelRequest`](crate::inference::ModelRequest) holds a
//! conversation, so the caller's messages are read under a strict rule — one user message, one
//! thing in it — rather than flattened into something the caller cannot see afterwards.
//!
//! One file per concern, the way the sibling directories are arranged: options are the public
//! surface, request builds a body, response reads one. The two routes do not share a parser or an
//! option type, because a voice and a language hint are not the same knob.

mod options;
mod request;
mod response;
#[cfg(test)]
mod tests;

pub use options::{
    AudioResponseFormat, AudioSpeechOptions, AudioTranscriptionOptions, Granularity,
    TranscriptionResponseFormat, Voice,
};
pub(crate) use request::{speech_request, transcription_request};
pub(crate) use response::{speech, transcription};

use crate::error::{Error, Result};
use crate::inference::ModelRequest;
use crate::message::PartKind;

/// Which audio route a call names, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Named {
    /// Speech synthesis.
    Speech,
    /// Transcription.
    Transcription,
}

impl Named {
    /// The shape this route produces, which the call's `output` has to agree with.
    pub(crate) const fn output(self) -> PartKind {
        match self {
            Self::Speech => PartKind::Audio,
            Self::Transcription => PartKind::Text,
        }
    }
}

/// Which audio route this call names, if any.
///
/// Both at once is a refusal rather than a precedence rule: they are different endpoints, one turns
/// text into audio and the other turns audio into text, and no call wants both.
pub(crate) fn named(request: &ModelRequest) -> Result<Option<Named>> {
    let speech = request.options.get::<AudioSpeechOptions>().is_some();
    let transcription = request.options.get::<AudioTranscriptionOptions>().is_some();
    match (speech, transcription) {
        (true, true) => {
            Err(Error::invalid("this call names both speech and a transcription").at("options"))
        }
        (true, false) => Ok(Some(Named::Speech)),
        (false, true) => Ok(Some(Named::Transcription)),
        (false, false) => Ok(None),
    }
}
