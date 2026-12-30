//! T2A speech synthesis, whole or streamed.
//!
//! The resource is `POST /v1/t2a_v2`. A whole call asks for hex bytes or a URL; a stream asks for hex,
//! because a URL is not a chunk. Subtitles travel beside the audio: as a file on a whole call or a
//! terminal stream frame, and as segment updates on a stream.

mod options;
mod request;
mod response;
mod stream;

#[cfg(test)]
mod tests;

pub use options::{
    AudioFormat, AudioSetting, Emotion, LanguageBoost, PronunciationDict, SoundEffect,
    SpeechOptions, SpeechOutputFormat, SubtitleType, VoiceModify, VoiceSetting,
};

use super::MiniMax;
use crate::error::Result;
use crate::inference::driver::frames::{Network, ResponseStream};
use crate::inference::{GenerateResponse, ModelRef, ModelRequest, Stream};

/// One whole speech call.
pub(crate) async fn generate(
    driver: &MiniMax,
    model: &ModelRef,
    request: ModelRequest,
) -> Result<GenerateResponse> {
    let prepared = request::build(model, &request, driver.config(), false)?;
    let posted = driver.post(prepared.prepared).await?;
    response::parse(
        &posted.body,
        &posted.model,
        posted.request_id,
        prepared.format.as_deref(),
        prepared.output_format,
    )
}

/// One streamed speech call.
pub(crate) async fn stream(
    driver: &MiniMax,
    model: &ModelRef,
    request: ModelRequest,
) -> Result<Box<dyn Stream>> {
    let prepared = request::build(model, &request, driver.config(), true)?;
    let model = prepared.prepared.model.clone();
    let (response, request_id) = driver.open_stream(prepared.prepared).await?;
    let assembler = stream::Assembler::new(model, request_id, prepared.format);
    Ok(Box::new(ResponseStream::new(
        assembler,
        Network::new(response),
        driver.config().stream_idle_timeout,
    )))
}
