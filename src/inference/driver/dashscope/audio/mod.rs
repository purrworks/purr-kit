//! Native text-to-speech: Qwen-TTS and Qwen-Audio-TTS.
//!
//! Qwen-TTS is a conversation call with a voice; Qwen-Audio-TTS is a synthesiser call with its own
//! format and prosody fields. They share a door and a result shape, not a parameter set.

mod options;
mod request;
mod response;
mod stream;

pub use options::{AudioFormat, AudioTtsOptions, HotFix, QwenTtsOptions, SpeechOptions};
pub(crate) use stream::Assembler;

use crate::error::Result;
use crate::inference::{GenerateResponse, ModelRef, ModelRequest, Stream};

use super::DashScope;

/// One whole speech call.
pub(crate) async fn generate(
    driver: &DashScope,
    model: &ModelRef,
    request: ModelRequest,
) -> Result<GenerateResponse> {
    let prepared = request::build(model, &request, driver.config())?;
    let posted = driver.post(prepared.prepared).await?;
    response::parse(
        &posted.body,
        driver.config().vendor(),
        &posted.model,
        posted.request_id,
        prepared.word_timestamps,
    )
}

/// One streamed speech call.
pub(crate) async fn stream(
    driver: &DashScope,
    model: &ModelRef,
    request: ModelRequest,
) -> Result<Box<dyn Stream>> {
    let prepared = request::build(model, &request, driver.config())?;
    let model = prepared.prepared.model.clone();
    let (response, request_id) = driver.open_stream(prepared.prepared).await?;
    let assembler = Assembler::new(
        driver.config().vendor(),
        model,
        request_id,
        prepared.format,
        prepared.word_timestamps,
    );
    Ok(Box::new(
        crate::inference::driver::frames::ResponseStream::new(
            assembler,
            crate::inference::driver::frames::Network::new(response),
            driver.config().stream_idle_timeout,
        ),
    ))
}
