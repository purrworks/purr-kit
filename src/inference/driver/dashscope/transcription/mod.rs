//! Synchronous short-audio transcription.
//!
//! The transcript reuses the conversation resource, not the conversation operation: one optional
//! system context and one audio turn, whole or as frames. Long-audio Filetrans and its task surface
//! are a different operation and are not implemented here.

mod options;
mod request;
mod response;
mod stream;

pub use options::TranscriptionOptions;
pub(crate) use stream::Assembler;

use crate::error::Result;
use crate::inference::{GenerateResponse, ModelRef, ModelRequest, Stream};

use super::DashScope;

/// One whole transcription call.
pub(crate) async fn generate(
    driver: &DashScope,
    model: &ModelRef,
    request: ModelRequest,
) -> Result<GenerateResponse> {
    let prepared = request::build(model, &request, driver.config(), false)?;
    let posted = driver.post(prepared).await?;
    response::parse(
        &posted.body,
        driver.config().vendor(),
        &posted.model,
        posted.request_id,
    )
}

/// One streamed transcription call.
pub(crate) async fn stream(
    driver: &DashScope,
    model: &ModelRef,
    request: ModelRequest,
) -> Result<Box<dyn Stream>> {
    let prepared = request::build(model, &request, driver.config(), true)?;
    let model = prepared.model.clone();
    let (response, request_id) = driver.open_stream(prepared).await?;
    let assembler = Assembler::new(driver.config().vendor(), model, request_id);
    Ok(Box::new(
        crate::inference::driver::frames::ResponseStream::new(
            assembler,
            crate::inference::driver::frames::Network::new(response),
            driver.config().stream_idle_timeout,
        ),
    ))
}
