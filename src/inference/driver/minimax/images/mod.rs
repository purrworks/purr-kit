//! H3 image generation and editing.
//!
//! The content decides the operation: one prompt goes to `POST /v1/images/generations`, and a prompt
//! beside reference images goes to `POST /v1/images/edits`. Both return a whole answer or an SSE
//! stream in which each image finishes on its own; `response_format = b64_json` is refused for a
//! stream because the vendor does not carry inline bytes there.

mod options;
mod request;
mod response;
mod stream;

#[cfg(test)]
mod tests;

pub use options::{
    AspectRatio, ImageArea, ImageOutputFormat, ImageResponseFormat, ImageSize, ImagesOptions,
};

use super::MiniMax;
use crate::error::Result;
use crate::inference::driver::frames::{Network, ResponseStream};
use crate::inference::{GenerateResponse, ModelRef, ModelRequest, Stream};

/// One whole image call.
pub(crate) async fn generate(
    driver: &MiniMax,
    model: &ModelRef,
    request: ModelRequest,
) -> Result<GenerateResponse> {
    let prepared = request::build(model, &request, driver.config(), false)?;
    let posted = driver.post(prepared.prepared).await?;
    response::parse(
        &posted.body,
        driver.config().vendor(),
        &posted.model,
        posted.request_id,
        &prepared.prompt,
        prepared.output_format,
    )
}

/// One streamed image call.
pub(crate) async fn stream(
    driver: &MiniMax,
    model: &ModelRef,
    request: ModelRequest,
) -> Result<Box<dyn Stream>> {
    let prepared = request::build(model, &request, driver.config(), true)?;
    let options = request
        .options
        .get::<ImagesOptions>()
        .cloned()
        .unwrap_or_default();
    let edit = request.messages.first().is_some_and(|message| {
        message
            .content
            .0
            .iter()
            .any(|part| matches!(part, crate::message::Part::Image { .. }))
    });
    let model = prepared.prepared.model.clone();
    let (response, request_id) = driver.open_stream(prepared.prepared).await?;
    let assembler = stream::Assembler::new(
        driver.config().vendor(),
        model,
        request_id,
        prepared.prompt,
        prepared.output_format,
        options.n,
        edit,
    );
    Ok(Box::new(ResponseStream::new(
        assembler,
        Network::new(response),
        driver.config().stream_idle_timeout,
    )))
}
