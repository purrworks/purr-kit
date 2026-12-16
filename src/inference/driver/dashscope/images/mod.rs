//! Synchronous Qwen-Image generation and editing.
//!
//! The operation reuses the conversation resource but not its response meaning: `n` images are parts
//! of one assistant turn. There is no image stream in this scope, so a streaming call is refused
//! before any request is sent.

mod options;
mod request;
mod response;

pub use options::{ImageResponseFormat, ImageSize, ImagesOptions, PromptExtendMode};

use super::DashScope;
use crate::error::Result;
use crate::inference::{GenerateResponse, ModelRef, ModelRequest};

/// One synchronous image call.
pub(crate) async fn generate(
    driver: &DashScope,
    model: &ModelRef,
    request: ModelRequest,
) -> Result<GenerateResponse> {
    let prepared = request::build(model, &request, driver.config())?;
    let posted = driver.post(prepared).await?;
    response::parse(
        &posted.body,
        driver.config().vendor(),
        &posted.model,
        posted.request_id,
    )
}
