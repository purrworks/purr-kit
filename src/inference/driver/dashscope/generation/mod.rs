//! The native conversation route: text, pictures, audio, video and files.
//!
//! Every call shares one request shape (`model`, `input.messages`, `parameters`) and one response
//! shape (`output.choices`, `usage`), and posts to the same resource. The content a message carries
//! changes how that message is spelled inside the body, not which endpoint receives it.

pub(crate) mod options;
mod request;
pub(crate) mod response;
mod stream;

pub(crate) use request::build;
pub use response::{NativeChoice, NativeGenerationResponse};
pub(crate) use stream::Assembler;

pub use options::{
    CitationFormat, ContentOptions, GenerationOptions, ImageDetail, PartAddress, ReasoningEffort,
    ResponseFormat, SearchOptions, SearchStrategy, ToolChoice,
};

use crate::error::Result;
use crate::inference::ModelRef;
use crate::inference::ModelRequest;
use crate::inference::driver::dashscope::config::Config;

/// The model a call resolves to, through the fallback and vendor check every driver shares.
pub(crate) fn model_of(request: &ModelRequest, config: &Config) -> Result<ModelRef> {
    crate::inference::driver::model::resolve_model(
        request.model.as_ref(),
        config.vendor(),
        config.default_model.as_ref(),
    )
}
