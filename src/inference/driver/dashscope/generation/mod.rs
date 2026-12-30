//! The native conversation route: text, pictures, audio, video and files.
//!
//! Every call shares one request shape (`model`, `input.messages`, `parameters`) and one response
//! shape (`output.choices`, `usage`), and posts to the same resource. The content a message carries
//! changes how that message is spelled inside the body, not which endpoint receives it.
//!
//! Search sources returned under `output.search_info.search_results` map into
//! `Part::Text.citations`. The `[1]`/`[ref_1]` markers that `enable_citation` asks for remain prose in
//! `text`, and choosing a `citation_format` does not decide whether the raw sources are preserved.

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
