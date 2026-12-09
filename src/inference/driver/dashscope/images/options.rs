//! The knobs the synchronous Qwen-Image resource has, typed.
//!
//! The image count is [`ImagesOptions::n`], separate from a conversation's choice count: an image
//! answer is one assistant turn carrying several images, not several assistant choices.

use std::collections::BTreeMap;

use crate::inference::ProviderOptions;

/// What to send with the synchronous image operation.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImagesOptions {
    /// How many images to produce.
    ///
    /// `None` leaves the host's default. Zero is refused locally: it is a request for no image, not a
    /// spelling of the default.
    pub n: Option<u32>,
    /// The requested dimensions.
    pub size: Option<ImageSize>,
    /// What the image should avoid.
    pub negative_prompt: Option<String>,
    /// A seed for reproducible generation, where the model honours one.
    pub seed: Option<u64>,
    /// Whether the host may rewrite the prompt.
    pub prompt_extend: Option<bool>,
    /// How a rewritten prompt is produced; `Agent` is valid only for text-to-image.
    pub prompt_extend_mode: Option<PromptExtendMode>,
    /// Whether the model may reason before it draws.
    pub enable_thinking: Option<bool>,
    /// Whether the host adds a watermark.
    pub watermark: Option<bool>,
    /// Whether the answer carries a URL or inline base64.
    pub response_format: Option<ImageResponseFormat>,
    /// Parameters this driver has no typed field for, sent verbatim in `parameters`.
    pub additional_parameters: BTreeMap<String, serde_json::Value>,
}

impl ProviderOptions for ImagesOptions {
    const ID: &'static str = "dashscope/images";
}

/// The dimensions of one generated image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSize {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl ImageSize {
    /// The `width*height` spelling the wire uses.
    #[must_use]
    pub fn to_wire(self) -> String {
        format!("{}*{}", self.width, self.height)
    }
}

/// How a rewritten prompt is produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptExtendMode {
    /// Use the caller's prompt as written.
    Direct,
    /// Let the host's agent expand the prompt; valid for text-to-image only.
    Agent,
}

impl PromptExtendMode {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Agent => "agent",
        }
    }
}

/// Which form an image answer takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageResponseFormat {
    /// A URL the caller can fetch before it expires.
    Url,
    /// Inline base64 bytes.
    B64Json,
}

impl ImageResponseFormat {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Url => "url",
            Self::B64Json => "b64_json",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::ProviderOptions;

    #[test]
    fn the_image_option_has_its_own_id() {
        assert_eq!(ImagesOptions::ID, "dashscope/images");
    }

    #[test]
    fn a_size_is_spelled_width_by_height() {
        assert_eq!(
            ImageSize {
                width: 1024,
                height: 768
            }
            .to_wire(),
            "1024*768"
        );
    }

    #[test]
    fn the_wire_words_are_explicit() {
        assert_eq!(PromptExtendMode::Direct.as_str(), "direct");
        assert_eq!(PromptExtendMode::Agent.as_str(), "agent");
        assert_eq!(ImageResponseFormat::Url.as_str(), "url");
        assert_eq!(ImageResponseFormat::B64Json.as_str(), "b64_json");
    }
}
