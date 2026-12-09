//! The knobs H3 Images has, typed.
//!
//! The operation — text-to-image or edit — is not an option: the request's content decides it. A
//! prompt with no reference image goes to `/v1/images/generations`, and one with reference images
//! goes to `/v1/images/edits`.

use std::collections::BTreeMap;

use crate::inference::ProviderOptions;

/// What to send with an H3 image call.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImagesOptions {
    /// How many images to produce, `1..=10`.
    pub n: Option<u32>,
    /// The requested output size: the server decides, or two explicit dimensions.
    pub size: Option<ImageSize>,
    /// The output aspect ratio, when the server decides the dimensions.
    pub aspect_ratio: Option<AspectRatio>,
    /// The output area level, when the server decides the dimensions.
    pub area: Option<ImageArea>,
    /// The container the output image travels in.
    pub output_format: Option<ImageOutputFormat>,
    /// Whether the answer carries a URL or inline base64.
    pub response_format: Option<ImageResponseFormat>,
    /// Whether to skip the vendor's prompt enhancement.
    ///
    /// Text-to-image only: an image edit always enhances the prompt and has no field to turn it off,
    /// so setting this beside reference images is refused rather than silently ignored.
    pub disable_prompt_enhanced: Option<bool>,
    /// Parameters this driver has no typed field for, sent verbatim beside the typed ones.
    pub additional_parameters: BTreeMap<String, serde_json::Value>,
}

impl ProviderOptions for ImagesOptions {
    const ID: &'static str = "minimax/images";
}

/// The size an image is generated at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageSize {
    /// Let the vendor choose from the aspect ratio and area.
    Auto,
    /// Two explicit dimensions, never scaled or rounded by this driver.
    Dimensions {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
}

impl ImageSize {
    /// The wire spelling: `auto` or `WIDTHxHEIGHT`.
    #[must_use]
    pub fn to_wire(self) -> String {
        match self {
            Self::Auto => "auto".to_owned(),
            Self::Dimensions { width, height } => format!("{width}x{height}"),
        }
    }
}

/// The aspect ratio an image is generated at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AspectRatio {
    /// Let the vendor's prompt enhancement decide.
    Auto,
    /// A concrete ratio, such as `16:9`.
    Ratio {
        /// The ratio's first term.
        x: u32,
        /// The ratio's second term.
        y: u32,
    },
}

impl AspectRatio {
    /// The wire spelling: `auto` or `X:Y`.
    #[must_use]
    pub fn to_wire(self) -> String {
        match self {
            Self::Auto => "auto".to_owned(),
            Self::Ratio { x, y } => format!("{x}:{y}"),
        }
    }

    /// Whether this is a concrete ratio rather than `auto`.
    #[must_use]
    pub const fn is_concrete(self) -> bool {
        matches!(self, Self::Ratio { .. })
    }
}

/// The target area level of an image the vendor sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageArea {
    /// Roughly 1024 by 1024 pixels.
    OneK,
    /// Roughly 2048 by 2048 pixels.
    TwoK,
    /// Roughly 4096 by 4096 pixels.
    FourK,
}

impl ImageArea {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OneK => "1K",
            Self::TwoK => "2K",
            Self::FourK => "4K",
        }
    }
}

/// The container an image is encoded in.
///
/// `jpg` is not a fourth variant: the vendor says it is equivalent to `jpeg` and reports the answer
/// as `jpeg`, so a second spelling here would make one format look like two.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageOutputFormat {
    /// PNG.
    Png,
    /// JPEG.
    Jpeg,
    /// WebP.
    Webp,
}

impl ImageOutputFormat {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpeg",
            Self::Webp => "webp",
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

    #[test]
    fn the_image_option_has_its_own_id() {
        assert_eq!(ImagesOptions::ID, "minimax/images");
    }

    #[test]
    fn a_size_and_a_ratio_are_spelled_the_way_the_wire_spells_them() {
        assert_eq!(ImageSize::Auto.to_wire(), "auto");
        assert_eq!(
            ImageSize::Dimensions {
                width: 2720,
                height: 1536
            }
            .to_wire(),
            "2720x1536"
        );
        assert_eq!(AspectRatio::Auto.to_wire(), "auto");
        assert_eq!(AspectRatio::Ratio { x: 16, y: 9 }.to_wire(), "16:9");
        assert!(!AspectRatio::Auto.is_concrete());
        assert!(AspectRatio::Ratio { x: 3, y: 1 }.is_concrete());
    }

    #[test]
    fn the_wire_words_are_explicit() {
        assert_eq!(ImageArea::OneK.as_str(), "1K");
        assert_eq!(ImageArea::TwoK.as_str(), "2K");
        assert_eq!(ImageArea::FourK.as_str(), "4K");
        assert_eq!(ImageOutputFormat::Png.as_str(), "png");
        assert_eq!(ImageOutputFormat::Jpeg.as_str(), "jpeg");
        assert_eq!(ImageOutputFormat::Webp.as_str(), "webp");
        assert_eq!(ImageResponseFormat::Url.as_str(), "url");
        assert_eq!(ImageResponseFormat::B64Json.as_str(), "b64_json");
    }
}
