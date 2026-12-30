//! A [`ModelRequest`] and a [`Config`], turned into one H3 image body.
//!
//! The operation is read from the conversation: a prompt with no picture is text-to-image, and a
//! prompt beside one to sixteen pictures is an edit. Everything the endpoint cannot express is
//! refused here rather than sent and refused after the call.

use serde_json::{Map, Value, json};

use super::options::{
    AspectRatio, ImageOutputFormat, ImageResponseFormat, ImageSize, ImagesOptions,
};
use crate::error::{Error, Result};
use crate::inference::driver::minimax::Prepared;
use crate::inference::driver::minimax::config::{Config, Resource};
use crate::inference::driver::minimax::media;
use crate::inference::{ModelRef, ModelRequest, ProviderOptions};
use crate::message::{MediaSource, Part, Role};

/// The most characters the vendor counts in a prompt, after trimming.
const PROMPT_LIMIT: usize = 32_000;

/// The most reference images one edit takes.
const REFERENCE_LIMIT: usize = 16;

/// The most bytes the vendor accepts in one JSON request body.
const BODY_LIMIT: u64 = 64 * 1024 * 1024;

/// The smallest and largest area an explicit size may cover.
const AREA_MIN: u64 = 655_360;
const AREA_MAX: u64 = 20_000_000;

/// The fields this driver owns on the image resources.
const OWNED: &[&str] = &[
    "model",
    "prompt",
    "images",
    "image",
    "stream",
    "n",
    "size",
    "aspect_ratio",
    "area",
    "output_format",
    "response_format",
    "disable_prompt_enhanced",
];

/// One image request, with the facts its answer reader needs.
#[derive(Debug)]
pub(crate) struct PreparedImages {
    /// What the transport sends.
    pub(crate) prepared: Prepared,
    /// The prompt with surrounding whitespace removed, for comparing a revised prompt back to it.
    pub(crate) prompt: String,
    /// The output format the caller asked for, when they named one.
    pub(crate) output_format: Option<ImageOutputFormat>,
}

/// The one user turn: its prompt, where that prompt sits, and its reference images.
struct Conversation {
    /// The prompt text.
    prompt: String,
    /// The prompt's content coordinate in `messages[0]`.
    prompt_index: usize,
    /// Reference images and their content coordinates.
    images: Vec<(usize, MediaSource)>,
}

/// Build one H3 image request.
pub(crate) fn build(
    model: &ModelRef,
    request: &ModelRequest,
    config: &Config,
    streaming: bool,
) -> Result<PreparedImages> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    let conversation = conversation(request)?;
    let options = request
        .options
        .get::<ImagesOptions>()
        .cloned()
        .ok_or_else(|| Error::invalid("an image call needs its own options").at("options"))?;
    // Cheap option and shape checks come before any inline image is base64-encoded.
    check_shape(
        &conversation.prompt,
        conversation.prompt_index,
        &conversation.images,
        &options,
        streaming,
    )?;
    check_extensions(&options)?;
    let mut wires = Vec::with_capacity(conversation.images.len());
    for (part_index, source) in &conversation.images {
        wires.push(media::wire_image(
            source,
            &format!("messages[0].content[{part_index}]"),
        )?);
    }
    let comparison_prompt = conversation.prompt.trim().to_owned();

    let mut body = Map::new();
    body.insert("model".to_owned(), json!(model.name()));
    body.insert("prompt".to_owned(), json!(conversation.prompt));
    if !wires.is_empty() {
        let images = wires
            .iter()
            .map(|wire| json!({"image_url": wire}))
            .collect();
        body.insert("images".to_owned(), Value::Array(images));
    }
    if let Some(n) = options.n {
        body.insert("n".to_owned(), json!(n));
    }
    if let Some(size) = options.size {
        body.insert("size".to_owned(), json!(size.to_wire()));
    }
    if let Some(ratio) = options.aspect_ratio {
        body.insert("aspect_ratio".to_owned(), json!(ratio.to_wire()));
    }
    if let Some(area) = options.area {
        body.insert("area".to_owned(), json!(area.as_str()));
    }
    if let Some(format) = options.output_format {
        body.insert("output_format".to_owned(), json!(format.as_str()));
    }
    let response_format = match (options.response_format, streaming) {
        (Some(format), _) => Some(format),
        // Streaming carries URLs; asking for the vendor's default would make the answer depend on
        // a value this driver does not read at build time.
        (None, true) => Some(ImageResponseFormat::Url),
        (None, false) => None,
    };
    if let Some(format) = response_format {
        body.insert("response_format".to_owned(), json!(format.as_str()));
    }
    if let Some(disable) = options.disable_prompt_enhanced {
        body.insert("disable_prompt_enhanced".to_owned(), json!(disable));
    }
    if streaming {
        body.insert("stream".to_owned(), json!(true));
    }
    for (key, value) in &options.additional_parameters {
        body.insert(key.clone(), value.clone());
    }

    let resource = if conversation.images.is_empty() {
        Resource::ImagesGenerations
    } else {
        Resource::ImageEdits
    };
    let prepared = Prepared::from_value(resource, Value::Object(body), model.clone())?;
    let size = prepared.body.len() as u64;
    if size > BODY_LIMIT {
        return Err(Error::invalid(format!(
            "an image request body is at most {BODY_LIMIT} bytes, and this one is {size}"
        ))
        .at("messages[0].content"));
    }
    Ok(PreparedImages {
        prepared,
        prompt: comparison_prompt,
        output_format: options.output_format,
    })
}

/// Refuse an extension that would replace one of the fields this driver owns.
fn check_extensions(options: &ImagesOptions) -> Result<()> {
    for key in options.additional_parameters.keys() {
        if OWNED.contains(&key.as_str()) {
            return Err(Error::invalid(format!(
                "{key:?} is a field this driver owns, and an extension may not replace it"
            ))
            .at(format!(
                "options.{}.additional_parameters.{key}",
                ImagesOptions::ID
            )));
        }
    }
    Ok(())
}

/// The one user turn: exactly one prompt, plus reference images with their content coordinates.
fn conversation(request: &ModelRequest) -> Result<Conversation> {
    if request.instructions.is_some() {
        return Err(
            Error::invalid("an image operation has no instructions field").at("instructions"),
        );
    }
    if !request.tools.is_empty() {
        return Err(Error::invalid("an image operation offers no tools").at("tools"));
    }
    if request.max_output_tokens.is_some() {
        return Err(
            Error::invalid("an image operation has no token ceiling").at("max_output_tokens")
        );
    }
    if request.messages.len() != 1 {
        return Err(Error::invalid(
            "an image operation takes exactly one user message, with no history",
        )
        .at("messages"));
    }
    let message = &request.messages[0];
    if message.role != Role::User {
        return Err(Error::invalid("an image operation takes one user message").at("messages[0]"));
    }
    let mut prompt = None;
    let mut images = Vec::new();
    for (index, part) in message.content.0.iter().enumerate() {
        let at = format!("messages[0].content[{index}]");
        match part {
            Part::Text { text, .. } => {
                if prompt.is_some() {
                    return Err(
                        Error::invalid("an image operation takes exactly one text prompt").at(at),
                    );
                }
                prompt = Some((text.clone(), index));
            }
            Part::Image { source } => images.push((index, source.clone())),
            other => {
                return Err(Error::unsupported(format!(
                    "an image operation carries a prompt and reference pictures, not a {:?} part",
                    other.kind()
                ))
                .at(at));
            }
        }
    }
    let (prompt, prompt_index) = prompt.ok_or_else(|| {
        Error::invalid("an image operation takes exactly one text prompt").at("messages[0].content")
    })?;
    Ok(Conversation {
        prompt,
        prompt_index,
        images,
    })
}

/// Every rule the typed options and the conversation must agree on.
fn check_shape(
    prompt: &str,
    prompt_index: usize,
    images: &[(usize, MediaSource)],
    options: &ImagesOptions,
    streaming: bool,
) -> Result<()> {
    let prompt = prompt.trim();
    if prompt.is_empty() {
        return Err(
            Error::invalid("an image prompt cannot be empty or whitespace").at("messages[0]"),
        );
    }
    let characters = prompt.chars().count();
    if characters > PROMPT_LIMIT {
        return Err(Error::invalid(format!(
            "an image prompt carries at most {PROMPT_LIMIT} characters, and this one has {characters}"
        ))
        .at(format!("messages[0].content[{prompt_index}]")));
    }
    if images.len() > REFERENCE_LIMIT {
        return Err(Error::invalid(format!(
            "an image edit takes at most {REFERENCE_LIMIT} reference images, and this one has {}",
            images.len()
        ))
        .at("messages[0].content"));
    }
    if !images.is_empty() && options.disable_prompt_enhanced.is_some() {
        // The edit endpoint always enhances the prompt and has no field to turn it off. Sending one
        // would either be refused or ignored, and the latter is a setting that silently did nothing.
        return Err(Error::invalid(
            "an image edit always applies prompt enhancement, so it cannot be disabled",
        )
        .at(format!(
            "options.{}.disable_prompt_enhanced",
            ImagesOptions::ID
        )));
    }
    if let Some(n) = options.n
        && !(1..=10).contains(&n)
    {
        return Err(Error::invalid("an image count is an integer in 1..=10")
            .at(format!("options.{}.n", ImagesOptions::ID)));
    }
    match options.size {
        Some(ImageSize::Dimensions { width, height }) => {
            if width == 0 || height == 0 {
                return Err(Error::invalid("an image size must be at least one pixel")
                    .at(format!("options.{}.size", ImagesOptions::ID)));
            }
            let area = u64::from(width).saturating_mul(u64::from(height));
            if !(AREA_MIN..=AREA_MAX).contains(&area) {
                return Err(Error::invalid(format!(
                    "an explicit image area is between {AREA_MIN} and {AREA_MAX} pixels, and \
                     this one is {area}"
                ))
                .at(format!("options.{}.size", ImagesOptions::ID)));
            }
            if width.saturating_mul(3) < height || height.saturating_mul(3) < width {
                return Err(Error::invalid(
                    "an explicit image's aspect ratio is between 1:3 and 3:1",
                )
                .at(format!("options.{}.size", ImagesOptions::ID)));
            }
            if options.aspect_ratio.is_some() || options.area.is_some() {
                return Err(Error::invalid(
                    "an explicit image size cannot be combined with an aspect ratio or an area",
                )
                .at(format!("options.{}.size", ImagesOptions::ID)));
            }
        }
        Some(ImageSize::Auto) | None => {
            if let Some(AspectRatio::Ratio { x, y }) = options.aspect_ratio {
                if !(1..=300).contains(&x) || !(1..=300).contains(&y) {
                    return Err(
                        Error::invalid("an aspect ratio's terms are integers in 1..=300")
                            .at(format!("options.{}.aspect_ratio", ImagesOptions::ID)),
                    );
                }
                if x.saturating_mul(3) < y || y.saturating_mul(3) < x {
                    return Err(Error::invalid("an aspect ratio is between 1:3 and 3:1")
                        .at(format!("options.{}.aspect_ratio", ImagesOptions::ID)));
                }
            }
        }
    }
    if options.disable_prompt_enhanced == Some(true)
        && !matches!(options.size, Some(ImageSize::Dimensions { .. }))
        && !options.aspect_ratio.is_some_and(AspectRatio::is_concrete)
    {
        return Err(Error::invalid(
            "with prompt enhancement disabled, a size that is not explicit needs a concrete aspect \
             ratio; `auto` is not one",
        )
        .at(format!(
            "options.{}.disable_prompt_enhanced",
            ImagesOptions::ID
        )));
    }
    if streaming && options.response_format == Some(ImageResponseFormat::B64Json) {
        return Err(Error::invalid(
            "inline base64 images cannot be streamed; ask for URLs or use a whole call",
        )
        .at(format!("options.{}.response_format", ImagesOptions::ID)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;
    use crate::ErrorKind;
    use crate::inference::driver::Auth;
    use crate::message::Content;

    fn model() -> ModelRef {
        ModelRef::new("minimax/MiniMax-H3-Image").unwrap()
    }

    fn config() -> Config {
        Config::new(Auth::Bearer("k".to_owned()), Default::default())
    }

    fn request(content: Content) -> ModelRequest {
        let mut request = ModelRequest {
            messages: std::sync::Arc::from([crate::message::Message {
                role: Role::User,
                content,
                metadata: None,
            }]),
            ..ModelRequest::default()
        };
        request.options.insert(ImagesOptions::default());
        request
    }

    fn body(prepared: &PreparedImages) -> Value {
        serde_json::from_slice(&prepared.prepared.body).unwrap()
    }

    fn options() -> ImagesOptions {
        ImagesOptions {
            n: Some(2),
            size: Some(ImageSize::Dimensions {
                width: 2720,
                height: 1536,
            }),
            output_format: Some(ImageOutputFormat::Webp),
            response_format: Some(ImageResponseFormat::B64Json),
            disable_prompt_enhanced: Some(true),
            ..ImagesOptions::default()
        }
    }

    #[test]
    fn text_to_image_uses_the_generations_resource_and_the_typed_fields() {
        let mut request = request(Content::text("an orange cat"));
        request.options.insert(options());
        let prepared = build(&model(), &request, &config(), false).unwrap();
        assert_eq!(prepared.prepared.resource, Resource::ImagesGenerations);
        assert_eq!(prepared.prompt, "an orange cat");
        let body = body(&prepared);
        assert_eq!(body["model"], "MiniMax-H3-Image");
        assert_eq!(body["prompt"], "an orange cat");
        assert_eq!(body["n"], 2);
        assert_eq!(body["size"], "2720x1536");
        assert_eq!(body["output_format"], "webp");
        assert_eq!(body["response_format"], "b64_json");
        assert_eq!(body["disable_prompt_enhanced"], true);
        assert!(body.get("images").is_none());
        assert!(body.get("stream").is_none());
        assert_eq!(prepared.output_format, Some(ImageOutputFormat::Webp));
    }

    #[test]
    fn an_edit_cannot_ask_to_disable_prompt_enhancement() {
        for disable in [true, false] {
            let mut request = request(Content::new([
                Part::Text {
                    text: "make it blue".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                Part::Image {
                    source: MediaSource::Url {
                        media_type: "image/png".to_owned(),
                        url: "https://example.com/ref.png".to_owned(),
                    },
                },
            ]));
            request.options.insert(ImagesOptions {
                disable_prompt_enhanced: Some(disable),
                ..ImagesOptions::default()
            });
            let error = build(&model(), &request, &config(), false).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid);
            assert_eq!(
                error.field.as_deref(),
                Some("options.minimax/images.disable_prompt_enhanced")
            );
        }
    }

    #[test]
    fn an_edit_uses_the_edits_resource_and_carries_references_as_data_uris() {
        let mut request = request(Content::new([
            Part::Text {
                text: "make it blue".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
            Part::Image {
                source: MediaSource::Inline {
                    media_type: "image/png".to_owned(),
                    bytes: vec![1, 2, 3],
                },
            },
            Part::Image {
                source: MediaSource::Url {
                    media_type: "image/png".to_owned(),
                    url: "https://example.com/ref.png".to_owned(),
                },
            },
        ]));
        request.options.insert(ImagesOptions::default());
        let prepared = build(&model(), &request, &config(), false).unwrap();
        assert_eq!(prepared.prepared.resource, Resource::ImageEdits);
        let body = body(&prepared);
        let images = body["images"].as_array().unwrap();
        assert_eq!(images.len(), 2);
        assert_eq!(images[0]["image_url"], "data:image/png;base64,AQID");
        assert_eq!(images[1]["image_url"], "https://example.com/ref.png");
    }

    #[test]
    fn a_streaming_build_sets_the_driver_owned_stream_flag_and_url_format() {
        let request = request(Content::text("a cat"));
        let prepared = build(&model(), &request, &config(), true).unwrap();
        let body = body(&prepared);
        assert_eq!(body["stream"], true);
        assert_eq!(body["response_format"], "url");
    }

    #[test]
    fn a_prompt_and_a_reference_list_are_checked() {
        let blank = request(Content::text("   "));
        let error = build(&model(), &blank, &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);

        let long = request(Content::text("x".repeat(PROMPT_LIMIT + 1)));
        let error = build(&model(), &long, &config(), false).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));

        let image_first = request(Content::new([
            Part::Image {
                source: MediaSource::Url {
                    media_type: "image/png".to_owned(),
                    url: "https://example.com/ref.png".to_owned(),
                },
            },
            Part::Text {
                text: "x".repeat(PROMPT_LIMIT + 1),
                citations: Vec::new(),
                transcript: None,
            },
        ]));
        let error = build(&model(), &image_first, &config(), false).unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("messages[0].content[1]"),
            "the coordinate is the prompt's own part, not always the first"
        );

        let two_prompts = request(Content::new([
            Part::Text {
                text: "one".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
            Part::Text {
                text: "two".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
        ]));
        let error = build(&model(), &two_prompts, &config(), false).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("messages[0].content[1]"));

        let too_many = request(Content::new(
            std::iter::once(Part::Text {
                text: "edit".to_owned(),
                citations: Vec::new(),
                transcript: None,
            })
            .chain((0..17).map(|_| Part::Image {
                source: MediaSource::Url {
                    media_type: "image/png".to_owned(),
                    url: "https://example.com/a.png".to_owned(),
                },
            })),
        ));
        let error = build(&model(), &too_many, &config(), false).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("messages[0].content"));
    }

    #[test]
    fn history_tools_instructions_and_other_media_are_refused() {
        let mut history = request(Content::text("a cat"));
        history.messages = std::sync::Arc::from([
            crate::message::Message::user("earlier"),
            crate::message::Message::user("a cat"),
        ]);
        assert_eq!(
            build(&model(), &history, &config(), false)
                .unwrap_err()
                .field
                .as_deref(),
            Some("messages")
        );

        let mut tools = request(Content::text("a cat"));
        tools.tools = std::sync::Arc::from([crate::message::ToolDefinition {
            name: crate::message::ToolName::new("read").unwrap(),
            description: "read".to_owned(),
            input_schema: json!({"type": "object"}),
        }]);
        assert_eq!(
            build(&model(), &tools, &config(), false)
                .unwrap_err()
                .field
                .as_deref(),
            Some("tools")
        );

        let mut instructions = request(Content::text("a cat"));
        instructions.instructions = Some(std::sync::Arc::new(Content::text("be brief")));
        assert_eq!(
            build(&model(), &instructions, &config(), false)
                .unwrap_err()
                .field
                .as_deref(),
            Some("instructions")
        );

        let audio = request(Content::new([
            Part::Text {
                text: "a cat".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
            Part::Audio {
                source: MediaSource::Url {
                    media_type: "audio/mpeg".to_owned(),
                    url: "https://example.com/a.mp3".to_owned(),
                },
                format: None,
                duration_millis: None,
                subtitles: None,
            },
        ]));
        assert_eq!(
            build(&model(), &audio, &config(), false).unwrap_err().kind,
            ErrorKind::Unsupported
        );
    }

    #[test]
    fn the_count_size_ratio_and_area_combinations_are_checked() {
        for n in [0, 11] {
            let mut request = request(Content::text("a cat"));
            request.options.insert(ImagesOptions {
                n: Some(n),
                ..ImagesOptions::default()
            });
            let error = build(&model(), &request, &config(), false).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid, "{n}");
            assert!(error.field.as_deref().unwrap().ends_with("n"));
        }

        for size in [
            ImageSize::Dimensions {
                width: 0,
                height: 1024,
            },
            ImageSize::Dimensions {
                width: 100,
                height: 100,
            },
            ImageSize::Dimensions {
                width: 20_000,
                height: 10,
            },
        ] {
            let mut request = request(Content::text("a cat"));
            request.options.insert(ImagesOptions {
                size: Some(size),
                ..ImagesOptions::default()
            });
            let error = build(&model(), &request, &config(), false).unwrap_err();
            assert!(error.field.as_deref().unwrap().ends_with("size"));
        }

        let mut explicit_with_ratio = request(Content::text("a cat"));
        explicit_with_ratio.options.insert(ImagesOptions {
            size: Some(ImageSize::Dimensions {
                width: 1024,
                height: 1024,
            }),
            aspect_ratio: Some(AspectRatio::Auto),
            ..ImagesOptions::default()
        });
        let error = build(&model(), &explicit_with_ratio, &config(), false).unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("size"));

        let mut explicit_with_area = request(Content::text("a cat"));
        explicit_with_area.options.insert(ImagesOptions {
            size: Some(ImageSize::Dimensions {
                width: 1024,
                height: 1024,
            }),
            area: Some(super::super::options::ImageArea::TwoK),
            ..ImagesOptions::default()
        });
        let error = build(&model(), &explicit_with_area, &config(), false).unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("size"));

        for ratio in [
            AspectRatio::Ratio { x: 0, y: 1 },
            AspectRatio::Ratio { x: 301, y: 1 },
            AspectRatio::Ratio { x: 4, y: 1 },
            AspectRatio::Ratio { x: 1, y: 4 },
        ] {
            let mut request = request(Content::text("a cat"));
            request.options.insert(ImagesOptions {
                aspect_ratio: Some(ratio),
                ..ImagesOptions::default()
            });
            let error = build(&model(), &request, &config(), false).unwrap_err();
            assert!(error.field.as_deref().unwrap().ends_with("aspect_ratio"));
        }
    }

    #[test]
    fn disabling_enhancement_needs_a_concrete_aspect_ratio_when_the_size_is_not_explicit() {
        for (size, ratio) in [
            (None, None),
            (Some(ImageSize::Auto), None),
            (Some(ImageSize::Auto), Some(AspectRatio::Auto)),
        ] {
            let mut request = request(Content::text("a cat"));
            request.options.insert(ImagesOptions {
                size,
                aspect_ratio: ratio,
                disable_prompt_enhanced: Some(true),
                ..ImagesOptions::default()
            });
            let error = build(&model(), &request, &config(), false).unwrap_err();
            assert!(
                error
                    .field
                    .as_deref()
                    .unwrap()
                    .ends_with("disable_prompt_enhanced"),
                "{size:?} {ratio:?}"
            );
        }

        let mut concrete = request(Content::text("a cat"));
        concrete.options.insert(ImagesOptions {
            size: Some(ImageSize::Auto),
            aspect_ratio: Some(AspectRatio::Ratio { x: 16, y: 9 }),
            disable_prompt_enhanced: Some(true),
            ..ImagesOptions::default()
        });
        assert!(build(&model(), &concrete, &config(), false).is_ok());
    }

    #[test]
    fn inline_base64_cannot_be_streamed() {
        let mut request = request(Content::text("a cat"));
        request.options.insert(ImagesOptions {
            response_format: Some(ImageResponseFormat::B64Json),
            ..ImagesOptions::default()
        });
        let error = build(&model(), &request, &config(), true).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.field.as_deref().unwrap().ends_with("response_format"));
    }

    #[test]
    fn an_extension_collision_is_refused_and_an_unowned_extension_is_sent() {
        let mut collision = request(Content::text("a cat"));
        collision.options.insert(ImagesOptions {
            additional_parameters: std::collections::BTreeMap::from([(
                "size".to_owned(),
                json!("1x1"),
            )]),
            ..ImagesOptions::default()
        });
        let error = build(&model(), &collision, &config(), false).unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("options.minimax/images.additional_parameters.size")
        );

        let mut extension = request(Content::text("a cat"));
        extension.options.insert(ImagesOptions {
            additional_parameters: std::collections::BTreeMap::from([(
                "output_compression".to_owned(),
                json!(80),
            )]),
            ..ImagesOptions::default()
        });
        let prepared = build(&model(), &extension, &config(), false).unwrap();
        assert_eq!(body(&prepared)["output_compression"], 80);
    }

    #[test]
    fn options_are_checked_before_an_inline_image_is_encoded() {
        // The image source is unusable, and the option is invalid too. Checking shape first must
        // report the option, rather than spending the base64 encode and failing on the image.
        let mut request = request(Content::new([
            Part::Text {
                text: "edit".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
            Part::Image {
                source: MediaSource::Inline {
                    media_type: "audio/mpeg".to_owned(),
                    bytes: vec![1, 2, 3],
                },
            },
        ]));
        request.options.insert(ImagesOptions {
            n: Some(11),
            ..ImagesOptions::default()
        });
        let error = build(&model(), &request, &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.field.as_deref().unwrap().ends_with(".n"), "{error:?}");
    }

    #[test]
    fn a_request_body_over_the_reference_limit_is_refused() {
        let bytes = vec![0u8; 49 * 1024 * 1024];
        let request = request(Content::new([
            Part::Text {
                text: "edit".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
            Part::Image {
                source: MediaSource::Inline {
                    media_type: "image/png".to_owned(),
                    bytes,
                },
            },
        ]));
        // The base64 form is larger than the raw bytes, which is what the vendor's 64 MiB limit is
        // measured against.
        let error = build(&model(), &request, &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
    }

    #[test]
    fn an_image_error_names_its_content_coordinate_after_the_prompt() {
        let request = request(Content::new([
            Part::Text {
                text: "make it winter".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
            Part::Image {
                source: crate::message::MediaSource::Inline {
                    media_type: "application/octet-stream".to_owned(),
                    bytes: vec![1, 2, 3],
                },
            },
        ]));
        let error = build(&model(), &request, &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("messages[0].content[1]"));
    }
}
