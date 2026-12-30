//! A [`ModelRequest`] and a [`Config`], turned into a synchronous image body.
//!
//! The image operation reuses the conversation resource but not its shape: one user message, one
//! text prompt, and optional image parts for an edit. Everything else is refused before a request
//! exists, so an accidental conversation is never billed as an image.

use serde_json::{Map, Value, json};

use super::options::{ImagesOptions, PromptExtendMode};
use crate::error::{Error, Result};
use crate::inference::driver::dashscope::config::{Config, Resource};
use crate::inference::driver::dashscope::media;
use crate::inference::driver::dashscope::request::Prepared;
use crate::inference::{ModelRef, ModelRequest, ProviderOptions};
use crate::message::{Part, Role};

/// The parameters this driver owns on the image resource.
const IMAGE_PARAMETERS: &[&str] = &[
    "n",
    "size",
    "negative_prompt",
    "seed",
    "prompt_extend",
    "prompt_extend_mode",
    "enable_thinking",
    "watermark",
    "response_format",
];

/// Build one synchronous image request.
pub(crate) fn build(model: &ModelRef, request: &ModelRequest, config: &Config) -> Result<Prepared> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    let (prompt_and_images, has_image) = body_content(request)?;
    let options = request
        .options
        .get::<ImagesOptions>()
        .cloned()
        .unwrap_or_default();

    let mut parameters = Map::new();
    if let Some(n) = options.n {
        if n == 0 {
            return Err(
                Error::invalid("an image request must ask for at least one image")
                    .at(format!("options.{}.n", ImagesOptions::ID)),
            );
        }
        parameters.insert("n".to_owned(), json!(n));
    }
    if let Some(size) = options.size {
        if size.width == 0 || size.height == 0 {
            return Err(Error::invalid("an image size must be at least one pixel")
                .at(format!("options.{}.size", ImagesOptions::ID)));
        }
        parameters.insert("size".to_owned(), json!(size.to_wire()));
    }
    if let Some(prompt) = &options.negative_prompt {
        parameters.insert("negative_prompt".to_owned(), json!(prompt));
    }
    if let Some(seed) = options.seed {
        parameters.insert("seed".to_owned(), json!(seed));
    }
    if let Some(extend) = options.prompt_extend {
        parameters.insert("prompt_extend".to_owned(), json!(extend));
    }
    if let Some(mode) = options.prompt_extend_mode {
        if mode == PromptExtendMode::Agent && has_image {
            return Err(Error::invalid(
                "the agent prompt-extend mode is valid for text-to-image, not for an edit with an input picture",
            )
            .at(format!(
                "options.{}.prompt_extend_mode",
                ImagesOptions::ID
            )));
        }
        parameters.insert("prompt_extend_mode".to_owned(), json!(mode.as_str()));
    }
    if let Some(thinking) = options.enable_thinking {
        parameters.insert("enable_thinking".to_owned(), json!(thinking));
    }
    if let Some(watermark) = options.watermark {
        parameters.insert("watermark".to_owned(), json!(watermark));
    }
    if let Some(format) = options.response_format {
        parameters.insert("response_format".to_owned(), json!(format.as_str()));
    }
    for (key, value) in &options.additional_parameters {
        if IMAGE_PARAMETERS.contains(&key.as_str()) {
            return Err(Error::invalid(format!(
                "{key:?} is a parameter this driver owns, and an extension may not replace it"
            ))
            .at(format!(
                "options.{}.additional_parameters.{key}",
                ImagesOptions::ID
            )));
        }
        parameters.insert(key.clone(), value.clone());
    }

    Ok(Prepared {
        resource: Resource::Generation,
        body: json!({
            "model": model.name(),
            "input": {"messages": [{"role": "user", "content": prompt_and_images}]},
            "parameters": Value::Object(parameters),
        }),
        model: model.clone(),
        warnings: Vec::new(),
    })
}

/// The one user message, checked before the body is built.
fn body_content(request: &ModelRequest) -> Result<(Vec<Value>, bool)> {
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
    let mut texts = 0;
    let mut has_image = false;
    let mut content = Vec::with_capacity(message.content.0.len());
    for (index, part) in message.content.0.iter().enumerate() {
        let at = format!("messages[0].content[{index}]");
        match part {
            Part::Text { text, .. } => {
                texts += 1;
                content.push(json!({"text": text}));
            }
            Part::Image { source } => {
                has_image = true;
                content.push(json!({"image": media::wire_string(source)}));
            }
            other => {
                return Err(Error::unsupported(format!(
                    "an image operation carries a prompt and input pictures, not a {:?} part",
                    other.kind()
                ))
                .at(at));
            }
        }
    }
    if texts != 1 {
        return Err(
            Error::invalid("an image operation takes exactly one text prompt")
                .at("messages[0].content"),
        );
    }
    Ok((content, has_image))
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use serde_json::json;

    use super::*;
    use crate::ErrorKind;
    use crate::inference::driver::Auth;
    use crate::message::{Content, MediaSource, ToolDefinition};

    fn model() -> ModelRef {
        ModelRef::new("dashscope/qwen-image").unwrap()
    }

    fn config() -> Config {
        Config::new(Auth::Bearer("k".to_owned()), Default::default())
    }

    fn request(content: Content) -> ModelRequest {
        ModelRequest {
            messages: std::sync::Arc::from([crate::message::Message {
                role: Role::User,
                content,
                metadata: None,
            }]),
            ..ModelRequest::default()
        }
    }

    fn options() -> ImagesOptions {
        ImagesOptions {
            n: Some(2),
            size: Some(super::super::options::ImageSize {
                width: 1024,
                height: 768,
            }),
            negative_prompt: Some("blurry".to_owned()),
            seed: Some(7),
            prompt_extend: Some(true),
            prompt_extend_mode: Some(super::super::options::PromptExtendMode::Agent),
            enable_thinking: Some(true),
            watermark: Some(false),
            response_format: Some(super::super::options::ImageResponseFormat::B64Json),
            ..ImagesOptions::default()
        }
    }

    #[test]
    fn text_to_image_has_one_prompt_and_the_typed_parameters() {
        let mut request = request(Content::text("a cat"));
        request.options.insert(options());
        let prepared = build(&model(), &request, &config()).unwrap();
        assert_eq!(prepared.resource, Resource::Generation);
        assert_eq!(
            prepared.body["input"]["messages"][0]["content"][0]["text"],
            "a cat"
        );
        assert_eq!(prepared.body["parameters"]["n"], 2);
        assert_eq!(prepared.body["parameters"]["size"], "1024*768");
        assert_eq!(prepared.body["parameters"]["negative_prompt"], "blurry");
        assert_eq!(prepared.body["parameters"]["seed"], 7);
        assert_eq!(prepared.body["parameters"]["prompt_extend"], true);
        assert_eq!(prepared.body["parameters"]["prompt_extend_mode"], "agent");
        assert_eq!(prepared.body["parameters"]["enable_thinking"], true);
        assert_eq!(prepared.body["parameters"]["watermark"], false);
        assert_eq!(prepared.body["parameters"]["response_format"], "b64_json");
    }

    #[test]
    fn editing_carries_pictures_beside_the_one_prompt() {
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
        ]));
        request.options.insert(ImagesOptions::default());
        let prepared = build(&model(), &request, &config()).unwrap();
        let content = prepared.body["input"]["messages"][0]["content"]
            .as_array()
            .unwrap();
        assert_eq!(content[0]["text"], "make it blue");
        assert_eq!(content[1]["image"], "data:image/png;base64,AQID");
    }

    #[test]
    fn the_agent_prompt_mode_is_refused_for_an_edit_with_an_input_picture() {
        let mut request = request(Content::new([
            Part::Text {
                text: "make it blue".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
            Part::Image {
                source: MediaSource::Url {
                    media_type: "image/png".to_owned(),
                    url: "https://example.com/a.png".to_owned(),
                },
            },
        ]));
        request.options.insert(ImagesOptions {
            prompt_extend_mode: Some(super::super::options::PromptExtendMode::Agent),
            ..ImagesOptions::default()
        });
        let error = build(&model(), &request, &config()).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/images.prompt_extend_mode")
        );
    }

    #[test]
    fn an_empty_image_count_or_size_is_refused() {
        let mut zero = request(Content::text("a cat"));
        zero.options.insert(ImagesOptions {
            n: Some(0),
            ..ImagesOptions::default()
        });
        let error = build(&model(), &zero, &config()).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.field.as_deref().unwrap().ends_with("n"));

        let mut bad_size = request(Content::text("a cat"));
        bad_size.options.insert(ImagesOptions {
            size: Some(super::super::options::ImageSize {
                width: 0,
                height: 1,
            }),
            ..ImagesOptions::default()
        });
        let error = build(&model(), &bad_size, &config()).unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("size"));
    }

    #[test]
    fn history_tools_instructions_and_other_media_are_refused() {
        let mut history = request(Content::text("a cat"));
        history.messages = std::sync::Arc::from([
            crate::message::Message::user("earlier"),
            crate::message::Message::user("a cat"),
        ]);
        assert_eq!(
            build(&model(), &history, &config())
                .unwrap_err()
                .field
                .as_deref(),
            Some("messages")
        );

        let mut tools = request(Content::text("a cat"));
        tools.tools = std::sync::Arc::from([ToolDefinition {
            name: crate::message::ToolName::new("read").unwrap(),
            description: "read".to_owned(),
            input_schema: json!({"type": "object"}),
        }]);
        assert_eq!(
            build(&model(), &tools, &config())
                .unwrap_err()
                .field
                .as_deref(),
            Some("tools")
        );

        let mut instructions = request(Content::text("a cat"));
        instructions.instructions = Some(std::sync::Arc::new(Content::text("be brief")));
        assert_eq!(
            build(&model(), &instructions, &config())
                .unwrap_err()
                .field
                .as_deref(),
            Some("instructions")
        );

        let unsupported = request(Content::new([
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
            build(&model(), &unsupported, &config()).unwrap_err().kind,
            ErrorKind::Unsupported
        );
    }

    #[test]
    fn an_extension_collision_is_refused() {
        let mut request = request(Content::text("a cat"));
        request.options.insert(ImagesOptions {
            additional_parameters: std::collections::BTreeMap::from([(
                "size".to_owned(),
                json!("1*1"),
            )]),
            ..ImagesOptions::default()
        });
        let error = build(&model(), &request, &config()).unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/images.additional_parameters.size")
        );
    }

    #[test]
    fn exactly_one_prompt_is_required() {
        let request = request(Content::new([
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
        let error = build(&model(), &request, &config()).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("messages[0].content"));
    }

    #[test]
    fn a_model_from_another_vendor_is_refused() {
        let wrong = ModelRef::new("openai/qwen-image").unwrap();
        let error = build(&wrong, &request(Content::text("a cat")), &config()).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("model"));
    }
}
