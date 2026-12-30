//! An [`EmbedRequest`] and a [`Config`], turned into one native embedding body.
//!
//! The option type selects the resource, and the input is checked against the shape that resource
//! takes before any request exists. A document this route cannot carry is an error naming its
//! coordinate, never a silently skipped input that changes the vector count.

use serde_json::{Map, Value, json};

use super::options::{EmbeddingOutput, MultiModalEmbeddingOptions, TextEmbeddingOptions};
use crate::error::{Error, Result};
use crate::inference::driver::dashscope::config::{Config, Resource};
use crate::inference::driver::dashscope::media;
use crate::inference::driver::dashscope::request::Prepared;
use crate::inference::{EmbedRequest, ModelRef, ProviderOptions};
use crate::message::{Content, Part};

/// One embedding request's resource, body and expected vector count.
#[derive(Debug)]
pub(crate) struct PreparedEmbedding {
    /// What the transport sends.
    pub(crate) prepared: Prepared,
    /// How many vectors the answer must carry.
    pub(crate) expected: usize,
    /// The width every dense vector must have, when one was requested.
    pub(crate) dimensions: Option<u32>,
    /// Which vector kinds the request asked for.
    pub(crate) output: Option<EmbeddingOutput>,
}

/// Which embedding resource a call names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Route {
    /// The native text-embedding resource.
    Text,
    /// The native multimodal-embedding resource.
    MultiModal,
}

/// The parameters this driver owns on the text-embedding resource.
const TEXT_PARAMETERS: &[&str] = &["text_type", "output_type", "instruct", "dimension"];

/// The parameters this driver owns on the multimodal-embedding resource.
const MULTIMODAL_PARAMETERS: &[&str] = &[
    "enable_fusion",
    "fps",
    "instruct",
    "res_level",
    "max_video_frames",
    "dimension",
];

/// Read the resource out of a request.
pub(crate) fn route(request: &EmbedRequest) -> Result<Route> {
    let text = request.options.contains(TextEmbeddingOptions::ID);
    let multimodal = request.options.contains(MultiModalEmbeddingOptions::ID);
    if text && multimodal {
        return Err(Error::invalid(
            "this call names two embedding routes: its options belong to two operations, and only \
             one of them can run",
        )
        .at("options"));
    }
    Ok(if multimodal {
        Route::MultiModal
    } else {
        Route::Text
    })
}

/// Build one embedding request.
pub(crate) fn build(
    model: &ModelRef,
    request: &EmbedRequest,
    config: &Config,
    route: Route,
) -> Result<PreparedEmbedding> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    let dimension = dimension(request)?;
    let mut prepared = match route {
        Route::Text => text(request, model.clone(), dimension)?,
        Route::MultiModal => multimodal(request, model.clone(), dimension)?,
    };
    prepared.dimensions = dimension;
    prepared.output = output(request);
    Ok(prepared)
}

/// The requested width, refusing a zero that no vector can satisfy.
fn dimension(request: &EmbedRequest) -> Result<Option<u32>> {
    match request.dimensions {
        Some(0) => {
            Err(Error::invalid("an embedding dimension must be at least 1").at("dimensions"))
        }
        other => Ok(other),
    }
}

/// The text-embedding body.
fn text(
    request: &EmbedRequest,
    model: ModelRef,
    dimension: Option<u32>,
) -> Result<PreparedEmbedding> {
    if request.input.is_empty() {
        return Err(Error::invalid("an embedding batch cannot be empty").at("input"));
    }
    let mut texts = Vec::with_capacity(request.input.len());
    for (index, content) in request.input.iter().enumerate() {
        texts.push(text_of(content, &format!("input[{index}]"))?);
    }
    let mut parameters = Map::new();
    if let Some(dimension) = dimension {
        parameters.insert("dimension".to_owned(), json!(dimension));
    }
    if let Some(options) = request.options.get::<TextEmbeddingOptions>() {
        if let Some(text_type) = options.text_type {
            parameters.insert("text_type".to_owned(), json!(text_type.as_str()));
        }
        if let Some(output) = options.output_type {
            parameters.insert("output_type".to_owned(), json!(output.as_str()));
        }
        if let Some(instruct) = &options.instruct {
            parameters.insert("instruct".to_owned(), json!(instruct));
        }
        merge_additional(
            &mut parameters,
            &options.additional_parameters,
            TEXT_PARAMETERS,
            TextEmbeddingOptions::ID,
        )?;
    }
    Ok(PreparedEmbedding {
        prepared: Prepared {
            resource: Resource::TextEmbedding,
            body: json!({
                "model": model.name(),
                "input": {"texts": texts},
                "parameters": Value::Object(parameters),
            }),
            model,
            warnings: Vec::new(),
        },
        expected: request.input.len(),
        dimensions: None,
        output: None,
    })
}

/// The multimodal-embedding body.
fn multimodal(
    request: &EmbedRequest,
    model: ModelRef,
    dimension: Option<u32>,
) -> Result<PreparedEmbedding> {
    let options = request
        .options
        .get::<MultiModalEmbeddingOptions>()
        .cloned()
        .unwrap_or_default();
    let expected = check_multimodal_input(request, options.enable_fusion)?;
    let mut contents = Vec::new();
    for (index, content) in request.input.iter().enumerate() {
        for (part_index, part) in content.0.iter().enumerate() {
            let at = format!("input[{index}].content[{part_index}]");
            contents.push(match part {
                Part::Text { text, .. } => json!({"text": text}),
                Part::Image { source } => {
                    json!({"image": media::wire_string(source)})
                }
                Part::Video { source } => {
                    json!({"video": media::wire_string(source)})
                }
                other => {
                    return Err(Error::unsupported(format!(
                        "multimodal embeddings carry text, image and video content, not a {:?} part",
                        other.kind()
                    ))
                    .at(at));
                }
            });
        }
    }
    let mut parameters = Map::new();
    if let Some(dimension) = dimension {
        parameters.insert("dimension".to_owned(), json!(dimension));
    }
    if let Some(fusion) = options.enable_fusion {
        parameters.insert("enable_fusion".to_owned(), json!(fusion));
    }
    if let Some(fps) = options.fps {
        if !fps.is_finite() || !(0.0..=1.0).contains(&fps) {
            return Err(
                Error::invalid(format!("fps must be finite in 0..=1, got {fps}"))
                    .at(format!("options.{}.fps", MultiModalEmbeddingOptions::ID)),
            );
        }
        parameters.insert("fps".to_owned(), float(fps));
    }
    if let Some(instruct) = &options.instruct {
        parameters.insert("instruct".to_owned(), json!(instruct));
    }
    if let Some(level) = options.res_level {
        if level > 3 {
            return Err(Error::invalid("res_level is in 0..=3").at(format!(
                "options.{}.res_level",
                MultiModalEmbeddingOptions::ID
            )));
        }
        parameters.insert("res_level".to_owned(), json!(level));
    }
    if let Some(frames) = options.max_video_frames {
        if !(1..=64).contains(&frames) {
            return Err(Error::invalid("max_video_frames is in 1..=64").at(format!(
                "options.{}.max_video_frames",
                MultiModalEmbeddingOptions::ID
            )));
        }
        parameters.insert("max_video_frames".to_owned(), json!(frames));
    }
    merge_additional(
        &mut parameters,
        &options.additional_parameters,
        MULTIMODAL_PARAMETERS,
        MultiModalEmbeddingOptions::ID,
    )?;
    Ok(PreparedEmbedding {
        prepared: Prepared {
            resource: Resource::MultiModalEmbedding,
            body: json!({
                "model": model.name(),
                "input": {"contents": contents},
                "parameters": Value::Object(parameters),
            }),
            model,
            warnings: Vec::new(),
        },
        expected,
        dimensions: None,
        output: None,
    })
}

/// Check the input against the fusion rule and answer how many vectors are expected.
fn check_multimodal_input(request: &EmbedRequest, fusion: Option<bool>) -> Result<usize> {
    if request.input.is_empty() {
        return Err(Error::invalid("an embedding batch cannot be empty").at("input"));
    }
    if fusion == Some(true) {
        if request.input.len() != 1 {
            return Err(
                Error::invalid("fused multimodal embeddings take exactly one document").at("input"),
            );
        }
        let content = &request.input[0];
        if content.0.is_empty() {
            return Err(Error::invalid("a fused document cannot be empty").at("input[0]"));
        }
        for (index, part) in content.0.iter().enumerate() {
            supported(part, &format!("input[0].content[{index}]"))?;
        }
        return Ok(1);
    }
    if fusion.is_none() {
        if request.input.len() != 1 {
            return Err(Error::invalid(
                "an unfused multimodal embedding takes exactly one document; set enable_fusion \
                 explicitly to choose fused or independent vectors",
            )
            .at("input"));
        }
        if request.input[0].0.len() != 1 {
            return Err(Error::invalid(
                "an unfused multimodal document must contain exactly one part; set enable_fusion \
                 explicitly for a fused document",
            )
            .at("input[0]"));
        }
        supported(&request.input[0].0[0], "input[0].content[0]")?;
        return Ok(1);
    }
    for (index, content) in request.input.iter().enumerate() {
        if content.0.len() != 1 {
            return Err(Error::invalid(
                "an independent multimodal document must contain exactly one part",
            )
            .at(format!("input[{index}]")));
        }
        supported(&content.0[0], &format!("input[{index}].content[0]"))?;
    }
    Ok(request.input.len())
}

/// Whether a part is one of the kinds multimodal embeddings take.
fn supported(part: &Part, at: &str) -> Result<()> {
    match part {
        Part::Text { .. } | Part::Image { .. } | Part::Video { .. } => Ok(()),
        other => Err(Error::unsupported(format!(
            "multimodal embeddings carry text, image and video content, not a {:?} part",
            other.kind()
        ))
        .at(at)),
    }
}

/// One text document's prose.
fn text_of(content: &Content, at: &str) -> Result<String> {
    let mut text = String::new();
    for (index, part) in content.0.iter().enumerate() {
        match part {
            Part::Text { text: fragment, .. } => text.push_str(fragment),
            other => {
                return Err(Error::unsupported(format!(
                    "text embeddings carry text content, not a {:?} part",
                    other.kind()
                ))
                .at(format!("{at}.content[{index}]")));
            }
        }
    }
    if text.is_empty() {
        return Err(Error::invalid("an embedded text cannot be empty").at(at));
    }
    Ok(text)
}

/// Copy the extension map into parameters, refusing a key a typed field owns.
fn merge_additional(
    parameters: &mut Map<String, Value>,
    additional: &std::collections::BTreeMap<String, Value>,
    typed: &[&str],
    id: &str,
) -> Result<()> {
    for (key, value) in additional {
        if typed.contains(&key.as_str()) {
            return Err(Error::invalid(format!(
                "{key:?} is a parameter this driver owns, and an extension may not replace it"
            ))
            .at(format!("options.{id}.additional_parameters.{key}")));
        }
        parameters.insert(key.clone(), value.clone());
    }
    Ok(())
}

/// A finite `f32` as the shortest JSON number it can be written as.
fn float(value: f32) -> Value {
    match value.to_string().parse::<serde_json::Number>() {
        Ok(number) => Value::Number(number),
        Err(_) => json!(value),
    }
}

/// The output selection, when a caller asks for one.
pub(crate) fn output(request: &EmbedRequest) -> Option<EmbeddingOutput> {
    request
        .options
        .get::<TextEmbeddingOptions>()
        .and_then(|options| options.output_type)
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
    use crate::message::{Content, MediaSource, Part};

    fn model() -> ModelRef {
        ModelRef::new("dashscope/text-embedding-v4").unwrap()
    }

    fn config() -> Config {
        Config::new(Auth::Bearer("k".to_owned()), Default::default())
    }

    fn request(input: Vec<Content>, options: impl FnOnce(&mut EmbedRequest)) -> EmbedRequest {
        let mut request = EmbedRequest {
            input,
            ..EmbedRequest::default()
        };
        options(&mut request);
        request
    }

    fn text(value: &str) -> Content {
        Content::text(value)
    }

    #[test]
    fn a_text_embedding_sends_texts_and_its_typed_parameters() {
        let request = request(vec![text("one"), text("two")], |request| {
            request.dimensions = Some(512);
            request.options.insert(TextEmbeddingOptions {
                text_type: Some(super::super::options::TextType::Query),
                output_type: Some(super::super::options::EmbeddingOutput::Dense),
                instruct: Some("be brief".to_owned()),
                ..TextEmbeddingOptions::default()
            });
        });
        let prepared = build(&model(), &request, &config(), Route::Text).unwrap();
        assert_eq!(prepared.expected, 2);
        assert_eq!(prepared.prepared.resource, Resource::TextEmbedding);
        assert_eq!(prepared.prepared.body["input"]["texts"][0], "one");
        assert_eq!(prepared.prepared.body["parameters"]["dimension"], 512);
        assert_eq!(prepared.prepared.body["parameters"]["text_type"], "query");
        assert_eq!(prepared.prepared.body["parameters"]["output_type"], "dense");
        assert_eq!(prepared.prepared.body["parameters"]["instruct"], "be brief");
    }

    #[test]
    fn a_text_embedding_refuses_media_and_an_empty_document() {
        let media = request(
            vec![Content::new([Part::Image {
                source: MediaSource::Url {
                    media_type: "image/png".to_owned(),
                    url: "https://example.com/a.png".to_owned(),
                },
            }])],
            |_| {},
        );
        let error = build(&model(), &media, &config(), Route::Text).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert!(error.field.as_deref().unwrap().contains("content[0]"));

        let empty = request(vec![Content::default()], |_| {});
        let error = build(&model(), &empty, &config(), Route::Text).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("input[0]"));
    }

    #[test]
    fn fusion_is_one_document_with_many_parts() {
        let content = Content::new([
            Part::Text {
                text: "what is this?".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
            Part::Image {
                source: MediaSource::Url {
                    media_type: "image/png".to_owned(),
                    url: "https://example.com/a.png".to_owned(),
                },
            },
            Part::Video {
                source: MediaSource::Url {
                    media_type: "video/mp4".to_owned(),
                    url: "https://example.com/a.mp4".to_owned(),
                },
            },
        ]);
        let request = request(vec![content], |request| {
            request.options.insert(MultiModalEmbeddingOptions {
                enable_fusion: Some(true),
                fps: Some(1.0),
                res_level: Some(2),
                max_video_frames: Some(12),
                ..MultiModalEmbeddingOptions::default()
            });
        });
        let prepared = build(&model(), &request, &config(), Route::MultiModal).unwrap();
        assert_eq!(prepared.expected, 1);
        assert_eq!(prepared.prepared.resource, Resource::MultiModalEmbedding);
        let contents = prepared.prepared.body["input"]["contents"]
            .as_array()
            .unwrap();
        assert_eq!(contents.len(), 3);
        assert_eq!(contents[0]["text"], "what is this?");
        assert_eq!(contents[1]["image"], "https://example.com/a.png");
        assert_eq!(contents[2]["video"], "https://example.com/a.mp4");
        assert_eq!(prepared.prepared.body["parameters"]["enable_fusion"], true);
    }

    #[test]
    fn independent_mode_takes_one_part_per_document() {
        let request = request(
            vec![
                text("one"),
                Content::new([Part::Image {
                    source: MediaSource::Url {
                        media_type: "image/png".to_owned(),
                        url: "https://example.com/a.png".to_owned(),
                    },
                }]),
            ],
            |request| {
                request.options.insert(MultiModalEmbeddingOptions {
                    enable_fusion: Some(false),
                    ..MultiModalEmbeddingOptions::default()
                });
            },
        );
        let prepared = build(&model(), &request, &config(), Route::MultiModal).unwrap();
        assert_eq!(prepared.expected, 2);
        assert_eq!(
            prepared.prepared.body["input"]["contents"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn the_server_default_cannot_create_an_ambiguous_vector_count() {
        let two = request(vec![text("one"), text("two")], |request| {
            request
                .options
                .insert(MultiModalEmbeddingOptions::default());
        });
        let error = build(&model(), &two, &config(), Route::MultiModal).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);

        let many_parts = request(
            vec![Content::new([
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
            ])],
            |request| {
                request
                    .options
                    .insert(MultiModalEmbeddingOptions::default());
            },
        );
        let error = build(&model(), &many_parts, &config(), Route::MultiModal).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
    }

    #[test]
    fn the_wrong_number_of_parts_in_independent_mode_is_refused() {
        let request = request(
            vec![Content::new([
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
            ])],
            |request| {
                request.options.insert(MultiModalEmbeddingOptions {
                    enable_fusion: Some(false),
                    ..MultiModalEmbeddingOptions::default()
                });
            },
        );
        let error = build(&model(), &request, &config(), Route::MultiModal).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("input[0]"));
    }

    #[test]
    fn multimodal_ranges_include_zero_and_their_documented_bounds() {
        let valid = request(vec![text("one")], |request| {
            request.options.insert(MultiModalEmbeddingOptions {
                enable_fusion: Some(true),
                fps: Some(0.0),
                res_level: Some(0),
                max_video_frames: Some(64),
                ..MultiModalEmbeddingOptions::default()
            });
        });
        let prepared = build(&model(), &valid, &config(), Route::MultiModal).unwrap();
        let parameters = &prepared.prepared.body["parameters"];
        assert_eq!(parameters["fps"], 0.0);
        assert_eq!(parameters["res_level"], 0);
        assert_eq!(parameters["max_video_frames"], 64);

        for options in [
            MultiModalEmbeddingOptions {
                enable_fusion: Some(true),
                fps: Some(1.1),
                ..MultiModalEmbeddingOptions::default()
            },
            MultiModalEmbeddingOptions {
                enable_fusion: Some(true),
                res_level: Some(4),
                ..MultiModalEmbeddingOptions::default()
            },
            MultiModalEmbeddingOptions {
                enable_fusion: Some(true),
                max_video_frames: Some(65),
                ..MultiModalEmbeddingOptions::default()
            },
        ] {
            let invalid = request(vec![text("one")], |request| {
                request.options.insert(options);
            });
            assert!(build(&model(), &invalid, &config(), Route::MultiModal).is_err());
        }
    }

    #[test]
    fn a_zero_dimension_and_an_extension_collision_are_refused() {
        let zero = request(vec![text("one")], |request| {
            request.dimensions = Some(0);
        });
        let error = build(&model(), &zero, &config(), Route::Text).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("dimensions"));

        let collision = request(vec![text("one")], |request| {
            request.options.insert(TextEmbeddingOptions {
                additional_parameters: std::collections::BTreeMap::from([(
                    "dimension".to_owned(),
                    json!(1),
                )]),
                ..TextEmbeddingOptions::default()
            });
        });
        let error = build(&model(), &collision, &config(), Route::Text).unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/text-embedding.additional_parameters.dimension")
        );
    }

    #[test]
    fn one_embedding_extension_field_is_sent() {
        let mut additional = std::collections::BTreeMap::new();
        additional.insert("custom".to_owned(), json!(true));
        let request = request(vec![text("one")], |request| {
            request.options.insert(TextEmbeddingOptions {
                additional_parameters: additional,
                ..TextEmbeddingOptions::default()
            });
        });
        let prepared = build(&model(), &request, &config(), Route::Text).unwrap();
        assert_eq!(prepared.prepared.body["parameters"]["custom"], true);
    }

    #[test]
    fn a_model_from_another_vendor_is_refused() {
        let wrong = ModelRef::new("openai/text-embedding-3").unwrap();
        let request = request(vec![text("one")], |_| {});
        let error = build(&wrong, &request, &config(), Route::Text).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("model"));
    }
}
