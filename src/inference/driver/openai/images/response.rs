//! What the two endpoints answer with.

use base64::Engine;
use serde_json::Value;

use super::options::ImageOutputFormat;
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    Details, Field, FinishReason, GenerateResponse, ModelRef, Outcome, Receipt, Usage, Warning,
    WorkKind,
};
use crate::message::{Content, MediaSource, Message, Part, PartKind, Role};

/// Read an image answer.
///
/// The response carries no model name, so the answering model is the one the call named: unlike a
/// chat answer there is no fallback that could have answered instead.
pub(crate) fn parse(
    body: &Value,
    requested: &ModelRef,
    request_id: Option<String>,
    format: Option<ImageOutputFormat>,
) -> Result<GenerateResponse> {
    let data = body["data"].as_array().ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "the image answer carries no data array",
        )
        .at("data")
    })?;
    if data.is_empty() {
        return Err(
            Error::new(ErrorKind::Unusable, "the image answer carries no images").at("data"),
        );
    }
    let media_type = format.map_or("image/png", ImageOutputFormat::media_type);
    let mut parts = Vec::with_capacity(data.len());
    let mut warnings = Vec::new();
    for (index, image) in data.iter().enumerate() {
        match (image["b64_json"].as_str(), image["url"].as_str()) {
            (Some(""), _) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("image {index} carries empty base64 bytes"),
                )
                .at(format!("data[{index}]")));
            }
            (Some(encoded), _) => {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .map_err(|error| {
                        Error::new(
                            ErrorKind::Unusable,
                            format!("image {index} is not base64: {error}"),
                        )
                        .at(format!("data[{index}]"))
                    })?;
                if bytes.is_empty() {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        format!("image {index} carries no bytes"),
                    )
                    .at(format!("data[{index}]")));
                }
                parts.push(Part::Image {
                    source: MediaSource::Inline {
                        media_type: media_type.to_owned(),
                        bytes,
                    },
                });
            }
            (None, Some("")) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("image {index} carries an empty URL"),
                )
                .at(format!("data[{index}]")));
            }
            (None, Some(url)) => {
                // A URL is a promise with an expiry date, and downloading it here would be a second
                // network door; the caller is told rather than left to discover it.
                parts.push(Part::Image {
                    source: MediaSource::Url {
                        media_type: media_type.to_owned(),
                        url: url.to_owned(),
                    },
                });
                warnings.push(Warning {
                    field: Field::Output,
                    code: "expiring_url".to_owned(),
                    message: format!(
                        "image {index} came back as a URL, which expires; fetch it now"
                    ),
                });
            }
            (None, None) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("image {index} carries neither bytes nor a URL"),
                )
                .at(format!("data[{index}]")));
            }
        }
        if let Some(revised) = image["revised_prompt"].as_str() {
            // What was drawn is not what was asked for. Dropping this silently would hide the
            // difference between the caller's prompt and the image they got.
            warnings.push(Warning {
                field: Field::Messages,
                code: "prompt_revised".to_owned(),
                message: format!("image {index} was drawn from a revised prompt: {revised}"),
            });
        }
    }

    Ok(GenerateResponse {
        model: requested.clone(),
        message: Message {
            role: Role::Assistant,
            content: Content::new(parts),
            metadata: None,
        },
        finish: FinishReason::Stop,
        outcome: Outcome {
            receipt: Receipt {
                request_id,
                response_id: body["id"].as_str().map(str::to_owned),
            },
            usage: usage(&body["usage"], data.len()),
        },
        warnings,
    })
}

/// The account, which on this endpoint is the only one that fills the per-kind breakdown.
fn usage(value: &Value, images: usize) -> Usage {
    let mut usage = Usage {
        input_tokens: value["input_tokens"].as_u64().unwrap_or_default(),
        output_tokens: value["output_tokens"].as_u64().unwrap_or_default(),
        ..Usage::default()
    };
    usage.work.insert(WorkKind::ImagesGenerated, images as u64);
    let mut details = Details::default();
    // Each bucket is reported or it is not; a zero the provider sent is a measurement and a missing
    // one is not, which is why these are inserted only when the number is there.
    for (kind, key) in [
        (PartKind::Text, "text_tokens"),
        (PartKind::Image, "image_tokens"),
    ] {
        if let Some(count) = value["input_tokens_details"][key].as_u64() {
            details.input_kinds.insert(kind, count);
        }
        if let Some(count) = value["output_tokens_details"][key].as_u64() {
            details.output_kinds.insert(kind, count);
        }
    }
    usage.details = details;
    usage
}
