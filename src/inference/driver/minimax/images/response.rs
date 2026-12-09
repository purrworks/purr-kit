//! An H3 image answer, read as images rather than as chat choices.
//!
//! One assistant turn carries every successful image. A failed item is not dropped: it becomes a
//! warning that names its index, code and message, and a call in which every item failed is an error
//! rather than an empty turn. A `base_resp` and `trace_id` pair is tolerated defensively at the top
//! level; the H3 documentation does not promise one, and a zero status says nothing about the images.

use serde_json::{Map, Value, json};

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::minimax::error::validate_envelope;
use crate::inference::driver::minimax::media;
use crate::inference::{
    Details, Field, FinishReason, GenerateResponse, ModelRef, Outcome, Receipt, Usage, Warning,
    WorkKind,
};
use crate::message::{Content, MediaSource, Message, Part, PartKind, Role};

use super::options::ImageOutputFormat;

/// Read one H3 image answer.
pub(crate) fn parse(
    body: &Value,
    vendor: &str,
    requested: &ModelRef,
    request_id: Option<String>,
    prompt: &str,
    requested_format: Option<ImageOutputFormat>,
) -> Result<GenerateResponse> {
    let object = body.as_object().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "the image answer is not an object").at("body")
    })?;
    validate_envelope(body, "body")?;
    for key in object.keys() {
        match key.as_str() {
            "created" | "data" | "output_format" | "usage" | "base_resp" | "trace_id" => {}
            "request_id" | "model" => {
                if object[key].as_str().is_none() && !object[key].is_null() {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        format!("the image answer's {key} is not a string"),
                    )
                    .at(key.as_str()));
                }
            }
            other => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("the image answer carries a {other:?} field this driver does not read"),
                )
                .at("body"));
            }
        }
    }
    if let Some(created) = object.get("created").filter(|value| !value.is_null())
        && created.as_u64().is_none()
    {
        return Err(Error::new(
            ErrorKind::Unusable,
            "the image answer's created timestamp is not an integer",
        )
        .at("created"));
    }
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
    let body_format = match body.get("output_format") {
        None | Some(Value::Null) => None,
        Some(Value::String(format)) => {
            media::image_media_type(Some(format), "output_format")?;
            Some(format.clone())
        }
        Some(_) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "the image answer's output format is not a string",
            )
            .at("output_format"));
        }
    };

    let mut parts = Vec::with_capacity(data.len());
    let mut warnings = Vec::new();
    let mut native_images = Vec::new();
    let mut failures: Vec<Error> = Vec::new();
    let mut successes = 0u64;
    for (index, item) in data.iter().enumerate() {
        let at = format!("data[{index}]");
        let fields = item.as_object().ok_or_else(|| {
            Error::new(ErrorKind::Unusable, "an image item is not an object").at(&at)
        })?;
        for key in fields.keys() {
            if !matches!(
                key.as_str(),
                "url"
                    | "b64_json"
                    | "size"
                    | "revised_prompt"
                    | "error"
                    | "output_format"
                    | "image_index"
            ) {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("an image item carries a {key:?} field this driver does not read"),
                )
                .at(&at));
            }
        }
        if let Some(named) = fields.get("image_index") {
            let named = named.as_u64().ok_or_else(|| {
                Error::new(ErrorKind::Unusable, "an image index is not an integer").at(&at)
            })?;
            if named != index as u64 {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("an image item at {index} names itself {named}"),
                )
                .at(&at));
            }
        }
        if let Some(error) = fields.get("error")
            && !error.is_null()
        {
            if fields.contains_key("url") || fields.contains_key("b64_json") {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "an image item carries both an image and an error",
                )
                .at(&at));
            }
            let (code, message) = item_error(error, &at)?;
            warnings.push(Warning {
                field: Field::Output,
                code: "image_failed".to_owned(),
                message: format!("image {index} failed: {message} ({code})"),
            });
            failures.push(
                crate::inference::driver::minimax::error::item_error(&code, &message).at(&at),
            );
            continue;
        }

        let format = match fields.get("output_format") {
            None | Some(Value::Null) => body_format.clone(),
            Some(Value::String(format)) => {
                media::image_media_type(Some(format), &format!("{at}.output_format"))?;
                Some(format.clone())
            }
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "an image item's output format is not a string",
                )
                .at(format!("{at}.output_format")));
            }
        }
        .or_else(|| requested_format.map(|format| format.as_str().to_owned()));
        let media_type = media::image_media_type(format.as_deref(), &at)?;

        let url = match fields.get("url") {
            None | Some(Value::Null) => None,
            Some(Value::String(url)) => Some(media::read_url(url, &format!("{at}.url"))?),
            Some(_) => {
                return Err(
                    Error::new(ErrorKind::Unusable, "an image item's URL is not a string")
                        .at(format!("{at}.url")),
                );
            }
        };
        let encoded = match fields.get("b64_json") {
            None | Some(Value::Null) => None,
            Some(Value::String(bytes)) => Some(bytes),
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "an image item's base64 bytes are not a string",
                )
                .at(format!("{at}.b64_json")));
            }
        };
        let source = match (url, encoded) {
            (Some(url), None) => {
                warnings.push(Warning {
                    field: Field::Output,
                    code: "expiring_url".to_owned(),
                    message: format!(
                        "the image at {at} is a URL that may expire; save it if the conversation \
                         needs it"
                    ),
                });
                MediaSource::Url {
                    media_type: media_type.to_owned(),
                    url: url.to_owned(),
                }
            }
            (None, Some(encoded)) => {
                let bytes = media::decode_base64(encoded, &format!("{at}.b64_json"))?;
                if bytes.is_empty() {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        "an image item carries empty base64 bytes",
                    )
                    .at(format!("{at}.b64_json")));
                }
                MediaSource::Inline {
                    media_type: media_type.to_owned(),
                    bytes,
                }
            }
            (Some(_), Some(_)) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "an image item carries both a URL and base64 bytes",
                )
                .at(&at));
            }
            (None, None) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "an image item carries neither bytes nor a URL",
                )
                .at(&at));
            }
        };
        let revised = match fields.get("revised_prompt") {
            None | Some(Value::Null) => None,
            Some(Value::String(revised)) => Some(revised.clone()),
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "an image item's revised prompt is not a string",
                )
                .at(format!("{at}.revised_prompt")));
            }
        };
        if let Some(revised) = &revised
            && revised != prompt
        {
            warnings.push(Warning {
                field: Field::Messages,
                code: "prompt_revised".to_owned(),
                message: format!("image {index} was drawn from a revised prompt: {revised}"),
            });
        }
        let size = match fields.get("size") {
            None | Some(Value::Null) => None,
            Some(Value::String(size)) if !size.is_empty() => Some(size.clone()),
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "an image item's size is not a non-empty string",
                )
                .at(format!("{at}.size")));
            }
        };
        let mut native = Map::new();
        native.insert("image_index".to_owned(), json!(index));
        if let Some(size) = &size {
            native.insert("size".to_owned(), json!(size));
        }
        if let Some(revised) = &revised {
            native.insert("revised_prompt".to_owned(), json!(revised));
        }
        if let Some(format) = &format {
            native.insert("output_format".to_owned(), json!(format));
        }
        native_images.push(Value::Object(native));
        parts.push(Part::Image { source });
        successes = successes.saturating_add(1);
    }

    if successes == 0 {
        return Err(failures.into_iter().next().unwrap_or_else(|| {
            Error::new(ErrorKind::Unusable, "the image answer carries no image").at("data")
        }));
    }

    let mut native = Map::new();
    if !native_images.is_empty() {
        native.insert("images".to_owned(), Value::Array(native_images));
    }
    if !body["usage"].is_null() {
        native.insert("usage".to_owned(), body["usage"].clone());
    }
    if let Some(created) = body.get("created").filter(|value| !value.is_null()) {
        native.insert("created".to_owned(), created.clone());
    }
    if !native.is_empty() {
        parts.push(Part::Data {
            media_type: Some("application/json".to_owned()),
            value: Value::Object(native),
        });
    }

    let model = match body["model"].as_str().filter(|name| !name.is_empty()) {
        Some(name) => {
            crate::inference::driver::model::answering_model(vendor, name).map_err(|_| {
                Error::new(
                    ErrorKind::Unusable,
                    "the answering model name is not one this crate can carry",
                )
                .at("model")
            })?
        }
        None => requested.clone(),
    };
    let request_id = match body["request_id"].as_str() {
        Some(id) if !id.is_empty() => Some(id.to_owned()),
        Some(_) => request_id,
        None => request_id,
    };
    Ok(GenerateResponse {
        model,
        message: Message {
            role: Role::Assistant,
            content: Content::new(parts),
            metadata: None,
        },
        finish: FinishReason::Stop,
        outcome: Outcome {
            receipt: Receipt {
                request_id,
                response_id: None,
            },
            usage: usage(&body["usage"], successes)?,
        },
        warnings,
    })
}

/// One item's `error` object, as its code and message.
fn item_error(value: &Value, at: &str) -> Result<(String, String)> {
    let fields = value
        .as_object()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "an image error is not an object").at(at))?;
    for key in fields.keys() {
        if !matches!(key.as_str(), "code" | "message") {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("an image error carries a {key:?} field this driver does not read"),
            )
            .at(at));
        }
    }
    let code = match fields.get("code") {
        Some(Value::String(code)) if !code.is_empty() => code.clone(),
        Some(Value::Number(code)) => code.to_string(),
        _ => {
            return Err(Error::new(ErrorKind::Unusable, "an image error carries no code").at(at));
        }
    };
    let message = match fields.get("message") {
        Some(Value::String(message)) => message.clone(),
        _ => "the provider reported a failed image".to_owned(),
    };
    Ok((code, message))
}

/// Image usage: token fields where reported, plus the image meter this operation is billed by.
pub(crate) fn usage(value: &Value, images: u64) -> Result<Usage> {
    let mut usage = Usage::default();
    if value.is_null() {
        usage.work.insert(WorkKind::ImagesGenerated, images);
        return Ok(usage);
    }
    let object = value
        .as_object()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "usage is not an object").at("usage"))?;
    let count = |key: &str| -> Result<Option<u64>> {
        match object.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value.as_u64().map(Some).ok_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    format!("the usage object's {key} is not an integer"),
                )
                .at("usage")
            }),
        }
    };
    if let Some(reported) = count("generated_images")?
        && reported != images
    {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("the answer reports {reported} images and carries {images}"),
        )
        .at("usage.generated_images"));
    }
    usage.input_tokens = count("input_tokens")?.unwrap_or_default();
    usage.output_tokens = count("output_tokens")?.unwrap_or_default();
    let mut details = Details::default();
    if let Some(input) = object.get("input_tokens_details") {
        let input = input.as_object().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "the input token details are not an object",
            )
            .at("usage.input_tokens_details")
        })?;
        for (kind, key) in [
            (PartKind::Text, "text_tokens"),
            (PartKind::Image, "image_tokens"),
        ] {
            if let Some(value) = input.get(key) {
                let count = value.as_u64().ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        format!("the input token detail {key} is not an integer"),
                    )
                    .at("usage.input_tokens_details")
                })?;
                details.input_kinds.insert(kind, count);
            }
        }
    }
    if let Some(output) = object.get("output_tokens_details") {
        let output = output.as_object().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "the output token details are not an object",
            )
            .at("usage.output_tokens_details")
        })?;
        if let Some(value) = output.get("image_tokens") {
            let count = value.as_u64().ok_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    "the output token detail image_tokens is not an integer",
                )
                .at("usage.output_tokens_details")
            })?;
            details.output_kinds.insert(PartKind::Image, count);
        }
    }
    usage.details = details;
    usage.work.insert(WorkKind::ImagesGenerated, images);
    if let Err(error) = usage.validate() {
        return Err(Error::new(ErrorKind::Unusable, error.message).at("usage"));
    }
    Ok(usage)
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    fn requested() -> ModelRef {
        ModelRef::new("minimax/MiniMax-H3-Image").unwrap()
    }

    fn parse_body(body: Value) -> Result<GenerateResponse> {
        parse(
            &body,
            "minimax",
            &requested(),
            Some("req-1".to_owned()),
            "a cat",
            None,
        )
    }

    #[test]
    fn every_success_is_a_part_and_a_failure_is_a_warning() {
        let body = json!({
            "created": 1,
            "data": [
                {
                    "url": "https://example.com/0.jpg",
                    "size": "2720x1536",
                    "revised_prompt": "a better cat"
                },
                {"error": {"code": "1027", "message": "output image failed content safety check"}}
            ],
            "output_format": "jpeg",
            "usage": {
                "generated_images": 1,
                "total_tokens": 7254,
                "input_tokens": 3174,
                "output_tokens": 4080,
                "input_tokens_details": {"text_tokens": 3174, "image_tokens": 0},
                "output_tokens_details": {"image_tokens": 4080}
            },
            "request_id": "body-1"
        });
        let answer = parse_body(body).unwrap();
        assert_eq!(answer.message.content.0.len(), 2);
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Image {
                source: MediaSource::Url { .. }
            }
        ));
        assert!(matches!(
            &answer.message.content.0[1],
            Part::Data { value, .. }
                if value["images"][0]["size"] == "2720x1536"
                    && value["images"][0]["revised_prompt"] == "a better cat"
        ));
        assert_eq!(
            answer.outcome.usage.work.get(&WorkKind::ImagesGenerated),
            Some(&1)
        );
        assert_eq!(answer.outcome.usage.input_tokens, 3174);
        assert_eq!(answer.outcome.usage.output_tokens, 4080);
        let codes: Vec<&str> = answer
            .warnings
            .iter()
            .map(|warning| warning.code.as_str())
            .collect();
        assert!(codes.contains(&"image_failed"), "{codes:?}");
        assert!(codes.contains(&"expiring_url"), "{codes:?}");
        assert!(codes.contains(&"prompt_revised"), "{codes:?}");
        assert_eq!(answer.outcome.receipt.request_id.as_deref(), Some("body-1"));
    }

    #[test]
    fn base64_json_is_decoded_and_the_requested_format_types_it() {
        let body = json!({
            "data": [{"b64_json": "AQID", "size": "1024x1024"}],
            "usage": {"generated_images": 1}
        });
        let answer = parse(
            &body,
            "minimax",
            &requested(),
            None,
            "a cat",
            Some(ImageOutputFormat::Webp),
        )
        .unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Image {
                source: MediaSource::Inline { media_type, bytes }
            } if media_type == "image/webp" && bytes == &[1, 2, 3]
        ));
        assert!(answer.warnings.is_empty());
    }

    #[test]
    fn a_zero_base_resp_and_a_trace_id_do_not_fail_a_successful_answer() {
        // H3 does not document these fields, but a gateway or the vendor's shared envelope may
        // carry them. A zero status must not turn a successful answer into an unknown-field error.
        let body = json!({
            "base_resp": {"status_code": 0, "status_msg": "success"},
            "trace_id": "t1",
            "data": [{"url": "https://example.com/a.jpg", "size": "1024x1024"}],
            "usage": {"generated_images": 1}
        });
        let answer = parse_body(body).unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Image {
                source: MediaSource::Url { .. }
            }
        ));
        assert_eq!(
            answer.outcome.usage.work.get(&WorkKind::ImagesGenerated),
            Some(&1)
        );
    }

    #[test]
    fn a_revised_prompt_equal_to_the_request_is_not_a_warning() {
        let body = json!({
            "data": [{"url": "https://example.com/a.jpg", "revised_prompt": "a cat"}],
            "usage": {"generated_images": 1}
        });
        let answer = parse_body(body).unwrap();
        assert!(
            !answer
                .warnings
                .iter()
                .any(|warning| warning.code == "prompt_revised")
        );
    }

    #[test]
    fn a_reported_count_that_does_not_match_the_parts_is_refused() {
        let body = json!({
            "data": [{"url": "https://example.com/a.jpg"}],
            "usage": {"generated_images": 2}
        });
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("usage.generated_images"));
    }

    #[test]
    fn all_items_failed_is_an_error_rather_than_an_empty_turn() {
        let body = json!({
            "data": [
                {"error": {"code": "1027", "message": "withheld"}},
                {"error": {"code": "1027", "message": "withheld"}}
            ],
            "usage": {"generated_images": 0}
        });
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Denied);
        assert_eq!(error.field.as_deref(), Some("data[0]"));
        assert!(error.message.contains("withheld"), "{error:?}");
    }

    #[test]
    fn a_text_item_or_an_unknown_field_is_refused() {
        for body in [
            json!({"data": [{"text": "not an image"}], "usage": {"generated_images": 1}}),
            json!({"data": [{"url": "https://example.com/a.jpg", "alt": "cat"}],
                "usage": {"generated_images": 1}}),
            json!({"data": [{"url": "https://example.com/a.jpg"}, {"token": 1}],
                "usage": {"generated_images": 2}}),
            json!({"data": [{"url": "https://example.com/a.jpg"}], "usage": {"generated_images": 1},
                "unknown": true}),
        ] {
            assert_eq!(parse_body(body).unwrap_err().kind, ErrorKind::Unusable);
        }
    }

    #[test]
    fn a_bare_string_in_the_url_field_is_not_read_as_bytes() {
        let body = json!({
            "data": [{"url": "AQID"}],
            "usage": {"generated_images": 1}
        });
        assert_eq!(parse_body(body).unwrap_err().kind, ErrorKind::Unusable);
    }

    #[test]
    fn an_item_that_names_a_different_index_is_refused() {
        let body = json!({
            "data": [{"url": "https://example.com/a.jpg", "image_index": 3}],
            "usage": {"generated_images": 1}
        });
        assert_eq!(parse_body(body).unwrap_err().kind, ErrorKind::Unusable);
    }
}
