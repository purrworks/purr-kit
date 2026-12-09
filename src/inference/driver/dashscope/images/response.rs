//! A synchronous image answer, read as images rather than chat choices.
//!
//! One assistant turn carries every returned image. The alternative — treating `n` images as `n`
//! choices — would make the canonical response shape choose one and lose the rest.

use serde_json::Value;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::dashscope::media::{self, MediaKind};
use crate::inference::{
    Details, Field, FinishReason, GenerateResponse, InputTokenUsage, ModelRef, Outcome, Receipt,
    Usage, Warning, WorkKind,
};
use crate::message::{Content, MediaSource, Message, Part, Role};

/// Read one synchronous image answer.
pub(crate) fn parse(
    body: &Value,
    vendor: &str,
    requested: &ModelRef,
    request_id: Option<String>,
) -> Result<GenerateResponse> {
    let choices = body["output"]["choices"].as_array().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "the image answer carries no choices").at("output.choices")
    })?;
    if choices.len() != 1 {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!(
                "the image answer carries {} choices, and an image turn is one message",
                choices.len()
            ),
        )
        .at("output.choices"));
    }
    let message = &choices[0]["message"];
    let content = message["content"].as_array().ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "the image answer carries no content array",
        )
        .at("output.choices[0].message.content")
    })?;
    let mut parts = Vec::with_capacity(content.len());
    let mut warnings = Vec::new();
    for (index, item) in content.iter().enumerate() {
        let at = format!("output.choices[0].message.content[{index}]");
        let object = item.as_object().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "an image content item is not an object",
            )
            .at(&at)
        })?;
        let mut image = None;
        for (key, value) in object {
            match key.as_str() {
                "image" => image = Some(value),
                "type" if value.as_str() == Some("image") => {}
                "type" => {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        r#"an image content item's type is not "image""#,
                    )
                    .at(&at));
                }
                other => {
                    return Err(Error::new(
                        ErrorKind::Unusable,
                        format!(
                            "an image content item carries a {other:?} field this driver does not read"
                        ),
                    )
                    .at(&at));
                }
            }
        }
        let image = image.ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "an image content item carries no image",
            )
            .at(&at)
        })?;
        let media = media::read(image, MediaKind::Image, &at)?;
        if matches!(media.source, MediaSource::Url { .. }) {
            warnings.push(Warning {
                field: Field::Output,
                code: "expiring_url".to_owned(),
                message: format!(
                    "the image at {at} is a URL that may expire; save it if the conversation needs it"
                ),
            });
        }
        parts.push(Part::Image {
            source: media.source,
        });
    }
    if parts.is_empty() {
        return Err(
            Error::new(ErrorKind::Unusable, "the image answer carries no images")
                .at("output.choices[0].message.content"),
        );
    }
    let count = u64::try_from(parts.len()).unwrap_or(u64::MAX);

    let reported = reported_count(body)?;
    if let Some((reported, at)) = reported
        && reported != count
    {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("the answer reports {reported} images and carries {count}"),
        )
        .at(at));
    }
    if let Some(warning) = prompt_rewrite(&body["output"])? {
        warnings.push(warning);
    }

    let finish = match choices[0]["finish_reason"].as_str() {
        None | Some("stop") => FinishReason::Stop,
        Some("length") => FinishReason::Length,
        Some("content_filter") => FinishReason::ContentFilter,
        Some(other) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("the image answer stopped for a reason this crate cannot carry: {other:?}"),
            )
            .at("output.choices[0].finish_reason"));
        }
    };
    let model = match body["model"].as_str() {
        Some(name) if !name.is_empty() => {
            crate::inference::driver::model::answering_model(vendor, name).map_err(|_| {
                Error::new(
                    ErrorKind::Unusable,
                    "the answering model name is not one this crate can carry",
                )
                .at("model")
            })?
        }
        _ => requested.clone(),
    };
    let request_id = body["request_id"]
        .as_str()
        .map(str::to_owned)
        .or(request_id);
    Ok(GenerateResponse {
        model,
        message: Message {
            role: Role::Assistant,
            content: Content::new(parts),
            metadata: None,
        },
        finish,
        outcome: Outcome {
            receipt: Receipt {
                request_id,
                response_id: None,
            },
            usage: usage(&body["usage"], count)?,
        },
        warnings,
    })
}

/// The count the host reported, and where it reported it.
fn reported_count(body: &Value) -> Result<Option<(u64, &'static str)>> {
    for (path, at) in [
        (&body["output"]["image_count"], "output.image_count"),
        (&body["usage"]["image_count"], "usage.image_count"),
        (
            &body["usage"]["output_image_count"],
            "usage.output_image_count",
        ),
        (
            &body["output"]["choices"][0]["message"]["image_count"],
            "output.choices[0].message.image_count",
        ),
    ] {
        match path {
            Value::Null => {}
            value => {
                return value
                    .as_u64()
                    .map(|count| Some((count, at)))
                    .ok_or_else(|| {
                        Error::new(
                            ErrorKind::Unusable,
                            "the reported image count is not an integer",
                        )
                        .at(at)
                    });
            }
        }
    }
    Ok(None)
}

/// The rewrite status, when the host reported one.
fn prompt_rewrite(output: &Value) -> Result<Option<Warning>> {
    match output.get("rewrite_status") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(status)) if status == "not_use" => Ok(None),
        Some(Value::String(status)) if status == "success" => Ok(Some(Warning {
            field: Field::Output,
            code: "prompt_rewritten".to_owned(),
            message: "the host reported that it rewrote the prompt".to_owned(),
        })),
        Some(Value::String(status)) => Err(Error::new(
            ErrorKind::Unusable,
            format!(
                "the image answer names a rewrite status this driver does not read: {status:?}"
            ),
        )
        .at("output.rewrite_status")),
        Some(_) => Err(Error::new(
            ErrorKind::Unusable,
            "the image answer's rewrite status is not a string",
        )
        .at("output.rewrite_status")),
    }
}

/// Image usage: token fields where reported, plus the image meter this operation is billed by.
fn usage(value: &Value, images: u64) -> Result<Usage> {
    if value.is_null() {
        let mut usage = Usage::default();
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
    let input_tokens = count("input_tokens")?
        .or(count("prompt_tokens")?)
        .or(count("total_tokens")?)
        .unwrap_or(0);
    let output_tokens = count("output_tokens")?.unwrap_or(0);
    let mut details = Details::default();
    if let Some(tokens) = count("image_tokens")? {
        details
            .input_kinds
            .insert(crate::message::PartKind::Image, tokens);
    }
    let mut usage = Usage {
        input_tokens,
        output_tokens,
        input: InputTokenUsage::default(),
        details,
        ..Usage::default()
    };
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

    use serde_json::json;

    use super::*;

    fn requested() -> ModelRef {
        ModelRef::new("dashscope/qwen-image").unwrap()
    }

    fn parse_body(body: Value) -> Result<GenerateResponse> {
        parse(&body, "dashscope", &requested(), Some("req-1".to_owned()))
    }

    #[test]
    fn every_image_is_a_part_of_one_assistant_turn() {
        let body = json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": [
                    {"image": "https://example.com/a.png"},
                    {"image": "data:image/png;base64,AQID"}
                ]}
            }], "image_count": 2},
            "usage": {"input_tokens": 3, "output_tokens": 1, "image_count": 2},
            "model": "qwen-image-2026-01-01",
            "request_id": "body-1"
        });
        let answer = parse_body(body).unwrap();
        assert_eq!(answer.message.content.0.len(), 2);
        assert!(matches!(
            answer.message.content.0[1],
            Part::Image {
                source: MediaSource::Inline { .. }
            }
        ));
        assert_eq!(
            answer.outcome.usage.work.get(&WorkKind::ImagesGenerated),
            Some(&2)
        );
        assert_eq!(answer.outcome.usage.input_tokens, 3);
        assert_eq!(answer.warnings.len(), 1);
        assert_eq!(answer.warnings[0].code, "expiring_url");
        assert_eq!(answer.model.as_str(), "dashscope/qwen-image-2026-01-01");
        assert_eq!(answer.outcome.receipt.request_id.as_deref(), Some("body-1"));
    }

    #[test]
    fn base64_json_is_decoded_into_inline_bytes() {
        let body = json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {"content": [{"image": {"b64_json": "AQID"}}]}
            }]},
            "usage": {"image_count": 1}
        });
        let answer = parse_body(body).unwrap();
        assert!(matches!(
            &answer.message.content.0[0],
            Part::Image {
                source: MediaSource::Inline { bytes, .. }
            } if bytes == &[1, 2, 3]
        ));
        assert_eq!(
            answer.outcome.usage.work.get(&WorkKind::ImagesGenerated),
            Some(&1)
        );
        assert!(answer.warnings.is_empty());
    }

    #[test]
    fn a_reported_count_that_does_not_match_the_parts_is_refused() {
        let body = json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {"content": [{"image": "https://example.com/a.png"}]}
            }], "image_count": 2},
            "usage": {"image_count": 2}
        });
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("output.image_count"));
    }

    #[test]
    fn a_text_item_in_an_image_answer_is_refused() {
        let body = json!({
            "output": {"choices": [{
                "finish_reason": "stop",
                "message": {"content": [{"text": "not an image"}]}
            }]},
            "usage": {"image_count": 1}
        });
        let error = parse_body(body).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
    }

    #[test]
    fn rewrite_status_distinguishes_not_use_from_a_rewrite() {
        let not_used = json!({
            "output": {
                "rewrite_status": "not_use",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": [{"type": "image", "image": "https://example.com/a.png"}]}
                }]
            },
            "usage": {"output_image_count": 1}
        });
        let answer = parse_body(not_used).unwrap();
        assert!(
            !answer
                .warnings
                .iter()
                .any(|warning| warning.code == "prompt_rewritten")
        );

        let rewritten = json!({
            "output": {
                "rewrite_status": "success",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": [{"image": "https://example.com/a.png"}]}
                }]
            },
            "usage": {"image_count": 1}
        });
        let answer = parse_body(rewritten).unwrap();
        assert!(
            answer
                .warnings
                .iter()
                .any(|warning| warning.code == "prompt_rewritten")
        );
    }

    #[test]
    fn an_unknown_rewrite_status_is_unusable() {
        let body = json!({
            "output": {
                "rewrite_status": "brand_new",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": [{"image": "https://example.com/a.png"}]}
                }]
            },
            "usage": {"image_count": 1}
        });
        assert_eq!(parse_body(body).unwrap_err().kind, ErrorKind::Unusable);
    }

    #[test]
    fn an_empty_image_answer_or_unknown_finish_reason_is_refused() {
        let empty = json!({
            "output": {"choices": [{"finish_reason": "stop", "message": {"content": []}}]},
            "usage": {"image_count": 0}
        });
        assert_eq!(parse_body(empty).unwrap_err().kind, ErrorKind::Unusable);

        let unknown = json!({
            "output": {"choices": [{
                "finish_reason": "brand_new",
                "message": {"content": [{"image": "https://example.com/a.png"}]}
            }]},
            "usage": {"image_count": 1}
        });
        assert_eq!(parse_body(unknown).unwrap_err().kind, ErrorKind::Unusable);
    }
}
