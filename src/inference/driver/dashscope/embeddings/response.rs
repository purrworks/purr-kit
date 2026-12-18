//! A native embedding answer, read without flattening what it carries.
//!
//! A dense vector is not the whole answer: sparse entries, a modality and an index are facts a
//! caller can need, and a canonical `EmbedResponse` has room for one dense vector per document. The
//! native types below keep all of it, in the order the host indexed it.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::{Details, InputTokenUsage, ModelRef, Outcome, Receipt, Usage};
use crate::message::PartKind;

/// One sparse entry in an embedding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseEmbedding {
    /// The token's index in the model's vocabulary.
    pub index: u32,
    /// The entry's weight.
    pub value: f32,
    /// The token itself, when the host reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
}

/// The content label a native embedding reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeModality {
    /// Text content.
    Text,
    /// Image content.
    Image,
    /// Video content.
    Video,
    /// A vector the host labels as a fusion.
    Fused,
    /// The host's other spelling of a fusion.
    Fusion,
    /// A vision-language vector, as the embedding models name it.
    Vl,
}

impl NativeModality {
    /// The word the wire uses.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Video => "video",
            Self::Fused => "fused",
            Self::Fusion => "fusion",
            Self::Vl => "vl",
        }
    }
}

/// One embedding, as the native resource returned it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeEmbedding {
    /// The document's index, restored to input order.
    pub index: u32,
    /// The dense vector, when one was returned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector: Option<Vec<f32>>,
    /// The sparse entries, when any were returned.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sparse: Vec<SparseEmbedding>,
    /// Which kind of content this embedding describes, when the host named one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modality: Option<NativeModality>,
}

/// A whole native embedding answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeEmbeddingResponse {
    /// Which model produced the vectors.
    pub model: ModelRef,
    /// Every embedding, sorted by its native index.
    pub embeddings: Vec<NativeEmbedding>,
    /// Which model answered, and what the batch spent.
    pub outcome: Outcome,
}

/// Read one native embedding answer.
pub(crate) fn parse(
    body: &Value,
    vendor: &str,
    requested: &ModelRef,
    header_request_id: Option<String>,
    expected: usize,
    output: Option<super::options::EmbeddingOutput>,
    dimensions: Option<u32>,
) -> Result<NativeEmbeddingResponse> {
    let embeddings = body["output"]["embeddings"].as_array().ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "the answer carries no output.embeddings array",
        )
        .at("output.embeddings")
    })?;
    if embeddings.len() != expected {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!(
                "{expected} documents were embedded into {} vectors",
                embeddings.len()
            ),
        )
        .at("output.embeddings"));
    }
    let mut indexed: BTreeMap<u32, NativeEmbedding> = BTreeMap::new();
    for (position, value) in embeddings.iter().enumerate() {
        let at = format!("output.embeddings[{position}]");
        let embedding = embedding(value, &at)?;
        if indexed.insert(embedding.index, embedding).is_some() {
            return Err(
                Error::new(ErrorKind::Unusable, "two embeddings share an index")
                    .at("output.embeddings"),
            );
        }
    }
    for index in 0..expected {
        let index = u32::try_from(index).map_err(|_| {
            Error::new(
                ErrorKind::Unusable,
                "the expected vector count is too large",
            )
            .at("vectors")
        })?;
        if !indexed.contains_key(&index) {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("the answer has no embedding for index {index}"),
            )
            .at("output.embeddings"));
        }
    }
    if let Some(index) = indexed.keys().find(|index| **index >= expected as u32) {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("the answer names embedding index {index}, outside the input range"),
        )
        .at("output.embeddings"));
    }

    for embedding in indexed.values() {
        let at = format!("output.embeddings[{}]", embedding.index);
        match output {
            Some(super::options::EmbeddingOutput::Dense) if embedding.vector.is_none() => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "the answer carries no dense vector, which this request asked for",
                )
                .at(format!("{at}.embedding")));
            }
            Some(super::options::EmbeddingOutput::Sparse) if embedding.sparse.is_empty() => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "the answer carries no sparse entries, which this request asked for",
                )
                .at(format!("{at}.sparse_embedding")));
            }
            Some(super::options::EmbeddingOutput::DenseAndSparse) if embedding.vector.is_none() => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "the answer carries no dense vector, which this request asked for",
                )
                .at(format!("{at}.embedding")));
            }
            Some(super::options::EmbeddingOutput::DenseAndSparse)
                if embedding.sparse.is_empty() =>
            {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    "the answer carries no sparse entries, which this request asked for",
                )
                .at(format!("{at}.sparse_embedding")));
            }
            Some(_) | None => {}
        }
        if let (Some(width), Some(vector)) = (dimensions, &embedding.vector)
            && vector.len() != width as usize
        {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "the vector has {} dimensions, and {width} were requested",
                    vector.len()
                ),
            )
            .at(format!("{at}.embedding")));
        }
    }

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
        .or(header_request_id);
    Ok(NativeEmbeddingResponse {
        model,
        embeddings: indexed.into_values().collect(),
        outcome: Outcome {
            receipt: Receipt {
                request_id,
                response_id: None,
            },
            usage: usage(&body["usage"])?,
        },
    })
}

/// One embedding object.
fn embedding(value: &Value, at: &str) -> Result<NativeEmbedding> {
    let object = value
        .as_object()
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "an embedding is not an object").at(at))?;
    let index = object
        .get("index")
        .or_else(|| object.get("text_index"))
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| Error::new(ErrorKind::Unusable, "an embedding carries no index").at(at))?;
    let vector = match object
        .get("embedding")
        .or_else(|| object.get("dense_embedding"))
    {
        None | Some(Value::Null) => None,
        Some(Value::Array(values)) => Some(dense(values, at)?),
        Some(_) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "an embedding's dense vector is not an array",
            )
            .at(format!("{at}.embedding")));
        }
    };
    let sparse = match object
        .get("sparse_embedding")
        .or_else(|| object.get("sparse"))
    {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(entries)) => entries
            .iter()
            .enumerate()
            .map(|(position, entry)| sparse_entry(entry, at, position))
            .collect::<Result<Vec<_>>>()?,
        Some(_) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "an embedding's sparse_embedding is not an array",
            )
            .at(format!("{at}.sparse_embedding")));
        }
    };
    let modality = match object.get("type").or_else(|| object.get("modality")) {
        None | Some(Value::Null) => None,
        Some(Value::String(word)) => Some(match word.as_str() {
            "text" => NativeModality::Text,
            "image" => NativeModality::Image,
            "video" => NativeModality::Video,
            "fused" => NativeModality::Fused,
            "fusion" => NativeModality::Fusion,
            "vl" => NativeModality::Vl,
            other => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("the embedding names a modality this driver does not read: {other:?}"),
                )
                .at(format!("{at}.type")));
            }
        }),
        Some(_) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "an embedding's modality is not a string",
            )
            .at(format!("{at}.type")));
        }
    };
    if vector.is_none() && sparse.is_empty() {
        return Err(Error::new(
            ErrorKind::Unusable,
            "an embedding carries neither a dense vector nor sparse entries",
        )
        .at(at));
    }
    Ok(NativeEmbedding {
        index,
        vector,
        sparse,
        modality,
    })
}

/// A dense vector, refusing a coordinate that is not a finite number.
fn dense(values: &[Value], at: &str) -> Result<Vec<f32>> {
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            coordinate(value).map_err(|message| {
                Error::new(ErrorKind::Unusable, message).at(format!("{at}.embedding[{index}]"))
            })
        })
        .collect()
}

/// One finite coordinate, or the reason it is refused.
fn coordinate(value: &Value) -> std::result::Result<f32, &'static str> {
    let number = value
        .as_f64()
        .ok_or("an embedding coordinate is not a number")?;
    let narrowed = number as f32;
    if !number.is_finite() || !narrowed.is_finite() {
        return Err("an embedding coordinate is not finite");
    }
    Ok(narrowed)
}

/// One sparse entry.
fn sparse_entry(value: &Value, parent: &str, position: usize) -> Result<SparseEmbedding> {
    let at = || format!("{parent}.sparse_embedding[{position}]");
    let object = value.as_object().ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "a sparse entry is not an object").at(at())
    })?;
    for key in object.keys() {
        if !matches!(key.as_str(), "index" | "value" | "token") {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("a sparse entry carries a {key:?} field this driver does not read"),
            )
            .at(at()));
        }
    }
    let index = object
        .get("index")
        .and_then(Value::as_u64)
        .and_then(|index| u32::try_from(index).ok())
        .ok_or_else(|| {
            Error::new(ErrorKind::Unusable, "a sparse entry carries no index").at(at())
        })?;
    let value = coordinate(object.get("value").unwrap_or(&Value::Null)).map_err(|message| {
        Error::new(ErrorKind::Unusable, message).at(format!("{}.value", at()))
    })?;
    let token = match object.get("token") {
        None | Some(Value::Null) => None,
        Some(Value::String(token)) => Some(token.clone()),
        Some(_) => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a sparse entry's token is not a string",
            )
            .at(format!("{}.token", at())));
        }
    };
    Ok(SparseEmbedding {
        index,
        value,
        token,
    })
}

/// One embedding call's usage, normalised only where the host's words are unambiguous.
pub(crate) fn usage(value: &Value) -> Result<Usage> {
    if value.is_null() {
        return Ok(Usage::default());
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
    let input = count("input_tokens")?;
    let prompt = count("prompt_tokens")?;
    let total = count("total_tokens")?;
    let text = count("text_tokens")?;
    let image = count("image_tokens")?;
    let video = count("video_tokens")?;
    let output = count("output_tokens")?.unwrap_or(0);

    let declared = input.or(prompt);
    let mut input_tokens = declared.or(total).unwrap_or(0);
    let mut input_kinds = std::collections::BTreeMap::new();
    if let Some(text) = text {
        input_kinds.insert(PartKind::Text, text);
    }
    if let Some(image) = image {
        input_kinds.insert(PartKind::Image, image);
    }
    if let Some(video) = video {
        input_kinds.insert(PartKind::Video, video);
    }
    // Some multimodal models report text `input_tokens` and image tokens separately; when the
    // published total accounts for both, that total is the inclusive input count. Without a total
    // the relation is not stated, so the declared input stays as reported rather than being guessed.
    if let (Some(declared), Some(image)) = (declared, image) {
        if total.is_some_and(|total| declared.saturating_add(image) == total) {
            input_tokens = total.unwrap_or(input_tokens);
        } else if text == Some(declared) || (text.is_none() && image > declared) {
            // The declared input is text only, or the image count cannot fit inside it, so the
            // separate image meter is additional rather than already included.
            input_tokens = declared.saturating_add(image);
        }
    } else if declared.is_none() && total.is_none() {
        input_tokens = text.unwrap_or(0).saturating_add(image.unwrap_or(0));
        input_tokens = input_tokens.saturating_add(video.unwrap_or(0));
    }
    let cache_read = count("cached_tokens")?.or(count("cache_read_tokens")?);
    let cache_write = count("cache_creation_input_tokens")?.or(count("cache_write_tokens")?);
    let usage = Usage {
        input_tokens,
        output_tokens: output,
        input: InputTokenUsage {
            cache_read_tokens: cache_read,
            cache_write_tokens: cache_write,
            uncached_tokens: match (cache_read, cache_write) {
                (Some(read), Some(write)) => {
                    let accounted = read.saturating_add(write);
                    if accounted > input_tokens {
                        return Err(Error::new(
                            ErrorKind::Unusable,
                            "cache tokens exceed the prompt total",
                        )
                        .at("usage"));
                    }
                    Some(input_tokens - accounted)
                }
                _ => None,
            },
        },
        details: Details {
            input_kinds,
            ..Details::default()
        },
        ..Usage::default()
    };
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
        ModelRef::new("dashscope/text-embedding-v4").unwrap()
    }

    fn parse_body(body: Value, expected: usize) -> Result<NativeEmbeddingResponse> {
        parse_with(body, expected, None, None)
    }

    fn parse_with(
        body: Value,
        expected: usize,
        output: Option<super::super::options::EmbeddingOutput>,
        dimensions: Option<u32>,
    ) -> Result<NativeEmbeddingResponse> {
        parse(
            &body,
            "dashscope",
            &requested(),
            Some("req-1".to_owned()),
            expected,
            output,
            dimensions,
        )
    }

    #[test]
    fn embeddings_are_restored_to_input_order_and_sparse_entries_are_kept() {
        let body = json!({
            "output": {"embeddings": [
                {"index": 1, "embedding": [0.5, 0.25], "type": "image",
                 "sparse_embedding": [{"index": 4, "value": 0.75, "token": "cat"}]},
                {"index": 0, "embedding": [1.0, 2.0], "type": "text"}
            ]},
            "usage": {"total_tokens": 7},
            "model": "text-embedding-v4-2026-01-01",
            "request_id": "body-1"
        });
        let answer = parse_body(body, 2).unwrap();
        assert_eq!(answer.embeddings[0].index, 0);
        assert_eq!(answer.embeddings[1].index, 1);
        assert_eq!(answer.embeddings[1].vector, Some(vec![0.5, 0.25]));
        assert_eq!(answer.embeddings[1].modality, Some(NativeModality::Image));
        assert_eq!(answer.embeddings[1].sparse.len(), 1);
        assert_eq!(answer.embeddings[1].sparse[0].token.as_deref(), Some("cat"));
        assert_eq!(answer.outcome.usage.input_tokens, 7);
        assert_eq!(answer.outcome.usage.output_tokens, 0);
        assert_eq!(answer.outcome.receipt.request_id.as_deref(), Some("body-1"));
        assert_eq!(
            answer.model.as_str(),
            "dashscope/text-embedding-v4-2026-01-01"
        );
    }

    #[test]
    fn a_text_index_is_an_index_too() {
        let body = json!({
            "output": {"embeddings": [{"text_index": 0, "embedding": [1.0]}]},
            "usage": {"total_tokens": 1}
        });
        let answer = parse_body(body, 1).unwrap();
        assert_eq!(answer.embeddings[0].index, 0);
        assert_eq!(answer.embeddings[0].modality, None);
    }

    #[test]
    fn missing_duplicate_out_of_range_and_count_mismatches_are_refused() {
        let missing = json!({
            "output": {"embeddings": [{"index": 0, "embedding": [1.0]}]},
            "usage": {"total_tokens": 1}
        });
        assert_eq!(
            parse_body(missing, 2).unwrap_err().kind,
            ErrorKind::Unusable
        );

        let duplicate = json!({
            "output": {"embeddings": [
                {"index": 0, "embedding": [1.0]},
                {"index": 0, "embedding": [2.0]}
            ]},
            "usage": {"total_tokens": 2}
        });
        assert_eq!(
            parse_body(duplicate, 2).unwrap_err().kind,
            ErrorKind::Unusable
        );

        let outside = json!({
            "output": {"embeddings": [{"index": 2, "embedding": [1.0]}]},
            "usage": {"total_tokens": 1}
        });
        assert_eq!(
            parse_body(outside, 1).unwrap_err().kind,
            ErrorKind::Unusable
        );

        let too_many = json!({
            "output": {"embeddings": [
                {"index": 0, "embedding": [1.0]},
                {"index": 1, "embedding": [2.0]}
            ]},
            "usage": {"total_tokens": 2}
        });
        assert_eq!(
            parse_body(too_many, 1).unwrap_err().kind,
            ErrorKind::Unusable
        );
    }

    #[test]
    fn a_non_finite_coordinate_or_sparse_value_is_refused() {
        let dense = json!({
            "output": {"embeddings": [{"index": 0, "embedding": [null, 1.0]}]},
            "usage": {"total_tokens": 1}
        });
        assert_eq!(parse_body(dense, 1).unwrap_err().kind, ErrorKind::Unusable);

        let sparse = json!({
            "output": {"embeddings": [{"index": 0, "sparse_embedding": [
                {"index": 0, "value": "NaN"}
            ]}]},
            "usage": {"total_tokens": 1}
        });
        assert_eq!(parse_body(sparse, 1).unwrap_err().kind, ErrorKind::Unusable);
    }

    #[test]
    fn coordinate_errors_keep_the_exact_dimension_and_sparse_entry_field() {
        let dense = json!({
            "output": {"embeddings": [{"index": 0, "embedding": [1.0, "NaN"]}]},
            "usage": {"total_tokens": 1}
        });
        let error = parse_body(dense, 1).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(
            error.field.as_deref(),
            Some("output.embeddings[0].embedding[1]")
        );

        let not_finite = json!({
            "output": {"embeddings": [{"index": 0, "embedding": [1.0, null]}]},
            "usage": {"total_tokens": 1}
        });
        let error = parse_body(not_finite, 1).unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("output.embeddings[0].embedding[1]")
        );

        let sparse_without_index = json!({
            "output": {"embeddings": [{"index": 0, "sparse_embedding": [
                {"value": 1.0}
            ]}]},
            "usage": {"total_tokens": 1}
        });
        let error = parse_body(sparse_without_index, 1).unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("output.embeddings[0].sparse_embedding[0]")
        );

        let sparse_value = json!({
            "output": {"embeddings": [{"index": 0, "sparse_embedding": [
                {"index": 0, "value": "NaN"}
            ]}]},
            "usage": {"total_tokens": 1}
        });
        let error = parse_body(sparse_value, 1).unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("output.embeddings[0].sparse_embedding[0].value")
        );

        let sparse_token = json!({
            "output": {"embeddings": [{"index": 0, "sparse_embedding": [
                {"index": 0, "value": 1.0, "token": 7}
            ]}]},
            "usage": {"total_tokens": 1}
        });
        let error = parse_body(sparse_token, 1).unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("output.embeddings[0].sparse_embedding[0].token")
        );
    }

    #[test]
    fn fusion_fused_and_vl_labels_are_preserved_exactly() {
        for (word, expected) in [
            ("fusion", NativeModality::Fusion),
            ("fused", NativeModality::Fused),
            ("vl", NativeModality::Vl),
        ] {
            let body = json!({
                "output": {"embeddings": [{"index": 0, "embedding": [1.0], "type": word}]},
                "usage": {"total_tokens": 1}
            });
            let answer = parse_body(body, 1).unwrap();
            assert_eq!(answer.embeddings[0].modality, Some(expected), "{word}");
        }
    }

    #[test]
    fn an_unknown_modality_or_sparse_field_is_refused_rather_than_dropped() {
        let modality = json!({
            "output": {"embeddings": [{"index": 0, "embedding": [1.0], "type": "audio"}]},
            "usage": {"total_tokens": 1}
        });
        assert_eq!(
            parse_body(modality, 1).unwrap_err().kind,
            ErrorKind::Unusable
        );

        let sparse = json!({
            "output": {"embeddings": [{"index": 0, "sparse_embedding": [
                {"index": 0, "value": 1.0, "weight": 2.0}
            ]}]},
            "usage": {"total_tokens": 1}
        });
        assert_eq!(parse_body(sparse, 1).unwrap_err().kind, ErrorKind::Unusable);
    }

    #[test]
    fn usage_shapes_keep_only_what_the_host_stated() {
        let total = usage(&json!({"total_tokens": 9})).unwrap();
        assert_eq!(total.input_tokens, 9);
        assert_eq!(total.output_tokens, 0);

        let prompt = usage(&json!({"prompt_tokens": 4, "total_tokens": 4})).unwrap();
        assert_eq!(prompt.input_tokens, 4);

        let separate = usage(&json!({
            "input_tokens": 3,
            "image_tokens": 2,
            "total_tokens": 5
        }))
        .unwrap();
        assert_eq!(separate.input_tokens, 5);
        assert_eq!(
            separate.details.input_kinds.get(&PartKind::Image).copied(),
            Some(2)
        );

        let text_only_input = usage(&json!({
            "input_tokens": 3,
            "text_tokens": 3,
            "image_tokens": 2
        }))
        .unwrap();
        assert_eq!(text_only_input.input_tokens, 5);

        let empty = usage(&Value::Null).unwrap();
        assert_eq!(empty, Usage::default());
    }

    #[test]
    fn requested_output_kinds_are_enforced_per_embedding() {
        use super::super::options::EmbeddingOutput;

        let sparse_only = json!({
            "output": {"embeddings": [{"index": 0, "sparse_embedding": [
                {"index": 0, "value": 1.0}
            ]}]},
            "usage": {"total_tokens": 1}
        });
        let error = parse_with(sparse_only, 1, Some(EmbeddingOutput::Dense), None).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(
            error.field.as_deref(),
            Some("output.embeddings[0].embedding")
        );

        let dense_only = json!({
            "output": {"embeddings": [{"index": 0, "embedding": [1.0]}]},
            "usage": {"total_tokens": 1}
        });
        let error = parse_with(dense_only, 1, Some(EmbeddingOutput::Sparse), None).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(
            error.field.as_deref(),
            Some("output.embeddings[0].sparse_embedding")
        );

        let both = json!({
            "output": {"embeddings": [{"index": 0, "embedding": [1.0],
                "sparse_embedding": [{"index": 0, "value": 1.0}]}]},
            "usage": {"total_tokens": 1}
        });
        assert!(parse_with(both.clone(), 1, Some(EmbeddingOutput::DenseAndSparse), None).is_ok());
        assert!(parse_with(both.clone(), 1, Some(EmbeddingOutput::Sparse), None).is_ok());
        assert!(parse_with(both, 1, Some(EmbeddingOutput::Dense), None).is_ok());

        let missing_dense = json!({
            "output": {"embeddings": [{"index": 0, "sparse_embedding": [
                {"index": 0, "value": 1.0}
            ]}]},
            "usage": {"total_tokens": 1}
        });
        assert_eq!(
            parse_with(
                missing_dense,
                1,
                Some(EmbeddingOutput::DenseAndSparse),
                None
            )
            .unwrap_err()
            .kind,
            ErrorKind::Unusable
        );
        let missing_sparse = json!({
            "output": {"embeddings": [{"index": 0, "embedding": [1.0]}]},
            "usage": {"total_tokens": 1}
        });
        assert_eq!(
            parse_with(
                missing_sparse,
                1,
                Some(EmbeddingOutput::DenseAndSparse),
                None
            )
            .unwrap_err()
            .kind,
            ErrorKind::Unusable
        );
    }

    #[test]
    fn requested_width_is_checked_for_every_dense_vector() {
        let too_wide = json!({
            "output": {"embeddings": [{"index": 0, "embedding": [1.0, 2.0]}]},
            "usage": {"total_tokens": 1}
        });
        let error = parse_with(too_wide, 1, None, Some(1)).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(
            error.field.as_deref(),
            Some("output.embeddings[0].embedding")
        );

        let right = json!({
            "output": {"embeddings": [{"index": 0, "embedding": [1.0, 2.0]}]},
            "usage": {"total_tokens": 1}
        });
        assert!(parse_with(right, 1, None, Some(2)).is_ok());

        let sparse = json!({
            "output": {"embeddings": [{"index": 0, "sparse_embedding": [
                {"index": 0, "value": 1.0}
            ]}]},
            "usage": {"total_tokens": 1}
        });
        assert!(parse_with(sparse, 1, None, Some(64)).is_ok());
    }

    #[test]
    fn a_sparse_only_answer_is_not_a_dense_answer() {
        let body = json!({
            "output": {"embeddings": [{"index": 0, "sparse_embedding": [
                {"index": 0, "value": 1.0}
            ]}]},
            "usage": {"total_tokens": 1}
        });
        let answer = parse_body(body, 1).unwrap();
        assert_eq!(answer.embeddings[0].vector, None);
        assert_eq!(answer.embeddings[0].sparse.len(), 1);
    }
}
