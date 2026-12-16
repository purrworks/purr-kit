//! What the endpoint answers with.

use serde_json::Value;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::{EmbedResponse, ModelRef, Outcome, Receipt, Usage};

/// Read a batch of vectors.
///
/// The wire does not promise that `data` arrives in the order the documents were sent, and
/// [`EmbedResponse::vectors`] promises it does, so every vector is put back under its `index` before
/// the response exists.
pub(crate) fn parse(
    body: &Value,
    vendor: &str,
    requested: &ModelRef,
    request_id: Option<String>,
) -> Result<EmbedResponse> {
    let data = body["data"].as_array().ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "the embedding answer carries no data array",
        )
        .at("data")
    })?;
    let mut indexed = Vec::with_capacity(data.len());
    for (position, entry) in data.iter().enumerate() {
        let index = entry["index"].as_u64().ok_or_else(|| {
            // Without the index there is no way back to the document this vector belongs to, and a
            // vector filed under the wrong document is worse than a refusal.
            Error::new(ErrorKind::Unusable, "an embedding carries no index")
                .at(format!("data[{position}].index"))
        })?;
        let coordinates = entry["embedding"].as_array().ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                format!("embedding {position} carries no vector"),
            )
            .at(format!("data[{position}].embedding"))
        })?;
        let mut vector = Vec::with_capacity(coordinates.len());
        for (coordinate, value) in coordinates.iter().enumerate() {
            let number = value.as_f64().ok_or_else(|| {
                Error::new(
                    ErrorKind::Unusable,
                    format!("embedding {position} has a coordinate that is not a number"),
                )
                .at(format!("data[{position}].embedding[{coordinate}]"))
            })?;
            let narrowed = number as f32;
            if !narrowed.is_finite() {
                // A number the vector's own type cannot hold arrives as an infinity, and an
                // infinity poisons every distance computed from it without ever failing.
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("embedding {position} has a coordinate beyond what f32 can hold"),
                )
                .at(format!("data[{position}].embedding[{coordinate}]")));
            }
            vector.push(narrowed);
        }
        indexed.push((index, vector));
    }
    indexed.sort_by_key(|(index, _)| *index);
    // A count that agrees is not a permutation: the door compares how many vectors came back with
    // how many documents were sent, so two vectors under one index would pass it while a document
    // silently received another's vector. One place per document is what this answer must be.
    for (position, (index, _)) in indexed.iter().enumerate() {
        if *index != position as u64 {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("an embedding is indexed {index} where document {position} was expected"),
            )
            .at("data"));
        }
    }

    let model = match body["model"].as_str() {
        Some(answered) if !answered.is_empty() => {
            crate::inference::driver::model::answering_model(vendor, answered).map_err(|_| {
                Error::new(
                    ErrorKind::Unusable,
                    "the answering model name is not one this crate can carry",
                )
                .at("model")
            })?
        }
        Some(_) | None => requested.clone(),
    };
    Ok(EmbedResponse {
        model,
        vectors: indexed.into_iter().map(|(_, vector)| vector).collect(),
        outcome: Outcome {
            receipt: Receipt {
                request_id,
                // This endpoint names no response object, so there is no id to report.
                response_id: None,
            },
            usage: usage(&body["usage"]),
        },
    })
}

/// What the batch spent, in the one meter this endpoint reports.
fn usage(value: &Value) -> Usage {
    Usage {
        // The account is a prompt total and nothing else: an embedding generates no tokens, so the
        // output count stays at zero, and no price was reported, so `billing` stays empty.
        input_tokens: value["prompt_tokens"].as_u64().unwrap_or_default(),
        ..Usage::default()
    }
}
