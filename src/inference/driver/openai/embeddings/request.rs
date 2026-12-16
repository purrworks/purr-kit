//! A batch of documents, and the body that carries it.

use serde_json::{Map, Value, json};

use super::options::EmbeddingsOptions;
use crate::error::{Error, Result};
use crate::inference::driver::openai::config::Config;
use crate::inference::{EmbedRequest, ModelRef};
use crate::message::Part;

/// A request body, ready to send, and the model the call resolved to.
#[derive(Debug)]
pub(crate) struct PreparedEmbeddings {
    /// The JSON body.
    pub body: Value,
    /// The model reference the call resolved to, for an answer that names none.
    pub model: ModelRef,
}

/// Build the body for one batch.
pub(crate) fn build(
    model: &ModelRef,
    request: &EmbedRequest,
    config: &Config,
    options: &EmbeddingsOptions,
) -> Result<PreparedEmbeddings> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    if request.input.is_empty() {
        // `Provider::embed` compares the vectors it received with the documents it was given, and
        // zero of each agrees, so an empty batch would otherwise reach the wire and be refused there.
        return Err(Error::invalid("an embedding call needs at least one document").at("input"));
    }
    let mut documents = Vec::with_capacity(request.input.len());
    for (index, document) in request.input.iter().enumerate() {
        // This endpoint embeds text, so anything else is refused rather than flattened into a
        // description the caller never wrote.
        if let Some(part) = document
            .0
            .iter()
            .find(|part| !matches!(part, Part::Text { .. }))
        {
            return Err(Error::unsupported(format!(
                "this endpoint embeds text, not a {:?} part",
                part.kind()
            ))
            .at(format!("input[{index}]")));
        }
        documents.push(Value::String(document.as_text()));
    }

    let mut body = Map::new();
    body.insert("model".to_owned(), json!(model.name()));
    body.insert("input".to_owned(), Value::Array(documents));
    if let Some(dimensions) = request.dimensions {
        body.insert("dimensions".to_owned(), json!(dimensions));
    }
    if let Some(user) = &options.user {
        body.insert("user".to_owned(), json!(user));
    }
    // Fixed to `float`: `EmbeddingsOptions` documents why this is not the caller's decision.
    body.insert("encoding_format".to_owned(), json!("float"));
    Ok(PreparedEmbeddings {
        body: Value::Object(body),
        model: model.clone(),
    })
}
