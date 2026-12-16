//! Native text and multimodal embeddings.
//!
//! One `Embedder` door serves dense canonical vectors; the native door keeps the sparse entries and
//! modality labels a `Vec<Vec<f32>>` cannot carry. The option type selects the resource, and the
//! input is checked against that resource's shape before a request exists.

mod options;
mod request;
mod response;

pub use options::{EmbeddingOutput, MultiModalEmbeddingOptions, TextEmbeddingOptions, TextType};
pub use response::{NativeEmbedding, NativeEmbeddingResponse, NativeModality, SparseEmbedding};

pub(crate) use request::Route;
use request::{build, output};

use async_trait::async_trait;

use super::DashScope;
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{EmbedRequest, EmbedResponse, Embedder, ModelRef, ProviderOptions};

/// The embedding options this driver's embedder serves.
pub(crate) const EMBED_ACCEPTS: &[&str] =
    &[TextEmbeddingOptions::ID, MultiModalEmbeddingOptions::ID];

/// One canonical embedding call, dense only.
pub(crate) async fn embed(
    driver: &DashScope,
    model: &ModelRef,
    request: EmbedRequest,
) -> Result<EmbedResponse> {
    let route = request::route(&request)?;
    if route == Route::Text
        && matches!(
            output(&request),
            Some(EmbeddingOutput::Sparse | EmbeddingOutput::DenseAndSparse)
        )
    {
        return Err(Error::unsupported(
            "the canonical embedder returns dense vectors; use DashScope::embed_native for sparse \
             or mixed output",
        )
        .at(format!("options.{}.output_type", TextEmbeddingOptions::ID)));
    }
    let prepared = build(model, &request, driver.config(), route)?;
    let posted = driver.post(prepared.prepared).await?;
    let native = response::parse(
        &posted.body,
        driver.config().vendor(),
        &posted.model,
        posted.request_id,
        prepared.expected,
        prepared.output,
        prepared.dimensions,
    )?;
    let mut vectors = Vec::with_capacity(native.embeddings.len());
    for embedding in native.embeddings {
        let vector = embedding.vector.ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "the answer carries a sparse-only embedding, which the canonical embedder cannot \
                 return: use DashScope::embed_native",
            )
            .at(format!("output.embeddings[{}].embedding", embedding.index))
        })?;
        vectors.push(vector);
    }
    Ok(EmbedResponse {
        model: native.model,
        vectors,
        outcome: native.outcome,
    })
}

/// One native embedding call, keeping sparse entries and modality labels.
pub(crate) async fn embed_native(
    driver: &DashScope,
    model: &ModelRef,
    request: EmbedRequest,
) -> Result<NativeEmbeddingResponse> {
    let route = request::route(&request)?;
    let prepared = build(model, &request, driver.config(), route)?;
    let posted = driver.post(prepared.prepared).await?;
    response::parse(
        &posted.body,
        driver.config().vendor(),
        &posted.model,
        posted.request_id,
        prepared.expected,
        prepared.output,
        prepared.dimensions,
    )
}

#[async_trait]
impl Embedder for DashScope {
    fn accepts(&self) -> &'static [&'static str] {
        EMBED_ACCEPTS
    }

    async fn embed(&self, model: &ModelRef, request: EmbedRequest) -> Result<EmbedResponse> {
        embed(self, model, request).await
    }
}
