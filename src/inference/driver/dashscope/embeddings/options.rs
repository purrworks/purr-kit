//! Every knob the two native embedding resources have, typed.
//!
//! The option type selects the resource: text embeddings and multimodal embeddings are different
//! endpoints with different input shapes, and no model name decides between them. The requested width
//! is not here: it is [`EmbedRequest::dimensions`](crate::inference::EmbedRequest::dimensions), and a
//! second home for it would be a second fact that could disagree.

use std::collections::BTreeMap;

use crate::inference::ProviderOptions;

/// What to send with the native text-embedding resource.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TextEmbeddingOptions {
    /// Whether the text is a query or a document.
    pub text_type: Option<TextType>,
    /// Which vector kinds to return.
    ///
    /// The canonical [`Embedder`](crate::inference::Embedder) serves dense vectors only; a sparse or
    /// mixed selection must use [`DashScope::embed_native`](super::super::DashScope::embed_native).
    pub output_type: Option<EmbeddingOutput>,
    /// An instruction prepended to the text.
    pub instruct: Option<String>,
    /// Parameters this driver has no typed field for, sent verbatim in `parameters`.
    pub additional_parameters: BTreeMap<String, serde_json::Value>,
}

impl ProviderOptions for TextEmbeddingOptions {
    const ID: &'static str = "dashscope/text-embedding";
}

/// What to send with the native multimodal-embedding resource.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MultiModalEmbeddingOptions {
    /// Whether one vector is fused from every part, or each part gets its own.
    ///
    /// `None` is not "probably false": it permits exactly one single-part document, so the server's
    /// default cannot turn one input into an ambiguous number of vectors.
    pub enable_fusion: Option<bool>,
    /// How many video frames per second are sampled, `0..=1`.
    pub fps: Option<f32>,
    /// An instruction prepended to the content.
    pub instruct: Option<String>,
    /// The resolution level requested for image content, `0..=3`.
    pub res_level: Option<u32>,
    /// The most video frames to sample, `1..=64`.
    pub max_video_frames: Option<u32>,
    /// Parameters this driver has no typed field for, sent verbatim in `parameters`.
    pub additional_parameters: BTreeMap<String, serde_json::Value>,
}

impl ProviderOptions for MultiModalEmbeddingOptions {
    const ID: &'static str = "dashscope/multimodal-embedding";
}

/// Whether embedded text is a query or a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextType {
    /// A search query.
    Query,
    /// A stored document.
    Document,
}

impl TextType {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Query => "query",
            Self::Document => "document",
        }
    }
}

/// Which vectors an embedding answer carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingOutput {
    /// Dense vectors only.
    Dense,
    /// Sparse entries only.
    Sparse,
    /// Both, per embedding.
    DenseAndSparse,
}

impl EmbeddingOutput {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Sparse => "sparse",
            Self::DenseAndSparse => "dense&sparse",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::Options;

    #[test]
    fn each_embedding_route_has_its_own_id() {
        assert_eq!(TextEmbeddingOptions::ID, "dashscope/text-embedding");
        assert_eq!(
            MultiModalEmbeddingOptions::ID,
            "dashscope/multimodal-embedding"
        );
        let mut set = Options::new();
        set.insert(TextEmbeddingOptions::default());
        set.insert(MultiModalEmbeddingOptions::default());
        assert_eq!(
            set.ids().collect::<Vec<_>>(),
            vec!["dashscope/multimodal-embedding", "dashscope/text-embedding"]
        );
    }

    #[test]
    fn the_wire_words_are_the_ones_the_resources_name() {
        assert_eq!(TextType::Query.as_str(), "query");
        assert_eq!(TextType::Document.as_str(), "document");
        assert_eq!(EmbeddingOutput::Dense.as_str(), "dense");
        assert_eq!(EmbeddingOutput::Sparse.as_str(), "sparse");
        assert_eq!(EmbeddingOutput::DenseAndSparse.as_str(), "dense&sparse");
    }
}
