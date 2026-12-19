use serde::{Deserialize, Serialize};

use super::Outcome;
use super::{ModelRef, Options, RequestMeasurement};
use crate::message::Content;

/// One embedding call.
///
/// A document is content, not an utterance: it has no role and may contain several parts.
#[derive(Debug, Clone, Default)]
pub struct EmbedRequest {
    /// One element per document.
    pub input: Vec<Content>,
    /// A requested width. `None` means the model's declared default.
    pub dimensions: Option<u32>,
    /// A driver's own options, typed by the driver.
    pub options: Options,
    /// The caller's measurement of this request.
    ///
    /// Ignored by drivers; the router uses it only when a target declares the corresponding limit.
    pub measurement: RequestMeasurement,
}

/// Vectors in input order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbedResponse {
    /// Which model produced the vectors.
    ///
    /// An embedding model is not the chat model, and a vector whose producer cannot be named cannot
    /// be compared with another one. A routed call requires this to equal the selected target's
    /// model reference exactly; a provider alias must be registered as the canonical model reference
    /// the provider returns.
    pub model: ModelRef,
    /// One vector per input document.
    pub vectors: Vec<Vec<f32>>,
    /// Which model answered, and what the batch spent.
    pub outcome: Outcome,
}

impl EmbedResponse {
    /// Check the accounting, and that every input got exactly one vector.
    ///
    /// # Errors
    ///
    /// A broken breakdown, or a response that does not answer each document once. The count
    /// mismatch is [`crate::ErrorKind::Unusable`], the same kind
    /// [`DecisionResponse::validate`](crate::inference::DecisionResponse::validate) uses for a wrong number of
    /// verdicts: the provider's answer disagrees with the request rather than the crate having a
    /// bug.
    pub fn validate(&self, expected: usize) -> crate::error::Result<()> {
        self.outcome.validate()?;
        if self.vectors.len() != expected {
            return Err(crate::error::Error::new(
                crate::ErrorKind::Unusable,
                format!(
                    "{} documents were embedded into {} vectors",
                    expected,
                    self.vectors.len()
                ),
            )
            .at("vectors"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[test]
    fn an_embedding_batch_round_trips_in_input_order() {
        let response = EmbedResponse {
            model: ModelRef::new("openai/embed-1").unwrap(),
            vectors: vec![vec![0.0, 0.5], vec![1.0, -0.5]],
            outcome: Outcome::default(),
        };
        let json = serde_json::to_string(&response).unwrap();
        let decoded: EmbedResponse = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, response);
    }
}
