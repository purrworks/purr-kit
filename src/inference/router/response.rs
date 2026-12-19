//! What a routed response must satisfy for the target whose constraints selected it.

use async_trait::async_trait;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::{
    DecisionResponse, EmbedResponse, GenerateResponse, Limits, ModelRef, ReasoningAccounting,
    Stream, StreamEvent, Usage,
};
use crate::message::{Content, Part, PartKind, Role};

/// The constraints a routed response inherits from its selected target.
#[derive(Debug)]
pub(super) struct ResponseCheck {
    model: ModelRef,
    limits: Limits,
    outputs: Vec<PartKind>,
}

impl ResponseCheck {
    /// Build the response check for one selected target.
    pub(super) fn new(model: ModelRef, limits: Limits, outputs: Vec<PartKind>) -> Self {
        Self {
            model,
            limits,
            outputs,
        }
    }

    /// The model reference the provider must name in its response.
    pub(super) fn model(&self) -> &ModelRef {
        &self.model
    }

    /// Check one whole generation response.
    pub(super) fn generation(&self, response: &GenerateResponse) -> Result<()> {
        self.check_model(&response.model)?;
        if response.message.role != Role::Assistant {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "a routed generation response must be an assistant message, got {:?}",
                    response.message.role
                ),
            )
            .at("message.role"));
        }
        self.check_output_content(&response.message.content, "message.content")?;
        self.check_usage(&response.outcome.usage)
    }

    /// Check one embedding response.
    pub(super) fn embedding(&self, response: &EmbedResponse) -> Result<()> {
        self.check_model(&response.model)?;
        self.check_usage(&response.outcome.usage)
    }

    /// Check one decision response.
    pub(super) fn decision(&self, response: &DecisionResponse) -> Result<()> {
        self.check_model(&response.model)?;
        self.check_usage(&response.outcome.usage)
    }

    /// Refuse a response that named another model than the selected target.
    fn check_model(&self, actual: &ModelRef) -> Result<()> {
        if actual == &self.model {
            return Ok(());
        }
        Err(Error::new(
            ErrorKind::Unusable,
            format!(
                "provider answered with model {actual}, but the routed target is {}; register the canonical model reference the provider returns rather than an alias",
                self.model
            ),
        )
        .at("model"))
    }

    /// Refuse a returned output part the selected target did not declare.
    fn check_output_content(&self, content: &Content, prefix: &str) -> Result<()> {
        for (index, part) in content.0.iter().enumerate() {
            let at = format!("{prefix}[{index}]");
            let kind = part.kind();
            if !self.outputs.contains(&kind) {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!(
                        "provider returned a {kind:?} part, which route target {} does not declare in capabilities.outputs",
                        self.model
                    ),
                )
                .at(at));
            }
            if let Part::ToolResult { result } = part {
                self.check_output_content(&result.content, &format!("{at}.content"))?;
            }
        }
        Ok(())
    }

    /// Refuse usage that contradicts a limit the selected target declared.
    ///
    /// An undeclared limit is unconstrained, not zero; checks run only for the limits the target
    /// actually declared.
    fn check_usage(&self, usage: &Usage) -> Result<()> {
        if let Some(limit) = self.limits.max_input_tokens
            && usage.input_tokens > u64::from(limit)
        {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "provider reported {} input tokens, exceeding the route target's max_input_tokens limit {limit}",
                    usage.input_tokens
                ),
            )
            .at("outcome.usage.input_tokens"));
        }
        let output_side_tokens = match usage.details.output.reasoning_accounting {
            ReasoningAccounting::IncludedInOutput => usage.output_tokens,
            ReasoningAccounting::Additional | ReasoningAccounting::Unknown => {
                let reasoning = usage.details.output.reasoning_tokens.unwrap_or(0);
                usage.output_tokens.checked_add(reasoning).ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unusable,
                        "provider reported output and reasoning tokens that overflow the output total",
                    )
                    .at("outcome.usage.output_tokens")
                })?
            }
        };
        if let Some(limit) = self.limits.max_output_tokens
            && output_side_tokens > u64::from(limit)
        {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "provider reported {output_side_tokens} output-side tokens, exceeding the route target's max_output_tokens limit {limit}"
                ),
            )
            .at("outcome.usage.output_tokens"));
        }
        Ok(())
    }
}

/// A routed generation stream whose assembled answer is checked against the selected target.
///
/// `next` and `close` delegate to the wrapped provider stream unchanged; `result` validates the
/// assembled answer after the provider's own result has succeeded.
pub(super) struct RoutedStream {
    inner: Box<dyn Stream>,
    check: ResponseCheck,
}

impl RoutedStream {
    /// Wrap a provider stream with the selected target's response checks.
    pub(super) fn new(inner: Box<dyn Stream>, check: ResponseCheck) -> Self {
        Self { inner, check }
    }
}

#[async_trait]
impl Stream for RoutedStream {
    async fn next(&mut self) -> Option<Result<StreamEvent>> {
        self.inner.next().await
    }

    fn result(self: Box<Self>) -> Result<GenerateResponse> {
        let RoutedStream { inner, check } = *self;
        let response = inner.result()?;
        check.generation(&response)?;
        Ok(response)
    }

    async fn close(self: Box<Self>) {
        self.inner.close().await;
    }
}
