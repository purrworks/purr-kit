//! Which registered route targets can serve one call, before any classifier, policy or selector.

use super::classifier::RoutingRequest;
use super::route::RouteTarget;
use crate::error::{Error, Result};
use crate::inference::{Operation, Options, Provider, RequestMeasurement};
use crate::message::{Content, MediaSource, Part, PartKind};

/// The output shape a generation operation produces, or `None` for a non-generation operation.
pub(super) fn generation_output(operation: Operation) -> Option<PartKind> {
    match operation {
        Operation::Chat | Operation::Transcribe => Some(PartKind::Text),
        Operation::Speech => Some(PartKind::Audio),
        Operation::Image => Some(PartKind::Image),
        Operation::Video => Some(PartKind::Video),
        Operation::Embed | Operation::Decide => None,
    }
}

/// One part kind in the request input, with the coordinate it came from.
struct InputOccurrence {
    kind: PartKind,
    at: String,
}

/// The largest known inline binary input and its coordinate.
struct InlinePayload {
    bytes: u64,
    at: String,
}

/// The facts one routing call imposes on every candidate target.
pub(super) struct Call<'a> {
    /// The fixed operation for embedding and decision calls; `None` for generation.
    operation: Option<Operation>,
    /// The caller's options, including the hosted web search requirement.
    options: &'a Options,
    /// The caller's pre-dispatch measurement.
    measurement: RequestMeasurement,
    /// The dispatch time in Unix milliseconds, refreshed before final decision revalidation.
    now_millis: u64,
    /// Every input part in the request, including nested tool-result content.
    inputs: Vec<InputOccurrence>,
    /// The largest inline binary payload, when the request has one.
    largest_inline: Option<InlinePayload>,
    /// Whether any binary input is a URL the consumer must fetch.
    has_url: bool,
    /// The output the request asks for, for a generation call.
    requested_output: Option<PartKind>,
    /// The requested output token ceiling, for a generation call.
    max_output_tokens: Option<u32>,
}

impl<'a> Call<'a> {
    /// Precompute the request facts shared by every candidate.
    pub(super) fn new(
        request: RoutingRequest<'a>,
        operation: Option<Operation>,
        now_millis: u64,
    ) -> Self {
        let mut inputs = Vec::new();
        let mut largest_inline = None;
        let mut has_url = false;
        let (options, measurement, requested_output, max_output_tokens) = match request {
            RoutingRequest::Generate(request) => {
                if let Some(instructions) = request.instructions.as_deref() {
                    collect_content(
                        instructions,
                        "instructions",
                        &mut inputs,
                        &mut largest_inline,
                        &mut has_url,
                    );
                }
                for (index, message) in request.messages.iter().enumerate() {
                    collect_content(
                        &message.content,
                        &format!("messages[{index}].content"),
                        &mut inputs,
                        &mut largest_inline,
                        &mut has_url,
                    );
                }
                (
                    &request.options,
                    request.measurement,
                    Some(request.output.unwrap_or(PartKind::Text)),
                    request.max_output_tokens,
                )
            }
            RoutingRequest::Embed(request) => {
                for (index, content) in request.input.iter().enumerate() {
                    collect_content(
                        content,
                        &format!("input[{index}].content"),
                        &mut inputs,
                        &mut largest_inline,
                        &mut has_url,
                    );
                }
                (&request.options, request.measurement, None, None)
            }
            RoutingRequest::Decide(request) => {
                collect_content(
                    &request.input,
                    "input",
                    &mut inputs,
                    &mut largest_inline,
                    &mut has_url,
                );
                (&request.options, request.measurement, None, None)
            }
        };
        Self {
            operation,
            options,
            measurement,
            now_millis,
            inputs,
            largest_inline,
            has_url,
            requested_output,
            max_output_tokens,
        }
    }

    /// The options this call carries.
    pub(super) fn options(&self) -> &'a Options {
        self.options
    }

    /// Replace the dispatch time with the fresh reading taken before final revalidation.
    pub(super) fn refresh_dispatch_time(&mut self, now_millis: u64) {
        self.now_millis = now_millis;
    }

    /// Whether this target can be selected before a policy chooses its operation.
    pub(super) fn check(&self, target: &RouteTarget, provider: &Provider) -> Result<()> {
        if let Some(retires_at) = target.lifecycle.retires_at
            && self.now_millis >= retires_at
        {
            return Err(Error::unsupported(format!(
                "route target {} on provider {:?} is retired",
                target.model, target.provider
            ))
            .at("lifecycle"));
        }

        if !target.capabilities.inputs.is_empty() {
            for input in &self.inputs {
                if !target.capabilities.inputs.contains(&input.kind) {
                    return Err(Error::unsupported(format!(
                        "route target {} on provider {:?} does not accept {:?} input",
                        target.model, target.provider, input.kind
                    ))
                    .at(input.at.clone()));
                }
            }
        }

        if let Some(output) = self.requested_output
            && !target.capabilities.outputs.contains(&output)
        {
            return Err(Error::unsupported(format!(
                "route target {} on provider {:?} does not declare {:?} output",
                target.model, target.provider, output
            ))
            .at("output"));
        }

        if let Some(limit) = target.limits.max_input_tokens {
            let Some(tokens) = self.measurement.input_tokens else {
                return Err(Error::invalid(format!(
                    "route target {} on provider {:?} declares max_input_tokens, so measurement.input_tokens is required",
                    target.model, target.provider
                ))
                .at("measurement.input_tokens"));
            };
            if tokens > u64::from(limit) {
                return Err(Error::invalid(format!(
                    "measurement.input_tokens {tokens} exceeds route target {} max_input_tokens {limit}",
                    target.model
                ))
                .at("measurement.input_tokens"));
            }
        }

        if let Some(limit) = target.limits.max_input_bytes {
            let measured = self.measurement.max_input_bytes;
            if self.has_url && measured.is_none() {
                return Err(Error::invalid(format!(
                    "route target {} declares max_input_bytes and the request contains a URL input, so measurement.max_input_bytes is required",
                    target.model
                ))
                .at("measurement.max_input_bytes"));
            }
            if let (Some(measured), Some(inline)) = (measured, self.largest_inline.as_ref())
                && measured < inline.bytes
            {
                return Err(Error::invalid(format!(
                    "measurement.max_input_bytes {measured} contradicts an inline binary input of {} bytes",
                    inline.bytes
                ))
                .at("measurement.max_input_bytes"));
            }
            if let Some(measured) = measured
                && measured > limit
            {
                return Err(Error::invalid(format!(
                    "measurement.max_input_bytes {measured} exceeds route target {} max_input_bytes {limit}",
                    target.model
                ))
                .at("measurement.max_input_bytes"));
            }
            if let Some(inline) = self.largest_inline.as_ref()
                && inline.bytes > limit
            {
                return Err(Error::invalid(format!(
                    "inline input of {} bytes exceeds route target {} max_input_bytes {limit}",
                    inline.bytes, target.model
                ))
                .at(inline.at.clone()));
            }
        }

        if let (Some(limit), Some(requested)) =
            (target.limits.max_output_tokens, self.max_output_tokens)
            && requested > limit
        {
            return Err(Error::invalid(format!(
                "max_output_tokens {requested} exceeds route target {} limit {limit}",
                target.model
            ))
            .at("max_output_tokens"));
        }

        if let Some(operation) = self.operation {
            if !target.capabilities.supports(operation) {
                return Err(Error::unsupported(format!(
                    "route target {} on provider {:?} does not serve operation {operation:?}",
                    target.model, target.provider
                ))
                .at("capabilities"));
            }
            if provider.accepted_options(operation).is_none() {
                return Err(Error::unsupported(format!(
                    "provider {:?} does not serve operation {operation:?}",
                    target.provider
                ))
                .at("provider"));
            }
        } else {
            let requested = self.requested_output.unwrap_or(PartKind::Text);
            let available = Operation::all().iter().any(|&operation| {
                generation_output(operation) == Some(requested)
                    && target.capabilities.supports(operation)
                    && provider.accepted_options(operation).is_some()
            });
            if !available {
                return Err(Error::unsupported(format!(
                    "route target {} on provider {:?} declares no operation that produces {requested:?}",
                    target.model, target.provider
                ))
                .at("operation"));
            }
        }

        let call_kind = self.operation.unwrap_or(Operation::Chat);
        if provider
            .project_options(call_kind, self.options)
            .requires_hosted_web_search()
            && !target.capabilities.hosted_web_search
        {
            return Err(Error::unsupported(format!(
                "route target {} on provider {:?} does not offer hosted web search required by options",
                target.model, target.provider
            ))
            .at("options"));
        }

        Ok(())
    }

    /// Check one explicit decision after the policy chose it.
    ///
    /// This repeats the target constraints and adds the operation the decision names; a policy
    /// cannot bypass eligibility, and a generation decision must name an operation that produces the
    /// requested output.
    pub(super) fn check_decision(
        &self,
        target: &RouteTarget,
        provider: &Provider,
        operation: Operation,
    ) -> Result<()> {
        if let Some(fixed) = self.operation {
            if operation != fixed {
                return Err(Error::unsupported(format!(
                    "a {fixed:?} call cannot use operation {operation:?}"
                ))
                .at("operation"));
            }
            return self.check(target, provider);
        }

        let Some(output) = generation_output(operation) else {
            return Err(Error::unsupported(format!(
                "operation {operation:?} is not a generation operation"
            ))
            .at("operation"));
        };
        let requested = self.requested_output.unwrap_or(PartKind::Text);
        if output != requested {
            return Err(Error::unsupported(format!(
                "operation {operation:?} produces {output:?}, but this request asks for {requested:?}"
            ))
            .at("operation"));
        }
        if !target.capabilities.supports(operation) {
            return Err(Error::unsupported(format!(
                "route target {} on provider {:?} does not serve operation {operation:?}",
                target.model, target.provider
            ))
            .at("operation"));
        }
        if provider.accepted_options(operation).is_none() {
            return Err(Error::unsupported(format!(
                "provider {:?} does not serve operation {operation:?}",
                target.provider
            ))
            .at("operation"));
        }
        self.check(target, provider)
    }
}

/// The unique input part kinds in one request, in first-seen order, without exposing any content.
///
/// This is the safe summary a Lua policy sees; nested tool-result content is included the same way
/// eligibility checks it.
#[cfg(feature = "router-lua")]
pub(super) fn unique_input_kinds(request: RoutingRequest<'_>) -> Vec<PartKind> {
    let mut kinds = Vec::new();
    match request {
        RoutingRequest::Generate(request) => {
            if let Some(instructions) = request.instructions.as_deref() {
                collect_unique_kinds(instructions, &mut kinds);
            }
            for message in request.messages.iter() {
                collect_unique_kinds(&message.content, &mut kinds);
            }
        }
        RoutingRequest::Embed(request) => {
            for content in &request.input {
                collect_unique_kinds(content, &mut kinds);
            }
        }
        RoutingRequest::Decide(request) => collect_unique_kinds(&request.input, &mut kinds),
    }
    kinds
}

#[cfg(feature = "router-lua")]
fn collect_unique_kinds(content: &Content, kinds: &mut Vec<PartKind>) {
    for part in &content.0 {
        let kind = part.kind();
        if !kinds.contains(&kind) {
            kinds.push(kind);
        }
        if let Part::ToolResult { result } = part {
            collect_unique_kinds(&result.content, kinds);
        }
    }
}

/// Collect every part kind under one content, descending into tool-result content.
fn collect_content(
    content: &Content,
    prefix: &str,
    inputs: &mut Vec<InputOccurrence>,
    largest_inline: &mut Option<InlinePayload>,
    has_url: &mut bool,
) {
    for (index, part) in content.0.iter().enumerate() {
        let at = format!("{prefix}[{index}]");
        inputs.push(InputOccurrence {
            kind: part.kind(),
            at: at.clone(),
        });
        match part {
            Part::ToolResult { result } => {
                collect_content(
                    &result.content,
                    &format!("{at}.content"),
                    inputs,
                    largest_inline,
                    has_url,
                );
            }
            Part::Image { source }
            | Part::Audio { source, .. }
            | Part::Video { source }
            | Part::File { source, .. } => match source {
                MediaSource::Inline { bytes, .. } => {
                    let bytes = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
                    if largest_inline
                        .as_ref()
                        .is_none_or(|largest| bytes > largest.bytes)
                    {
                        *largest_inline = Some(InlinePayload {
                            bytes,
                            at: at.clone(),
                        });
                    }
                }
                MediaSource::Url { .. } => *has_url = true,
            },
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_operations_map_to_their_output_kinds() {
        assert_eq!(generation_output(Operation::Chat), Some(PartKind::Text));
        assert_eq!(
            generation_output(Operation::Transcribe),
            Some(PartKind::Text)
        );
        assert_eq!(generation_output(Operation::Speech), Some(PartKind::Audio));
        assert_eq!(generation_output(Operation::Image), Some(PartKind::Image));
        assert_eq!(generation_output(Operation::Video), Some(PartKind::Video));
        assert_eq!(generation_output(Operation::Embed), None);
        assert_eq!(generation_output(Operation::Decide), None);
    }
}
