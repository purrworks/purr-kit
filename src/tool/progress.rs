//! Progress a tool reports while it runs, and the sink that receives it.
//!
//! Progress is observational: a tool emits an existing [`Part`] through the handle its
//! [`Binding`](super::Binding) carries, and the part goes to the caller's [`ToolProgressSink`] without
//! entering the conversation, the tool's result or a model request. A call without a sink gets an
//! inert handle, so a tool never needs to know whether anyone is listening.

use crate::message::{Part, ToolName};

/// A receiver for progress a tool reports while it runs.
///
/// The callback is synchronous and best-effort: [`report`](Self::report) is called on the tool's
/// execution path and must return quickly, with no channel, runtime or background task created here;
/// a sink that needs to hand a part to another task owns that machinery itself. Whether a sink is
/// attached does not change what a tool returns.
pub trait ToolProgressSink: Send + Sync {
    /// Receive one progress part for a call.
    ///
    /// `tool` is the name of the tool that is running. `call_id` is `Some` with the call's id when
    /// the call was dispatched in a batch, and `None` for a single call. `part` is the progress
    /// payload: [`Part::Text`] for prose and [`Part::Data`] for structured progress.
    fn report(&self, tool: &ToolName, call_id: Option<&str>, part: Part);
}

/// One call's progress handle, borrowed from its [`Binding`](super::Binding).
///
/// A handle cannot outlive the binding that produced it, so progress ends with the call that granted
/// it. A binding assembled without a sink yields a handle whose [`enabled`](Self::enabled) is false
/// and whose [`emit`](Self::emit) does nothing.
pub struct Progress<'a> {
    tool: Option<&'a ToolName>,
    call_id: Option<&'a str>,
    sink: Option<&'a dyn ToolProgressSink>,
}

impl<'a> Progress<'a> {
    /// A handle that has no sink to report to.
    pub(super) fn disabled() -> Self {
        Self {
            tool: None,
            call_id: None,
            sink: None,
        }
    }

    /// A handle attached to the call's sink.
    pub(super) fn attached(
        tool: &'a ToolName,
        call_id: Option<&'a str>,
        sink: &'a dyn ToolProgressSink,
    ) -> Self {
        Self {
            tool: Some(tool),
            call_id,
            sink: Some(sink),
        }
    }

    /// Whether this call has a sink that receives reported parts.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.sink.is_some()
    }

    /// Report one part to the call's sink.
    ///
    /// Best-effort: there is no return value and no error, and a call without a sink discards the
    /// part. The call's result does not depend on whether or how a sink handles it.
    pub fn emit(&self, part: Part) {
        if let (Some(sink), Some(tool)) = (self.sink, self.tool) {
            sink.report(tool, self.call_id, part);
        }
    }
}
