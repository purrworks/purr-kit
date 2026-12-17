//! Everything one call is bound to.
//!
//! A parameter rather than a field on the tool, and nothing here is read from ambient state: a tool
//! that held its capabilities could not be shared between two callers, and one that read them from the
//! environment could be handed authority its caller never granted.
//!
//! The binding **borrows** its capabilities rather than owning them. A tool that needs one across
//! calls clones the `Arc` explicitly, which makes the lifetime visible at the line where it happens;
//! a tool cannot keep the binding itself, so authority ends with the call that granted it.
//!
//! The binding also borrows the call's progress sink, when one was supplied. Progress is
//! observational and best-effort, and the handle [`Binding::progress`] returns borrows the binding
//! for the same reason capabilities do: a tool cannot keep it past the call that granted it.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::message::ToolName;

use super::capability::{CapView, Capability};
use super::progress::{Progress, ToolProgressSink};

/// What one call may reach.
///
/// The zero value is **not** "unrestricted": [`Binding::valid`] is false and a dispatcher refuses it.
/// A binding is only ever assembled by whoever owns the capabilities.
#[derive(Clone)]
pub struct Binding<'a> {
    caps: Option<CapView<'a>>,
    progress: Option<(&'a ToolName, Option<&'a str>, &'a dyn ToolProgressSink)>,
}

impl<'a> Binding<'a> {
    /// Assemble the authority for one call.
    #[must_use]
    pub fn new(caps: CapView<'a>) -> Self {
        Self {
            caps: Some(caps),
            progress: None,
        }
    }

    /// A binding that carries nothing, which is what a tool gets when nothing was assembled.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            caps: None,
            progress: None,
        }
    }

    /// Assemble a binding that also carries progress for one call.
    ///
    /// Internal to the registry: a caller attaches a sink through
    /// [`Registry::call_with_progress`](super::Registry::call_with_progress) or
    /// [`Registry::call_batch_with_progress`](super::Registry::call_batch_with_progress), rather than
    /// handing a tool a binding of its own.
    #[must_use]
    pub(super) fn with_progress(
        caps: CapView<'a>,
        tool: &'a ToolName,
        call_id: Option<&'a str>,
        sink: &'a dyn ToolProgressSink,
    ) -> Self {
        Self {
            caps: Some(caps),
            progress: Some((tool, call_id, sink)),
        }
    }

    /// The progress handle for this call.
    ///
    /// A binding built with [`Binding::new`], [`Binding::empty`] or for a registry call without a
    /// sink carries no progress, so the handle is disabled and [`Progress::emit`] is a no-op.
    #[must_use]
    pub fn progress(&self) -> Progress<'_> {
        match &self.progress {
            Some((tool, call_id, sink)) => Progress::attached(tool, *call_id, *sink),
            None => Progress::disabled(),
        }
    }

    /// Whether anything was assembled at all.
    #[must_use]
    pub fn valid(&self) -> bool {
        self.caps.is_some()
    }

    /// The capabilities this call may read.
    ///
    /// This is the binding's already-narrowed view; narrowing it again can only shrink it.
    #[must_use]
    pub fn caps(&self) -> CapView<'a> {
        self.caps.clone().unwrap_or_else(CapView::empty)
    }

    /// The capability this tool declared, when it is both present and permitted.
    ///
    /// A tool that needs the value across calls writes `Arc::clone(binding.get::<T>()?)`, because the
    /// binding borrows: authority that outlives one call is a decision the tool makes in the open,
    /// not something the binding hands over.
    ///
    /// # Errors
    ///
    /// The binding carries no capabilities at all, or this one is absent or was not declared.
    pub fn get<T: Capability + ?Sized>(&self) -> Result<&'a Arc<T>> {
        self.caps
            .as_ref()
            .ok_or_else(|| Error::internal("a binding without capabilities"))?
            .get::<T>()
    }
}
