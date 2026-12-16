//! Everything one call is bound to.
//!
//! A parameter rather than a field on the tool, and nothing here is read from ambient state: a tool
//! that held its capabilities could not be shared between two callers, and one that read them from the
//! environment could be handed authority its caller never granted.
//!
//! The binding **borrows** its capabilities rather than owning them. A tool that needs one across
//! calls clones the `Arc` explicitly, which makes the lifetime visible at the line where it happens;
//! a tool cannot keep the binding itself, so authority ends with the call that granted it.

use std::sync::Arc;

use crate::error::{Error, Result};

use super::capability::{CapView, Capability};

/// What one call may reach.
///
/// The zero value is **not** "unrestricted": [`Binding::valid`] is false and a dispatcher refuses it.
/// A binding is only ever assembled by whoever owns the capabilities.
#[derive(Clone)]
pub struct Binding<'a> {
    caps: Option<CapView<'a>>,
}

impl<'a> Binding<'a> {
    /// Assemble the authority for one call.
    #[must_use]
    pub fn new(caps: CapView<'a>) -> Self {
        Self { caps: Some(caps) }
    }

    /// A binding that carries nothing, which is what a tool gets when nothing was assembled.
    #[must_use]
    pub fn empty() -> Self {
        Self { caps: None }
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
