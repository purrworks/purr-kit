//! Building a backend for one confinement, and refusing what it cannot enforce.
//!
//! A sandbox mechanism serves **one confinement at a time**: a manager is opened with its boundary, so
//! `SessionSpec` carries no `Confine` and a call cannot ask for a wider one than the manager was
//! opened to keep. The consequence is the shape of this module: a mechanism is a **factory**, and the
//! thing it produces is a [`SessionManager`], which is the caller's handle — the caller opens it,
//! holds it, and closes it. The crate deliberately ships no generic process capability for a tool:
//! the application defines the capability, narrows the operations it exposes and owns the manager's
//! lifetime. A capability-based tool receives no process capability by default; a tool constructed
//! with its own sandbox holds authority the application gave it directly.

use std::sync::Arc;

use async_trait::async_trait;

use super::{BackendCapabilities, Confine, SessionManager};
use crate::error::Result;

/// A sandbox mechanism: what it can enforce, and how to open one instance of it.
#[async_trait]
pub trait Backend: Send + Sync {
    /// What this mechanism can enforce.
    ///
    /// A property of the mechanism rather than of one manager, so it is readable before anything is
    /// opened: this is what decides whether a confinement may be opened at all.
    fn capabilities(&self) -> BackendCapabilities;

    /// Open a session manager confined to `confine`.
    ///
    /// The in-process hosts check [`Enforcement::can_enforce`](crate::sandbox::Enforcement::can_enforce)
    /// here as well as in [`Sandbox::open`], so calling them directly cannot open a boundary they
    /// cannot keep. A remote host's endpoint applies the same check before opening the far side.
    ///
    /// # Errors
    ///
    /// The mechanism cannot open, or cannot enforce this confinement — a missing helper binary, a
    /// kernel feature, a permission, or a boundary weaker than it claims.
    async fn open(&self, confine: &Confine) -> Result<Arc<dyn SessionManager>>;
}

/// A backend, and the confinement it is used under.
pub struct Sandbox<B> {
    backend: B,
}

impl<B: Backend> Sandbox<B> {
    /// Use this backend.
    #[must_use]
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    /// What the backend can enforce, for an operator to read at start-up.
    #[must_use]
    pub fn capabilities(&self) -> BackendCapabilities {
        self.backend.capabilities()
    }

    /// Open a live boundary, after checking that this backend can keep it.
    ///
    /// The check runs here before anything is created. In-process hosts repeat it inside their own
    /// [`Backend::open`], while a remote endpoint checks before opening its side, because a direct
    /// call must not be able to open a boundary that quietly enforces less than it says.
    ///
    /// # Errors
    ///
    /// The backend cannot enforce this confinement, or it failed to open. The first leaves nothing
    /// open: the check runs before anything is created.
    pub async fn open(&self, confine: &Confine) -> Result<Arc<dyn SessionManager>> {
        confine.validate()?;
        self.backend
            .capabilities()
            .enforcement
            .can_enforce(confine)?;
        self.backend.open(confine).await
    }
}
