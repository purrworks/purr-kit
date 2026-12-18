//! The half of a host that every host shares: a process, its pipes, its log and its lifecycle.
//!
//! A supervisor starts one process per session, keeps what it prints by cursor, reaps its exit, and
//! owns the manager that holds the sessions it started. None of that changes when the confinement
//! does, so it is written once: what a host supplies is [`Spawn`] — what it can enforce, and how its
//! confinement goes in front of the argv — and the supervisor supplies everything else. `local` is the
//! host whose answer to both halves is "nothing": it wraps no command and draws no boundary. `bwrap`
//! is the host whose answer is a command: on Linux it supplies `bwrap --ro-bind … -- sh -c …` here and
//! keeps every other line.
//!
//! Every method here needs a tokio runtime. A session is four tasks — two that read one pipe each into
//! the log, one that owns the child for the session's life, and the caller's own — and a task lives on
//! the runtime that spawned it, so a boundary opened on one runtime cannot be driven from another. The
//! tasks are what the standard library's blocking calls could not give: a parked read is woken by a
//! chunk, by an end of stream and by the exit, rather than by a clock that keeps asking.

mod exit;
mod log;
mod manager;
mod process;
mod session;
#[cfg(test)]
mod tests;
// The manager whose lifetime is also its egress transport's is used by the two hosts that have one;
// `local` has none, so it is gated on the hosts that do rather than carried dead in every build.
#[cfg(any(
    all(feature = "sandbox-bwrap", target_os = "linux"),
    all(feature = "sandbox-seatbelt", target_os = "macos")
))]
pub(super) mod managed;

use std::sync::Arc;

use async_trait::async_trait;

use crate::error::{Error, Result};
use crate::sandbox::{Backend, BackendCapabilities, Confine, SessionManager, SessionSpec};
use manager::Manager;

/// The chunk-cut rule, for the tests that assert it beside the host rather than here.
///
/// `local` is the only host that asserts it, so a build with just `sandbox-bwrap` does not re-export
/// an item nothing imports.
#[cfg(all(test, feature = "sandbox-local"))]
pub(super) use process::boundary;

/// What one host brings to a supervisor: its claims, and its command line.
pub(crate) trait Spawn: Send + Sync {
    /// What this host can enforce, declared before anything is opened.
    fn capabilities(&self) -> BackendCapabilities;

    /// The whole command line: this host's confinement goes in front of the spec's argv.
    ///
    /// `confine` is passed because a host that draws the boundary itself has to translate it: a
    /// bwrap host turns read roots into `--ro-bind`, write roots into `--bind`, and a denied
    /// network into `--unshare-net`. A host that draws nothing ignores it.
    fn argv(&self, spec: &SessionSpec, confine: &Confine) -> Result<Vec<String>>;
}

/// One process, its pipes, its log and its exits, for any host that confines by wrapping a command.
pub(crate) struct Supervisor {
    spawn: Arc<dyn Spawn>,
}

impl Supervisor {
    /// A supervisor that runs what `spawn` builds and claims what `spawn` claims.
    pub(crate) fn new(spawn: Arc<dyn Spawn>) -> Self {
        Self { spawn }
    }
}

#[async_trait]
impl Backend for Supervisor {
    fn capabilities(&self) -> BackendCapabilities {
        self.spawn.capabilities()
    }

    async fn open(&self, confine: &Confine) -> Result<Arc<dyn SessionManager>> {
        // `Sandbox::open` makes this check too, but a caller may hold a concrete host and call
        // `Backend::open` directly; repeating it here keeps that path from silently downgrading a
        // boundary the host cannot keep. `can_enforce` reports the same kind and field the central
        // gate would, so the two entry points agree.
        confine.validate()?;
        self.spawn.capabilities().enforcement.can_enforce(confine)?;
        // A session is tasks on a runtime, and `tokio::spawn` outside one panics rather than failing.
        // Checked here so the answer is an error a caller can handle, at the point it can still choose
        // what to do about it, instead of a panic inside `start`.
        if tokio::runtime::Handle::try_current().is_err() {
            return Err(Error::unsupported(
                "this host runs sessions on a tokio runtime, so it cannot be opened without one",
            )
            .at("runtime"));
        }
        // No host built on this supervisor has a clock, so none claims `Enforcement::deadline`; the
        // central gate refuses a policy deadline already, and this check still refuses a direct open,
        // because a spawn that claimed a clock this supervisor does not have would be a silent
        // downgrade. The output cap is kept by the log, so it is declared and this check does not
        // see it.
        if confine.exec.timeout_millis.is_some() {
            return Err(Error::unsupported(
                "this host has no clock of its own, so it cannot keep a deadline",
            )
            .at("exec.timeout_millis"));
        }
        let manager: Arc<dyn SessionManager> =
            Arc::new(Manager::new(confine.clone(), Arc::clone(&self.spawn)));
        Ok(manager)
    }
}
