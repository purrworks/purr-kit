//! The host behind `sandbox-local`: it starts a real process and confines nothing.
//!
//! Two limits follow from that, and both are declared rather than worked around. A pty is a kernel
//! allocation on a master device, not a flag on a pipe, so [`Local`] reports `tty: false` and refuses
//! a session that asks for one instead of handing back a pipe and calling it a terminal. A file, a
//! network, or a resource boundary is the operating system's to draw, and this host draws none:
//! `Sandbox::open` reads that from `capabilities` and refuses the confinement at construction, and
//! `Local`'s own `Backend::open` repeats the same gate so a direct call cannot bypass it.
//!
//! A session here is driven by a tokio runtime: the two pipes are drained by tasks, the child is owned
//! by a third, and a `read` is woken by a chunk rather than by a clock. A handle is therefore at home on
//! the runtime that started it, and `SessionManager::start` is called from inside one.
//!
//! One session owns one process, not a process tree. A descendant this host did not start outlives
//! the session that produced it, on both platforms: on Unix `kill` reaches a single pid and this host
//! puts the child in no process group of its own, and on Windows the child is started without a Job
//! Object. Ending a session therefore ends the one process it was given, which is what a terminal
//! does, and nothing that process started.

#[cfg(test)]
mod tests;

use std::sync::Arc;

use async_trait::async_trait;

use super::supervisor::{Spawn, Supervisor};
use crate::error::Result;
use crate::sandbox::{
    Backend, BackendCapabilities, Confine, Enforcement, SessionFeatures, SessionManager,
    SessionSpec,
};

/// The host that starts a process, with no boundary around it.
pub struct Local {
    supervisor: Supervisor,
}

impl Local {
    /// The host, as a value.
    #[must_use]
    pub fn new() -> Self {
        Self {
            supervisor: Supervisor::new(Arc::new(Plain)),
        }
    }
}

impl Default for Local {
    fn default() -> Self {
        Self::new()
    }
}

/// This host's half of the supervisor: no confinement, and no claims.
struct Plain;

impl Spawn for Plain {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            // Two are `true`: the environment, which the supervisor sets on the child itself, and the
            // output cap, which it keeps by dropping the oldest chunks. Everything else stays `false`,
            // which is what makes `Sandbox::open` refuse a boundary rather than run without it.
            enforcement: Enforcement {
                env_allow_list: true,
                max_output_bytes: true,
                ..Enforcement::default()
            },
            features: SessionFeatures {
                signal: true,
                ..SessionFeatures::default()
            },
        }
    }

    fn argv(&self, spec: &SessionSpec, _confine: &Confine) -> Result<Vec<String>> {
        // Nothing goes in front of the command line, because this host confines by starting the
        // process as it was asked for.
        Ok(spec.argv.clone())
    }
}

#[async_trait]
impl Backend for Local {
    fn capabilities(&self) -> BackendCapabilities {
        self.supervisor.capabilities()
    }

    async fn open(&self, confine: &Confine) -> Result<Arc<dyn SessionManager>> {
        self.supervisor.open(confine).await
    }
}
