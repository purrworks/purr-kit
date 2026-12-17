//! Where a registry's tools come from, and the one source this crate ships.
//!
//! A source is a seam rather than a mechanism: it answers what it offers right now, and nothing else.
//! There is no retry, no watcher and no reconnect here — a reconnect belongs to a transport below a
//! source, and *when* to ask again is a decision the application owns, the same way it owns the loop
//! and the schedule of a catalogue.

use std::sync::Arc;

use async_trait::async_trait;

use crate::error::Result;

use super::registry::Tool;

/// Somewhere tools come from.
///
/// The registry asks every source when it is refreshed and swaps the answers in whole, so a source is
/// read far more often than it is consulted: it hands over the tools it lists, and the registry decides
/// what is served, what replaced what, and what a failure did to the previous answer.
///
/// A source is a tool's *provenance*, not its transport. The crate ships [`Static`] and, behind the
/// `mcp` feature, `Mcp`; a plugin directory or a database is a source an application
/// writes, with whatever client it already has below it.
#[async_trait]
pub trait Source: Send + Sync {
    /// The name a report uses for this source.
    fn name(&self) -> &str;

    /// Every tool it offers right now.
    ///
    /// A source that cannot be reached answers `Err`, never an empty list. "The server has no tools"
    /// and "I could not ask the server" are different facts, and a registry that could not tell them
    /// apart would erase a conversation's tools on a network blip.
    ///
    /// A tool listed here must declare no [`needs`](Tool::needs). A capability is a handle into this
    /// process, and a tool that answers from somewhere else cannot be given one; the registry refuses a
    /// listing that declares it rather than narrowing a handle to a second process. That is a boundary
    /// rather than a limitation: a source that needs a secret, a credential or a client to reach its
    /// tools holds them itself, below the seam, and does not ask the application to hand them through a
    /// tool call.
    async fn list(&self) -> Result<Vec<Arc<dyn Tool>>>;
}

/// A fixed list, as a [`Source`].
///
/// The source for tools this process already holds: a plugin's tools, an assembly that arrived from
/// somewhere else, a test double. `Registry::register` is the shorthand for one tool of that kind, and
/// it publishes immediately — a source's list arrives on the next
/// [`refresh`](super::Registry::refresh), because a source is only read when it is asked.
pub struct Static {
    name: String,
    tools: Vec<Arc<dyn Tool>>,
}

impl Static {
    /// Name a list.
    #[must_use]
    pub fn new(name: impl Into<String>, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        Self {
            name: name.into(),
            tools: tools.into_iter().collect(),
        }
    }
}

#[async_trait]
impl Source for Static {
    fn name(&self) -> &str {
        &self.name
    }

    async fn list(&self) -> Result<Vec<Arc<dyn Tool>>> {
        Ok(self.tools.clone())
    }
}
