//! What a refresh changed, and what each source last said.
//!
//! One noun: the report. A caller reads it to answer two questions a `bool` cannot — the prompt carries
//! the tool list, so a change invalidates a cached prefix, and a caller that watches for a tool
//! disappearing needs to know *which* one. It is the same shape as the skill catalogue's `Refresh`,
//! because it is the same question asked of a different list.

use crate::Error;
use crate::message::ToolName;

/// What a refresh changed, and which sources it could not use.
///
/// Names rather than tools: the caller already holds the definitions through
/// [`Registry::definitions`](super::Registry::definitions), and a report is something a program logs,
/// compares and branches on.
///
/// Each list is sorted by name, so two identical refreshing runs produce identical reports whatever
/// order the sources answered in. A local [`register`](super::Registry::register) or
/// [`extend`](super::Registry::extend) is published immediately and is not reported by a refresh:
/// refresh compares the source listings that were swapped in, not the process's own table.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Refresh {
    /// Names that appeared.
    pub added: Vec<ToolName>,
    /// Names whose definition changed, compared by value: the same schema written twice is not a change,
    /// and a caller that invalidated its prompt over one would be paying for nothing.
    ///
    /// Only source-owned tools are compared here. A tool registered through
    /// [`register`](super::Registry::register) or [`extend`](super::Registry::extend) is published
    /// immediately and its definition is not read by a refresh, so a local tool whose definition is
    /// computed dynamically is not reported as changed.
    pub changed: Vec<ToolName>,
    /// Names that disappeared.
    ///
    /// A name a later source took over is here too: the earlier source no longer serves it, even though
    /// the snapshot still answers to that name. It appears in [`added`](Refresh::added) in the same
    /// report, because what changed is who serves it.
    pub removed: Vec<ToolName>,
    /// Sources this refresh asked and could not use, with the reason.
    ///
    /// Two causes, because both leave the attempt with nothing to serve: the source could not be
    /// reached, or it answered and its listing was refused because a tool it offered declared a
    /// capability. A failed source keeps serving the tools it served before, so this is not a change to
    /// what the model sees — it is something the caller may want to log, retry later, or show a human.
    pub failed: Vec<SourceFailure>,
}

impl Refresh {
    /// Whether what the registry serves says the same thing it did before.
    ///
    /// [`failed`](Refresh::failed) is not part of it, for the reason a failed source keeps its tools:
    /// the snapshot the model reads did not change. A caller asking "may I keep the prompt I built"
    /// wants this answer; a caller asking "is anything wrong" reads the failures.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.changed.is_empty() && self.removed.is_empty()
    }
}

/// One source whose listing a refresh could not use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFailure {
    /// The name the source gave.
    pub source: String,
    /// What went wrong: the failure the source returned, or the refusal of a listing it did return.
    pub error: Error,
}

/// What one source's last listing came back with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Listing {
    /// Nobody has asked it yet.
    ///
    /// Not the same fact as [`Listing::Succeeded`] with no tools, and kept separate for that reason: a
    /// source that has not been listed is not a source that listed nothing.
    Never,
    /// It answered. Which tools it offered is [`SourceStatus::tools`].
    Succeeded,
    /// It was asked and produced nothing usable: it could not be reached, or its listing was refused
    /// because a tool it offered declared a capability. Anything it served before is still being served.
    Failed(Error),
}

/// Where one source stands: its name, its last listing, and what it serves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceStatus {
    /// The name the source gave.
    pub source: String,
    /// What the last attempt to list it came back with.
    pub listing: Listing,
    /// How many names in the snapshot it serves.
    ///
    /// Counted after collisions, so it is what the source actually answers for rather than how many
    /// tools it listed. After a failed listing it counts the tools that were kept, which is why a source
    /// reported as failed can still serve something.
    pub tools: usize,
}
