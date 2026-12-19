//! Instructions a caller can offer.
//!
//! A skill is a directory whose entry point is `SKILL.md`, following the published Agent Skills
//! layout rather than inventing one. What travels here is the catalogue entry — a name, one line, and
//! where the body lives — because that is the first level of disclosure: a prompt carries every name
//! and description, and nobody pays for the bodies until one is asked for.
//!
//! Asking a catalogue what it has and reading a body are different transactions. [`SkillIndex`] is the
//! first: a query, fallible, and it answers with entries. The trait is async so a remote store can
//! await its own I/O; this crate creates no runtime, thread or background task for it, and local
//! snapshots — `Query`, `Document`, `Bm25`, `Directory::skills` and `Live::snapshot` — remain
//! synchronous. The second is not here — a body is bytes, and
//! the only door to bytes is the file tree, inside the same boundary as everything else. A second door
//! to the same files would be a boundary with a side entrance.

mod catalogue;
#[cfg(feature = "skill-directory")]
pub mod index;
mod item;
mod name;
#[cfg(test)]
mod tests;

pub use catalogue::{SkillIndex, Sources, Warning, find};
pub use item::{Skill, SkillMeta};
pub use name::SkillName;
