//! What a tool is, what it may touch, and where a registry finds one.
//!
//! A tool declares the capabilities it reads, by name, and receives exactly those; a call naming a
//! tool the registry does not hold is refused by name. Nothing here decides whether a call *should*
//! run: a tool that reports a failure returns content the model reads, and a caller that wants a human
//! in the loop asks before dispatching.
//!
//! A capability is a trait with a name, not an enum, and purr-kit implements none of them: which
//! capabilities exist is the application's decision, and this module only supplies the slot a tool
//! reads one from.
//!
//! Tools arrive two ways: registered by the application, which publishes them immediately, or listed by
//! a [`Source`] when [`Registry::refresh`] asks, which is the only operation here that can take as long
//! as a network does. A source is a seam this crate does not implement — a server, a plugin directory
//! and a database are all application code — and the schedule of a refresh is the caller's, like every
//! other policy in this kit.
//!
//! A catalogue too large to render is searched through [`ToolIndex`], which is derived from what the
//! registry serves rather than held by it: the caller hands [`Registry::definitions`] over, so no cache
//! here can outlive a refresh nobody told it about. The trait is async so a remote store can await its
//! own I/O; it creates no runtime, thread or background task, and [`Lexical`] ranks a handed-over slice
//! synchronously.
//!
//! One part of a definition is the caller's rather than the tool's: the description a model reads.
//! [`Described`] wraps a tool and replaces that text, which is how a prompt budget and a retrieval rank
//! are adjusted without a second implementation of the tool.
//!
//! A tool reports progress while it runs through [`Binding::progress`]: [`Progress::emit`] hands a
//! [`Part`](crate::message::Part) to the caller's [`ToolProgressSink`], and the record stays out of the
//! conversation and the tool's result. [`Registry::call_with_progress`] and
//! [`Registry::call_batch_with_progress`] attach a sink; [`Registry::call`] and [`Registry::call_batch`]
//! attach none, so progress there is a no-op.

mod binding;
mod capability;
mod describe;
mod index;
#[cfg(feature = "mcp")]
pub mod mcp;
mod progress;
mod refresh;
mod registry;
mod source;
#[cfg(test)]
mod tests;

pub use binding::Binding;
pub use capability::{Allow, CapSet, CapView, Capability, CapabilitySlot, Unsatisfied};
pub use describe::Described;
pub use index::{Lexical, ToolIndex};
#[cfg(feature = "mcp")]
pub use mcp::Mcp;
pub use progress::{Progress, ToolProgressSink};
pub use refresh::{Listing, Refresh, SourceFailure, SourceStatus};
pub use registry::{Registry, Tool, ToolMeta};
pub use source::{Source, Static};
