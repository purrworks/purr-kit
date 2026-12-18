//! The vocabulary a remote boundary speaks, and nothing else.
//!
//! Serde types over the crate's own shapes — a boundary, a session, a page — with no transport in
//! them. Both halves compile against this module, so the field one half writes and the field the other
//! half reads cannot drift, and a build that wants only one half still carries one copy of the
//! vocabulary.

mod boundary;
mod capability;
mod credential;
mod failure;
mod output;
mod session;

#[cfg(test)]
mod tests;

pub use boundary::{BoundaryAnswer, BoundaryRequest};
pub use capability::CapabilityReport;
pub use credential::Credential;
pub use failure::Failure;
#[cfg(any(feature = "sandbox-remote", test))]
pub(crate) use output::MAX_ENCODED_BYTES;
pub use output::{OutputPage, WireChunk, WireStream};
pub use session::{SessionAnswer, SessionRequest, SessionState};

/// The version both halves speak, and the value of [`PROTOCOL_HEADER`].
///
/// Version 2 scopes every session route under the boundary that owns it, so a session id is no
/// longer a global address and an old handle cannot reach a session that reused its id.
pub const PROTOCOL_VERSION: u32 = 2;

/// The header every request and response carries.
///
/// Lowercase because the value is handed to a `HeaderName` built from a static string, and HTTP header
/// names are case-insensitive on the wire.
pub const PROTOCOL_HEADER: &str = "purr-sandbox-protocol";
