//! What a command may touch, and which backend can actually enforce it.
//!
//! Four **orthogonal** dimensions rather than one ladder: files, network, environment, resources. A
//! single ordered enum reads well in a table and then cannot express "writes under `/srv`, no network,
//! and only these four environment variables", which is the shape every real deployment asks for.
//!
//! The second half is [`Enforcement`]: what a backend can **actually** keep, declared rather than
//! discovered. A boundary a backend cannot enforce must be an error where an operator sees it, never a
//! silent downgrade.

mod backend;
mod confine;
mod enforce;
mod env;
mod exec;
mod exit;
mod factory;
mod files;
pub mod host;
mod net;
#[cfg(any(feature = "sandbox-remote", feature = "sandbox-serve"))]
pub mod proto;
#[cfg(feature = "sandbox-serve")]
pub mod serve;
#[cfg(test)]
mod tests;

pub use backend::{
    OutputChunk, Session, SessionInfo, SessionManager, SessionOutput, SessionStream,
};
pub use confine::Confine;
pub use enforce::{BackendCapabilities, Enforcement, SessionFeatures};
pub use env::EnvPolicy;
pub use exec::{ExecOptions, ExecPolicy, Resources, SessionSpec, tighter};
pub use exit::{ExitReason, SessionExit};
pub use factory::{Backend, Sandbox};
pub use files::Files;
pub use net::{Mitm, NetAction, NetMode, NetPolicy, NetRule};
