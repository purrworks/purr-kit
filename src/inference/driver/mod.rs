//! Vendors, bound over a network.
//!
//! An implementation lives in one directory per vendor, behind a feature a caller enables, because a
//! driver binds something outside this crate: a vendor's HTTP surface. `docs/architecture.md` states
//! the rule — only this directory, `sandbox/host/` and `skill/index/` may name a crate that arrives
//! behind a feature, and `tests/core_dependencies.rs` holds the other half of it.
//!
//! Nothing here is a runtime. A driver answers one call; how many calls a conversation takes is the
//! application's decision, and this crate has no loop to put them in.
//!
//! A credential shape lives above any one vendor, because a header name belongs to the credential
//! rather than to the host that receives it.

mod auth;

#[cfg(feature = "anthropic")]
pub mod anthropic;

#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "dashscope",
    feature = "minimax"
))]
mod config;

#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "dashscope",
    feature = "minimax"
))]
mod frames;

#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "dashscope",
    feature = "minimax"
))]
mod model;

#[cfg(feature = "dashscope")]
pub mod dashscope;

#[cfg(feature = "minimax")]
pub mod minimax;

#[cfg(feature = "openai")]
pub mod openai;

#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "dashscope",
    feature = "minimax"
))]
mod transport;

pub use auth::Auth;
