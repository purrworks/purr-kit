//! What a call names, what a model declares, what comes back, and what it cost.
//!
//! A call names a model ([`id`]); the model declares what it can do ([`model`]); a driver's own options
//! ride beside the request, typed at both ends and erased only in between ([`options`]). The call
//! shapes are here too, for generation, embedding and decision, along with the traits a driver
//! implements ([`Generator`], [`Embedder`], [`Decider`]). [`router`] selects one registered target per
//! call — exact match or BM25, with an optional classifier and policy — and dispatches through the
//! chosen [`Provider`].
//!
//! Every answer carries both halves of what a caller needs to record: which model answered, and what it
//! used.
//!
//! Accounting lives here rather than in a module of its own because nothing else has a price. A tool
//! spends wall-clock time inside a sandbox boundary and reports no meter; a conversation's spend is
//! the sum of its model calls.

mod decision;
mod details;
pub mod driver;
mod embedding;
mod generation;
pub mod id;
pub mod model;
mod money;
pub mod options;
mod outcome;
mod provider;
pub mod router;
#[cfg(test)]
mod tests;
mod usage;

pub use decision::{
    Candidate, DecisionRequest, DecisionResponse, Probability, Question, QuestionKind, Verdict,
};
pub use details::{CacheTtl, Details};
pub use embedding::{EmbedRequest, EmbedResponse};
pub use generation::{GenerateResponse, ModelRequest, StreamEvent};
pub use id::{ModelId, ModelRef};
pub use model::{
    Capabilities, FinishReason, Lifecycle, Limits, ModelDescriptor, Operation, RequestMeasurement,
};
pub use money::{Billing, Money};
pub use options::{Field, Options, ProviderOptions, Warning, accept};
pub use outcome::{Outcome, Receipt};
pub use provider::{Decider, Embedder, Generator, Provider, Stream};
pub use router::{
    ClassificationContext, Classifier, RouteCandidate, RouteContext, RouteDecision, RouteTarget,
    Router, RoutingClassification, RoutingPolicy, RoutingRequest,
};
#[cfg(feature = "router-lua")]
pub use router::{LuaLimits, LuaPolicy};
pub use usage::{InputTokenUsage, OutputTokenUsage, ReasoningAccounting, Usage, WorkKind};
