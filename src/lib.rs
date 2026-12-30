//! A little kit for agents with claws.
//!
//! `purr-kit` supplies the pieces an application needs to assemble its own agent, and nothing that
//! assembles one for it.
//!
//! | Module | What it covers |
//! | --- | --- |
//! | [`error`] | One failure shape, with a coordinate in the request. |
//! | [`message`] | Messages, their parts, the citations, transcripts and subtitles those parts carry, and the tool definitions that ride beside them. |
//! | [`inference`] | Model identity, capabilities, limits and lifecycle, the call shapes and their measurements, the driver traits, and what a call cost. |
//! | [`inference::router`] | Per-call routing: registered targets ranked by BM25, an optional classifier and policy, and dispatch through the chosen provider. Behind `router-lua`, the Lua policy runs in a sandboxed Lua 5.4 VM. |
//! | [`inference::driver`] | Vendors, over a network, with one credential shape, one configuration shape, one model-reference rule, one URL-joining rule and one transport rule shared above them. Four ship: `openai`, `anthropic`, `dashscope` and `minimax`, each behind its own feature. |
//! | [`tool`] | Tool definitions in execution, the capabilities a tool declares, a registry that can be refreshed from sources, an index over what it serves, a wrapper that replaces the description a model reads, and progress a tool reports through a sink without entering the conversation. |
//! | `tool::mcp` | An MCP server as a source of tools, behind `mcp`: a child process, a pair of streams, or a Streamable HTTP endpoint, including a caller-owned HTTP client for authentication and transport configuration. That one directory sits under `tool/` because a source is what it produces, not because it is a tool. |
//! | [`sandbox`] | Four independent boundary dimensions, and what a backend can enforce. |
//! | `sandbox::host` | Platforms, behind `sandbox-local`, `sandbox-bwrap`, `sandbox-seatbelt` and `sandbox-remote`. Four ship: `local`, which starts a real process, gives it an allow-listed environment, and confines nothing — and declares that rather than pretending; `bwrap`, which turns a confinement into bubblewrap mounts, namespaces and, for `AllowList`/`Proxy`, a host-side proxy reached over a Unix socket; `seatbelt`, which turns it into a macOS Seatbelt profile applied by `sandbox-exec` and reaches that same proxy over a token-guarded loopback port; and `remote`, whose boundary is on the far side of a connection. A host says what it can enforce and how its confinement wraps the argv; one supervisor above it supplies the process, its pipes, its log by cursor, its exit and its lifecycle. |
//! | `sandbox::proto`, `sandbox::serve` | The protocol the remote host and its endpoint share, behind `sandbox-remote` and `sandbox-serve`: the wire vocabulary, the version every request names, and `Endpoint`, which answers one connection's routes for one `Sandbox`, plus `Identity`, who that connection serves. `serve_as` takes a stream it did not open and the identity its caller authenticated, so the listener, TLS, the gateway and signals stay the caller's; `serve` is `serve_as` with `Identity::Anonymous`. |
//! | [`search`] | A question, a document, and Okapi BM25 over a name and a description. |
//! | [`skill`] | Instructions with a name, one line, and a path to the body. |
//! | `tracing` | The telemetry layer, crate-internal: the event and span macros, and the three rules that decide what may be one. Disabled unless the `tracing` feature is on: no event, a unit span and no field evaluated. |
//!
//! What is absent is as deliberate as what is present. There is no loop, no storage and no session:
//! the application owns the conversation and decides when to call a model or run a tool. An
//! implementation of a seam — a driver, a sandbox host, a skill index — is a feature a caller enables,
//! so a build that enables none of them carries no vendor interface at all. `openai`, `anthropic`,
//! `dashscope` and `minimax` are such features, and each carries the routes its own vendor serves;
//! `minimax` is the media half of its vendor — H3 images and T2A speech — while its conversations
//! belong to `anthropic`; `sandbox-local`,
//! `sandbox-bwrap`, `sandbox-seatbelt` and `sandbox-remote` are ones too, because a host binds a
//! runtime — a connection for the last — and a caller
//! who does not want a process host should not compile one; and `mcp` is one because a protocol client is a thing a build
//! either asked for or did not; `sandbox-serve` is the one feature with no host behind it, because what
//! it compiles is the endpoint a remote host talks to. `router-lua` is an implementation feature as
//! well: the core router ranks and dispatches without it, while the feature adds the Lua policy and
//! with it a bundled Lua 5.4 VM. The `tracing` feature is a fifth kind: it enables no implementation, it turns on the events this crate
//! emits about its own work, and a build without it emits none of them and evaluates none of their fields.
//! `docs/architecture.md` states the rules that decide where a type lives.

pub mod error;
pub mod inference;
pub mod message;
pub mod sandbox;
pub mod search;
pub mod skill;
pub mod tool;

mod tracing;

pub use error::{Error, ErrorKind, Result};
pub use inference::{
    Billing, CacheTtl, Candidate, Capabilities, ClassificationContext, Classifier, Details, Field,
    FinishReason, InputTokenUsage, Lifecycle, Limits, ModelDescriptor, ModelId, ModelRef, Money,
    Operation, Options, Outcome, OutputTokenUsage, ProviderOptions, ReasoningAccounting, Receipt,
    RequestMeasurement, RouteCandidate, RouteContext, RouteDecision, RouteTarget, Router,
    RoutingClassification, RoutingPolicy, RoutingRequest, Usage, Warning, WorkKind,
};
#[cfg(feature = "router-lua")]
pub use inference::{LuaLimits, LuaPolicy};
pub use message::{
    Citation, CitationLocation, Content, MediaSource, Message, Metadata, Part, PartKind, Role,
    TextRange, TimedSpan, ToolArguments, ToolCall, ToolDefinition, ToolName, ToolResult,
    TranscriptMeta,
};
