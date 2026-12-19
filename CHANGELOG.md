# Changelog

One section per release, newest first. Entries record caller-visible changes and migration, not every
commit or implementation detail.

## 0.1.0 - 2026-12-19

**Upgrading from `0.1.0-rc.4`.** The first public `0.1.0` release contains breaking API and
behavior changes; the migration steps are collected below.

### Changed

- **Router constraints are enforced.** Targets and candidates carry `Capabilities`, `Limits` and
  `Lifecycle`. Router filters candidates before classification or policy, revalidates the selection
  immediately before dispatch and checks whole and streamed responses against the selected canonical
  model, declared outputs and token limits. Register the model reference a provider actually returns.
- **Generation policies choose an operation.** `RouteDecision` gains `operation`, `RouteContext`
  gains the request, and generation without a policy decision fails at `operation`. Embed and Decide
  keep fixed operations and default selection. `Operation` adds `Video`; operation/output pairs are
  Chat or Transcribe → Text, Speech → Audio, Image → Image and Video → Video.
- **Requests carry caller measurements.** `ModelRequest`, `EmbedRequest` and `DecisionRequest` gain
  `RequestMeasurement { input_tokens, max_input_bytes }`. Router requires them only for targets that
  declare the corresponding limit; the crate does not count tokens or fetch URLs. An unset Chat
  output ceiling inherits the target limit, but no ceiling is injected into media request shapes.
- **Dispatch is operation-aware.** `Generator` adds defaulted `accepts_for`, `generate_for` and
  `generate_stream_for`; Provider adds `generate_for` and `generate_stream_for`, with options checked
  and projected per operation. Legacy multi-route generators must override these methods instead of
  letting a selected operation reach option-inferred dispatch. Direct operation-less Provider calls
  retain their compatibility behavior.
- **Provider generation is optional.** Use `Provider::from_embedder` or `Provider::from_decider` for
  a pure provider; `Provider::new` is unchanged and `generator()` now returns an `Option`. Valid
  generation requests without a generator are `Unsupported` at `operation` after normal request
  validation. Pure providers can serve Router embedding and decision targets.
- **Indexes support remote I/O.** `SkillIndex::search/list` and `ToolIndex::search` are async. Add
  `.await` to calls and `#[async_trait]` / `async fn` to custom implementations. Local BM25,
  `Directory::skills` and `Live::snapshot` stay synchronous; no production Tokio dependency or
  background task is added.
- **Lua routing returns operations.** Decisions include `operation`; `nil` uses the default only for
  Embed/Decide. Lua sees a safe request summary without message or option values. Measurements above
  `i64::MAX` are exact decimal strings; smaller values remain Lua integers.
- **Sandbox authority is application-defined.** No generic process capability is planned: an
  application wraps and grants the process operations a tool needs and owns their lifetime.
  `SessionFeatures.events` is removed because Session has no event-stream operation; `tty` declares
  allocation and merged output, not resize support.

### Added

- `Mcp::http_with_client` accepts a caller-owned `reqwest::Client` for authentication headers, TLS
  roots, proxies and redirect policy. The `mcp` feature now enables the existing direct `reqwest`
  dependency; default `Mcp::http`, timeouts, reconnects and credential redaction are unchanged.
- `RouteTarget::from_descriptor` checks that a `ModelDescriptor` matches the registered model.
  `ProviderOptions::requires_hosted_web_search` lets Router check each candidate's projected options.

## 0.1.0-rc.4 - 2026-12-19

**Upgrading from `0.1.0-rc.3`.** This candidate contains breaking API, persisted-data and wire
changes.

### Changed

- **Sandbox protocol v2:** session routes are boundary-scoped, `SessionRequest` no longer carries a
  boundary, and version-1 peers are refused. Session ownership and reuse checks stay server-side.
- `WorkspaceId` accepts one RFC-1123 host label. `MediaSource::Inline.bytes` is padded base64 on the
  wire; persisted numeric byte arrays must be re-encoded.
- `Usage::fold` returns `Result` for incompatible or overflowing prices. `Usage::validate` rejects
  overflowing token/cache totals, while meter accumulation saturates. Work meters remain unknown
  unless both sides report them.
- `Resources::max_output_bytes = None` means the 1 MiB default, not unbounded. Session listings hide
  wrapped launch arguments. In-process hosts repeat `can_enforce` in their own `open`, and a remote
  endpoint applies the check before opening its side.
- Router filters exact matches by operation and validates/projects provider options. Lua removes
  protected calls and native string patterns; exhausted instruction budgets stay exhausted.

### Added

- Provider option projection supports application-owned fallback. MCP adds configurable timeouts,
  bounded connections and progress notifications delivered through `ToolProgressSink`.
- A router example demonstrates aliases, mixed-provider options and fallback.

### Fixed

- Driver validation, stream error preservation, reasoning replay, response-size bounds and stalled
  error bodies were hardened across all vendors.
- Sandbox output draining, policy narrowing, proxy limits and remote failure mapping were hardened;
  MCP credential redaction, skill refresh and tool snapshot consistency were improved.

## 0.1.0-rc.3 - 2026-12-17

**Upgrading from `0.1.0-rc.2`.** This candidate introduces the model-operation vocabulary and two
media drivers.

### Changed

- Provider methods take `model: &ModelRef`; request structs and `Config::default_model` no longer
  select the model.
- `Operation` declares tasks separately from content kinds. `Capabilities` gains `operations` and
  `supports`; `Output` is replaced by `PartKind`. Persisted `embed`/`decide` outputs move to
  `operations`.
- `CapView` and `Binding` are `Clone`, not `Copy`; narrowing cannot recover undeclared authority.
- `Usage::work_value` returns `Option<u64>`. `ToolMeta::default` conservatively assumes mutation.
- Tool/model names are validated consistently. `Enforcement` and `SessionState` gain serde-defaulted
  deadline/failure fields; `sandbox::tighter` is removed.

### Added

- `inference::router` ranks registered targets and dispatches through a selected provider, with an
  optional classifier, routing policy and bounded `router-lua` implementation.
- `StreamEvent::PartEnd` closes streamed parts. `ToolProgressSink` reports progress outside messages
  and model requests.
- `dashscope` adds native conversations, images, speech, transcription and embeddings. `minimax`
  adds H3 images and T2A speech; conversations remain with Anthropic and video is unsupported.

### Fixed

- Message/tool/driver validation gained field coordinates. Remote output bounds, MCP failures, skill
  refresh and network narrowing received correctness and security fixes.

## 0.1.0-rc.2 - 2026-12-06

**Upgrading from `0.1.0-rc.1`.** This candidate adds remote and confined execution, tool sources
and vendor drivers.

### Migration

- `skill::Query` moved to `search::Query`.
- Tool capabilities use typed `CapabilitySlot`s: `Tool::needs` returns slots, `CapSet::missing` is
  `unsatisfied`, and capability lookups take a slot.
- `Registry::get` was removed; use `call`, `meta` or `definitions`. Obtain sandbox managers through
  `Backend::open` and sessions through `SessionManager::start`.
- `Question`, `Verdict` and `SessionOutput` gained fields. Struct literals need updating; serde
  defaults keep older JSON readable where documented.
- Generation validates conversations before dispatch, and streams use an idle timeout rather than a
  whole-stream deadline.

### Added

- `sandbox-local`, `sandbox-bwrap` and `sandbox-seatbelt` provide process hosts with explicit
  enforcement declarations. `sandbox-remote` and `sandbox-serve` add the versioned remote protocol,
  endpoint identity and ownership checks.
- `tool::Source`, `Static` and `Mcp` supply tools to a refreshing registry. `ToolIndex` and `Lexical`
  provide BM25 discovery; `Described` changes only a tool's model-facing description.
- `openai` adds responses, images, speech, transcription, embeddings and decisions. `anthropic` adds
  whole and streamed messages with tools and replayable thinking.
- Directory/live skill indexes, search, typed decisions, usage accounting and the skills, tools, MCP,
  persona and serve examples complete the initial application seams.

### Changed

- Registry dispatch uses snapshots. Egress proxying uses hyper while policy stays in this crate.
- HTTP drivers share reqwest/rustls transport with ring and the platform trust store.
- Session output is bounded and reports dropped prefixes or abandoned tails; local sessions own one
  process rather than a process tree.

### Fixed

- HTTP half-close handling, local-session cleanup and close/input behavior were corrected.

## 0.1.0-rc.1

The first release candidate. The crate is named `purr-kit`; the shorter crates.io name was already
held by an unrelated parser.

- `error`: one structured error with kind, field, message and retry delay.
- `message`: messages, multimodal parts, tool definitions, calls, results and raw JSON arguments.
- `inference`: model identity and capabilities, generation, streaming, embeddings, decisions and
  usage accounting, with Provider and driver traits.
- `sandbox`: file, network, environment and resource boundaries with explicit enforcement reports.
- `tool`: Tool, Registry, Binding and application-defined typed capabilities.
- `skill` and `search`: discoverable instructions and BM25 ranking.
- `skill-directory` is the first optional implementation; default features are empty and the core
  carries only serde, serde_json and async-trait.
- No agent loop, store, daemon, session service or always-on provider client is included.
