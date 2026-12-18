# Changelog

One section per release, newest first. What moved and why, not every commit: a change a
caller has to act on is named with the shape it changed.

## Unreleased

### Changed

- **Breaking:** The sandbox wire protocol is version 2: session routes are boundary-scoped under
  `/v1/boundaries/{boundary}/sessions[/{id}/…]`, and `SessionRequest` no longer carries `boundary`.
  The endpoint resolves a session only under the boundary stamped at registration and still checks
  its owner and manager, so an old manager or session handle gets `404` when another boundary reuses
  a session id rather than reaching the new session. Remote session handles and manager calls,
  including `terminate`, name their boundary on every request; the remote manager no longer keeps a
  local started-id filter and lets the endpoint answer `404` for a session absent from the named
  boundary. Version-1 peers are refused at the protocol header or capability report.
- **Breaking:** `WorkspaceId::new` now accepts only one RFC-1123 host label — 1 to 63 ASCII letters,
  digits or hyphens, not starting or ending with a hyphen — so underscores, overlong ids and hyphen
  edges are refused rather than pasted into a hostname.
- **Breaking:** `router-lua` removes `pcall`, `xpcall` and the native string pattern functions
  (`string.find`, `string.match`, `string.gmatch`, `string.gsub`), and an exhausted instruction
  budget stays exhausted so every later call fails closed. Its budget counts Lua bytecode only;
  native library calls remain bounded by the memory ceiling and their inputs, and classification
  JSON nested deeper than 128 levels is `Unusable` at `classification`. Scripts using the removed
  entry points must change.
- **Breaking:** `MediaSource::Inline.bytes` serializes as a padded RFC 4648 base64 string instead of
  a JSON array of byte values, and deserialization accepts only that string. The core encodes and
  strictly decodes the field itself, so the compact form adds no dependency; persisted messages that
  carry numeric arrays must be re-encoded.
- **Breaking:** `Usage::fold` returns `Result<Usage>` and refuses prices that cannot be added — a
  currency or scale mismatch, or units that overflow `i64` — rather than silently dropping the cost.
  `Usage::add_meter` keeps a work meter only when both sides reported it, and `Usage::validate`
  refuses token totals or cache sums that overflow instead of saturating them into a passing check.
- `Resources::max_output_bytes = None` means the host's one-mebibyte default ceiling, not unbounded:
  `Resources::narrowed_to` returns an explicit cap, `Confine::narrows_to` compares against that
  effective ceiling, and a session can no longer widen an undeclared boundary with a huge value —
  the remote endpoint refuses it and a session manager caps it at the default.
- `SessionInfo::argv` now reports the caller's own command line rather than the host's wrapped
  launch argv, so a listing cannot expose a proxy token or profile argument a wrapper carries.
- The shipped sandbox hosts repeat `can_enforce` in their own `Backend::open`, so calling a concrete
  host's `open` directly cannot bypass the gate `Sandbox::open` applies.
- The `tracing` layer with its feature off evaluates no event or span field, parent expression or
  clock, while still type-checking every expression at the call site.
- The router's default choice filters exact hint matches by the call's operation and answers
  `Unsupported` at `capabilities` when every matching target lacks it; its BM25 table is built
  lazily on the first query, and candidate values are materialized only when a policy or classifier
  asks for them.
- The router now checks every request option name against the applicable candidate targets and
  projects the request's options to what the selected provider accepts for that call before
  dispatch, so one request can carry several providers' typed options for an application-owned
  fallback. A name no applicable candidate accepts is refused before dispatch as `Invalid` at
  `options.<id>`; direct `Provider` calls keep their strict option check. Existing single-provider
  requests and direct provider calls behave as before.

### Added

- `Options::retain_accepted` projects an option set to a list of accepted names while sharing the
  kept entries, and `Provider::accepted_options` / `Provider::project_options` expose a provider's
  declared option names per operation and the same projection for callers that try providers
  directly in a fallback chain.
- `Mcp::with_connect_timeout` and `Mcp::with_request_timeout` configure the 30-second connect and
  60-second request bounds; MCP stream sources now consume their stream pair on the first connection
  attempt, including a cancelled, timed-out or failed handshake, and refuse to reuse it.
- MCP `tools/call` progress notifications now reach `ToolProgressSink`: when a call carries a sink,
  `notifications/progress` received during the call are emitted as `Part::Data` with `progress`, plus
  `total` and `message` when present, under the call's tool name and id, and never enter the returned
  content. Progress is observational and best-effort: early notifications use a bounded per-token
  queue and a short post-response drain, and calls without a sink subscribe to nothing.
- `examples/router`, `benches/router.rs`, the fifteen-run feature gate and the macOS
  `platform-lint-doc` check were added to document and guard the router, options projection and
  platform-gated hosts.

### Fixed

- Skill catalogue refreshes serialize their swap so an older build cannot overwrite a newer snapshot,
  and compare outside the snapshot lock so readers are not gated by a large diff. Tool batches resolve
  every call from the snapshot they began with; refresh reports compare source tools by definition,
  including a source that reuses the same tool object with a changed definition, while dynamic local
  definitions are not reported as changed or deep-copied on every refresh.
- DashScope streams report a JSON refusal carried by HTTP 200 rather than a truncated stream, close
  URL audio and word-timestamp parts before `End`, refuse malformed tool indices (a null index falls
  back to its position), blank error messages and empty media URLs, and request
  `result_format: "message"` for transcription. `Message` equality treats empty metadata as absent,
  a skills root that cannot resolve to an absolute path is invalid, `Provider::embed` refuses zero
  dimensions before dispatch, and `CheckedStream` latches an interim usage failure through to
  `result`.
- OpenAI and Anthropic reasoning round trips stay consistent: OpenAI reads raw reasoning `content`
  beside `summary` and its stream emits the same newline separator between the two halves; Anthropic
  drops reasoning from another vendor with a `reasoning_not_replayable` warning instead of replaying
  a foreign signature, refuses a delta for an already-closed block, and refuses a tool call whose
  assembled arguments are not an object. A function call with an empty `call_id` or unusable name
  fails before `PartEnd`.
- A streamed call's non-success refusal body is read within the configured timeout in the OpenAI,
  Anthropic, DashScope and MiniMax drivers rather than waiting on a stalled peer. SSE transport
  failures keep their `Timeout` or `Unavailable` kind instead of being flattened to `Unusable`; SSE
  events and total streams are bounded at 16 MiB and 64 MiB, and non-streaming response bodies at
  64 MiB for success and 1 MiB for errors.
- MCP connections and requests are bounded by timeouts; expired HTTP sessions are not replayed,
  response caching is disabled, calls and listings are not retried, 401/403 map to `Denied`, URL
  credentials are redacted from transport errors including URLs containing parentheses, and
  failed-call summaries are bounded. Tool argument decoding no longer repeats unexpected values but
  keeps safe diagnostics such as missing field names, type categories and custom validation
  messages. Azure project names refuse percent escapes, MiniMax non-JSON error bodies are truncated,
  driver response and SSE bodies are bounded, and grouped `use crate::{…}` imports are checked by
  the layering gate, including paths guarded by outer attributes.
- Sandbox session termination and close preserve output already buffered in the pipes: a cancelled
  pump drains what is readable before stopping, marks a possibly truncated tail when a descendant
  still holds a pipe, and reports `tail_lost` instead of a clean `eof`; a failed terminate still
  stops the pumps and a close still releases the input. A session with no input side keeps answering
  `Unsupported` after terminate, `dyn Session::collect` closes the handle on read or wait failure,
  and a page carrying chunks without advancing its cursor is refused.
- `EnvPolicy::narrows_to` refuses dropping an injection while its variable stays allowed, because
  that exposes the host's value; `Files::normalized` validates every root before `/` folds the list
  and refuses `read_only` with a `/` write root, while normalizing roots sorted and deduplicated.
  bwrap cleans `options.work_dir` before checking readable roots, skips non-executable files in its
  program lookup, and `Remote::connect` ignores environment proxies.
- The egress proxy bounds a request head at ten seconds with a timer, compares its token in constant
  time, and strips response headers named in `Connection`; the seatbelt loopback proxy caps live
  connections at 64 and refuses excess connections without blocking shutdown. The remote wire maps
  a stalled answer body to `Timeout` and a truncated body to `Unavailable`, and the endpoint checks
  a reused session id's own `wait` once without treating a ready error as an ended session, leaving
  the failure for the watcher rather than replacing a still-tracked session.

## 0.1.0-rc.3 - 2026-12-17

**Upgrading from `0.1.0-rc.2`.** This release contains breaking API changes; the migration and
persisted-data consequences are collected here.

### Changed

- **Breaking:** Provider and driver calls name their models explicitly. `ModelRequest`,
  `EmbedRequest` and `DecisionRequest` no longer carry `model`; their methods take
  `model: &ModelRef` first, and `Config::default_model` is removed. The hidden bench builders
  follow the same rule.
- **Breaking:** `Operation` (`Chat`, `Transcribe`, `Speech`, `Image`, `Embed`, `Decide`)
  declares what a model does. `Capabilities` gains `operations` and `supports`; an empty list
  serves no operations. `Output` is removed in favour of `PartKind`, and modalities or
  `embedding_dimensions` no longer imply an operation. Struct literals must add `operations`;
  `ModelRequest.output` accepts only text and media generation kinds. Persisted `outputs`
  containing `"embed"` or `"decide"` must move those declarations to `operations`.
- **Breaking:** `CapView` and `Binding` are `Clone`, not `Copy`. Narrowing intersects the
  permitted capabilities, so a tool cannot recover a capability its caller did not declare.
- **Breaking:** `Usage::work_value` returns `Option<u64>`, distinguishing an absent meter from a
  measured zero. `ToolMeta::default` assumes `mutates_state: true`, making an undeclared tool
  unsafe to retry.
- **Breaking:** `ToolName` accepts only ASCII letters, digits, `_` and `-`, up to 128 bytes.
  `ModelId` and `ModelRef` deserialization now applies the same validation as construction.
- **Breaking:** `Enforcement` gains `deadline` and `SessionState` gains `failure`; struct
  literals must add them, while serde defaults keep older JSON readable. `sandbox::tighter` is
  removed. The shipped hosts do not claim deadline enforcement, and a failed remote wait is now a
  terminal failure rather than an endless poll.

### Added

- `inference::router` registers named providers and models, ranks candidates from a model hint,
  and dispatches generation, streaming, embedding and decisions without retrying. It supports an
  application `Classifier` and `RoutingPolicy`; no match is `UnknownModel`. The optional
  `router-lua` feature adds a pure, memory- and instruction-bounded Lua policy.
- `StreamEvent::PartEnd { index }` marks each completed streamed part before `End`, including a
  part with no delta of its own. Callers matching `StreamEvent` exhaustively must add the arm.
- `ToolProgressSink` and `Progress` report best-effort `Part` values while a tool runs.
  `Registry::call_with_progress` and `call_batch_with_progress` opt in; progress stays outside
  messages, tool results and model requests.
- `dashscope` adds native conversations, images, speech, transcription and embeddings, with
  `DashScope::generate_native` for multiple choices. `minimax` adds H3 image generation/editing
  and T2A speech, whole or streamed; MiniMax conversations remain with `anthropic`, and video is
  unsupported. Both drivers have live-key examples.

### Fixed

- Message, tool and driver validation rejects malformed requests before dispatch and unusable
  responses afterward, with structured field coordinates. Stream errors survive `Stream::result`;
  rate-limit delays make `Budget` errors retryable; empty metadata is omitted.
- `NetPolicy::narrows_to` handles mode-dependent empty allow lists and refuses unproved rule or
  proxy changes. Remote output pages are bounded by bytes and chunks, close is idempotent, and
  ended-session tombstones are bounded.
- MCP failures summarize structured and media content without putting inline bytes in the error
  message, and a lost child is dropped before reconnecting. Skill searches probe every source,
  concurrent refreshes compare and swap atomically, and directory errors distinguish invalid UTF-8
  paths from denied access.

## 0.1.0-rc.2 - 2026-12-06

**Upgrading from `0.1.0-rc.1`.** The main source-compatibility changes are:

- `skill::Query` moved to `search::Query`; change the import to `use purr_kit::search::Query;`.
- Tool capabilities are typed slots: `Tool::needs` returns `&'static [CapabilitySlot]`,
  `CapSet::missing` is `CapSet::unsatisfied`, and `CapSet::has`/`CapView::has` take a slot. An
  implementation that only declares `Capability::NAME` still compiles, with `Capability::SLOT`
  supplied by default.
- `Registry::get` was removed; use `call`, `meta` or `definitions`. `LocalManager` and `LocalSession`
  are no longer exported; obtain managers and sessions through `Backend::open` and
  `SessionManager::start`.
- `Question`, `Verdict` and `SessionOutput` gained fields, so Rust struct literals and enum-variant
  construction must be updated. New fields use serde defaults where documented, so stored JSON
  continues to decode.
- `Provider::generate` and `generate_stream` now refuse an ill-formed conversation before dispatch,
  and a streamed call is bounded by its idle window rather than by the whole-call deadline.

### Added

- Five examples with their own READMEs: `skills`, `tools`, `mcp`, `persona`, and the
  `serve`/`serve-client` pair. `serve-client -- --confined` asks the server's host to enforce a
  boundary or refuse it. The gate compiles every example and runs the three that need neither a key
  nor a network through `make examples`.

- `sandbox::serve` and `sandbox::host::remote`, behind `sandbox-serve` and `sandbox-remote`, put a
  boundary on the far side of a connection. `sandbox::proto` carries their HTTP/1.1 vocabulary —
  `CapabilityReport`, `BoundaryRequest`/`BoundaryAnswer`,
  `SessionRequest`/`SessionAnswer`/`SessionState`, `OutputPage`, `Failure` and `Credential` — with
  `PROTOCOL_VERSION = 1` and the `Purr-Sandbox-Protocol` header. Another protocol version is refused
  with `409` rather than answered under rules the request did not accept.

- `Endpoint::new` and `Endpoint::with_credential` answer `GET /v1/capabilities`, the boundary and
  session routes, and `GET /healthz`. `Endpoint::serve` accepts any `AsyncRead + AsyncWrite`, leaving
  the listener, accept loop, TLS, signals and socket peer credentials to the caller. The endpoint
  repeats `can_enforce` before opening and `narrows_to` for every session. An unknown route is `404`,
  a wrong method `405` naming `Allow`, a malformed body `400` at its field, and a spec that widens a
  boundary is `409` at `spec.options`.

- `Remote::connect(target, credential)` fetches capabilities before a boundary can be opened, which
  is why connecting is async while `Backend::capabilities()` stays synchronous. `RemoteTarget::tcp`
  takes a URL and `RemoteTarget::uds` a socket behind `#[cfg(unix)]`; `Remote::with_client` lets the
  caller own TLS roots. Plain HTTP off loopback is refused, including when it would carry a bearer
  token. `tests/remote_tls.rs` proves a real handshake with development-only `tokio-rustls` and
  `rcgen`.

- Output keeps `next_seq`, `eof`, `dropped_before` and `tail_lost`; a write is one request, and
  `wait` polls with a short backoff. A page over 64 KiB is refused at encode rather than split by the
  transport. A connect error or stall is `Unavailable`, a timeout `Timeout`, a 4xx keeps its failure
  kind, a 5xx without one is `Internal`, and an unknown kind is `Unusable` at `kind`. A boundary
  lives in the endpoint's process memory: it outlives the connection that opened it, so a reconnecting
  client can reuse its id, but not an endpoint restart. `SessionManager::list` answers empty because
  the protocol has no session-list route.

- `sandbox::serve::Identity` and `Endpoint::serve_as` make ownership explicit: a boundary belongs to
  the identity that opened it, a session to that boundary's owner, and another identity gets `403`
  on a route naming them rather than a hidden resource; opening a boundary under an id already open
  gets `409` for every identity. `serve` is `serve_as` with `Identity::Anonymous`. A start that races
  a close is checked against the manager that was authorized, not merely the id. Authentication and
  TLS belong to the gateway or accept loop; `Credential` is for a same-machine client.

- `sandbox::host::bwrap`, behind `sandbox-bwrap` on Linux, turns `Confine::files.read` roots into
  `--ro-bind` mounts and write roots into `--bind` mounts. Empty lists retain their documented
  whole-host meaning, and `read_only` keeps that whole host read-only without narrowing it; narrowed
  lists must cover the runtime paths at `open`. `DenyAll` creates a network namespace, and
  `AllowList`/`Proxy` reach the host-side proxy through a Unix socket and a `socat` bridge.

- The bwrap proxy applies `NetPolicy::rules` and `allow_hosts` before dialing and supports `CONNECT`
  and absolute-form HTTP through an `http://` upstream. Unsupported upstream schemes, interception
  `https://` and `socks5://` upstreams, TLS interception and upstream authentication are refused.
  `open` probes bwrap and, for proxy modes, `socat` and a shell, so an unavailable boundary is
  `Unsupported` rather than a weaker one. Closing the boundary
  stops the proxy and its tunnels. No pty, deadline, memory/CPU/disk ceiling or TLS interception is
  claimed.

- `sandbox::host::seatbelt`, behind `sandbox-seatbelt` on macOS, generates a deny-default Seatbelt
  profile with read and write subpaths and applies it through `sandbox-exec`. Narrowed read lists
  must cover `/usr`, `/bin`, `/sbin`, `/System`, `/Library` and `/private/etc`. `DenyAll` emits no
  network rule; `Default` emits `(allow network*)`; proxy modes use a token-guarded loopback proxy
  rather than a second policy implementation in SBPL.

- The seatbelt host probes both that `sandbox-exec` starts and that a deny-default profile is actually
  enforced. A missing binary or a failed probe is `Unsupported`, without matching locale-specific
  error text. It does not claim a pty, deadline, resource ceiling or TLS interception.

- `sandbox::host::local`, behind `sandbox-local`, runs real processes with an `EnvPolicy` allow-list
  plus `inject`, and cursor-read output, but confines nothing. It declares `env_allow_list`, `signal`
  and `max_output_bytes`, and refuses file, network and resource boundaries through `Sandbox::open`;
  `tty` is refused as well. A boundary must be driven on its tokio runtime.

- `tool::Source` and `Static` let a registry obtain tools from elsewhere. `Registry::add_source`
  connects nothing; `Registry::refresh` asks each source in order, swaps in a whole snapshot, and
  returns `Refresh` with `added`/`changed`/`removed`/`failed`. `Registry::status` exposes
  `SourceStatus` and `SourceFailure`. A failed source keeps its previous tools, an unlisted source
  reports `Listing::Never`, and a listed tool declaring capabilities is refused rather than handed a
  handle into the wrong process.

- `tool::mcp::Mcp`, behind `mcp`, lists an MCP server as a `Source` over `Mcp::child`, `Mcp::stream`
  or `Mcp::http`. Construction connects nothing; a listing reconnects, while a call never retries
  because it may have mutated state. A listing preserves each name, description and `inputSchema`.
  Results map block by block, including `structuredContent` as a `Part::Data`; an unmappable block is
  an error rather than silently dropped output, and a failed call becomes `ToolResult` content with
  `is_error` when dispatched.

- `tool::ToolIndex::search` and `tool::Lexical` search definitions by `Query`, with `query.offset`
  and `query.limit`. `Lexical` ranks only the name and description using BM25 and holds no cache of
  its own. `Registry` deliberately has no separate `search`: callers pass the definitions they intend
  to offer the model.

- `tool::Described::new` replaces a tool's description while preserving its name, `input_schema`,
  `needs()` and `meta()`; `execute` forwards the narrowed binding. The next refresh reports the tool
  as `changed`, and a `Lexical` search reranks it.

- `inference::Candidate` records one label a model weighed and its `Probability`.

- `inference::driver::openai`, behind `openai`, supports text and tool calls over `POST /responses`,
  whole or streamed. `Config` takes an `Endpoint` (`OpenAi`, `Azure` on v1, or a custom base URL), an
  `Auth` (`Bearer` or a named header), deadlines and an optional default model. `ResponsesOptions`
  covers reasoning, text format, tool choice, truncation, service tier, prompt caching, hosted tools
  and `include`. Streamed answers preserve `Start`, `Text`, `Reasoning`, `ToolCall` and `End`; an idle
  stream is `Timeout`, an unfinished one `Truncated`. An unsupported part is `Unsupported`, an unknown
  output item `Unusable`, and an unfamiliar `finish_reason` is never invented.

- The OpenAI driver also supports `ImagesOptions` for `POST /images/generations`, `ImageEditOptions`
  for `/images/edits`, `AudioSpeechOptions` for `/audio/speech`, `AudioTranscriptionOptions` for
  `/audio/transcriptions`, `EmbeddingsOptions` for `POST /embeddings`, and `DecisionsOptions` for
  `POST /decisions`. Image URLs are marked `expiring_url`, images count as
  `WorkKind::ImagesGenerated`, speech answers one `Part::Audio` with the media type
  `response_format` implies, `duration_millis: None` and `WorkKind::InputCharacters`, and
  `verbose_json` timestamps arrive as an `application/json` `Part::Data`. Embeddings sort by the wire's `index`
  with `encoding_format` fixed to `float`, refuse a non-text document at `input[i]` and an empty
  batch, and decisions refuse malformed or out-of-range verdicts rather than coercing them.

- `inference::driver::anthropic`, behind `anthropic`, supports `POST /v1/messages`, whole or streamed,
  with tool calls and replayable thinking. `Config` carries `x-api-key`, `anthropic-version`,
  deadlines and an optional default model; `MessagesOptions` carries sampling, stop sequences,
  thinking, tool choice, prompt caching, service tier, speed, effort and format. Streamed answers are
  assembled from `message_start`, block frames and `message_delta`. The wire's `input_tokens` stays
  `uncached`, the inclusive total adds both cache buckets, and `Details::cache_writes` is filled per
  TTL when reported rather than set to zero.

- The Anthropic driver refuses `pause_turn`, unrepresentable server-tool results and `system`-role
  messages rather than flattening them. Tool results travel as `tool_result` blocks in user messages.
  It has no `Embedder` or `Decider`, so those operations are `Unsupported` by absence rather than by a
  stub.

### Fixed

- `sandbox`: the egress proxy and `sandbox::serve::Endpoint` now answer a client that sent a complete
  request and then shut its write side. Both HTTP/1.1 servers set hyper's `half_close`; previously the
  EOF dropped the pending response, so a client such as `socat -` or a shell pipeline saw a closed
  connection with no answer.

- `sandbox::host::local`: `Session::close` now answers `Ok` after ending a process even when a write
  holds its input. It waits for that input rather than surfacing a `Conflict` at `stdin` after the
  child is already gone.

- `sandbox::host::local`: `close_input` reports `Conflict` instead of parking behind a full pipe; a
  poisoned exit lock no longer breaks later reads; and `Backend::open` outside a tokio runtime is
  refused with `Unsupported` at `runtime` instead of panicking on the first session.

### Changed

- `tool::Registry`: dispatch resolves names through cached indexes instead of rebuilding the whole
  catalogue and cloning every definition per call. Source precedence and public signatures are
  unchanged. On the included benchmark, 100 calls over 100 tools fell from about 3.1 ms to 32 µs.

- `sandbox`: the egress proxy now uses hyper for HTTP/1.1 framing while keeping policy in this crate.
  A chunked request body is forwarded up to `BODY_LIMIT` (1 MiB); a request head over 64 KiB answers
  `431`; a control byte still answers `400`. One connection still carries one request, pipelined bytes
  are never forwarded, `HEAD` preserves `Content-Length`, and `Connection`-named headers are dropped.

- Tool capabilities are a name **and a type**. `CapabilitySlot` carries both, `Capability::SLOT` is
  defaulted from the implementation, and `Tool::needs` returns `&'static [CapabilitySlot]` instead of
  `&'static [&'static str]`. `CapSet::has`/`CapView::has` take a slot, `CapSet::missing` is
  `CapSet::unsatisfied` returning `Vec<Unsatisfied>`, `CapView::unsatisfied` mirrors it, and
  `Allow::of` accepts slots while `Allow::permits` still takes a name. Wrong-type providers are
  refused with both types named instead of being reported as absent; identity is compared by `TypeId`,
  and `Registry::unsatisfied` reports the same gap. `CapSet::provide` remains an infallible insert
  with the later value winning.

- The HTTP implementations use `reqwest` 0.13 with `rustls-no-provider`; this crate links `ring`
  directly and installs it when constructing a client. This avoids the aws-lc-rs C/CMake build while
  keeping the platform trust store through `rustls-platform-verifier`. An application that already
  installed a provider keeps it.

- `search` owns the BM25 engine. `skill::Query` is no longer re-exported; use `search::Query`, with
  `search::Document` and `search::Bm25`. Ranking weights, prefix handling, CJK tokenisation and tie
  order are unchanged, and `search` has no feature or runtime dependency.

- `tool::Registry` keeps a snapshot and clones it by value. `Registry::get` is removed in favour of
  `call`, `meta` and `definitions`, which cannot bypass declared-needs checks or binding narrowing.
  A source replaces a registered tool of the same name, and a later source replaces an earlier one.

- `sandbox`: session output is bounded by the narrower of `Resources.max_output_bytes` and the call's
  request, defaulting to one mebibyte. Past the cap, oldest chunks are dropped and
  `SessionOutput.dropped_before` identifies the first surviving sequence number only to a reader that
  fell behind. `Some(0)` keeps only the newest chunk. `Enforcement::max_output_bytes` declares whether
  a backend can enforce that ceiling.

- `sandbox::SessionOutput` also carries `tail_lost: Option<u64>`, identifying output that can never be
  read because the process ended while another process held its pipes. This also stops
  `dyn Session::collect` waiting forever for a grandchild's pipes to close. `eof` still means the host
  will read no more, and bytes already available are delivered before the loss is reported.

- Local sessions explicitly own one process, not a process tree. Ended sessions are reaped and removed
  from the manager's table, while their handles still answer `wait` and `read`. On Windows
  `SessionExit::signal` is always `None`. `LocalManager` and `LocalSession` are no longer exported;
  use `Backend::open` and `SessionManager::start`.

- The vendor drivers share configuration, model-reference and transport rules in
  `inference::driver::{config, model, transport}`. Typed `extra` holds vendor-only fields;
  `openai::Config`, `openai::Endpoint`, `anthropic::Config` and `anthropic::Endpoint` still resolve.
  `request_id` falls back from `request-id` to `x-request-id`, OpenAI's `organization`/`project` and
  Anthropic's `api_version` stay in typed `extra`, and an OpenAI gateway's `api-version` stays a query
  parameter.

- `inference::driver::Auth` is shared by both drivers and exposes `header()` and `validate()`;
  `inference::driver::openai::Auth` remains a re-export.

- A streamed call is bounded by `stream_idle_timeout`, not by the client's whole-call `timeout`.
  Whole calls keep their deadline; long streams are no longer cut off while frames are still
  arriving.

- `Provider::generate` and `generate_stream` validate conversation shape before dispatch through
  `message::validate_well_formed`, so an unanswered tool call or a tool result under the wrong role is
  refused locally. `embed` and `decide` are unchanged.

- `inference::Verdict` choice and score carry `confidence: Option<Probability>` and
  `candidates: Vec<Candidate>`; `Refused.reason` is `Option<String>`. `Question` carries
  `levels: Vec<String>` for `QuestionKind::Score` questions, and `DecisionResponse::validate` rejects
  `candidates` that name a label the question never offered in `choices` or `levels`. No declared
  levels constrains nothing, just as an empty `Capabilities::inputs` filters nothing. Struct literals
  and enum-variant construction must be updated; the new fields use `#[serde(default)]`, so stored
  JSON still decodes. A refusal whose wire gave no reason keeps `Refused.reason` as `None` rather than
  inventing one.

## 0.1.0-rc.1

The first release candidate. Everything below is new; there is no earlier version to
differ from.

The crate is published as `purr-kit`, not `purr`: the shorter name belongs to a SMILES
parser on crates.io that has held it since 2020 and cannot be released. The module names
inside the crate are the ones the design documents use.

### Modules

- `error`: one `Error { kind, field, message, retry_after_millis }`, with `ErrorKind`
  closed so a caller can match on it.
- `message`: `Message`, `Content`, `Part`, `ToolCall`, `ToolResult`, `ToolName`,
  `ToolDefinition`, and the arguments a model sent, kept as the bytes it sent.
- `inference`: model identity and capabilities, `ModelRequest` and `GenerateResponse`,
  a `Stream` of events, embeddings, decisions, and the accounting a call returns —
  `Usage`, `Details`, `Money`, `Outcome`, `Receipt`. `Provider` is the door an
  application calls; `Generator`, `Embedder` and `Decider` are the doors a driver
  implements.
- `sandbox`: four independent boundary dimensions — files, network, environment,
  resources — and what a backend reports it can enforce. A boundary the mechanism cannot
  keep is `Err` where the instance is built, never a weaker boundary that runs.
- `tool`: `Tool`, `Registry`, `Binding`, and a capability as a trait with a name.
  A tool receives the capabilities it declared and nothing else.
- `skill`: `Skill`, `SkillName`, `Query`, `SkillIndex`, `Sources`, and a warning when a
  skill's name disagrees with its directory.

### Features

- `skill-directory`: `skill::index::Directory`, a catalogue read from a directory of
  `SKILL.md` files and ranked with BM25 over the name and the description, and `Live`, the
  same catalogue rebuilt outside the lock and swapped in whole.

  This is the only implementation that ships. `default = []`, and the core's dependency set
  is `serde`, `serde_json` and `async-trait`; `tests/core_dependencies.rs` holds both
  claims.

### Not here

No loop, no store, no session, no provider client, and no tool. A driver for a model
provider belongs in `inference/driver/` behind a feature, a sandbox host in
`sandbox/host/`, and neither exists yet. An application writes the ones it needs.
