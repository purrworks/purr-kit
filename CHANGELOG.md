# Changelog

One section per release, newest first. What moved and why, not every commit: a change a
caller has to act on is named with the shape it changed.

## Unreleased

### Changed

- **Breaking:** `Output` is removed. `Capabilities.outputs` and `ModelRequest.output` now use
  `PartKind`, and `Output::all`, `Output::is_generation` and `Output::part_kind` are gone. No output
  kind is inferred: an empty `Capabilities::outputs` declares no output (not even `Text`), and
  `embedding_dimensions` declares neither an output kind nor an operation. `Operation` is the sole
  task declaration, and `ModelRequest::output` accepts only `PartKind::{Text, Image, Audio, Video}`
  (or `None`, meaning text); `Provider` refuses every other `PartKind` before dispatch as
  `ErrorKind::Invalid` at `output`. Persisted capability JSON whose `outputs` contains `"embed"` or
  `"decide"` no longer decodes: declare those in `operations` instead.
- **Breaking:** `Capabilities` gains `operations: Vec<Operation>` and `Capabilities::supports`, and
  the new `Operation` enum (`Chat`, `Transcribe`, `Speech`, `Image`, `Embed`, `Decide`) names the
  call kind separately from the modalities. `inputs` and `outputs` no longer imply an operation: a
  model with audio input and text output is not automatically a transcription service. An
  undeclared `operations` list serves none, and no operation is inferred from modalities or
  `embedding_dimensions`. Struct literals must add the new field; `#[serde(default)]` keeps stored
  JSON decoding.
- **Breaking:** `ModelRequest`, `EmbedRequest` and `DecisionRequest` no longer carry a `model`
  field. `Provider::generate`, `generate_stream`, `embed` and `decide`, the matching
  `Generator`, `Embedder` and `Decider` methods, and `DashScope::generate_native` /
  `embed_native` take `model: &ModelRef` as their first argument. `Config::default_model` is
  removed, so a call names its model explicitly; a model naming another vendor is still refused by
  the driver at `model`. The `#[doc(hidden)]` bench body builders `responses_body_for_bench`,
  `images_form_for_bench` and `messages_body_for_bench` take `model: &ModelRef`, and
  `stream_assembler_for_bench` returns a `Result` because its model reference is validated.
- **Breaking:** `CapView` and `Binding` are `Clone` rather than `Copy`. Narrowing a `CapView` now
  intersects its allowed names into an owned set, so a tool cannot widen the binding the registry
  narrowed for it by re-narrowing it.
- **Breaking:** `Usage::work_value` returns `Option<u64>` rather than collapsing an absent meter to
  `0`, so a measured zero and a missing measurement stay different facts.
- **Breaking:** `sandbox::tighter` is removed. It was exported while its own documentation said it
  was not caller-reachable, and no manager in the crate used it.
- **Breaking:** `Enforcement` gains `deadline: bool`, and `SessionState` gains
  `failure: Option<Failure>`. Both default to `false`/`None` through serde, so stored or older JSON
  continues to decode; the sandbox protocol's `CapabilityReport` carries the extra flag as an
  additive field. The shipped sandbox hosts leave `deadline` false and the central gate refuses
  `ExecPolicy::timeout_millis` before opening anything; a custom backend that keeps a clock claims
  it. A session whose host wait fails now reports a terminal failure instead of reading as running.
- **Breaking:** `ToolName::new` enforces the provider-safe alphabet — ASCII letters, digits, `_` and
  `-`, at most 128 bytes — rather than only rejecting whitespace and control characters, so a name
  containing punctuation a provider refuses is caught before a call is spent.
- **Breaking:** `ModelId` and `ModelRef` deserialization now runs the same validation as their
  constructors, refusing an empty id or a reference that is not exactly `vendor/name`.
- **Breaking:** `ToolMeta::default` is conservative: `mutates_state` is `true` and `self_timeout`
  is `false`, so a tool that declares nothing is not retried as though it were safe. `Registry::meta`
  therefore returns `Some` for every served tool, with the conservative claim when nothing was
  overridden.
- `Error::is_retryable` treats `ErrorKind::Budget` as retryable only when `retry_after_millis` is
  present; a 429 carrying `Retry-After` is transient, a spent quota without one is not.
- `EmbedResponse::validate` reports a vector-count mismatch as `Unusable` at `vectors`, matching
  `DecisionResponse::validate`; a choice question with no choices is refused before dispatch as
  `Invalid` at `questions[i].choices`.
- Message validation now rejects empty tool call/result ids, two calls sharing an id in one
  message, and non-result parts under `Role::Tool`. Validation errors in `message`, conversation
  checks, tool schemas and argument decoding carry `field` coordinates such as `messages[i]`,
  `messages[i].content[j]`, `input_schema` and `arguments`.
- `Message` serialization omits `metadata` when it is `Some(Metadata::default())`, matching its
  documentation that an empty metadata value says the same thing as absence.
- `Sources::search` asks every source even after the page is full, so a later source's failure
  still fails the query; `Live::refresh` compares and swaps under one write lock so concurrent
  refreshes report one serial chain of changes.
- `NetPolicy::narrows_to` reads an empty allow list with its mode (`AllowList` empty permits
  nothing, `Proxy` empty permits everything), refuses changed rules or a changed upstream proxy,
  and compares interception hosts, body inspection and Unix-socket lists. `Sandbox::open` now gates
  `ExecPolicy::timeout_millis` through `Enforcement::deadline`.
- `OutputPage` refuses more than 64 chunks as well as more than 64 KiB of bytes, and the remote
  wire's answer cap is shared with the encoder so both halves agree. `Remote`'s `SessionManager`
  close is idempotent on an already-absent boundary.
- The endpoint bounds ended-session tombstones to 64 and prunes the oldest, while a live session
  keeps its output readable until closed; the protocol's `SessionState` reports a failed wait.
- MCP error results summarize all content (text, structured data, media) rather than text alone,
  keep `ErrorKind::Denied` as the tool's own refusal, and a lost child is dropped before its
  replacement connects.
- Skill directory reading checks `SKILL.md` before requiring a UTF-8 directory name, rejects
  non-UTF-8 paths instead of reporting them lossily, maps `PermissionDenied` to `Denied`, and
  rejects a file-type error instead of silently skipping the entry.
- OpenAI, Anthropic, DashScope and MiniMax request builders validate option ranges, finiteness,
  header names/values, base URLs, Azure project/api-version interpolation, tool-choice targets and
  custom-header collisions before dispatch, and stream assemblers preserve the original
  stream-level failure through `Stream::result`. Response parsers report missing text, arguments,
  empty base64/url payloads and unusable model names as `Unusable` instead of coercing defaults.
- `Route::parse` rejects empty path segments, and the endpoint's protocol response header uses
  `PROTOCOL_VERSION` rather than a second hardcoded spelling.
- `MediaSource::Url::media_type` is documented as required (MCP links without a type use
  `application/octet-stream`), and skill metadata documentation states that YAML scalar values are
  normalised to canonical text.

### Added

- `tool::ToolProgressSink` and `tool::Progress` report observational progress from a running tool.
  `Binding::progress()` returns a call-scoped handle whose `emit` passes an existing
  `message::Part` to a synchronous, best-effort sink; `enabled()` is false and `emit` is a no-op
  for `Binding::new`, `Binding::empty`, `Registry::call` and `Registry::call_batch`.
  `Registry::call_with_progress` and `Registry::call_batch_with_progress` supply the sink, tagging
  each event with the tool name and `Some(call.id)` for batch calls. Progress never enters
  `Message`, `ToolResult.content` or a model request, is not merged into the final `Content`, and is
  not sent automatically on completion; unknown tools and unsatisfied capabilities produce none,
  while progress emitted before a failure is kept.
- `StreamEvent::PartEnd { index }` closes each streamed content part at its zero-based part position.
  Exactly one is emitted per streamed part after its last content event and before
  `StreamEvent::End`, including a part with no content event of its own (a whole part or a redacted
  block); a driver closing several delta-backed parts together at its terminal frame emits them in
  ascending index order, while a whole part closes immediately after its `Part` event. None is
  emitted for a part a malformed, failed or truncated stream did not finish. For a tool call,
  `PartEnd` means its arguments were assembled and validated internally, while the full
  `ToolArguments` still comes from `Stream::result`. Anthropic, OpenAI Responses, DashScope
  generation/transcription/speech and MiniMax image/speech streams emit it; callers matching
  `StreamEvent` exhaustively must add the arm.
- `inference::router` selects one registered target per call and dispatches through it: `Router`
  registers providers by name and `RouteTarget`s carrying a model reference, name, description and
  capabilities; `generate`, `generate_stream`, `embed` and `decide` take only a `model_hint` beside
  the existing request types. Candidates are ranked with `search::Bm25` over name and description
  (`Bm25::rank_with_scores` adds the scores beside the existing `rank` order), with every registered
  target offered to a policy, unmatched targets scored `0.0` and ties kept in registration order.
  The default selection is an exact, case-insensitive match against a target's name, model reference
  or model id, otherwise the best BM25 candidate; no match is `UnknownModel` at `model_hint`. An
  optional application-implemented `Classifier` runs before an optional `RoutingPolicy` and sees the
  hint, ranked candidates and the request (`RoutingRequest`: generate/embed/decide), so it can call a
  small model on the request content; it runs only when a policy is attached (otherwise its result
  has no consumer), its `RoutingClassification` reaches the policy as plain JSON data, and classifier
  and policy failures fail closed. Policies see the call's `operation` (when `embed`/`decide` fixes
  one) beside the hint and candidates; the default BM25 fallback skips targets that do not serve
  that operation. The chosen provider and target are validated, `embed` requires `Operation::Embed`
  and `decide` requires `Operation::Decide`, streaming selects once before opening the stream,
  provider errors propagate unchanged, and nothing retries.
- `router-lua`, behind `mlua` with vendored Lua 5.4, adds `inference::router::LuaPolicy`: a routing
  policy written in Lua where `route(ctx)` receives the hint, operation (when fixed), ranked
  candidates (with score and capabilities) and classification, and returns `nil` or
  `{ provider = "...", model = "..." }`. The VM loads only the pure standard libraries and removes
  base file, loader, print and collector globals, so no `os`, `io`, `package`, `debug`, file or
  network surface exists, and configurable `LuaLimits` (memory ceiling and instruction budget,
  defaulting to 16 MiB and 1,000,000 instructions via `LuaPolicy::with_limits`) make looping or
  allocation-heavy scripts fail closed. Scripts may filter, weight and randomise with their own Lua
  logic, and syntax errors, runtime errors, invalid returns and unregistered selections are
  refused.

- `inference::driver::minimax`, behind `minimax`, serves the media half of the vendor and
  deliberately not the conversation half: H3 text-to-image and image edits over
  `POST /v1/images/generations` and `POST /v1/images/edits` with `ImagesOptions`, and T2A speech over
  `POST /v1/t2a_v2` with `SpeechOptions`, each whole or streamed. `MiniMax::provider` serves only a
  `Generator`; no embedder and no decider. The options select the operation, never a model name, and
  `PartKind::Text`, `PartKind::Video` and a call naming neither option set are `Unsupported` before any
  socket is opened. The vendor's conversations belong to the Anthropic-compatible driver; video is a
  task API this crate does not model, so it is not polled inside `generate`.
- Image answers keep a partial success: every successful image is a part of one assistant turn, a
  failed item becomes a warning with its index, code and message, and a call in which every item
  failed is an error rather than an empty turn. `ImagesGenerated` counts the images that succeeded.
  The image stream reorders completion events by `image_index`; a stream that ends without
  `completed` is `Truncated`.
- Speech answers decode the vendor's hexadecimal payload rather than base64, keep
  `audio_length` as the part's duration and `usage_characters` as `InputCharacters`, and return
  `subtitle_file` as a URL part. A stream keeps the first chunk's audio template, replaces the
  accumulated bytes with the final complete payload, and replaces a subtitle segment by its
  `text_begin` rather than appending the same sentence again. `base_resp.status_code != 0` is an
  error even under HTTP `200`.
- `Endpoint` is the international or China host, with a complete custom prefix for a gateway, the
  historical `api.minimaxi.com` host or the `https://api-uw.minimax.io` TTS host. A whole image call
  needs a deadline that covers the vendor's ten-minute wait; this driver does not retry a
  non-idempotent generation.
- `examples/minimax`, run by hand with a live key: a whole and a streamed image, and a whole and a
  streamed speech clip with subtitles.

- `inference::driver::dashscope`, behind `dashscope`, speaks the vendor's own `/api/v1` surface and
  nothing else. `DashScope::provider` serves `Generator` and `Embedder`: conversations (prose,
  pictures, audio, video and files, by URL or inline base64) over the multimodal-generation resource,
  whole or streamed; synchronous image generation and editing with `ImagesOptions`; Qwen-TTS and
  Qwen-Audio-TTS with a two-dialect `SpeechOptions`; short-audio transcription with
  `TranscriptionOptions`; and text or multimodal embeddings through `TextEmbeddingOptions` or
  `MultiModalEmbeddingOptions`. `DashScope::embed_native` keeps sparse entries and modality labels.
  The options select the operation; neither a model name nor the media a request happens to carry
  does. Rerank, asynchronous tasks, Filetrans, embedding batches and Realtime are absent.

- `DashScope::generate_native` returns every choice a native call produced in
  `NativeGenerationResponse`; the canonical `GenerateResponse` has one assistant turn, so `n` other
  than `None`/`1` is refused before dispatch through `Provider`. Usage is the call's and is not copied
  into each choice.

- `Endpoint` carries a `Region` and an optional `WorkspaceId` for the shared, workspace and trial
  hosts, with `Custom` as the escape hatch for a gateway. A region or workspace that cannot form the
  selected host is refused in `DashScope::new`, before any request. Native errors are read from the
  vendor's own `{ code, message, request_id }` envelope, including an error code carried by an HTTP
  `200`, and a stream that ends without a terminal frame is `Truncated`.

- `examples/dashscope`, run by hand with a live key: independent calls covering text, the tool round
  trip, a stream, native choices, an inline-image turn, embeddings, a generated image, TTS and ASR.

### Fixed

- Tool and MCP documentation now agrees with the code on three transports, the sources the crate
  ships, what `Described` changes, sorted `Refresh.failed` entries, the MCP `Debug` form and the
  capability set; architecture and README tables list every implementation directory and the
  development dependencies, and the layering guard covers the `error` module.
- `skills.opened` emits only the duration, since the skill and warning counts are returned on
  `Directory`; docs/skills describes the release threshold as sixty-four or more and drops a
  spliced paragraph.
- `sandbox::host::supervisor` records an exit even through a poisoned lock, refuses a
  non-existent bwrap bind root at open, continues accepting after a transient accept error, and
  documents that a held session handle keeps output readable after the manager forgets it.
- `Files::read_only`, `Resources::max_output_bytes` at zero, and the hostname allow-list's
  resolve-at-dial semantics are documented as implemented.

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
