# Changelog

One section per release, newest first. What moved and why, not every commit: a change a
caller has to act on is named with the shape it changed.

## Unreleased

### Added

- Five example programs, each with its own README: `skills` reads a directory of `SKILL.md` files,
  `tools` runs a registry with no feature, the `serve` pair puts a real boundary over a Unix socket
  (`serve-client -- --confined` asks the server's host to keep one or refuse it), `mcp` lists a
  server's tools as a `Source`, and `persona` assembles every seam on the application side. The gate
  compiles all of them and runs none.

- `sandbox::serve` and `sandbox::host::remote`, behind `sandbox-serve` and `sandbox-remote`: a
  boundary on the far side of a connection, and the endpoint that puts it there. `sandbox::proto`
  is the vocabulary both halves speak — `CapabilityReport`, `BoundaryRequest`/`BoundaryAnswer`,
  `SessionRequest`/`SessionAnswer`/`SessionState`, `OutputPage`, `Failure`, `Credential` — with
  `PROTOCOL_VERSION = 1` and the `Purr-Sandbox-Protocol` header every request names it in. The
  envelope is HTTP/1.1 on any byte stream; another version is answered `409` naming both, never
  under rules it did not agree to.

- `Endpoint::new(sandbox)` — or `with_credential`, to require a bearer token — answers
  `GET /v1/capabilities`, `POST /v1/boundaries`, `DELETE /v1/boundaries/{id}`, `POST /v1/sessions`,
  `POST /v1/sessions/{id}/input`, `POST /v1/sessions/{id}/input/close`,
  `GET /v1/sessions/{id}/output?after=&max=`, `POST /v1/sessions/{id}/terminate`,
  `GET /v1/sessions/{id}`, `DELETE /v1/sessions/{id}` and `GET /healthz`. `Endpoint::serve` takes
  an `AsyncRead + AsyncWrite` and nothing else, so the listener, accept loop, TLS, signals and a
  Unix socket's peer credentials are the caller's; the checks are the in-process ones in the same
  order — `can_enforce` before a boundary opens, `narrows_to` per session, `409` at `spec.options`
  for a spec asking for more, `409` for a taken id, `404` for an unknown route, `405` naming what
  `Allow` permits, `400` naming the field for a malformed body — and a session needs no tool
  binding, because a capability is granted by the application rather than by the boundary.

- `Remote::connect(target, credential)` fetches the report and refuses a version it does not speak,
  which is why connecting is async while `Backend::capabilities()` stays synchronous and there is no
  `Remote::new`; `RemoteTarget::tcp` takes a URL, `RemoteTarget::uds` a socket path behind
  `#[cfg(unix)]`, and `Remote::with_client` is for a caller that owns its TLS roots. A non-loopback
  `http://` target and a bearer token over one are refused at `connect`, and the `ring` provider is
  installed where the first client is built. Every session operation is one request — a write is
  one write, closed input closes — and `wait` polls the state with a short backoff; `next_seq`,
  `eof`, `dropped_before` and `tail_lost` cross the wire, and a page larger than the 64 KiB one
  answer may hold is refused at encode rather than split by the transport. A connect error or a
  stall is `Unavailable`, a timeout `Timeout`, a 4xx body its own `kind`, a 5xx without one
  `Internal`, and an unknown `kind` string `Unusable` at `kind`. A boundary does not outlive the
  connection that opened it, `SessionManager::list` answers empty because the protocol has no route
  that lists sessions, and the wire is not a security boundary by itself: TLS, peer credentials and
  the gateway's authentication are the caller's. `sandbox-remote` names `reqwest`, `rustls`, `tokio`
  and `base64`; `sandbox-serve` names `hyper`, `hyper-util`, `http-body-util`, `tokio` and the same
  `base64`.

- `sandbox::serve::Identity` and `Endpoint::serve_as`: a connection serves as the identity the
  application that accepted it named, because the gateway in front of a deployed endpoint is what
  authenticated the caller. A boundary records the identity that opened it, a session belongs to its
  boundary's owner, and every route naming either answers `403` to another identity before its own
  rules run — `401` is the gateway's answer, and hiding existence would be a second policy.
  `Endpoint::serve` is `serve_as` with `Identity::Anonymous`. A start that outlives its boundary is
  refused and the process closed rather than registered under the boundary that replaced it: the
  close removes its entry before awaiting, so the comparison is with the manager that was
  authorized, not with the id. `Credential` keeps its shape and now says who it is for: a client on
  the same machine, by Unix socket peer credentials or a loopback token.

- A TLS proof for the remote pair, in `tests/remote_tls.rs`: a self-signed certificate minted in the
  test, an acceptor on `127.0.0.1:0`, and a `Remote` that runs capabilities, a boundary, a session
  and its output to an exit through the handshake. `tokio-rustls` and `rcgen` are development-only,
  so they add nothing to what an implementation enables.

- `sandbox::host::seatbelt`, behind `sandbox-seatbelt`: `open` generates a profile —
  `(deny default)`, one `(allow file-read* (subpath …))` per read root, one
  `(allow file-write* (subpath …))` per write root — and runs
  `sandbox-exec -p <profile> -- <argv…>`, so the working directory is the supervisor's. An empty
  read list is the whole host read-only and an empty write list makes it writable, as in `bwrap`;
  a narrowed read list must cover `/usr`, `/bin`, `/sbin`, `/System`, `/Library` and
  `/private/etc`, or `open` refuses it at `files.read`. A path enters the profile as an escaped
  SBPL string, and a control character in one is refused.

- `DenyAll` emits no network rule; `Default` emits `(allow network*)`, the one posture the host
  grants wholesale, and a `Default` that also names an allow list or a proxy is refused at `net`.
  `AllowList` and `Proxy` emit exactly one `(remote ip "localhost:PORT")` and apply the policy in
  this crate's proxy over the loopback transport: each boundary draws sixteen bytes from
  `/dev/urandom`, carries them as the proxy URL's userinfo, and the proxy answers `401` unless
  `Proxy-Authorization` names them. The policy is not written in SBPL because a second
  implementation would answer differently from `bwrap`'s, and because macOS resolves names through
  `mDNSResponder`.

- `sandbox-exec` is deprecated and has no replacement for an ordinary process, so `open` probes it
  twice: `(allow default)` must let a read of `/private/etc/hosts` succeed, and
  `(deny default)(allow process-exec)` must refuse it. A missing binary, a first run the tool
  rejects (its stderr is in the message) and a succeeding second run are all `Unsupported`, and no
  error text is matched. The host is macOS-only and does not allocate a pty, impose a deadline, cap
  memory, CPU or disk, or terminate TLS.

- `sandbox::host::bwrap`, behind `sandbox-bwrap`: each `Confine::files.read` root becomes a
  `--ro-bind` and each write root a `--bind`; a narrowed boundary starts from an empty root and
  requires the read list to cover the base runtime paths, so the mount list is built at `open` and a
  read list that misses one is refused there. An empty read list is the whole host read-only and an
  empty write list makes that whole host writable — the meaning `Files` documents — so `read_only`
  is how a caller keeps the root read-only without narrowing what can be read. `DenyAll` is a new
  network namespace; `AllowList` and `Proxy` use it too, with a host-side proxy over a Unix socket
  reached through a `socat` TCP-loopback bridge.

- The proxy applies `NetPolicy::rules` (first match wins) and `allow_hosts` (suffix, exact host or
  IP, optional port) before dialing, and `Proxy` relays `CONNECT` and absolute-form HTTP through the
  `http://` upstream; `https://` and `socks5://` upstreams, TLS interception and upstream
  authentication are refused as `Unsupported`. It answers one request per connection, forwards the
  body a `Content-Length` declares and refuses a chunked body with `400`, because bytes behind a
  request it did not read would otherwise reach the server as a request of their own. `close` and
  `Drop` stop it, closing the tunnel of every session still using it before the socket directory
  goes away.

- `bwrap` is probed with the namespace flags a real session asks for, and the two proxy modes
  additionally probe `socat` and a shell inside the same mounts; a host without them refuses the
  mode with `Unsupported` rather than running without the boundary. The host is Linux-only and does
  not allocate a pty, impose a deadline, cap memory, CPU or disk, or terminate TLS.

- `tool`: a registry can be told where tools come from. `Source` is the seam — `name()` and an
  async `list()` — and `Registry::add_source` adds one without connecting; `Registry::refresh` asks
  every source in the order added and reports an `added`/`changed`/`removed`/`failed` `Refresh`,
  while `Registry::status` says what each source's last listing came back with (`Listing`,
  `SourceStatus`, `SourceFailure`). `Static` is the one source shipped. What is served is a snapshot
  built outside any lock and swapped in whole, so a slow source delays the next prompt and never a
  reader; a source that cannot be listed keeps the tools it served before, a source that never
  listed contributes nothing and reports `Listing::Never`, which is not the same fact as a source
  that listed nothing, and a listing whose tools declare `Tool::needs()` is refused with
  `Unsupported` at `tool` rather than narrowed. There is no retry, timer or listener: the schedule
  is the application's, and a reconnect belongs to the transport below a source.

- `tool::mcp::Mcp`, behind `mcp`: an MCP server as a `Source`. `Mcp::child` starts one,
  `Mcp::stream` drives one over a pair of streams the caller opened, and `Mcp::http` reaches one at
  a Streamable HTTP endpoint — one feature for both transports. Nothing is reached at construction:
  the first `list()` spawns, dials or handshakes, which is the rule `Registry::add_source` keeps and
  what lets a registry be assembled before its runtime exists; the source's name is the caller's
  for the same reason. A listing maps every tool — name, description and `inputSchema` verbatim —
  whole or refused, so a tool whose name this crate cannot hand a provider is an `Error` naming it
  rather than a catalogue that quietly lost one.

- A lost connection is replaced by the next `list()`, and a call never retries: a tool may have
  mutated state, so the caller decides, and a call through a connection that died is an `Err` — a
  `ToolResult` with `is_error` once a dispatcher renders it — until the next refresh. A source built
  from a pair of streams cannot reconnect, because the first connection consumed them.

- A result is mapped block by block — text, inline image or recording, resource text, blob bytes,
  link URI, and `structuredContent` as a `Part::Data` — and a block this adapter does not map is an
  error naming it, never a part dropped; a block kind the protocol has not defined arrives as
  `Unusable` before the adapter sees it. A tool listed here declares no capability, and the client
  answers no prompts, resources, sampling, roots or elicitation. `rmcp` never enters the core:
  behind `dep:` and the feature, with its default `server` set off.

- `tool`: `ToolIndex::search` takes a `Query` and the definitions and answers names in presentation
  order, at most `query.limit` after `query.offset`; what matching means is the implementation's
  decision. `tool::Lexical` ships: Okapi BM25 over a tool's name and description, rebuilt from the
  slice it is handed on every call, holding nothing so an answer is a pure function of that slice
  and the index adds no staleness of its own — equally it cannot tell whether that slice is the one
  still being served, so an application that wants a cache owns its invalidation. Argument names are
  deliberately not indexed, because they are the most repeated tokens in a catalogue and widen every
  document without separating any two. An empty query answers every tool in name order, and a query that matches nothing is an
  empty list. `Registry` gains no `search` of its own, and `benches/tool.rs` measures both the
  rebuild and the `definitions()` clone.

- `tool::Described`: a tool whose description the caller writes. `Described::new` takes the tool and
  the text, and the definition it serves is the inner tool's with that one field replaced — name,
  `input_schema`, `needs()` and `meta()` are the inner tool's, byte for byte — while `execute`
  forwards the binding the registry narrowed. The description is what a model reads to decide
  whether to call a tool, and the one part of a definition a caller can rewrite without disagreeing
  with the implementation. The name and the schema are deliberately not overridable: a schema is
  what parses the arguments, and a name is the model's call target, the registry's key and part of
  a cached prompt prefix. Two consequences, both the feature: the next `refresh` reports the tool as
  `changed` — which is also what invalidates a cached prompt prefix — and a `Lexical` search reranks
  it. An empty description costs the tool its half of a search.

- `sandbox::host::local`, behind `sandbox-local`: `Local` implements `Backend` over
  `tokio::process`, so a session is a real OS process — argv, working directory, an environment that
  is only the `EnvPolicy` allow-list plus `inject`, and three pipes. `LocalSession` reads both
  streams by cursor, writes and closes its input, terminates the process and maps an exit code or a
  signal into `SessionExit`; output is ordered by sequence number, a chunk ends on a UTF-8 boundary,
  and a read waits for output rather than returning an empty page.

- It confines nothing and says so: `env_allow_list`, `signal` and `max_output_bytes` are `true`,
  every confinement dimension is `false`, so `Sandbox::open` refuses a file boundary, a network
  posture or a resource ceiling at construction. `tty` is `false` too — a pty is a kernel
  allocation, not a flag on a pipe — and a session that asks for one is refused with `Unsupported`
  at `tty`. A caller enables the feature and is on a tokio runtime: a session is tasks, and a
  boundary opened on one runtime cannot be driven from another.

- `inference::Candidate`: one label a model weighed, and how likely it thought it was.

- `inference::driver::openai`, behind `openai`: a driver for one text turn over `POST /responses`.
  `Config` takes an `Endpoint` (`OpenAi`, `Azure` on the v1 surface, or any base URL that speaks the
  wire), an `Auth` (`Bearer`, or a named header such as Azure's `api-key`), the deadlines and an
  optional default model; `ResponsesOptions` carries reasoning effort and summary, text format and
  verbosity, tool choice, truncation, service tier, prompt-cache keys, hosted tools and the
  `include` list. It refuses what it cannot honour: a part the wire has no field for is
  `Unsupported` naming the message and part, an output item it does not read is `Unusable` naming
  the item, a `finish_reason` this vocabulary lacks is never invented, and a reasoning part without
  both its id and its encrypted content is dropped with a warning. `generate_stream` reports
  `Start`, `Text`, `Reasoning`, `ToolCall` and `End` as they arrive and takes the answer from the
  terminal event, so `result()` is what the non-streaming call would have returned; an event it does
  not read is skipped, safe only because the terminal object is the answer. A stream quiet for the
  idle window is `Timeout`, one ending without a terminal event is `Truncated`, and an error event
  reports that error rather than the truncation behind it.

- Two image routes — `ImagesOptions` for `POST /images/generations`, `ImageEditOptions` for
  `/images/edits`, the edit taking its sources from the message and its mask from the options —
  mark a URL result `expiring_url` rather than downloading it, report a revised prompt, and count
  what came back as `WorkKind::ImagesGenerated`. Two audio routes — `AudioSpeechOptions` for
  `/audio/speech`, `AudioTranscriptionOptions` for `/audio/transcriptions` — answer a clip's bytes
  as one `Part::Audio` with the media type its `response_format` implies and `duration_millis: None`,
  count the only account they can give as `WorkKind::InputCharacters`, and turn `verbose_json`
  timestamps into one `application/json` `Part::Data` rather than prose, reading usage as tokens or a
  duration; a transcription uploads one inline recording and refuses a URL rather than fetching it,
  and a transcript that reported no usage stays unreported rather than zero. Neither audio route
  streams, so `generate_stream` says so.

- One embedding route — `EmbeddingsOptions` for `POST /embeddings`, served through `Embedder` —
  reads a document as its text parts and refuses anything else at `input[i]`, refuses an empty
  batch, sorts vectors by the wire's `index`, maps `prompt_tokens` to `input_tokens` with no
  completion tokens or price, and fixes `encoding_format` to `float`. One decision route —
  `DecisionsOptions` for `POST /decisions`, served through `Decider` — answers text and predicate,
  choice and score questions in order, refuses a short answer, an out-of-range probability or a
  boolean choice rather than reattributing, clamping or coercing it, leaves unreported usage
  unreported, and keeps a refusal's `reason: None` because the wire states none. There is no video
  route and no chat-completions dialect: what is not served is absent from the public surface rather
  than stubbed.

- `inference::driver::anthropic`, behind `anthropic`: `POST /v1/messages` — one conversation, whole
  or streamed, with tool calls and the thinking a replay needs. `Config` takes an `Endpoint`, an
  `Auth` (`x-api-key` as a named header), the `anthropic-version` value every request sends, the
  deadlines and an optional default model; `MessagesOptions` carries temperature, top-p and top-k,
  stop sequences, a thinking config with its budget, tool choice, a prompt-cache breakpoint, a
  metadata user id, service tier and speed, and output effort and format. The answer is assembled:
  `message_stop` carries nothing, so a streamed call builds it from `message_start`, the block
  frames and `message_delta` and holds the half-built one until the last frame. `input_tokens`
  excludes the cache on this wire, so the inclusive total is the wire's count plus both cache
  buckets and `uncached` is the wire's own count; `Details::cache_writes` is filled per TTL — five
  minutes, one hour — when the host reports the breakdown, and stays empty rather than zero when it
  did not.

- It refuses `pause_turn` rather than reading a continuing turn as a stop, a server-tool result
  block it could only flatten into prose, and a `system`-role message, because this wire's system
  prompt is a top-level field. A tool result travels as a `tool_result` block inside a **user**
  message, and every result of one assistant turn becomes blocks of that same message. This driver
  has no `Embedder` and no `Decider`: the vendor serves neither endpoint, so `Provider` answers
  `Unsupported` for both by absence rather than a stub.

### Fixed

- `sandbox::host::local`: `Session::close` answers `Ok` for a session whose input a write holds. It
  ended the process and then went through `close_input`, which answers `Conflict` at `stdin` when a
  write holds the input — right for a caller who can retry, wrong for a release that has already
  ended the child. After the kill the parked writer is unpolled rather than stuck: its next write
  fails on a read end that is gone. `close` waits for the input now, and both callers share the one
  `Open` → `Closed` transition; the test holds the input rather than hoping for the race macOS CI
  lost on #30.

- `sandbox::host::local`: four ways a working host could fail in the wrong shape. `close_input`
  answers `Conflict` at `stdin` when a write holds the input instead of queueing behind a write
  parked on a full pipe; a poisoned exit lock no longer fails every later read, because a
  `SessionExit` is a plain value that cannot be half-written; `Backend::open` refuses a boundary
  outside a tokio runtime with `Unsupported` at `runtime`, where `tokio::spawn` used to panic at the
  first session; and the half second `read` waits before calling a tail lost is documented as the
  judgement it is.

### Changed

- `sandbox`: the egress proxy's HTTP/1.1 side is `hyper`'s rather than this crate's parser, because
  reading a request head, framing a body and relaying a `CONNECT` are a bug per edge case while the
  decisions that keep the boundary are this crate's either way. Three client-visible changes: a
  chunked request body is forwarded up to `BODY_LIMIT` (1 MiB) instead of refused with `400`; a
  request head past 64 KiB answers `431` where it used to answer `400`; and a header carrying a
  control byte is still `400`, but with the parser's empty body. One connection still carries one
  request, and the request a client pipelines behind the first is still never forwarded. An answer
  carries the `Content-Length` the origin declared, because hyper writes no length for a body it
  does not send — a `HEAD` reply would otherwise arrive with nothing at all; a request loses that
  header, and a field the client named in `Connection` is dropped.

- `tool`: a capability is a name **and a type**, and both are declared. `CapabilitySlot` carries
  the pair — `of::<T>()` takes the name from `Capability::NAME` and the identity from the type —
  `Capability::SLOT` is that slot for the implementing type, defaulted so an impl still writes only
  `NAME`, and `Tool::needs` returns `&'static [CapabilitySlot]`. The failure this closes: a tool
  needing `dyn A` while the application provided `dyn B` under the same name passed the narrowing
  and then failed in `Binding::get::<dyn A>()` with "this call does not carry the A capability" —
  false, because it did carry that name. Identity is `TypeId`, compared exactly, so the wrong
  provider is refused at assembly and the error names both types; `TypeId` is reached through a
  function because `TypeId::of` is not a `const fn` on MSRV 1.90, so the slot stays a `const`.

- Breaking, and what a caller changes: `Tool::needs` returns `&'static [CapabilitySlot]` instead
  of `&'static [&'static str]`; `CapSet::has` and `CapView::has` take a `CapabilitySlot` instead of
  a `&str`; `CapSet::missing` is `CapSet::unsatisfied`, returning `Vec<Unsatisfied>` saying whether
  nothing is provided under the name or another type carries it; `CapView::unsatisfied` is the same
  list for a view; `Allow::of` takes `&[CapabilitySlot]` while `Allow::permits` still takes a name;
  `Registry::unsatisfied` keeps its signature and also reports a tool whose capability the set
  carries under another type; and `Capability` gains `SLOT`, while an impl that declares only
  `NAME` compiles unchanged. `CapSet::provide` stays infallible and keyed by name, so two providers
  of one name remain an insert with the later value winning; what is gone is the silence, because a
  tool that declared the replaced type is refused with the type that holds the name in the message.

- The two vendor drivers and the MCP source are built on `reqwest` 0.13, whose `rustls` feature
  expands to **aws-lc-rs**, a C and CMake build every consumer would need a toolchain for. This
  crate asks for `rustls-no-provider`, links rustls itself with `ring`, and installs that provider
  where it builds its first client, so a build that enables `openai`, `anthropic` or `mcp` compiles
  no C. A caller does nothing: `install_default` answers `Err` when a provider is already
  installed, so a binary that pinned one keeps it, and the trust store is still the platform's,
  through `rustls-platform-verifier`.
  `deny.toml` keeps a named exception for `webpki-root-certs`, a data crate named only for
  `cfg(target_arch = "wasm32")`; no build here compiles that branch, and its licence stays refused
  for everything else.

- `search`: the BM25 engine is a module of its own, and `skill::Query` is gone rather than
  re-exported. `Query` is `search::Query` and the ranker is `search::Bm25`, so a caller changes its
  `use` to `use purr_kit::search::Query;` and no second spelling exists to keep working by
  accident. The engine takes a borrowed `search::Document` — a name and a description — rather than
  a `&[Skill]`, so a tool index ranks a name and a description without `tool` depending on `skill`.
  `skill::index::Directory` builds the document from a skill and ranks exactly what it ranked
  before: same weights, prefix rule, CJK tokenisation and tie order. The module needs nothing but
  `std`, so it is not behind a feature, and the engine's tests now run in every build.

- `tool::Registry`: `get` is gone rather than changed. `call`, `meta` and `definitions` answer
  every question it answered, and an owned `Arc<dyn Tool>` would be a way to run a tool while
  skipping the declared-needs check and the binding narrowing that `call` exists to perform.

- `tool::Registry` holds a snapshot rather than a `Vec`, and `Clone` copies it: a clone starts out
  serving the same tools and the two are independent afterwards. Sharing the cell would have shared
  half a registry, because a refresh rebuilds the snapshot from the source list the refreshing
  registry holds. `register` and `extend` still publish immediately, and a source replaces a
  registered tool of the same name whichever of the two was added first; a source that should not
  offer a name filters it out of its own `list`.

- `sandbox::host::supervisor`: the bounded log has tests at the sizes it actually sees — a whole
  number of pump-sized chunks, a chunk larger than the cap, and two readers where one keeps up and
  one falls behind — plus `benches/log.rs`, which replays a real session's output.

- `sandbox::Enforcement`: `max_output_bytes` declares whether a backend enforces the cap, so a
  backend that does not is refused at construction when a confine declares one. The local host
  keeps the cap and is no longer refused there.

- `sandbox::host::supervisor`: output is kept in a bounded log rather than a `Vec` that grew with
  the command. The room is the narrower of the confine's `Resources.max_output_bytes` and the
  per-call request, one mebibyte when neither declares one, and `Some(0)` keeps only the chunk that
  just arrived. Past it the oldest chunks are dropped, and `SessionOutput.dropped_before` names the
  first sequence number still held — but only on a page whose cursor is behind it. A chunk's
  sequence number is no longer its index, because the front moves.

- `sandbox::host::supervisor`: the half of a host that does not depend on a confinement lives in
  one place. A host supplies what it can enforce and how its confinement wraps the argv; the
  supervisor supplies one process per session, its two pipes read into a log by cursor, its exit
  reaped, and the manager's lifecycle. No public path or signature changed:
  `sandbox::host::local::Local` is still the host, built with `Local::new()`.

- `sandbox::host::local`'s contract now says what it always meant: a session owns one process, not
  a process tree, so a descendant the host did not start outlives `Session::close` and
  `SessionManager::close`. On Unix `kill` reaches one pid and the child sits in no process group of
  its own; on Windows the child is started without a Job Object. `ExitReason::Signaled` is
  documented as Unix-only, `SessionExit::signal` is always `None` on Windows, and
  `ExitReason::TimedOut` is one the local host refuses to produce. Nothing public changed shape.

- `sandbox::SessionOutput` carries `tail_lost: Option<u64>`: the position from which output will
  never be readable, because the process ended while something else still held its pipes. A child
  that backgrounds a grandchild exits with both pipe ends still held, so waiting for the pipes to
  close parked the reader on a process already gone and `dyn Session::collect` never returned.
  `eof` still means "this host will not read any more"; the new field says what that cost, mirrors
  `dropped_before` at the other end of the log, and is `None` for output that ended with its
  process. Once a page names the coordinate the pumps stop keeping what their pipes deliver, so a
  later read there returns nothing and `eof` never goes back to false; bytes already taken are
  handed over first.

- `sandbox::host::local` no longer exports `LocalManager` and `LocalSession`: both are built only
  by that host and reached only through `Backend::open` and `SessionManager::start`.

- A local session that ends no longer lingers. `LocalSession::terminate` reaps the process it
  killed, so `Session::wait` answers at once and no zombie remains; `LocalManager::start` drops
  ended sessions from the boundary's table, so a long-lived manager holds the processes that could
  still produce output rather than every byte of output each session ever produced. A handle
  outlives its entry and still answers `wait` and `read`; unread output is gone with the entry.
  Nothing public changed.

- The vendor drivers share one URL-joining rule in `inference::driver::transport`: a base URL's
  trailing slash is trimmed before the resource path is appended, and an OpenAI gateway's
  `api-version` remains a query parameter rather than a path segment. Nothing public changed.

- The vendor drivers' configuration shape moved into `inference::driver::config`; OpenAI's
  `organization`/`project` and Anthropic's `api_version` live in each `Config`'s typed `extra`
  rather than in a union that gives every driver meaningless fields. The public `openai::Config`,
  `openai::Endpoint`, `anthropic::Config` and `anthropic::Endpoint` paths still resolve.

- The model-reference rule moved into `inference::driver::model`: both drivers share
  response-model construction, default-model fallback and the vendor check. Nothing public changed.

- The vendor drivers share one transport rule in `inference::driver::transport`: client
  construction, per-call deadlines, response-header reading and transport-error mapping no longer
  live in two copies. `request_id` tries `request-id` and then `x-request-id` in both drivers, so
  OpenAI calls through a gateway keep the host's request id too; that header fallback is the only
  behaviour change.

- A streamed call is no longer bounded by the whole-call deadline. `reqwest`'s client-level
  timeout is a **total** one, so a driver that set it on the client cut any stream longer than
  `timeout` while its frames were still arriving and `stream_idle_timeout` never got a chance. Both
  drivers leave the client unbounded, carry `timeout` on each whole call, and let a stream be
  bounded by its idle window alone; a caller running long answers should see fewer `Timeout`s, and
  the ones that remain mean the stream really did go quiet.

- `inference::driver::Auth`: the credential shape moved out of the OpenAI driver, so a second
  vendor reuses one `Bearer`/named-header type instead of copying its validation and redaction.
  `header()` and `validate()` are public because a caller sending its own request to a gateway
  asks the same two questions. `inference::driver::openai::Auth` still resolves as a re-export.

- `Provider::generate` and `generate_stream` refuse a conversation that is not well formed — an
  assistant turn asking for tools nothing answers, a tool result under a role that cannot carry it.
  `message::validate_well_formed` existed, was documented as the check before forwarding, and was
  called by nothing; an ill-formed conversation reached the provider and came back as a 400 naming
  neither the message nor the call. `embed` and `decide` are untouched: neither is a conversation.

- `inference::Verdict`'s `choice` and `score` carry the evidence: `confidence: Option<Probability>`
  and `candidates: Vec<Candidate>`. A caller that routes on how close the runner-up came can read
  it; a driver that dropped it would report a confidence nobody measured.

- `inference::Verdict::Refused.reason` is `Option<String>`. Some wires say only that the model
  declined, and a sentence we wrote would be quoted as the model's own.

- `inference::Question` carries `levels: Vec<String>` for `QuestionKind::Score`. The scale used to
  be entirely the caller's interpretation, which a provider that requires an ordered list cannot
  honour.

- `DecisionResponse::validate` also refuses a verdict whose `candidates` name a label the question
  never offered — for a choice against `choices`, for a score against `levels`. A question that
  declared no levels constrains nothing, the same way an empty `Capabilities::inputs` filters
  nothing.

- These are breaking changes for anyone building `Question` or `Verdict` with a struct literal or
  an enum variant; every new field is `#[serde(default)]`, so stored JSON still decodes.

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
