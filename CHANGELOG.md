# Changelog

One section per release, newest first. What moved and why, not every commit: a change a
caller has to act on is named with the shape it changed.

## Unreleased

### Added

- `sandbox::serve` and `sandbox::host::remote`, behind the features `sandbox-serve` and
  `sandbox-remote`: a sandbox whose boundary is on the far side of a connection, and the endpoint that
  puts it there. `sandbox::proto` is the vocabulary both halves speak — `CapabilityReport`,
  `BoundaryRequest` and `BoundaryAnswer`, `SessionRequest`, `SessionAnswer` and `SessionState`,
  `OutputPage`, `Failure` and `Credential` — with `PROTOCOL_VERSION = 1` and the header every request
  names it in, `Purr-Sandbox-Protocol`. The envelope is HTTP/1.1 over any byte stream; a request
  carrying another version is answered `409` with a failure naming both, never answered under rules it
  did not agree to.

  `Endpoint::new(sandbox)` — or `Endpoint::with_credential`, to require a bearer token — answers one
  connection at `GET /v1/capabilities`, `POST /v1/boundaries`, `DELETE /v1/boundaries/{id}`,
  `POST /v1/sessions`, `POST /v1/sessions/{id}/input`, `POST /v1/sessions/{id}/input/close`,
  `GET /v1/sessions/{id}/output?after=&max=`, `POST /v1/sessions/{id}/terminate`,
  `GET /v1/sessions/{id}`, `DELETE /v1/sessions/{id}` and `GET /healthz`. `Endpoint::serve` takes an
  `AsyncRead + AsyncWrite` and nothing else, so the listener, the accept loop, TLS and signals are the
  caller's: a unix socket's peer credentials are theirs too, because `serve` sees bytes and no peer.
  The endpoint checks what the in-process path checks and in the same order: `can_enforce` before a
  boundary is opened, `narrows_to` against that boundary for every session started in it, a spec that
  asks for more a `409` at `spec.options`, a taken id a `409`, an unknown route a `404`, a wrong
  method a `405` naming what `Allow` permits, a malformed body a `400` naming the field. A session
  needs no tool binding: a capability is granted to a tool by the application, not by the boundary,
  so the protocol carries none.

  `Remote::connect(target, credential)` fetches the endpoint's `CapabilityReport`, refuses a version
  it does not speak, and stores the capabilities — which is why connecting is async while `Backend`'s
  `capabilities()` stays synchronous and why there is no `Remote::new`. `RemoteTarget::tcp` takes a
  URL and `RemoteTarget::uds` a socket path behind `#[cfg(unix)]`; `Remote::with_client` is for a
  caller that owns its TLS roots and its client. A non-loopback `http://` target is refused at
  `connect`, and so is a bearer token over one, because a token and a boundary request must not cross
  a network in the clear; the `ring` provider is installed where the first client is built, the way
  the drivers do it, because `reqwest` builds nothing without one under `rustls-no-provider`. Every
  session operation is one request — a write is one write, closed input closes — and `wait` polls the
  session's state with a short backoff, because the seam has no watch channel to subscribe to over a
  wire. `SessionOutput` keeps its invariants across the wire: `next_seq`, `eof`, `dropped_before` and
  `tail_lost` are carried, and a page larger than the 64 KiB one answer may hold is refused at encode
  rather than split by the transport.

  A transport failure maps to the vocabulary a caller already branches on: a connect error or a stall
  is `Unavailable`, a request that ran out of time is `Timeout`, a 4xx body is its own `kind`, and a
  5xx without one is `Internal`. An
  unknown `kind` string is `Unusable` at `kind` rather than being folded into a neighbouring variant,
  because `ErrorKind` has no catch-all and a failure read as the wrong kind is worse than a refusal.

  What the pair does not promise is part of it: a boundary does not outlive the connection that opened
  it, and `SessionManager::list` answers empty because the protocol has no route that lists sessions
  — the seam's word for "no reliable source". The wire is not a security boundary by itself: TLS,
  peer credentials and the gateway's authentication are the caller's, while the identity ownership
  the endpoint does keep is the next entry. `sandbox-remote` names `reqwest`, `rustls`, `tokio` and
  `base64`; `sandbox-serve` names `hyper`, `hyper-util`, `http-body-util`, `tokio` and the same
  `base64`, because the page's encoding is the protocol's rather than either half's.

- `sandbox::serve::Identity` and `Endpoint::serve_as`, the ownership rule of the remote pair. A
  connection serves as the identity the application that accepted it named, because the gateway in
  front of a deployed endpoint is what authenticated the caller and how it says so is the
  application's business. A boundary records the identity that opened it, a session belongs to its
  boundary's owner, and every route that names a boundary or a session answers `403` to another
  identity before its own rules run — `401` is the gateway's answer, and hiding existence would be a
  second policy. `Endpoint::serve` is `serve_as` with `Identity::Anonymous`, so a one-tenant
  deployment is unchanged. A start that outlives its boundary is refused rather than registered under
  the boundary that replaced it: the close removes its entry before awaiting, so an id can change hands
  while a process is being started, and the comparison is with the manager that was authorized, not
  with the id. `Credential` keeps its shape and now says who it is for: a client on the same machine,
  by Unix socket peer credentials or a loopback token.

- A TLS proof for the remote pair, in `tests/remote_tls.rs`: a self-signed certificate minted in the
  test, an acceptor built from it on `127.0.0.1:0`, and a `Remote` that runs capabilities, a
  boundary, a session and its output to an exit through the handshake. The test's `tokio-rustls` and
  `rcgen` are development-only dependencies, so they add nothing to what an implementation enables.

- `sandbox::host::local`: the first sandbox host. `Local` implements `Backend` over `tokio::process`,
  so a session is a real OS process: `LocalManager::start` builds the
  command from `SessionSpec.argv`, sets its working directory and an environment that is only the
  `EnvPolicy` allow-list plus `EnvPolicy.inject`, and opens the three pipes. `LocalSession` reads the
  two output streams by cursor, writes and closes its input, terminates the process, and maps an exit
  code or a signal into `SessionExit`. Output from both streams is ordered by sequence number, a
  chunk's bytes end on a UTF-8 boundary, and a read waits for output rather than reporting an empty
  page.

  It confines nothing, and says so: `capabilities()` reports `env_allow_list`, `signal` and
  `max_output_bytes` as `true` and every other dimension as `false`, so `Sandbox::open` refuses a file boundary, a network posture
  or a resource ceiling at construction instead of running without it. `tty` is `false` too — a pty is
  a kernel allocation rather than a flag on a pipe — and a session that asks for one is refused with
  `Unsupported` at `tty`.

  It is behind the feature `sandbox-local`, and that is what a caller has to do about it: enable the
  feature, and be on a tokio runtime. A session is tasks — two drain the pipes into the log, one owns
  the child for the session's life, and a parked read is woken by a chunk rather than by a clock — so
  the host needs tokio, and a caller who does not want a process host does not compile one. A boundary
  opened on one runtime cannot be driven from another, because the tasks live on the runtime that
  spawned them. `default = []` still means a core build carries no implementation at all, and `openai`
  or `anthropic` alone now compile tokio's process machinery too, because one crate serves all three
  features.

- `sandbox::host::bwrap`, behind the feature `sandbox-bwrap`: a second host that delegates the
  boundary to bubblewrap. Each `Confine::files.read` root becomes a `--ro-bind` and each write root a
  `--bind`; a narrowed boundary starts from an empty root and requires the read list to cover the
  base runtime paths `bwrap` needs, so a caller cannot gain `/usr` behind its back. An empty read
  list is the whole host, read-only, and an empty write list makes that whole host writable — the
  meaning `Files` already documents — so a caller who wants a boundary names both lists, and
  `read_only` is the way to keep the root read-only without narrowing what can be read. The mount
  list is built at `open`, so a read list that misses a base path is refused where the boundary is
  created rather than at the first command. `DenyAll` is a
  new network namespace. `AllowList` and `Proxy` use that namespace too, with a host-side proxy over
  a Unix socket reached from inside the sandbox through a `socat` TCP-loopback bridge; the proxy
  applies `NetPolicy::rules` (first match wins) and `NetPolicy::allow_hosts` (suffix, exact host or
  IP, optional port) before dialing, and `Proxy` relays `CONNECT` and absolute-form HTTP through the
  `http://` upstream in `NetPolicy::proxy`. `https://` and `socks5://` upstreams, TLS interception
  and upstream authentication are refused as `Unsupported` rather than approximated. The proxy
  answers one request per connection: it forwards the body a `Content-Length` declares and no more,
  and refuses a chunked body with `400`, because the bytes behind a request it did not read would
  otherwise reach the server as a request of their own — which `Proxy` mode's upstream, being an
  HTTP proxy, would dial past every rule here. The proxy's
  lifecycle is the manager's: `close` and `Drop` stop it, and stopping closes the tunnel of every
  session still using it before the socket directory goes away.

  `bwrap` is an external binary, probed with the namespace flags a real session asks for, and
  `AllowList`/`Proxy` additionally probe `socat` and a shell inside the same mounts the session will
  have. A host without them refuses the mode with `Unsupported` at open; it never runs without the
  boundary. The host is Linux-only: `sandbox-bwrap` compiles it only for a Linux target, so a build elsewhere
  carries no bwrap host rather than one that refuses every session. It does not
  allocate a pty, impose a deadline, cap memory/CPU/disk or terminate TLS, and those are refused by
  `can_enforce` or the shared supervisor rather than silently dropped.

- `sandbox::host::seatbelt`, behind the feature `sandbox-seatbelt`: the macOS host. `open` generates a
  Seatbelt profile — `(deny default)`, one `(allow file-read* (subpath …))` per `Confine::files.read`
  root and one `(allow file-write* (subpath …))` per write root — and runs `sandbox-exec -p <profile>
-- <argv…>`, so the working directory is the supervisor's rather than a flag. An empty read list is
  the whole host read-only and an empty write list makes it writable, the same reading `bwrap` gives
  them; a narrowed read list has to cover the base runtime paths `/usr`, `/bin`, `/sbin`, `/System`,
  `/Library` and `/private/etc`, or `open` refuses it at `files.read`. A path enters the profile as an
  escaped SBPL string, and a control character in one is refused rather than quoted. `DenyAll` emits
  no network rule. `Default` emits `(allow network*)`, because a profile that starts from `(deny
default)` has to say explicitly that it leaves the network alone — the one posture this host
  grants wholesale rather than narrows — and a `Default` that also names an allow list or a proxy is
  refused at `net`. `AllowList` and `Proxy` emit exactly one `(remote ip "localhost:PORT")` and
  apply the policy in this crate's proxy, reached over the loopback transport: each boundary draws
  sixteen bytes from `/dev/urandom`, carries them as the proxy URL's userinfo, and the proxy answers
  `401` unless `Proxy-Authorization` names them. The policy is not written in SBPL because a second
  implementation would answer differently from the one `bwrap` runs, and because macOS resolves names
  through `mDNSResponder`, where a filter on the sandbox's own resolver would be a rule about a socket
  rather than a rule about a host.

  `sandbox-exec` is deprecated in its 2017 manual page and has no replacement for an ordinary process,
  so `open` probes it with two runs: `(allow default)` must let a read of `/private/etc/hosts`
  succeed, proving the binary starts and the policy language parses, and `(deny default)(allow
process-exec)` must refuse the same read, proving the profile is enforced. A missing binary, a
  first run the tool rejects (its stderr is in the message) and a second run that succeeds are all
  `Unsupported` at `seatbelt`; no error text is matched, so a locale that spells the refusal
  differently is not mistaken for one that did not refuse. The host is macOS-only: `sandbox-seatbelt` compiles it only for a macOS
  target, so a build elsewhere carries no host rather than one that refuses every session. It does not
  allocate a pty, impose a deadline, cap memory/CPU/disk or terminate TLS.

- `tool`: a registry can now be told where tools come from. `Source` is the seam — `name()` and an
  async `list()` — and `Registry::add_source` adds one without connecting to it, `Registry::refresh`
  asks every source in the order they were added and reports an `added`/`changed`/`removed`/`failed`
  `Refresh`, and `Registry::status` says what each source's last listing came back with (`Listing`,
  `SourceStatus`, `SourceFailure`). `Static` is the one source the crate ships: a fixed list, for tools
  this process already holds. What is served is a snapshot built outside any lock and swapped in
  whole, so a slow source delays the next prompt and never a reader of `definitions()`. A source that
  cannot be listed keeps the tools it served before, a source that never listed contributes nothing,
  and a listing whose tools declare `Tool::needs()` is refused with `Unsupported` at `tool` rather
  than narrowed — a capability is a handle into this process, which a tool answering from somewhere
  else cannot be given. There is no retry, timer or listener here; the schedule of a refresh is the
  application's, and a reconnect belongs to the transport below a source.

- `tool::mcp::Mcp`, behind the `mcp` feature: an MCP server as a `Source`. `Mcp::child` starts one,
  `Mcp::stream` drives one over a pair of streams the caller opened, and `Mcp::http` reaches one at a
  Streamable HTTP endpoint — one feature for both transports, because a feature in this crate is a
  capability and not a wire. Nothing is reached at construction: the first `list()` spawns, dials or
  handshakes, which is the rule `Registry::add_source` already keeps and what lets an application
  assemble its registry before its runtime exists. `list()` maps every tool the server lists — name,
  description and `inputSchema` verbatim — and a listing is mapped whole or refused: a tool whose name
  this crate cannot hand a provider is an `Error` naming it rather than a catalogue that quietly lost
  one.

  A lost connection is replaced by the next `list()`, and a tool call never retries: a tool may have
  mutated state, so whether to repeat one is the caller's decision and not a transport's. A tool is
  bound to the connection that listed it, so a call through a connection that has died is an `Err` —
  a `ToolResult` with `is_error` once a dispatcher renders it — and the next `refresh` is what puts
  live tools in front of the model. A source built from a pair of streams says it cannot reconnect
  rather than pretending, because the first connection consumed them.

  A result is mapped block by block: text, an inlined image or recording as `MediaSource::Inline`, a
  resource's text, a blob's bytes, a link's URI, and `structuredContent` as a `Part::Data`. A block
  this adapter does not map is an error naming it, never a part dropped — a dropped block reads to a
  model as "the tool returned nothing", which is an answer the server did not give. A block kind the
  protocol has not defined yet fails the result's own decoding before the adapter sees it, so it
  arrives as `Unusable`; the adapter's arm for an unknown variant is the compiler's price for a
  `non_exhaustive` enum and the place a future block kind gets an answer. A tool listed here declares
  no capability, for the reason a source may not. The client answers no prompts, resources, sampling,
  roots or elicitation, because answering those would be answering for the application.

  `rmcp` is what makes this possible, and it never enters the core: it is a protocol client, behind
  `dep:` and the feature, with its default `server` feature set off. `mcp` also names `base64` for a
  block's inline payload and `tokio` for the child process and the lock its connection state sits
  behind.

- `tool`: an index over what a registry serves. `ToolIndex` is the seam — `search` takes a `Query` and
  the definitions and answers with names, in the order they should be presented, at most `query.limit`
  of them after skipping `query.offset` — and what matching means is the implementation's decision,
  for the reason `SkillIndex` gives: two stores answering one question under one trait must not each
  claim to be the answer. The crate ships one, `tool::Lexical`: Okapi BM25 over a tool's name and its
  description, rebuilt from the slice it is handed on every call. It holds nothing, so an answer is a
  pure function of the definitions the caller passed and the index adds no staleness of its own — and
  equally, it cannot tell whether that slice is the one still being served: keeping `definitions()`
  across a `Registry::refresh` is the caller's decision, and the answer then describes the catalogue
  that slice holds. An application that wants a cached index or an embedding store implements the
  trait. Argument names are deliberately **not** indexed: they are the
  most repeated tokens in a tool catalogue, so they widen every document without separating any two of
  them, and a tool's contract is its description. An empty query answers with every tool in name
  order, so "show me what there is" and "find me something" cannot disagree, and a query that matches
  nothing is an empty list rather than the whole catalogue. `Registry` gains no `search` of its own:
  the index is derived from `definitions()`, and the caller decides when to rebuild. `benches/tool.rs`
  measures both halves of the per-query cost: the rebuild, and the `definitions()` clone that the
  documented path pays and the index itself never sees.

- `tool::Described`: a tool whose description the caller writes. `Described::new` takes the tool and the
  text, and the definition it serves is the inner tool's with that one field replaced — the name, the
  `input_schema`, `needs()` and `meta()` are the inner tool's, byte for byte — while `execute`
  forwards the binding the registry narrowed. A description is what a model reads to decide whether to
  call a tool, and the one part of a definition a caller can rewrite without disagreeing with the
  implementation, which is why the crate's own tools are not a frozen commitment to a sentence and a
  server's — often long, sometimes vague — can be trimmed for a prompt budget. The name and the schema
  are deliberately not overridable: a schema is what an implementation parses its arguments with, so
  an override there would make the call protocol and the implementation disagree at a place far from
  the cause, and a name is the model's call target, the registry's key and part of what a cached
  prompt prefix holds. Two consequences for a caller, and both are the feature: the next `refresh`
  reports the tool as `changed`, which is also what invalidates that cached prefix, and a `Lexical`
  search reranks it, because a description is half of what the index reads. An empty description is
  allowed and costs the tool its half of a search: it is found by its name and by no term that says
  what it is for.

### Fixed

- `sandbox::host::local`: `Session::close` answers `Ok` for a session whose input a write holds. It
  ended the process and then went through `close_input`, which answers `Conflict` at `stdin` when a
  write holds the input — an answer that is right for a caller who can choose to retry, and wrong for a
  release that has already ended the child. After the kill the parked writer is unpolled rather than
  stuck: its next write fails on a read end that is gone and it drops the handle. `close` waits for the
  input now, and both callers share the one `Open` → `Closed` transition. Found by macOS CI on #30,
  whose scheduling lost the race; the test that pins it holds the input instead of hoping for it.

- `sandbox::host::local`: four ways a working host could fail in the wrong shape. `close_input` now
  answers `Conflict` at `stdin` when a write holds the input, instead of queueing behind a write that
  is parked on a full pipe — the close was unavailable in exactly the case a caller reaches for it.
  A poisoned exit lock no longer fails every later read: a panic in one task used to turn `list` and
  `read` into `internal` for the life of the boundary, over a `SessionExit` that is a plain value and
  cannot be half-written. `Backend::open` refuses a boundary outside a tokio runtime with
  `Unsupported` at `runtime`, where `tokio::spawn` used to panic at the first session. And the half
  second that `read` waits before calling a tail lost is documented as the judgement it is, rather
  than left as a bare number.

### Changed

- `sandbox`: the egress proxy's HTTP/1.1 side is `hyper`'s rather than this crate's parser. Reading a
  request head, framing a body and relaying a `CONNECT` are a bug per edge case written by hand, and
  the decisions that keep the boundary — the token before a rule, a rule before an allow list, an
  allow list before a dial — are this crate's either way, so they stay here and the framing leaves.
  Three things a client can see changed with it: a chunked request body is forwarded up to `BODY_LIMIT`
  (1 MiB) instead of being refused with `400`; a request head past 64 KiB answers `431` where it used
  to answer `400`; and a header carrying a control byte is still `400`, but the body is the parser's
  empty one rather than a sentence from this crate. One connection still carries one request, and the
  request a client pipelines behind the first is still never forwarded: with keep-alive on, hyper would
  answer that second request, and in `Proxy` mode it would name a destination no rule here had seen.
  What the framing keeps is the header a reply is: an answer carries the `Content-Length` the origin
  declared, because hyper writes no length for a body it does not send — a `HEAD` reply would otherwise
  arrive with nothing at all. A request still loses that header, because hyper writes the length of the
  body it forwards, and a field the client named in `Connection` is dropped with the rest of them.

- `tool`: a capability is a name **and a type**, and both are declared. `CapabilitySlot` is the value
  that carries the pair — `CapabilitySlot::of::<T>()`, a `const fn` that takes the name from
  `Capability::NAME` and the identity from the type — and `Capability::SLOT` is that slot for the
  implementing type, defaulted so an impl still writes only `NAME`. `Tool::needs` returns
  `&'static [CapabilitySlot]`, so a tool declares the type it reads rather than a string that has to
  match one:

  ```rust
  fn needs(&self) -> &'static [CapabilitySlot] {
      &[<dyn Ledger as Capability>::SLOT]
  }
  ```

  The failure this closes is a lie the old shape could not avoid. A tool that needs `dyn A` while the
  application provided `dyn B` under the same name passed `CapSet::missing`, passed `CapView::has`,
  passed the narrowing, and then failed in `Binding::get::<dyn A>()` with "this call does not carry the
  A capability" — false, because the call did carry that name. Identity is `TypeId`, so it is refused
  at assembly now, and the error names both types: it is a wrong provider rather than a missing one.
  `TypeId` is reached through a function rather than written into the constant, because `TypeId::of` is
  not a `const fn` on the promised MSRV 1.90; the slot stays a `const` and a slot list allocates
  nothing.

  Breaking, and what a caller changes:

  - `Tool::needs` returns `&'static [CapabilitySlot]` instead of `&'static [&'static str]`.
  - `CapSet::has` and `CapView::has` take a `CapabilitySlot` instead of a `&str`. A name is no longer
    an answerable question: two types can declare one name, and asking by name is what used to lie.
  - `CapSet::missing` is now `CapSet::unsatisfied` and returns `Vec<Unsatisfied>` — one entry per slot
    the set cannot serve, saying whether nothing is provided under the name or another type carries it.
    `Unsatisfied` is new, and its `Display` is the clause a report joins.
  - `CapView::unsatisfied` is the same list for a view, so a call says which of the two it hit.
  - `Allow::of` takes `&[CapabilitySlot]`; `Allow::permits` still takes a name. Narrowing is about
    which names a call may see, and the type is settled by the slot lookup and `get`'s downcast — a
    slot list here would be a second notion of equality to keep in step with that one.
  - `Registry::unsatisfied` keeps its signature and now also reports a tool whose declared capability
    the set carries under another type.
  - `Capability` gains `SLOT`; an impl that declares only `NAME` compiles unchanged.

  `CapSet::provide` stays infallible and stays keyed by name, so two providers of one name remain an
  insert with the later value winning. What is gone is the silence: a tool that declared the replaced
  type is refused at assembly with the type that holds the name in the message, and the set never
  describes a value it does not hold. A `Result` there would put a `?` on every assembly line to report
  what the caller did on that line, and would allow two values under one key, which is the state the
  name exists to rule out.

- The two vendor drivers and the MCP source are built on `reqwest` 0.13. 0.13 renamed its TLS
  features — `rustls-tls-native-roots` is now `rustls` — and `rustls` there expands to rustls with
  **aws-lc-rs**, a C and CMake build that every consumer's machine would then need a toolchain for.
  This crate does not take that: it asks `reqwest` for `rustls-no-provider`, links rustls itself with
  `ring`, and installs that provider where it builds its first client. So a build that enables
  `openai`, `anthropic` or `mcp` compiles no C, which is what it did on 0.12 — the provider changed
  back to ring, and the reason it had to be stated is that it changed sideways with the bump.

  What a caller has to do about it: nothing. The provider is installed by the crate that links it, and
  `install_default` answers `Err` when a provider is already installed, so a binary that pinned one of
  its own keeps it and these calls change nothing. The trust store is still the platform's
  (`rustls-platform-verifier`), which is the opposite of the bundled root list this crate refuses.

  One cost stays on the audit rather than the build machine: `deny.toml` keeps a named exception for
  `webpki-root-certs`, a data crate `rustls-platform-verifier` names for `cfg(target_arch = "wasm32")`
  only. No build of this crate compiles that branch, and its licence (`CDLA-Permissive-2.0`) is still
  refused by the global allow list for everything else.

- `search`: the BM25 engine is a module of its own, and `skill::Query` is gone rather than re-exported.
  `Query` is `search::Query` and the ranker is `search::Bm25`; there is no `skill::Query` path, so a
  caller must change its `use` — `use purr_kit::search::Query;` — and no second spelling exists to
  keep working by accident. The engine takes a borrowed `search::Document` — a name and a description
  — rather than a `&[Skill]`, which is the one shape change: it no longer knows what a skill is, so a
  tool index that ranks a name and a description uses it without `tool` depending on `skill`.
  `skill::index::Directory` builds the document from a skill, and ranks exactly what it
  ranked before: same weights, same prefix rule, same CJK tokenisation, same order on a tie. The
  module needs nothing but `std`, so it is not behind a feature and the engine's tests now run in every
  build rather than only under `skill-directory` — the core test count rises by fourteen and the
  full-feature count does not move.

- `tool::Registry`: `get` is gone rather than changed. `call`, `meta` and `definitions` answer every
  question it answered, and an owned `Arc<dyn Tool>` handed to a caller would be a way to run a tool
  while skipping the declared-needs check and the binding narrowing that `call` exists to perform —
  the one rule this module keeps.

- `tool::Registry` now holds a snapshot rather than a `Vec`, and `Clone` copies it: a clone starts out
  serving the same tools and the two registries are independent afterwards, so a refresh on one is not a
  refresh of the other. Sharing the cell would have shared half a registry — a refresh rebuilds the
  snapshot from the source list the refreshing registry holds, so a clone that added a source would lose
  those tools the next time the original refreshed, with nothing on its own report saying so.
  `register` and `extend` still publish a tool immediately — a registered tool is a value the process
  holds, not a listing — and a source replaces a registered tool of the same name, whichever of the two
  was added first: the process's own tools are the first contributor, so a caller cannot shadow a
  source's tool from `register`, and a source that should not offer a name filters it out of its own
  `list`.

- `sandbox::host::supervisor`: the bounded log has tests at the sizes it actually sees — a cap that is
  a whole number of pump-sized chunks, a chunk larger than the cap, and two readers where one keeps up
  and one falls behind — plus `benches/log.rs`, which replays a real session's output through
  `Session::read` so the numbers are the log's rather than the scheduler's.

- `sandbox::Enforcement`: output kept by a host is bounded, and now says so. `max_output_bytes`
  declares whether a backend enforces `Resources.max_output_bytes`; a backend that does not is
  refused at construction when a confine declares a cap, which is what `can_enforce` is for. The
  local host keeps the cap, so it is no longer refused there — the field is the vocabulary that
  removes the special case.

- `sandbox::host::supervisor`: output is kept in a bounded log rather than in a `Vec` that grew with
  the command. The room is the narrower of the confine's `Resources.max_output_bytes` and the
  per-call request, one mebibyte when neither declares one, and `Some(0)` keeps nothing but the chunk
  that just arrived. Past it the oldest chunks are dropped, and `SessionOutput.dropped_before` names
  the first sequence number still held — but only on a page whose cursor is actually behind it, so a
  reader that keeps up is never told about a gap it does not have. A chunk's sequence number is no
  longer its index, because the front moves.

- `sandbox::host::supervisor`: the half of a host that does not depend on a confinement now lives in
  one place. A host supplies what it can enforce and how its confinement wraps the argv — `local`
  answers "nothing" to both — and the supervisor supplies the rest: one process per session, its two
  pipes read into a log by cursor, its exit reaped, and the manager's lifecycle. That is the seam a
  second host needs, so `sandbox-exec` on macOS or `bwrap` on Linux supplies a prefix and a set of
  claims rather than another copy of the process plumbing. No public path or signature changed:
  `sandbox::host::local::Local` is still the host, and it is still built with `Local::new()`.

- `sandbox::host::local`'s contract now says what it always meant: a session owns one process, not a
  process tree, so a descendant the host did not start outlives `Session::close` and
  `SessionManager::close`. On Unix `kill` reaches one pid and the child sits in no process group of
  its own; on Windows the child is started without a Job Object. `SessionManager::close`'s doc said
  "every session still inside it" — the sessions are its own processes, so it now says "the sessions
  inside it" and names the descendants it does not reach. `ExitReason::Signaled` is documented as
  Unix-only, with `SessionExit::signal` always `None` on Windows, and `ExitReason::TimedOut` as one
  the local host refuses to produce. Nothing public changed shape.

- `sandbox::SessionOutput` carries `tail_lost: Option<u64>`: the position from which output will never
  be readable, because the process ended while something else still held its pipes. A child that
  backgrounds a grandchild — `sh -c "sleep 30 &"` — exits with both pipe ends still held, so waiting
  for the pipes to close parked the reader on a process that was already gone and
  `dyn Session::collect` never returned. `eof` still means "this host will not read any more"; the new
  field says what that cost, and its shape mirrors `dropped_before` at the other end of the log — a
  prefix a backend discarded is named, and so is a tail it abandoned. `None` is an output that ended
  with its process. The guarantee is kept rather than asserted: once a page names the coordinate the
  pumps stop keeping what their pipes deliver, so a later read there returns nothing instead of the
  bytes the page called lost, and `eof` never goes back to false. Bytes already taken are handed over
  first, so a short-lived process is not truncated by the rule.
- `sandbox::host::local` no longer exports `LocalManager` and `LocalSession`. Both are built only by
  that host and reached only through `Backend::open` and `SessionManager::start`, so the names
  advertised two types a caller could neither construct nor name to any effect.

- A local session that ends no longer lingers. `LocalSession::terminate` now reaps the process it
  killed, so `Session::wait` answers at once instead of polling and the application keeps no zombie
  for every session it ever ended, and `LocalManager::start` drops the sessions that have ended from
  the boundary's table, so a long-lived manager holds the processes that could still produce output
  rather than one child and every byte of output for each session it ever ran. A handle outlives its
  entry and still answers `wait` and `read`; output a caller had not read by the time the entry was
  dropped is gone with it. Nothing public changed.

- The vendor drivers now share one URL-joining rule in `inference::driver::transport`: a base URL's
  trailing slash is trimmed before the resource path is appended, and an OpenAI gateway's
  `api-version` remains a query parameter rather than a path segment. Nothing public changed.

- The vendor drivers' configuration shape moved into `inference::driver::config`. OpenAI's
  `organization`/`project` and Anthropic's `api_version` now live in each `Config`'s typed `extra`,
  rather than in a union that gives every driver meaningless fields. The public `openai::Config`,
  `openai::Endpoint`, `anthropic::Config` and `anthropic::Endpoint` paths still resolve.

- The model-reference rule moved into `inference::driver::model`: both drivers now share
  response-model construction, default-model fallback and the vendor check. Nothing public changed.

- The vendor drivers now share one transport rule in `inference::driver::transport`: client
  construction, per-call deadlines, response-header reading and transport-error mapping no longer
  live in two copies. `request_id` tries `request-id` and then falls back to `x-request-id` in both
  drivers, so OpenAI calls through a gateway keep the host's request id too. No public API changed;
  the only behaviour change is that header fallback.

- A streamed call is no longer bounded by the whole-call deadline. `reqwest`'s client-level timeout is
  a **total** one that runs until the response body has finished, so a driver that set it on the client
  cut any stream longer than `timeout` — 120 seconds by default — while its frames were still arriving,
  and `stream_idle_timeout`, the window that exists to judge exactly that, never got a chance. Both
  drivers now leave the client unbounded, carry `timeout` on each whole call, and let a stream be
  bounded by its idle window alone. A caller who runs long answers should see fewer `Timeout`s, and the
  ones that remain mean the stream really did go quiet.

- `inference::driver::Auth`: the credential shape moved out of the OpenAI driver, so a second vendor
  reuses one `Bearer`/named-header type instead of copying its validation and redaction. It brings
  two public methods with it — `header()` and `validate()` — because a caller sending its own request
  to a gateway this crate has no driver for asks the same two questions. The move is not a break:
  `inference::driver::openai::Auth` still resolves, because a moved type that keeps its old path is a
  re-export.

- `Provider::generate` and `Provider::generate_stream` now refuse a conversation that is not well
  formed — an assistant turn asking for tools that nothing answers, a tool result under a role that
  cannot carry it. `message::validate_well_formed` existed, was documented as the check before a
  conversation is forwarded, and was called by nothing; an ill-formed conversation reached the
  provider and came back as a 400 naming neither the message nor the call. A request that used to be
  sent and rejected upstream is now refused before dispatch, so this is a behaviour change even
  though no signature moved. `embed` and `decide` are untouched: neither is a conversation.

- `inference::Verdict`'s `choice` and `score` carry the evidence now: `confidence: Option<Probability>`
  and `candidates: Vec<Candidate>`. A caller that routes on how close the runner-up came can read it;
  a driver that dropped it would be reporting a confidence nobody measured.
- `inference::Verdict::Refused.reason` is `Option<String>`. Some wires say only that the model
  declined, and a sentence we wrote would be quoted as the model's own.
- `inference::Question` carries `levels: Vec<String>` for `QuestionKind::Score`. The scale used to be
  entirely the caller's interpretation, which a provider that requires an ordered list of levels
  cannot honour.

`DecisionResponse::validate` now also refuses a verdict whose `candidates` name a label the question
never offered — for a choice against `choices`, for a score against `levels`. A question that declared
no levels constrains nothing, the same way an empty `Capabilities::inputs` filters nothing.

These are breaking changes for anyone building `Question` or `Verdict` with a struct literal or an
enum variant; every new field is `#[serde(default)]`, so stored JSON still decodes.

### Added

- `inference::Candidate`: one label a model weighed, and how likely it thought it was.
- `inference::driver::openai`, behind the `openai` feature: a driver that answers one text turn over
  `POST /responses`. `Config` takes an `Endpoint` (`OpenAi`, `Azure` on the v1 surface, or any base URL
  that speaks the same wire), an `Auth` (`Bearer`, or a named header such as Azure's `api-key`), the
  deadlines, and an optional default model. `ResponsesOptions` carries every knob that endpoint has,
  typed: reasoning effort and summary, text format and verbosity, tool choice, truncation, service
  tier, prompt-cache keys, hosted tools, and the `include` list.
- The driver refuses what it cannot honour instead of degrading it: a part the wire has no field for
  is `Unsupported` naming the message and the part, an output item it does not read is `Unusable`
  naming the item, and a `finish_reason` this vocabulary lacks is never invented. A reasoning part
  without both its id and its encrypted content is dropped with a warning, because replaying half of
  one is a request the provider rejects.

- `generate_stream` for the same route: `Start`, `Text`, `Reasoning`, `ToolCall` and `End` as they
  arrive, and an answer taken from the terminal event rather than assembled from the fragments — so
  what `result()` returns is the value the non-streaming call would have returned. An event this
  driver does not read is skipped, which is safe only because the terminal object is the answer. A
  stream that goes quiet for the idle window is `Timeout`; one that ends without a terminal event is
  `Truncated`; one that produced an error reports that error rather than the truncation behind it.

- Two image routes: `ImagesOptions` for `POST /images/generations` and `ImageEditOptions` for
  `POST /images/edits`, selected by the options a call carries. An edit takes its source images from
  the message and its mask from the options, because a matte is a knob of the call while
  `Part::Image` already means "an image to edit". Image answers are the one place a provider fills in
  this crate's per-content-kind breakdown, and `WorkKind::ImagesGenerated` counts what came back.
  A URL result is marked `expiring_url` rather than downloaded — fetching it here would be a second
  network door — and a revised prompt is reported, because what was drawn is then not what was asked.

- Two audio routes: `AudioSpeechOptions` for `POST /audio/speech` and `AudioTranscriptionOptions`
  for `POST /audio/transcriptions`, selected by the options a call carries. Speech answers the clip's
  own bytes as one `Part::Audio`, with the media type its `response_format` implies and
  `duration_millis: None` — a length this crate did not measure is not one it writes down — and the
  only account it can give is `WorkKind::InputCharacters`, counted from the text that was sent. A
  transcription uploads one inline recording, refusing a URL rather than fetching it for the same
  reason an image result is not downloaded; `verbose_json` timestamps arrive as one `application/json`
  `Part::Data` rather than being flattened into prose, and its usage is read as either tokens or a
  duration in milliseconds, so a transcript that reported none stays unreported instead of zero.
  Neither route streams: each has its own dialect to parse, so `generate_stream` says that rather
  than quietly returning the whole answer.

- One embedding route: `EmbeddingsOptions` for `POST /embeddings`, served through `Embedder` rather
  than the generator's door, because a batch of documents is not a conversation. A document is read
  as its text parts and anything else is refused at `input[i]` — this endpoint embeds text, and
  flattening an image into its caption would be a request the caller did not make — and an empty
  batch is refused before dispatch, because the door compares vectors with documents and zero of each
  agrees. The vectors are sorted by the wire's `index` before they are returned, because
  `EmbedResponse::vectors` promises input order and the wire does not; `usage.prompt_tokens` becomes
  `input_tokens`, with no completion tokens and no price, since this endpoint reports neither.
  `encoding_format` is fixed to `float`: asking for `base64` would only mean decoding the same
  floats on the way in.

- One decision route: `DecisionsOptions` for `POST /decisions`, served through `Decider`, with text
  input and predicate, choice and score questions answered in order. Choice and score verdicts keep
  their confidence and candidate distributions, while a refusal keeps `reason: None` because the
  wire states no reason. A short answer, an out-of-range probability or a boolean choice is refused
  rather than reattributed, clamped or coerced; unreported usage stays unreported.

This driver has no video route and no chat-completions dialect: routes it does not serve are absent
from the public surface rather than stubs answering `Unsupported`.

- `inference::driver::anthropic`, behind the `anthropic` feature: a driver that answers
  `POST /v1/messages` — one conversation, whole or streamed, with tool calls and the thinking a replay
  needs. `Config` takes an `Endpoint` (`Anthropic`, or any base URL that speaks the same wire), an
  `Auth` (`x-api-key`, as a named header), the `anthropic-version` value every request sends, the
  deadlines, and an optional default model. `MessagesOptions` carries the knobs this endpoint has at
  the request level: temperature, top-p and top-k, stop sequences, a thinking config with its budget,
  tool choice, a prompt-cache breakpoint, a metadata user id, service tier and speed, and output
  effort and format.

- Two facts about the Anthropic driver are the opposite of the chat surface's driver. **The answer is
  assembled**: `message_stop` carries nothing, so a streamed call builds the answer from
  `message_start`, the block frames and `message_delta`, and holds the half-built one until the last
  frame arrives — where the OpenAI driver reads its answer out of one terminal object and its
  increments are only a preview. And **`input_tokens` excludes the cache** on this wire, where the
  OpenAI one includes it, so the inclusive total this crate promises is the wire's own count plus both
  cache buckets, and the wire's count is what `uncached` reports. `Details::cache_writes` is filled per
  TTL — five minutes, one hour — when the host reports the breakdown, which is the one bucket no other
  driver here can fill; a breakdown that was not reported stays empty rather than zero.

- What it refuses instead of reinterpreting: `pause_turn`, which is a server-side turn that continues
  on the next request and would arrive as half an answer if it were read as a stop; a server-tool
  result block, because this driver declares no server tool and flattening a structured result into
  prose would present it as something it is not; and a `system`-role message, because this wire's
  system prompt is a top-level field rather than a turn in the transcript. A tool result travels as a
  `tool_result` block inside a **user** message, and every result of one assistant turn becomes blocks
  of that same message — the opposite direction to the chat surface, where one assistant turn expands
  into three input items.

- This driver has no `Embedder` and no `Decider`. This vendor serves no embeddings endpoint and no
  decisions endpoint, so `Provider` answers `Unsupported` for both by absence rather than through a
  stub that always refuses.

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
