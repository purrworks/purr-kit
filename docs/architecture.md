# Architecture

<p align="center">
  <a href="architecture.md">English</a> ·
  <a href="CN/architecture.md">简体中文</a>
</p>

purr-kit is an SDK for applications that assemble their own agents. It covers four
things: calling a model, describing and running a tool, confining what a tool may
touch, and offering reusable instructions.

There is no loop, no daemon, no storage and no session. The application owns the
conversation and decides when to call a model or run a tool. purr-kit supplies the
types, the seams, and — in the features a caller enables — the implementations that
make them usable.

## Where to read next

| File                              | What it answers                                                                                      |
| --------------------------------- | ---------------------------------------------------------------------------------------------------- |
| [docs/sandbox.md](sandbox.md)     | A boundary, the hosts that keep one, the remote pair, and where serving one begins.                  |
| [docs/tools.md](tools.md)         | Capabilities, the registry, tool progress, tool indices, `Described`, and an MCP server as a source. |
| [docs/skills.md](skills.md)       | `SKILL.md`, the catalogue, ranking, refresh and warnings.                                            |
| [docs/telemetry.md](telemetry.md) | The events this crate emits, and the three rules that decide what may be one.                        |

## One crate, opt-in implementations

The crate is deliberately one crate rather than a workspace. A seam and the code that
implements it are versioned together, so a change to `Generator` cannot leave a driver
on an older version of the same trait; pre-1.0, that is worth more than the
independence a second crate would buy.

The cost of one crate is a manifest that knows about every implementation, and it is
paid with features rather than with dependencies:

```toml
[features]
default = []
sandbox-local = ["dep:tokio"]
sandbox-bwrap = ["dep:http-body-util", "dep:hyper", "dep:hyper-util", "dep:tokio"]
sandbox-seatbelt = ["dep:http-body-util", "dep:hyper", "dep:hyper-util", "dep:tokio"]
sandbox-remote = ["dep:base64", "dep:reqwest", "dep:rustls", "dep:tokio"]
sandbox-serve = ["dep:base64", "dep:http-body-util", "dep:hyper", "dep:hyper-util", "dep:tokio"]
skill-directory = ["dep:yaml_serde"]
router-lua = ["dep:mlua"]
openai = ["dep:base64", "dep:sse-stream", "dep:futures-util", "dep:reqwest", "dep:rustls", "dep:tokio"]
# A second driver names the same crates: they are what any driver over HTTP needs, not one vendor's.
anthropic = ["dep:base64", "dep:sse-stream", "dep:futures-util", "dep:reqwest", "dep:rustls", "dep:tokio"]
# A third driver names the same crates, for the same reason: a driver over HTTP needs them, not a vendor.
dashscope = ["dep:base64", "dep:sse-stream", "dep:futures-util", "dep:reqwest", "dep:rustls", "dep:tokio"]
# A fourth driver names the same crates for the same reason, and adds the vendor's media surface:
# H3 image generation and editing, and T2A speech, whole or streamed.
minimax = ["dep:base64", "dep:sse-stream", "dep:futures-util", "dep:reqwest", "dep:rustls", "dep:tokio"]
mcp = ["dep:base64", "dep:reqwest", "dep:rmcp", "dep:rustls", "dep:tokio", "rmcp/client", "rmcp/reqwest-tls-no-provider", "rmcp/transport-child-process", "rmcp/transport-streamable-http-client-reqwest"]
tracing = ["dep:tracing"]
```

`default = []` is what makes the claim true: the core needs nothing beyond `serde`,
`serde_json` and `async-trait`, and every implementation is a name a caller writes
down. `tests/core_dependencies.rs` holds the claim: the required list is exactly those
three, and every optional dependency is reachable through a `dep:` entry, so none can
sit in the manifest where nobody can turn it on. `dep:` also means an implementation
that is not enabled is not in the dependency graph at all, so `cargo tree` answers
"what did I bring in" without qualification.

Implementations live **inside the capability they serve**, in one subdirectory each,
because that is where a reader looks for them and because a driver and a sandbox host
have nothing to say to each other:

| Directory           | What it binds to                           | Example                                                                                                                                                                                                                     |
| ------------------- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `inference/driver/` | a vendor, over a network                   | an HTTP client for one model provider                                                                                                                                                                                       |
| `inference/router/` | a scripted policy, when `router-lua` is on | `LuaPolicy`: a `RoutingPolicy` written in Lua, with pure libraries only                                                                                                                                                     |
| `sandbox/host/`     | a platform, through the operating system   | `local`: a process on this machine, confined by nothing; `bwrap`: mounts and a network namespace drawn by bubblewrap; `seatbelt`: a profile drawn by macOS Seatbelt; `remote`: one boundary on the far side of a connection |
| `sandbox/proto/`    | the sandbox wire's vocabulary              | the shapes one endpoint and one client serialize, with no transport in them                                                                                                                                                 |
| `sandbox/serve/`    | an accepted connection, over HTTP/1.1      | `Endpoint`: the routes one `Sandbox` answers, each connection serving as one `Identity`                                                                                                                                     |
| `skill/index/`      | a place instructions are stored            | a directory of `SKILL.md` files                                                                                                                                                                                             |
| `tool/mcp/`         | a protocol, over a pipe or a network       | `Mcp`: a server's tools, as a `Source`                                                                                                                                                                                      |

`tool/` has one such directory and no tools of its own. A tool is the application's own code — that is
what a tool _is_ — so this crate ships the mechanism that runs one; what `tool/mcp/` binds is a
protocol, and what it produces is a source rather than a tool.

Two rules keep the feature set from drifting:

- **Only a directory that binds something outside the crate may name a crate that arrives
  behind a feature.** The directories above do — a vendor, a routing policy's Lua VM
  (`inference/router/`, whose `lua.rs` is the one module behind `router-lua`, compiled only when that
  feature is named because the router core needs no VM), a platform, the two halves of the
  sandbox wire (`sandbox/proto/`, which encodes a page's bytes, and `sandbox/serve/`, which
  answers HTTP/1.1), a place instructions are stored, a protocol. A core module that reaches
  for `reqwest` is a defect, not a temporary shortcut. The directory names say _why_ the code
  there is allowed to: it binds something outside the crate. `serde`, `serde_json` and
  `async-trait` are not exceptions to this — they are the three crates the core always has,
  and the rule is about the rest. The one file outside those directories that names a
  feature-gated crate is `src/tracing.rs`: it wraps the `tracing` crate so every `event!` and
  `span!` emits no event and evaluates no field when the feature is off, which is why the macro
  layer sits beside `lib.rs` rather than inside a capability.
- **The tests run fifteen times**: with no features, with all of them, and then once for each of
  `sandbox-local`, `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-remote`, `sandbox-serve`, `mcp`,
  `tracing`, `router-lua`, `openai`, `anthropic`, `dashscope`, `minimax` and `skill-directory`. A gate
  that runs only the full set cannot tell whether the core still stands alone; the first run is the
  one that answers the claim above, and the thirteen single-feature runs answer it for a feature no
  other run compiles by itself — every host, each half of the wire on its own, the MCP source, a macro
  layer with two shapes, the Lua policy whose feature compiles a VM the core does not carry, each
  driver, and the directory index. `lint` and `doc` make the same fifteen runs, because a warning and
  a broken link are properties of a feature set too; the macOS job also lints and documents the
  Seatbelt host where it compiles.

## Modules

```text
error        one error shape, with a coordinate in the request
message      Message · Content · Part · PartKind · ToolCall · ToolResult
             ToolArguments · ToolName · ToolDefinition
             Citation · CitationLocation · TextRange · TimedSpan · TranscriptMeta
inference    ModelRef · Capabilities · Limits · Lifecycle · Operation · RequestMeasurement
             ModelRequest · GenerateResponse · StreamEvent
             EmbedRequest · EmbedResponse
             Question · Candidate · Verdict · DecisionRequest · DecisionResponse
             ProviderOptions · Options
             Usage · Outcome · Money
             Generator · Embedder · Decider · Stream · Provider
             router/  Router · RouteTarget · RouteCandidate · RouteDecision
                      RoutingPolicy · RouteContext · RoutingClassification
                      Classifier · ClassificationContext · RoutingRequest
                      LuaPolicy · LuaLimits  a policy scripted in Lua, behind router-lua
sandbox      Confine · Enforcement · ExecOptions · SessionExit
             SessionSpec · Resources · Files · NetPolicy · EnvPolicy
             SessionManager · Session
             Backend · Sandbox
             proto/   CapabilityReport · BoundaryRequest · BoundaryAnswer · Credential
                      SessionRequest · SessionAnswer · SessionState · OutputPage · Failure
             serve/   Endpoint · Identity  one sandbox, answered over one connection, for one identity
             host/    Local              a process on this machine, confined by nothing
                      Bwrap              mounts and a network namespace drawn by bubblewrap
                      Seatbelt           a profile drawn by macOS Seatbelt
                      Remote             one boundary on the far side of a connection
tool         Tool · ToolMeta · Registry · Binding
             Progress · ToolProgressSink  Part payload reported during a call, not in a message
             ToolIndex · Lexical
             Capability · CapabilitySlot · CapSet · CapView · Allow · Unsatisfied
             Source · Static · Refresh · SourceStatus
             Listing · SourceFailure
             mcp/     Mcp               an MCP server, reached as a source of tools
skill        Skill · SkillName · SkillMeta · SkillIndex · Sources · Warning
             index/   Directory          a catalogue read from a directory, ranked by BM25
                      Live · Refresh     the same, rebuilt and swapped while it is being read
search       Query · Document · Bm25     a question, a thing to rank, and the ranker
```

`tool::Progress` and `tool::ToolProgressSink` carry progress a tool reports while it runs: the
payload is an existing `Part` delivered synchronously to a sink, and it never enters a message, a
`ToolResult` or a model request.

`SkillIndex` and `ToolIndex` are async seams so a genuinely remote index can await its own I/O; the
core adds no runtime, thread, background task or production `tokio` dependency for them, and each
implementation owns its timeouts and retries. The asynchronous seam does not make local snapshots
asynchronous: `Query`, `Document`, `Bm25`, `Directory::skills` and `Live::snapshot` remain
synchronous, and `Directory`, `Live` and `Lexical` do their local work synchronously in a ready
future. `Sources` awaits its sources in order, preserving first-source precedence, offset/limit paging
and whole-query failure.

`Capabilities` keeps content shapes and tasks apart: `inputs` and `outputs` are `PartKind` lists
naming what a call carries and produces, while `operations` (`Operation`) names the call kinds a
model serves. An audio-input chat model and a transcription model can declare the same `inputs` and
`outputs` and differ only in `Operation`; nothing is inferred from one to the other. An empty
`outputs` list declares no output shape and `embedding_dimensions` declares neither an output kind
nor an operation.

`inference::router` is a per-call selector and dispatcher rather than a loop or a store: it first
validates a generation request's output shape — a non-generation part kind is `Invalid` at `output`,
matching `Provider` — and before any classifier or policy it filters the registered targets into one
eligible set. A target is eligible
only when its provider is registered, its `Lifecycle` is active at dispatch time, its
`Capabilities.inputs` accepts every input part kind (instructions, messages, nested tool-result
content, embedding documents and decision input), a generation request's output kind — text when
`ModelRequest::output` is `None` — is declared in `Capabilities.outputs` with at least one compatible
declared operation, every `Limits` field it declares can be met by the request and its
`RequestMeasurement`, a fixed `Operation::Embed` or `Operation::Decide` is declared and served by its
provider, and a hosted web search option that survives projection to the candidate's provider is
met by `Capabilities::hosted_web_search`. The remaining targets are ranked with
`search::Bm25`. Embedding and decision calls fix their operation and `None` from a policy uses the
exact-then-BM25 default over eligible targets; a generation call does not invent an operation, so
its policy must return a `RouteDecision` naming one. Every explicit decision is revalidated against
the same constraints plus the target's declared and the provider's available operation and
operation/output compatibility, with the lifecycle read from the dispatch clock again immediately
before that final check so a target retiring while a classifier or policy runs is refused. An option
belonging to the selected provider for a different operation is refused as `Invalid` rather than
silently projected away; a target's `max_output_tokens` ceiling is installed only on a selected
`Chat` request when the caller left it unset, because image, speech and transcription request shapes
carry no such field. Dispatch goes once through the operation-aware `Provider::generate_for` /
`Provider::generate_stream_for` for the selected operation. A `Generator` declares per-operation
supported operations and accepted option ids, defaults conservatively to `Chat` only, and validates
that its concrete route and options agree with the selected operation; the operation-less
`Provider::generate` / `Provider::generate_stream` remain compatibility wrappers with their old
behavior. It retries nothing; the
caller owns fallbacks. `RouteTarget` and `RouteCandidate` carry the model facts a routing decision
reads — `Capabilities`, `Limits` and `Lifecycle` — while `RouteDecision` names the provider, model and
`Operation`, and `RouteContext` carries the `RoutingRequest` so a policy can choose a generation
operation from the actual request. The classifier and policy are application seams: the classifier
sees the request (`RoutingRequest`) and the eligible ranked candidates, while the policy sees the
request, the eligible candidates and the resulting classification; behind `router-lua`, `LuaPolicy`
runs a script in a sandboxed Lua 5.4 VM
with only the pure standard libraries, no `os`, `io`, `package`, `debug`, file loading, network,
protected calls (`pcall`, `xpcall`) or native string pattern matching, no Rust callbacks or
credentials, and strict validation of the returned table. The Lua context exposes a safe request
summary — request kind, requested output, unique input `PartKind`s, option ids, `max_output_tokens`
and measurement values — rather than message contents or option values. A Lua decision carries
`operation` spelled by its wire name; `nil` falls back to the default only for a fixed `embed` or
`decide` operation, and a generation decision without an operation fails closed. Measurement values
that fit in a Lua integer stay numbers; larger `u64` values are exact base-10 strings. Its instruction
budget counts Lua bytecode only: native library calls run in C and are bounded by the memory ceiling
and their inputs rather than by the hook, so a script is trusted configuration and the limits are
kept conservative.

After a routed call the response must still agree with the target whose constraints selected it:
`GenerateResponse`, `EmbedResponse` and `DecisionResponse` must name the exact selected `ModelRef`
(a provider alias must therefore be registered under the canonical reference the provider returns),
a generation answer must be an assistant message whose every returned `PartKind` is declared in
`Capabilities.outputs`, and reported usage must stay within the target's declared
`Limits.max_input_tokens` and `Limits.max_output_tokens`. Output-side accounting adds reported
reasoning tokens to `output_tokens` when accounting is `Additional` — and conservatively when it is
`Unknown` — with overflow `Unusable`. A response-side violation is `Unusable` at
the response coordinate. A routed stream delegates `next` and `close` to the provider stream and
applies those checks in `result` after the assembled answer. Direct `Provider` calls do not gain the
router's eligibility, model-catalog or response checks; they keep their own request and response
boundary.

Provider options travel beside a request as typed `ProviderOptions` values keyed by
`ProviderOptions::ID`, so one request can carry the options of several candidate providers at once
(`openai/responses` beside `anthropic/messages`, say). The router checks every option name against
the eligible candidates only and refuses a name no eligible candidate accepts as `Invalid` at
`options.<id>` before dispatch, so a typo is never silently discarded and an ineligible target cannot
make an unknown option appear accepted. After selecting the target it projects the request's options
to the subset that provider accepts for that call kind, leaving the other candidates' entries on the
caller's original request for an application-owned fallback. For generation, an option must be
accepted for a compatible operation the eligible target declares, and an option the selected
provider accepts only for another operation is refused rather than projected away. A provider with
no matching options still runs with an empty set and applies its own defaults, while a driver that
requires an option to choose a route still refuses the call by its own contract.
`Provider::accepted_options` exposes the names a provider declares for one operation, while
`Options::retain_accepted` and `Provider::project_options` perform the same
projection for a caller that tries providers directly. Direct `Provider` calls stay strict: an
option the driver does not declare is still `Invalid` at `options.<id>`.
`ProviderOptions::requires_hosted_web_search` answers whether an option set asks for the provider's
hosted web search, and `Options::requires_hosted_web_search` holds under any-set semantics. The
router evaluates it on the options projected to each candidate's provider for the call kind, so a
hosted-search option carried for one provider does not filter an unrelated fallback; options never
select an operation.

Implementations sit in the capability they serve, and each one names only the routes it actually
answers. `Auth`, `config`, `frames`, `model` and `transport` sit above the vendor
line: a header name belongs to the credential rather than to the host that receives it, while the
configuration shape, stream loop, model-reference rule, URL joining and HTTP rules do not change with
the vendor.
`config` is generic over the vendor's `extra` type rather than a union of every vendor's fields, so
no driver carries a knob its host cannot use. A model id may contain a slash, so `model` builds a
reference from its vendor label and name separately rather than parsing the two halves back out of a
formatted string. `transport` owns URL joining, the client, its per-call deadline, response-header
reading and transport-failure mapping so a second driver cannot drift from the first:

```text
skill/index/         directory         a catalogue built by walking a directory
inference/driver/    Auth              a credential shape: a bearer token, or a named header
                     config            one configuration shape, with vendor-only fields in `extra`
                     frames            one frame source and stream loop for every vendor
                     model             one model-reference and vendor-check rule for every vendor
                     transport         one URL-joining, HTTP client, deadline, response-header and failure rule
                     openai            text (whole or streamed), images, speech, transcription, embeddings, decisions
                     anthropic         one conversation, whole or streamed: prose, tool calls, thinking
                     dashscope         native /api/v1: conversations, images, speech, transcription and embeddings
                     minimax           media only: H3 images and T2A speech, whole or streamed
sandbox/proto/       mod               the protocol version and the header both halves carry
                     capability        what an endpoint can enforce, as the endpoint reports it
                     credential        how a client on the same machine proves it may use an endpoint
                     boundary          a boundary request, and the id it is answered with
                     session           a session request, its answer and its state
                     output            one page: chunks, the cursor past them, and what was lost
                     failure           the one error, with a kind the wire spells
sandbox/serve/       route             the routes, their statuses, the endpoint's refusals, and who owns a boundary
                     state             the boundaries and the sessions one endpoint holds open
                     identity          who a connection serves, as the application that accepted it knows
sandbox/host/        supervisor        one process per session: its pipes, its log by cursor, its exit, its lifecycle
                      managed           the manager whose lifetime is also its egress transport's
                     proxy             the host-side egress proxy behind AllowList and Proxy: policy, request parsing, relay
                     local             the host that applies no confinement, so the argv is the spec's own
                     bwrap             the host that turns a confine into bwrap mounts, a namespace and an argv wrapper
                      proxy            the proxy's Unix transport: the socket a socat bridge forwards to
                      profile          the mounts, namespaces and argv a bwrap session runs with
                     seatbelt          the host that turns a confine into a Seatbelt profile and a sandbox-exec argv
                      loopback         the proxy's loopback transport, reachable only with the token the boundary drew
                      profile          the policy a seatbelt session runs under, and the argv that applies it
                     remote            the client half of the protocol: one boundary on the far side of a connection
                      wire             every request the client makes, and the one failure mapping
                      manager          the sessions started through one boundary
                      session          one session on the far side, driven by requests
tool/mcp/            transport         where a server is, and the one connection this source keeps to it
                     content           a call result, mapped block by block or refused
                     error             a protocol failure, in this crate's vocabulary
```

The supervisor is the half of a host that does not depend on a confinement: it starts the process,
keeps its output by cursor, reaps its exit and owns the lifecycle. A host says what it can enforce
and how its confinement goes in front of the argv, and nothing else — `local` answers both with
nothing, while `bwrap` answers with mounts, namespace flags and, for the two proxy modes, a wrapper
that starts `socat` before the session's own command. Underneath, a session is tasks on a tokio
runtime: two drain the pipes into the log, one owns the child for the session's life, and a parked
read is woken by a chunk rather than by a clock. That runtime is why each host is behind its own
feature and not in every build.

Twelve implementations ship today: the directory index, four vendor drivers, four sandbox hosts, one
tool source, the endpoint half of the remote pair and the Lua routing policy `router-lua` adds.
`openai`, `anthropic`, `dashscope` and
`minimax` are one vendor each, and each directory grows one route at a time; the routes a driver does not carry are
absent from its option types, not stubbed behind them. `local` starts a
real process, passes it an allow-listed environment, reads its two streams by cursor, writes to its
input and kills it; it refuses a pty, a file boundary, a network posture and a resource ceiling,
because it can keep none of them. `bwrap` starts the same process inside an empty root, turns each
read root into a read-only mount and each write root into a writable one, unshares a network
namespace, and enforces `AllowList` and `Proxy` through a host-side proxy reached over a Unix socket;
it needs the external `bwrap` binary, and those two modes additionally need `socat` and a shell inside
the boundary. `seatbelt` hands the same process to `sandbox-exec` under a profile generated from the
confine, and reaches the same host-side proxy over a loopback port the profile allows and a token the
boundary draws, because macOS has no `socat` bridge to a Unix socket. It is compiled only for macOS.
`dashscope` speaks the vendor's own `/api/v1` surface and nothing else: every conversation — prose, a
picture, an audio clip, a video or a file — posts to
`POST /services/aigc/multimodal-generation/generation`, whole or streamed. Images and Qwen-TTS reuse
that resource with their own body shapes; Qwen-Audio-TTS uses
`POST /services/audio/tts/SpeechSynthesizer`; short-audio transcription reuses the conversation
resource; and text and multimodal embeddings use their own two resources. The options a caller typed
select the operation, never a model name, and content the selected operation cannot spell is refused
before anything is spent. Rerank, asynchronous tasks, Filetrans, embedding batches and Realtime are
absent.
`minimax` serves the media half of its vendor and deliberately not the conversation half: H3
text-to-image and image edits over `POST /v1/images/generations` and `POST /v1/images/edits`, and T2A
speech over `POST /v1/t2a_v2`, each whole or streamed. `MiniMax::provider` serves only a `Generator`,
because this host has no media embedding or typed judgment operation in scope. The vendor's
conversations belong to the `anthropic` compatibility driver; video belongs to a task API this crate
does not model, so `PartKind::Video` is `Unsupported` rather than a poll inside `generate`. Voice clone,
Files, voice management, music, rerank, asynchronous tasks and WebSocket sessions are absent, and a
URL an answer returned is never downloaded.
`remote` binds a connection instead of a platform: it reports what the endpoint reports and every
session it starts is a handle that names work on the far side.

All twelve are features, and each sandbox host is one for the same reason the drivers are: it binds
something outside the crate. What it binds is a runtime, so `sandbox-local`, `sandbox-bwrap`,
`sandbox-seatbelt`, `sandbox-remote` and `sandbox-serve` are what buy the tasks — `sandbox-serve`
ships the endpoint rather than a host, and is behind a feature for the same reason: a build that
only calls models should not compile an HTTP server. A build that enables nothing compiles no
implementation and runs no command; a caller who wants one writes its name down.

A directory names what it has rather than what it might: a tree that listed a host nobody had written
would send a reader to enable a feature that does not exist, which is the failure a document about a
tree nobody has always causes.

Dependencies point one way:

```text
error ← message ← inference ← tool
             ↖     ↙  sandbox ←┘
              ↖  search  skill ←┘
```

Nothing except application code depends on `tool`, so everything below it stays
usable without it. A program that only embeds text does not need a registry.

`search` sits below `inference`, `skill` and `tool` and depends on nothing: it ranks text and knows
nothing about what the text describes. `inference::router` borrows a route target's name and
description into a `Document` to rank candidates, `skill` borrows its own name and description into
one to rank a catalogue, and `tool::Lexical` borrows a tool's name and description the same way —
which is why the ranker is a module of its own rather than a private part of `skill/index/`. Sitting
below all three is what lets the ranking be shared without `tool` depending on `skill` and without
the router carrying a second ranker.

What a tool index ranks is the name and the description, and **not** the arguments a tool takes.
Argument names are the most repeated tokens in a tool catalogue — `id`, `limit`, `query`, `name` — so
indexing them widens every document without separating any two of them, while a tool's contract is its
description. It is a choice rather than a property of the text, and the recall it gives up is stated
where the code states it: descriptions written to be found are what a query lands on.

## Where a type goes

### Declarative types in `message`, executable code in `tool`

`ToolDefinition` and `ToolName` live in `message`. A definition is not a message,
but both are input the model reads. Keeping them here also avoids a cycle:
`inference` needs `ToolDefinition`, and a tool may call a model, so naming it from
`tool` would make the two modules depend on each other.

`MediaSource::Inline` serializes its `bytes` as a padded RFC 4648 base64 string rather than a JSON
array of octets: the array costs three or four characters per byte on the wire, and a media payload
is the largest field a message carries. The core encodes and strictly decodes that one field itself,
so the compact form adds no dependency below the drivers.

## Dependencies point downward

`inference` names model calls and does not know who makes them. `sandbox` names
boundaries and does not know what a tool is. `skill` names instructions and does
not know where they are mounted.

A lower module that calls a higher one makes the higher one impossible to replace.

## Not included

**Loop.** How many turns to allow, whether tool calls run in parallel, when to
stop: these are application policy. Building the loop from `ModelRequest`,
`GenerateResponse` and `ToolResult` takes a few dozen lines.

**Storage.** purr-kit keeps nothing. Where the conversation lives is the caller's
decision.

**Sessions and permissions.** There is no tenant, principal, envelope or budget.
An application that needs them builds them.

**A provider client in the core.** `inference` defines the traits, and a driver that
implements one lives in `inference/driver/` behind a feature. What is absent is a
client that arrives whether or not a caller asked for it, because then every build
would carry a vendor's interface and every audit would include it. Four drivers exist —
`openai`: a text turn over `POST /responses`, whole or streamed; an image over
`POST /images/generations` and `/images/edits`; speech and a transcript over
`POST /audio/speech` and `/audio/transcriptions`; a batch of documents into vectors over
`POST /embeddings`; and a batch of typed questions into verdicts over `POST /decisions`. And
`anthropic`: one conversation over `POST /v1/messages`, whole or streamed, with tool calls and the
thinking a replay needs — one route, because that is the one this wire is a conversation at. And
`dashscope`: one vendor's native `/api/v1` surface for conversations (prose or media, whole or
streamed), synchronous images, Qwen-TTS and Qwen-Audio-TTS, short-audio transcription, and text or
multimodal embeddings. Its endpoint carries the region and optional workspace, because those are facts
of the host rather than of a request; its options carry the operation, because a model name is not an
operation. Rerank, asynchronous tasks, Filetrans and Realtime are not part of it. And `minimax`: H3
images and T2A speech only — the media operations its vendor serves as one call — with the
conversation half left to `anthropic`, and video left out because it is a task rather than a unary
generation. Its two endpoints are the two account regions, with a complete custom prefix as the escape
hatch for a gateway or a region-specific TTS host.

**A `utils` module.** No such module exists. There is no rule for what would
belong in it, so nothing could be kept out. Small helpers stay with the type they
serve.

## Content shapes and task kinds, and the check at the door

`PartKind` names content shapes: the parts a message carries, the `Capabilities::inputs` and
`Capabilities::outputs` a model declares, and `ModelRequest::output` for a generation call. The four
generation shapes — text, image, audio and video — are what a request may ask for. The other kinds —
file, data, tool call, tool result and reasoning — are parts a message can carry, not output shapes a
`ModelRequest::output` can ask for. `PartKind::ToolCall` still appears in `Capabilities::outputs` as
the declaration-only tool-calling capability: it describes content an assistant turn can carry, not a
shape a request can demand.

`Operation` names the task a model serves: a conversation turn, transcription, speech, image
generation, video generation, embeddings or a typed decision. It is declared only in `Capabilities::operations`; no
operation is inferred from `inputs`, `outputs` or `embedding_dimensions`, and an audio-input chat
model and a transcription model can declare the same content shapes and differ only by `Operation`.

Because `ModelRequest::output` is a `PartKind`, it can name a kind that is not a generation shape, so
`Provider` refuses every kind other than text, image, audio or video before dispatch (`None` still
means text). The check lives in `Provider` and not in each driver for the reason it lives in `sandbox`
rather than in each backend: a driver that forgot to ask is indistinguishable from one that asked and
passed.

`Provider` carries optional generator, embedder and decider capabilities, and at least one is named
by a constructor: `Provider::new` takes a generator, while `Provider::from_embedder` and
`Provider::from_decider` build a provider with no generation operation (`Provider::generator()`
returns `Option<&dyn Generator>`). A valid generation request on a provider without one — through
any generation door, operation-less or operation-aware, whole or streamed — fails as `Unsupported`
at `operation` after the existing conversation and output-shape validation (which still fails as
`Invalid` first), while `embed` and `decide` need no placeholder generator and a router target can
point at a pure embedder or decider.

The model a call names is an argument of the call, not a field of the request: `Provider::generate`,
`generate_stream`, `embed` and `decide` — and the traits behind them — take a `&ModelRef` beside the
request. One conversation can then be sent to a second model without rewriting the request, and a
driver checks the vendor of the argument it was handed rather than reading a field back out of the
request. There is no configured default model: a call names its model.

`RequestMeasurement` rides on `ModelRequest`, `EmbedRequest` and `DecisionRequest`: drivers ignore it,
and a router reads it only when a target declares the corresponding `Limits` field. Its values are
caller assertions, not crate measurements: the crate neither counts tokens nor resolves or downloads
URLs to measure payload bytes, and `max_input_bytes` is the caller's largest single binary input
after resolving URLs rather than a total. `None` is unmeasured, never zero.

`Details` splits one call's account by content kind using the same `PartKind` the
messages use. It once had a narrower `Modality` enum — the same five variants with no
link between them — and a kind added to one silently went uncounted by the other.

## OpenAI Responses media wire contract

`openai/responses` carries media only in shapes the official Responses wire names; nothing below is
inferred from another vendor. Sources checked: the
[Responses create API reference](https://developers.openai.com/api/reference/resources/responses/methods/create),
the [images guide](https://developers.openai.com/api/docs/guides/images-vision), the
[file inputs guide](https://developers.openai.com/api/docs/guides/file-inputs), the
[OpenAPI specification](https://raw.githubusercontent.com/openai/openai-openapi/master/openapi.yaml),
and the official SDK types under
[`src/openai/types/responses`](https://github.com/openai/openai-python/tree/main/src/openai/types/responses).

A user message carries an image by URL or as inline bytes in a data URL; both use `image_url`:

```json
{
  "role": "user",
  "content": [
    { "type": "input_image", "image_url": "https://example.com/a.png", "detail": "auto" },
    { "type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "auto" }
  ]
}
```

`image_url` is `format: uri`; inline bytes are a `data:<media-type>;base64,<base64>` URL, not a
separate bare-base64 field. `type` is always `input_image`. The message schema marks `detail`
required with default `auto` (`low`, `high`, `auto`, `original`); the Python and curl guide
examples omit it, and the SDK replay validator allows omitted or null `detail` only for `user`.
`file_id` is an optional alternative source, but `MediaSource` has no `file_id`, so the driver
never sends one. `prompt_cache_breakpoint` is optional and not modeled.

A user message carries a file by URL with `file_url`, or inline with `file_data` as a data URL:

```json
{
  "role": "user",
  "content": [
    { "type": "input_file", "file_url": "https://example.com/a.pdf" },
    { "type": "input_file", "filename": "a.pdf", "file_data": "data:application/pdf;base64,AA==" }
  ]
}
```

`file_data` is a `data:<media-type>;base64,<base64>` data URL, as every inline example in the file
inputs guide writes it. The schema marks `filename` optional (only `type` is required); inline
examples include it, while `file_url` and `file_id` examples omit it. `filename` comes only from
`Part::File.name`: the driver must not invent one from `media_type`. `file_id` is not represented by
`MediaSource` and is never guessed. `detail` is optional (`auto`, `low`, `high`, default `auto`).

A `function_call_output.output` is either a plain string or an array of content blocks:

```json
{
  "type": "function_call_output",
  "call_id": "call_1",
  "output": "plain text"
}
```

```json
{
  "type": "function_call_output",
  "call_id": "call_1",
  "output": [
    { "type": "input_text", "text": "see screenshot" },
    { "type": "input_image", "image_url": "https://example.com/a.png", "detail": "original" },
    { "type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "original" }
  ]
}
```

The `POST /responses` input item schema allows `input_text`, `input_image` and `input_file` blocks
in this array; the official SDK type union also names `input_audio`
(`ResponseFunctionCallOutputItemParam`), which this contract does not map and which stays an
explicit `Unsupported` shape. Inside the output array, `input_image` has the same `image_url` field
with the same URL or base64 data URL spelling; its `detail` is optional/nullable
(`low`, `high`, `auto`, `original`) and `image_url` carries `maxLength: 20971520`. `input_file`
uses the same field names; its schema describes `file_data` as base64-encoded data.

`include: ["message.input_image.image_url"]` is response-side output data, not a request-side image
field: the API reference says "Include image urls from the input message" and lists it under
additional output data to include in the model response. It does not change `input_image`, does not
trigger a URL download, and is not auto-added. Once a request actually emits an `input_image`, an
offline body assertion must prove the include is not dangling: assert the body carries the
`input_image` block and that a caller-set `Include::MessageInputImageImageUrl` appears as exactly
`"message.input_image.image_url"` in `include`, with the image block unchanged whether the option
is present or absent.

The message schema does not restrict these blocks by role: `EasyInputMessage` allows `user`,
`assistant`, `system` and `developer`, and the API reference describes its content list as "Text,
image, or file input"; the guide examples are all `user`. The SDK replay validator treats omitted or
null `detail` and null `file_data`/`file_url`/`filename` as `user`-only, so non-user media blocks
would need those fields absent or non-null.

Even though the schema allows some assistant input media blocks, this driver chooses an explicit
application-layer contract: when a response carries an `Image`, `Audio`, `Video` or `File` part in
an assistant message and the caller wants the model to see that media again, the application must
construct a new `Role::User` message carrying the needed `Part`. The driver never reclassifies
assistant media as user content and never flattens it into descriptive text. Native assistant
media replay is not implemented in this milestone; an assistant media part remains an explicit
`Unsupported` error at its exact `messages[index].content[part]` coordinate.

`Reasoning` replay is a separate vendor-native exception: a part is replayed only when its `source`
is absent or names this vendor and both `id` and `signature` are present; otherwise it is dropped
with a `reasoning_not_replayable` warning. A tool returning an image travels in a `Role::Tool`
message as a `ToolResult` whose `function_call_output` is the block array above; that is not
assistant media replay either. URLs are never downloaded, and any part or wire shape not covered
by these verified shapes is refused with an explicit `Unsupported` error at its message coordinate
rather than dropped or flattened.

## Citations, transcripts and subtitles

Citations and transcript metadata ride on `Part::Text`, and subtitles ride on `Part::Audio`.
No `Part`, `PartKind` or `StreamEvent` variant is added: `PartKind` stays at nine variants,
`Part::kind()`, `Capabilities`, the router and the Lua `WireName` spelling are unchanged. The
types live in `message`: `src/message/citation.rs` holds `TextRange`, `Citation` and
`CitationLocation`, and `src/message/transcript.rs` holds `TimedSpan` and `TranscriptMeta`.

### Citations

`Part::Text` gains `citations: Vec<Citation>` (serde `default`, skip when empty) and
`transcript: Option<TranscriptMeta>` (serde `default`, skip `None`). `Citation` carries:

| Field        | Type                | serde                  | Meaning                                                                                                    |
| ------------ | ------------------- | ---------------------- | ---------------------------------------------------------------------------------------------------------- |
| `span`       | `Option<TextRange>` | `default`, skip `None` | Citation range inside the answer text; only OpenAI Responses `url_citation` provides it, `None` otherwise. |
| `cited_text` | `Option<String>`    | `default`, skip `None` | Quoted source text; Anthropic requires it, OpenAI does not provide it.                                     |
| `location`   | `CitationLocation`  | required               | Location inside the source, separate from the answer-side `span`.                                          |
| `source`     | `Option<String>`    | `default`, skip `None` | Vendor tag for replay; `None` is vendor-neutral.                                                           |

`TextRange { start: u64, end: u64 }` has required fields with no `default` and no skip: offsets
are 0-based, `start` inclusive and `end` exclusive. For OpenAI Responses they count Unicode code
points; indices from other providers stay raw `u64` without code-unit conversion or slicing
assumptions. `TextRange { start: 0, end: 0 }` is a valid empty range and is not `None`.
`CitationLocation` is tagged `at` with `snake_case` variant names:

| Variant         | Fields                                                                                                                               | Meaning                                                                                                                                                                                                                                                  |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Url`           | `url: String`, `title: Option<String>`, `encrypted_index: Option<String>`                                                            | Web URL source (OpenAI `url_citation`, Anthropic `web_search_result_location`, or a DashScope search result carrying only `url`/`title`); `url` is non-empty; `encrypted_index` is Anthropic's opaque replay handle and `None` for OpenAI and DashScope. |
| `DocumentChars` | `document_index: u64`, `document_title: Option<String>`, `file_id: Option<String>`, `start_char_index: u64`, `end_char_index: u64`   | Anthropic `char_location`: 0-based document index; character offsets are 0-based, `start` inclusive and `end` exclusive; Anthropic does not specify their encoding, so values stay raw `u64` and are never sliced.                                       |
| `DocumentPages` | `document_index: u64`, `document_title: Option<String>`, `file_id: Option<String>`, `start_page_number: u64`, `end_page_number: u64` | Anthropic `page_location`: 0-based document index; pages are 1-based and `end` is exclusive.                                                                                                                                                             |
| `Unknown`       | `wire_type: Option<String>`, `raw: serde_json::Value`                                                                                | Any unrecognized provider citation object, one whose `type` is missing or not a string, or a DashScope search result with fields `Url` cannot hold, preserved whole rather than dropped.                                                                 |

Optional fields in those variants use serde `default` and skip `None`; required fields do not.
`Unknown.wire_type` is the wire `type` string when it is a string and `None` otherwise, while
`raw` always keeps the whole object. `Unknown` is a provider-object fallback, not a catch-all for
purr's own serde shape: a future `at` tag still fails to deserialize.

Parsing validates rather than clamps. OpenAI `url_citation` needs a non-empty `url`,
non-negative `start_index`/`end_index` and `start <= end <= text.chars().count()`, and otherwise
fails as `Unusable` at the annotation field; a missing or `null` `title` is `None`. Anthropic
`char_location` needs `cited_text` and `start_char_index <= end_char_index`; `page_location`
needs `cited_text`, `start_page_number >= 1` and `end_page_number > start_page_number`;
`web_search_result_location` needs `cited_text`, a non-empty `url` and `encrypted_index`. An
unrecognized or untyped object becomes `Unknown { wire_type, raw }` with `span: None`,
`cited_text: None` and `source: Some(vendor)`. A `Url` citation stores the URL; nothing
downloads it. Chat Completions is out of scope, and its index units are not inferred from
Responses.

DashScope returns search sources under `output.search_info.search_results`. Each entry must be an
object with a non-empty `url` string and an optional string `title`; `search_info` must be an object
and `search_results` an array, and malformed shapes fail as `Unusable` at their `output.search_info`
coordinates. An entry carrying only `url` and `title` becomes `CitationLocation::Url`; one carrying
any other field (the documented `index`, `icon`, `site_name` or an unknown key) is preserved whole
as `CitationLocation::Unknown { wire_type, raw }`, so no field is dropped and the numeric `index` is
never put into `encrypted_index`. `span` is `None`, `cited_text` is `None` because the verified
wire shape names no quoted text, and `source` is the configured vendor. Markers such as `[1]` or
`[ref_1]` stay verbatim in `Part::Text.text`. Sources are turn-level: they attach to the only
`Text` part when the turn has exactly one, and otherwise become a separate `text: ""` `Text` part
with `transcript: None`, rather than choosing prose or fabricating a span. Streaming `result()`
applies the same rule at its terminal frame without a new `StreamEvent`. `enable_source` asks the
host for these results; `enable_citation` and `citation_format` only choose the prose marker
spelling and do not decide whether the raw sources are kept.

### Transcripts, subtitles and extra wire fields

`TranscriptMeta` carries `language: Option<String>`, `emotion: Option<String>`,
`segments: Option<Vec<TimedSpan>>`, `words: Option<Vec<TimedSpan>>`,
`additional_annotations: Vec<serde_json::Value>` (serde `default`, skip when empty) and
`additional_fields: BTreeMap<String, serde_json::Value>` (serde `default`, skip when empty).
`TimedSpan` carries `text: String`, `start_millis: Option<f64>`, `end_millis: Option<f64>`,
`text_start: Option<u64>`, `text_end: Option<u64>`, `words: Option<Vec<TimedSpan>>` and
`additional_fields: BTreeMap<String, serde_json::Value>`; every `Option` and map field has serde
`default` and skips `None` or an empty map. Units and absence rules:

- `start_millis` and `end_millis` are milliseconds. MiniMax reports milliseconds as-is; OpenAI
  verbose transcription reports seconds, mapped as `seconds * 1000.0` without rounding. `None`
  (not reported) is not `Some(0.0)`.
- `text_start` and `text_end` are character offsets supplied by MiniMax: `text_start` inclusive,
  `text_end` exclusive. An intermediate streaming entry may carry only `text_start`; it keeps
  `Some(start)` with `text_end: None` rather than dropping the start. Like `DocumentChars`, the
  encoding is not specified, so values stay raw `u64` without slicing.
- `segments`, `words` and `Part::Audio.subtitles` are `Option<Vec<TimedSpan>>`: `None` means not
  reported, `Some(vec![])` means an explicit empty list, and the two differ in serde and
  structure. `Part::Audio.subtitles` is `None` when no inline subtitles were returned — including
  a `subtitle_file` URL-only answer — and `Some(vec![])` only for an explicit empty list; it is
  serde `default` plus skip `None`. A streaming `Chunk.template` still carries `subtitles: None`;
  final subtitles appear only on the final `Part::Audio`, with no realtime subtitle
  `StreamEvent`.
- `language` and `emotion` keep `Some("")` when the wire explicitly sends an empty string, and
  are `None` only when unreported.

`additional_fields` and `additional_annotations` record different facts. `additional_fields` is
an unmodeled key-value set on that span or transcript object itself, keyed by the original wire
key in a sorted `BTreeMap` — OpenAI `task`/`duration` on the transcript, and
`id`/`seek`/`tokens`/`temperature`/`avg_logprob`/`compression_ratio`/`no_speech_prob` on segments
or words. `additional_annotations` is the ordered, heterogeneous list of provider annotation
objects that were not modeled (DashScope annotations other than `audio_info`), kept in arrival
order with duplicates. Neither substitutes for the other and neither duplicates the other.
Drivers write only keys not consumed by typed fields: an OpenAI segment never repeats
`text`/`start`/`end`, a word never repeats `word`/`start`/`end`, a transcript never repeats
`text`/`language`/`segments`/`words`/`usage`, and a DashScope `audio_info` annotation is consumed
into `language`/`emotion` and never also placed in `additional_annotations`, even when a
higher-priority source already supplied those typed fields. A known key in a caller-built map is
not an error: typed fields stay authoritative and the map round-trips verbatim. Message types add
no custom validation or `deny_unknown_fields`. DashScope transcription metadata lives on
`Part::Text.transcript` without a `Part::Data` sidecar; MiniMax `extra_info` remains in
`Part::Data` and does not duplicate `subtitles`.

Old JSON stays readable: `{"kind":"text","text":"hi"}` and an old `Part::Audio` deserialize
with default new fields, and skipped defaults re-serialize to the old shape.
`Some(TranscriptMeta::default())` serializes as `"transcript":{}` and is not normalized to
`None`. `Content::text` constructs the defaults, and `Content::as_text()` still joins only
`Part::Text.text`, so citations, transcript metadata and subtitles never enter the prose. No
custom `PartialEq` is needed: the derived one agrees with serde because `None`, `Some(empty)` and
`Some(default)` remain distinct.

### Citation replay

OpenAI Responses `input_text` has no `annotations` field, so a `Part::Text` with non-empty
`citations` sends prose only and produces one
`Warning { field: Field::Messages, code: "citations_not_replayable", .. }` per part — even when
`source` names `openai`, across assistant history, user and system input, instructions and
tool-result prose. Empty citations produce no warning, and the request is not blocked.
`transcript` and `subtitles` are response-side metadata and are never sent upstream, without a
warning. Assistant media replay still follows the user-resent contract above.

Anthropic replays `Part::Text.citations` on the text block's `citations`; `transcript` and `span`
are not sent and produce no warning. Citations are filtered first by `source`: `None` or the
current driver's vendor is replayable, while a citation from another vendor is skipped and
reported as `citations_not_replayable`. `DocumentChars` maps to `char_location` and
`DocumentPages` to `page_location` when `cited_text: Some` is present; `Url` with
`encrypted_index: Some` and `cited_text: Some` maps to `web_search_result_location`; a citation
missing a required replay field is skipped and counted rather than fabricated, and one warning
per `Part::Text` carries the skipped count. An `Unknown` whose source passes the filter replays
its `raw` object verbatim. `encrypted_index` round-trips only the citation field: full hosted web
search replay also needs `web_search_tool_result.encrypted_content` server blocks and hosted-tool
request options, which the driver still refuses or does not implement, so this is not hosted web
search support.

Anthropic response `text` block citations map into `Part::Text.citations` (the old
`citations_dropped` warning is removed), and streamed `citations_delta` objects accumulate into
the final `GenerateResponse` without adding a `StreamEvent`.

DashScope message content is a string with no citations field, so any `Part::Text` with non-empty
`citations` sends prose only and produces one
`Warning { field: Field::Messages, code: "citations_not_replayable", .. }` per part, with the
coordinate and citation count. That covers instructions, system and user content, assistant prose
and tool-result prose; the paragraph joining prose and `Data` is unchanged. Empty citations warn
nothing, and `transcript` is not sent upstream without a warning. Request warnings precede response
warnings.

## Streamed answers

A streaming generation emits `StreamEvent` values on one part index space: `Text`, `Reasoning`,
`ToolCall`, `Part` and `Chunk` each address a content part by its zero-based position, and `PartEnd`
closes a part after its last content event and before `End`. Exactly one `PartEnd` is emitted for
every part that was actually streamed, including a part with no content event of its own (a whole
part or a redacted block); a driver closing several delta-backed parts together at its terminal
frame emits them in ascending index order, while a whole part closes immediately after its `Part`
event. A malformed, failed or truncated stream emits none for a part it could not finish. For a
tool call, `PartEnd` means its arguments were assembled and validated internally, while the full
`ToolArguments` still comes from `Stream::result` rather than from the increments.

## Dependencies

Always present, and three is the whole list:

| Crate         | Why                                                                                                                                                                                                                                       |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `serde`       | Every shape that travels has to be encodable.                                                                                                                                                                                             |
| `serde_json`  | `ToolArguments` keeps the bytes a model sent.                                                                                                                                                                                             |
| `async-trait` | An `async fn` in a trait is not object-safe on the pinned toolchain, and `Provider`, `SkillIndex` and `ToolIndex` hold boxed or dynamic trait values; the alternative is `Pin<Box<dyn Future>>` in every driver and index implementation. |

An implementation that needs a crate adds its own row here, behind a feature, and `dep:` keeps an
implementation that is not enabled out of the dependency graph entirely.

| Feature                                                                                                                                       | Crate            | Why                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| --------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `skill-directory`                                                                                                                             | `yaml_serde`     | `SKILL.md` frontmatter is YAML, and a directory index is the only thing that has to parse it. The core never reads a file, so a caller who does not enable it never carries a YAML parser.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `openai`, `anthropic`, `dashscope`, `minimax`, `mcp`, `sandbox-remote`                                                                        | `reqwest`        | A vendor's HTTP surface, the client under the MCP Streamable HTTP transport, and the client the remote host speaks the sandbox protocol with. Default features are off: the default set selects native-tls, and which TLS stack a binary links is the binary's decision. It is asked for `rustls-no-provider`, so the provider is whoever links one — the next row. `rmcp` names the same crate rather than a second HTTP client, so a build has one of these in it and not two.                                                                                                                                                                                                                                                                                                                         |
| `openai`, `anthropic`, `dashscope`, `minimax`, `mcp`, `sandbox-remote`                                                                        | `rustls`         | The provider, linked here rather than chosen by `reqwest`. `reqwest` 0.13 has no ring feature: its `rustls` feature expands to aws-lc-rs, a C and CMake build that a library would then require of every machine that compiles it. 0.12 gave exactly one provider — ring — and this keeps it: the manifest asks for `rustls-no-provider`, enables ring, and installs it where it builds a client, because `reqwest` reads the installed default rather than deriving one from crate features. The trust store is the platform's, through `rustls-platform-verifier`, so the bundled-root-list rule is untouched.                                                                                                                                                                                         |
| `mcp`                                                                                                                                         | `rmcp`           | The MCP protocol, as a client. A source that speaks a wire needs a decoder for that wire, and a hand-written one is a bug per edge case. Default features are off because `server` is in them: a library that reaches servers compiles no server.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `openai`, `anthropic`, `dashscope`, `minimax`                                                                                                 | `sse-stream`     | Server-sent events are a wire format with edge cases (CRLF, multi-line `data:`, a boundary that spans reads, a leading BOM split across reads), and parsing them by hand is a bug per edge case. 0.2.6 is the release `rmcp` 3.x's `^0.2.4` already resolves to, so the drivers and the MCP source share one parser in a build; 0.3 would be a second copy until `rmcp` 4. Its parser removes a leading BOM natively on the first line only, and its field parsing is strict: unknown fields, lines without `:`, duplicate `event`/`id`/`retry` lines and unparsable `retry` values are errors rather than ignored. Metadata-only blocks carry no data and are skipped as keep-alives. Its default feature set is empty, so this crate only decodes.                                                     |
| `openai`, `anthropic`, `dashscope`, `minimax`                                                                                                 | `futures-util`   | `.next()` over the event stream `sse-stream` produces.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `openai`, `anthropic`, `dashscope`, `minimax`, `mcp`, `sandbox-remote`, `sandbox-serve`                                                       | `base64`         | Inline media travels as a data URL, an answer's bytes arrive base64-encoded, and a sandbox page carries a chunk's bytes the same way — including an MCP block's payload, which has no other encoding on that wire.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-serve`                                                                                          | `hyper`          | The HTTP/1.1 side of the egress proxy, and of the sandbox endpoint that answers the remote host. Reading a request, framing a body and relaying a `CONNECT` are a bug per edge case written by hand, and the decisions that keep the boundary — a token before a rule, a rule before an allow list, an allow list before a dial — are this crate's own either way. `http1` with the `client` and `server` it needs and nothing else: a sandbox is not spoken to over HTTP/2, and the default set carries machinery no host here runs. Behind `dep:`, so a build with no proxy carries no HTTP stack.                                                                                                                                                                                                     |
| `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-serve`                                                                                          | `hyper-util`     | `TokioIo`, the adapter between hyper's IO traits and tokio's, which is what lets one proxy speak to the `UnixStream` a `bwrap` bridge forwards from and the `TcpStream` a `seatbelt` loopback or an upstream proxy is. `tokio` is the only part asked for; the client and server helpers `hyper-util` also carries are the ones this crate does not use.                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-serve`                                                                                          | `http-body-util` | The body adapters: `Limited` bounds the request body before anything is dialled, and `Full` is the page this proxy writes itself.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `openai`, `anthropic`, `dashscope`, `minimax`, `sandbox-local`, `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-remote`, `sandbox-serve`, `mcp` | `tokio`          | For a driver, the `time` module: a stream that says nothing is a timeout, and hand-rolling that clock is a wheel the ecosystem already has. For the remote client, `time` is the backoff `wait` polls with. For the host: `process` and `io-util` for the pipes, `rt` for the tasks that drain them, `sync` for the wakeup a parked read waits on, `macros` for racing the child's exit against a kill, and `net` for the egress proxy that makes `AllowList` and `Proxy` real, over a Unix socket for `bwrap` and a loopback port for `seatbelt`. For the MCP source, `process` starts a server and `sync` is the lock its connection state sits behind. Cargo unifies features, so a build that enables only `openai` compiles the process machinery too — the cost of one crate serving ten features. |
| `router-lua`                                                                                                                                  | `mlua`           | The Lua 5.4 VM behind `LuaPolicy`. `vendored` builds the bundled Lua so no system Lua is required, `lua54` fixes the language, and `send` makes the VM and its handles `Send + Sync` so a `Router` can be shared across threads. Default features are off so no async or serde bridge arrives with it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `tracing`                                                                                                                                     | `tracing`        | The events this crate emits about its own work. Default features are off and `std` is on: the attribute macro and the `log` bridge are things a library does not need, and a subscriber is the application's. `dep:` keeps it out of a build that did not ask, so the core stays three crates.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |

`tests/core_dependencies.rs` keeps both halves honest: the required list is exactly the three above,
and every optional dependency must be named by a feature as `dep:`, so none can sit in the manifest
unreachable.

`tokio` is also a development dependency for `#[tokio::test]`, and `async-trait` is repeated for
integration tests that implement the crate's async traits. Two more exist for one test:
`tests/remote_tls.rs` needs a handshake it can observe rather than a client it can build, so it
terminates TLS on its own listener and mints the certificate that listener presents. `rmcp` and
`axum` serve the MCP tests' loopback endpoint.

| Crate (dev)    | Why                                                                                                                                                                                                                   |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `async-trait`  | Integration tests are separate crates and see only `[dev-dependencies]`; implementing `Source` by hand would test the desugaring rather than the seam.                                                                |
| `tokio`        | `#[tokio::test]`, the async tests' runtime, and the examples' listener that accepts on a multi-thread runtime and stops on `SIGTERM`.                                                                                 |
| `tokio-rustls` | The server half of `tests/remote_tls.rs`. Default features are off because that set links aws-lc-rs, and the test only needs the provider `rustls` already names.                                                     |
| `rcgen`        | The certificate that test presents and trusts. A committed fixture would be a key in the tree and an expiry date in the future; minting one per run keeps both out. Neither is a production dependency of this crate. |
| `rmcp`         | The server half of the MCP tests: a `server` build of the same crate the client speaks to, over a duplex pair and over a loopback socket. Nothing that ships gets any of it.                                          |
| `axum`         | What serves the loopback endpoint in those tests. `rmcp`'s own tests use it, and a test dependency an order of magnitude larger than the test is its own kind of accident.                                            |

Anything else arrives with an implementation, is named by a feature, and is compiled only when that
feature is on: there is no implementation in this crate that an always-on core build carries.

One host is a process host, not a sandbox: `local` declares every boundary it cannot keep as `false`,
and `Sandbox::open` — as well as the host's own `Backend::open` — therefore refuses a confinement it
would only pretend to enforce. A host appears
when it can enforce what it claims, on the platform it claims it for; the name `local` says which
platform and says what it does not do. The second host, `bwrap`, claims more because it delegates the
work to bubblewrap: the mounts are read-only or writable as the boundary says, the network namespace
is real, and the two proxy modes run through a host-side proxy this crate owns.

The proxy's HTTP/1.1 side is `hyper`'s rather than this crate's own parser, because what it has to
keep is a policy — the token, then the rules, then the allow list, and a dial only after all three —
and a hand-written parser adds a bug per edge case without saying anything about that policy. `hyper`
reads the request, bounds the head, frames the body and relays the response; `hyper-util`'s `TokioIo`
is what lets the same code speak to the `UnixStream` a `bwrap` boundary forwards from and the loopback
port a `seatbelt` one reaches; `http-body-util` bounds the request body before anything is dialled.
One request per connection is kept on purpose, by turning keep-alive off: bytes pipelined behind the
first request are still never forwarded, and a `CONNECT` still hands the socket over rather than
guessing where its bytes end.

## Errors

One `Error` type with four fields:

- `kind`: what a program branches on, as a closed set so a dashboard can group by it
- `field`: a dotted path into the request, so a caller can find the spot
- `message`: for a human
- `retry_after_millis`: how long to wait before a retry, when the failure names a
  delay. A caller reads a field instead of parsing a number out of `message`.

A failure the model must read is a `ToolResult` with `is_error` set. The text is
the recovery information, and the model reads content rather than status codes.

## Stability

Starting with `0.1.0`, the `0.1.x` line keeps public APIs source-compatible and persisted shapes
readable; candidates before `0.1.0` may break. Breaking changes wait for `0.2.0` and are named in the
changelog; a security fix may still refuse input that should
never have been accepted. The sandbox protocol has its own explicit version and refuses mismatched
peers rather than reinterpreting their data. These are compatibility promises, not a claim that the
crate is frozen: new capabilities and implementations can arrive compatibly in `0.1.x`.

Adding fields to public enum struct variants (`Part::Text` gaining `citations` and `transcript`,
`Part::Audio` gaining `subtitles`) is a Rust source-breaking change that belongs in `0.2.0`.
Constructing a variant or destructuring its fields without `..` stops compiling (`E0027` for
patterns), while `Part::Text { text, .. }`, `Part::Audio { .. }` and exhaustive matches over the
nine `PartKind` variants still compile. Old JSON remains readable because the new fields default
and are skipped when default; a `0.1.0` reader of new JSON has no `deny_unknown_fields`, ignores
the new fields and loses citations, transcript metadata and subtitles if it round-trips them.
