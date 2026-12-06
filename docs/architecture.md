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
openai = ["dep:base64", "dep:eventsource-stream", "dep:futures-util", "dep:reqwest", "dep:rustls", "dep:tokio"]
# A second driver names the same crates: they are what any driver over HTTP needs, not one vendor's.
anthropic = ["dep:base64", "dep:eventsource-stream", "dep:futures-util", "dep:reqwest", "dep:rustls", "dep:tokio"]
mcp = ["dep:base64", "dep:rmcp", "dep:rustls", "dep:tokio", "rmcp/client", "rmcp/reqwest-tls-no-provider", "rmcp/transport-child-process", "rmcp/transport-streamable-http-client-reqwest"]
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

| Directory           | What it binds to                         | Example                                                                                                                                                                                                                     |
| ------------------- | ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `inference/driver/` | a vendor, over a network                 | an HTTP client for one model provider                                                                                                                                                                                       |
| `sandbox/host/`     | a platform, through the operating system | `local`: a process on this machine, confined by nothing; `bwrap`: mounts and a network namespace drawn by bubblewrap; `seatbelt`: a profile drawn by macOS Seatbelt; `remote`: one boundary on the far side of a connection |
| `skill/index/`      | a place instructions are stored          | a directory of `SKILL.md` files                                                                                                                                                                                             |
| `tool/mcp/`         | a protocol, over a pipe or a network     | `Mcp`: a server's tools, as a `Source`                                                                                                                                                                                      |

`tool/` has one such directory and no tools of its own. A tool is the application's own code — that is
what a tool _is_ — so this crate ships the mechanism that runs one; what `tool/mcp/` binds is a
protocol, and what it produces is a source rather than a tool.

Two rules keep the feature set from drifting:

- **Only those four directories may name a crate that arrives behind a feature.** A
  core module that reaches for `reqwest` is a defect, not a temporary shortcut. The
  directory names say _why_ the code there is allowed to: it binds something outside
  the crate. `serde`, `serde_json` and `async-trait` are not exceptions to this — they
  are the three crates the core always has, and the rule is about the rest.
- **The tests run nine times**: with no features, with all of them, and then once for each of
  `sandbox-local`, `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-remote`, `sandbox-serve`, `mcp`
  and `tracing`. A gate that runs only the full set cannot tell whether the core still stands alone;
  the first run is the one that answers the claim above, and the seven single-feature runs answer it
  for a feature no other run compiles by itself — every host, each half of the wire on its own, the
  MCP source, and a macro layer with two shapes. `lint` and `doc` make the same nine runs, because a
  warning and a broken link are properties of a feature set too.

## Modules

```text
error        one error shape, with a coordinate in the request
message      Message · Content · Part · ToolCall · ToolResult · Arguments
             ToolName · ToolDefinition
inference    ModelRef · Capabilities · Limits · Output
             ModelRequest · GenerateResponse · StreamEvent
             EmbedRequest · EmbedResponse
             Question · Candidate · Verdict · DecisionRequest · DecisionResponse
             ProviderOptions · Options
             Usage · Outcome · Money
             Generator · Embedder · Decider · Stream · Provider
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
                     remote            the client half of the protocol: one boundary on the far side of a connection
                      wire             every request the client makes, and the one failure mapping
                      manager          the sessions started through one boundary
                      session          one session on the far side, driven by requests
                      loopback         the proxy's loopback transport, reachable only with the token the boundary drew
                      profile          the policy a seatbelt session runs under, and the argv that applies it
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

Nine implementations ship today: the directory index, two vendor drivers, four sandbox hosts,
one tool source, and the endpoint half of the remote pair. `openai` and `anthropic` are one vendor
each, and each directory grows one route at a time; the routes
a driver does not carry are absent from its option types, not stubbed behind them. `local` starts a
real process, passes it an allow-listed environment, reads its two streams by cursor, writes to its
input and kills it; it refuses a pty, a file boundary, a network posture and a resource ceiling,
because it can keep none of them. `bwrap` starts the same process inside an empty root, turns each
read root into a read-only mount and each write root into a writable one, unshares a network
namespace, and enforces `AllowList` and `Proxy` through a host-side proxy reached over a Unix socket;
it needs the external `bwrap` binary, and those two modes additionally need `socat` and a shell inside
the boundary. `seatbelt` hands the same process to `sandbox-exec` under a profile generated from the
confine, and reaches the same host-side proxy over a loopback port the profile allows and a token the
boundary draws, because macOS has no `socat` bridge to a Unix socket. It is compiled only for macOS.
`remote` binds a connection instead of a platform: it reports what the endpoint reports and every
session it starts is a handle that names work on the far side.

All nine are features, and each sandbox host is one for the same reason the drivers are: it binds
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
             ↖        sandbox ←┘
              ↖       skill  ←┘
                 search ←┘
```

Nothing except application code depends on `tool`, so everything below it stays
usable without it. A program that only embeds text does not need a registry.

`search` sits below all of it and depends on nothing: it ranks text and knows nothing about what the
text describes. `skill` borrows its own name and description into a `Document` and ranks a catalogue
with it, and `tool::Lexical` borrows a tool's name and description the same way — which is why the
ranker is a module of its own rather than a private part of `skill/index/`. Sitting below both is what
lets the ranking be shared without `tool` depending on `skill`.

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
would carry a vendor's interface and every audit would include it. Two drivers exist —
`openai`: a text turn over `POST /responses`, whole or streamed; an image over
`POST /images/generations` and `/images/edits`; speech and a transcript over
`POST /audio/speech` and `/audio/transcriptions`; a batch of documents into vectors over
`POST /embeddings`; and a batch of typed questions into verdicts over `POST /decisions`. And
`anthropic`: one conversation over `POST /v1/messages`, whole or streamed, with tool calls and the
thinking a replay needs — one route, because that is the one this wire is a conversation at.

## One vocabulary, and the check that replaces a type

`Output` names both what a request asks for and what a model declares it can do. The
four shapes — text, image, audio, video — are the first kind. The three operations —
tool calls, embeddings, decisions — are the second: a tool call rides on a shape
rather than replacing it, and the other two have their own request types.

One enum rather than two because the two would need a hand-written table between
them, and a table that no compiler checks is a table that drifts. The cost is that
`ModelRequest::output` can now name an operation, which a generation call cannot
honour, so `Provider` refuses it before dispatch. The check lives in `Provider` and
not in each driver for the reason it lives in `sandbox` rather than in each backend: a
driver that forgot to ask is indistinguishable from one that asked and passed.

`Details` splits one call's account by content kind using the same `PartKind` the
messages use. It once had a narrower `Modality` enum — the same five variants with no
link between them — and a kind added to one silently went uncounted by the other.

## Skills

A skill is a directory whose entry point is `SKILL.md`, as the published Agent Skills specification
defines it. `purr-kit` carries the catalogue entry — `name`, `description`, `directory`, and the optional
`license`, `compatibility` and `metadata` — and computes the two paths a caller needs:
`entry()`, and `resource(relative)` for anything bundled beside the body.

Reading a root is the expensive half of a scan — about eighteen microseconds of syscalls per skill,
against a few hundred bytes of content — and the reads are independent, so above sixty-four skills they
are spread across four threads. Below that the threads cost more than they save, and the answers are
identical either way, including which error is reported first.

The core does not read `SKILL.md` and does not parse it: parsing frontmatter would make the three
dependencies above include a YAML parser, for a file the caller already has. The parsing lives in
`skill/index/`, behind `skill-directory` — the row is in the dependency table. A skill names the two
paths a body and its resources live at, and whatever reads them — a file capability the application
provides, a sandbox's file boundary, an object store — reads them under its own rules. This crate
contributes the paths and the entry that resolves a resource, not the access.

A catalogue is a thing you ask questions of: `SkillIndex::search` takes a `Query` — the text, and how many
to return at most, and how many to skip — and `list` is the same question with neither. The page size is
part of the question rather than a truncation after it, because a store that ranks by similarity cannot
stop early if it learns how many are wanted only after scoring everything.

What the text _is_ stays the storage's business: one store matches a substring, another splits on spaces
and ranks by BM25, a third embeds it and compares vectors. That is why several keywords need no parameter
here — a query is text, and what to do with it is the thing the trait is a seam to.

The directory index ranks, through `search::Bm25`. Okapi BM25 over two fields, with the name weighted
three times the description, because a skill is reached by its name and the description is read
second. A term prefix matches at half weight and only one match per field counts, so an exact hit
outranks a prefix and a document cannot climb by prefixing several indexed terms at once. CJK is
indexed as single characters plus adjacent pairs: those scripts have no spaces, and a pair is the
smallest unit that carries meaning without a segmentation dictionary. A document matching nothing is
absent rather than last, and equal scores keep catalogue order, so the same question twice cannot
reorder a page. Nothing here is a knob; a caller wanting a different ranking wants a different index.

A name that disagrees with its directory is a **warning**, not a failure. The specification says they
match, third-party skills break it often enough that refusing them would refuse skills that work, so the
name from the frontmatter is kept — it is the one a model sees — and `Directory::warnings` reports the
disagreement, in a stable order of its own — sorted by path, which is not the same order the skills
come in, because a warning exists precisely when a name and a directory disagree. A reader that turns it into a failure refuses
working skills; a reader that drops it makes the oddity invisible.

A running application needs its catalogue to follow the filesystem, and the schedule is the caller's:
`Live` answers _how_ to refresh, not _when_. `refresh()` rebuilds outside the lock and swaps the snapshot
in whole, so a search already running never waits for a disk — the next read waits for moving an `Arc`.
It reports the added, changed and removed names, because a prompt that carries the catalogue is a cache
key and "something changed" does not say whether the prompt is now wrong. Warnings come from the new
snapshot rather than accumulating, so a warning about a skill that has since been fixed does not outlive
it. A refresh that fails keeps the previous catalogue serving: an agent whose skills failed to re-read is
degraded, one whose skills vanished because a file was half-written is broken.

What is deliberately absent is the watcher. inotify, FSEvents, a signal, a timer or a check before each
turn are policies of an application, and a library that owned the thread would be owning a runtime. The query goes **into** the storage — a directory walks its files, a database
runs its own `LIKE`, an embedding store compares vectors — because an interface that returned a slice to
be filtered would force every store to hand over everything first, which is what a large catalogue cannot
afford. Which of those rules applies is the storage's decision; the crate does not define one, because a
definition would let two stores answer the same question differently while both claiming to implement the
trait.

Two things follow. A prompt renders the name and description of every skill on every turn, so a caller
asks once and holds the answer: the per-turn path is a slice it already has, not a query. And a query
that cannot be answered is `Err`, not an empty list — a mount that is missing and a catalogue that is
empty are different answers, and an index that swallowed the first would present it as the second.

A deployment keeps instructions in more than one place — one directory shipped with the application,
one beside the project, one the user maintains — so `Sources` reads several in the order given and the
first to offer a name keeps it. Order is the policy: overriding one shipped skill is a matter of
listing a directory first, not of deleting a file, and the entry that won still carries its own
directory, so which copy is active is answerable from the catalogue itself.

An implementation of that seam parses the frontmatter, because it is the only thing that can fill in a
`name` and a `description` from a file. That parsing lives in `skill/index/`, behind a feature, where
the crate may name a YAML parser — the same rule as a driver naming an HTTP client.

## An MCP server is a source

The Model Context Protocol is a wire for asking a server what tools it has and for calling one of them.
That is the shape `Source` already has — a name, and an async listing — so a server arrives here as a
source rather than as a second registry or a second kind of tool: `tool::Mcp` lists a server's tools as
this crate's tools, and calling one is a `tools/call` on the connection that listed it. Both transports
are one feature, `mcp`, because a feature in this crate is a capability and not a wire: `Mcp::child`
starts a server, `Mcp::stream` drives one over a pair of streams the caller opened, and `Mcp::http`
reaches one at a Streamable HTTP endpoint.

**Construction connects to nothing.** `child`, `stream` and `http` record where the server is and
return; the first `list` is what spawns, dials or initialises. This is the rule `Registry::add_source`
already keeps, and it is what lets an application assemble its registry before its runtime exists — the
tests hold that, by building all three outside one. It is also why the source's name is the caller's:
a report names a source before anything has been reached, so a name read out of a handshake would be a
name that does not exist yet.

**A listing reconnects, and a call never retries.** A listing asks for the catalogue again, so it is
the one operation that can afford a handshake; a connection that has been lost is dropped and replaced
there, and nowhere else. A call does not: a tool may have mutated state, so whether to repeat one is
the caller's decision and not a transport's. A tool is bound to the connection that listed it, so a
call through a connection that has since died is `Err` — which a dispatcher turns into a
`ToolResult` with `is_error` — and the next refresh is what puts live tools in front of the model. A
source built from a pair of streams says so instead of pretending: those streams were consumed by the
first connection, and a second one is impossible.

**Content is mapped, or the call is refused.** A result's blocks become `Part`s — text as `Text`, an
inlined image or recording as `Image`/`Audio` with `MediaSource::Inline`, a resource's text as `Text`,
a blob's bytes as a `File`, a link's URI as a `File` by `MediaSource::Url` — and a result's
`structuredContent` is appended as a `Part::Data`, because a server that answered with only that would
otherwise arrive as an empty result. The rule behind the list is coverage rather than taste: a block
this adapter does not map is an error naming it, never a part dropped, because a dropped block reads to
a model as "the tool returned nothing" and "nothing" is an answer the server did not give. A block kind
the protocol has not defined yet fails the result's own decoding before the adapter sees it, so the
refusal a caller reads in that case is `Unusable` rather than `Unsupported`; the adapter's own arm for
an unknown variant is the compiler's price for a `non_exhaustive` enum, and the place a new block kind
lands with an answer.

A tool a source lists declares no capability, and this source does not diverge from that: a capability
is a handle into this process, and a tool answering from another one cannot be given it. The client
answers no prompts, resources, sampling, roots or elicitation either — a client that answered those
would be answering for the application.

`rmcp` is therefore never in the core: it is a protocol client, so it is behind `dep:` and a feature,
with its default feature set left off because that set includes `server`. A build that wants no MCP
client carries no MCP client, which is the same rule as a driver's.

## Dependencies

Always present, and three is the whole list:

| Crate         | Why                                                                                                                                                                     |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `serde`       | Every shape that travels has to be encodable.                                                                                                                           |
| `serde_json`  | `ToolArguments` keeps the bytes a model sent.                                                                                                                           |
| `async-trait` | An `async fn` in a trait is not object-safe on the pinned toolchain, and `Provider` holds a `dyn Generator`; the alternative is `Pin<Box<dyn Future>>` in every driver. |

An implementation that needs a crate adds its own row here, behind a feature, and `dep:` keeps an
implementation that is not enabled out of the dependency graph entirely.

| Feature                                                                                                               | Crate                | Why                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| --------------------------------------------------------------------------------------------------------------------- | -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `skill-directory`                                                                                                     | `yaml_serde`         | `SKILL.md` frontmatter is YAML, and a directory index is the only thing that has to parse it. The core never reads a file, so a caller who does not enable it never carries a YAML parser.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `openai`, `anthropic`, `mcp`, `sandbox-remote`                                                                        | `reqwest`            | A vendor's HTTP surface, the client under the MCP Streamable HTTP transport, and the client the remote host speaks the sandbox protocol with. Default features are off: the default set selects native-tls, and which TLS stack a binary links is the binary's decision. It is asked for `rustls-no-provider`, so the provider is whoever links one — the next row. `rmcp` names the same crate rather than a second HTTP client, so a build has one of these in it and not two.                                                                                                                                                                                                                                                                                                                          |
| `openai`, `anthropic`, `mcp`, `sandbox-remote`                                                                        | `rustls`             | The provider, linked here rather than chosen by `reqwest`. `reqwest` 0.13 has no ring feature: its `rustls` feature expands to aws-lc-rs, a C and CMake build that a library would then require of every machine that compiles it, which is what this crate had on 0.12 and keeps. So the manifest asks for `rustls-no-provider`, enables exactly one provider — ring — and installs it where it builds a client, because `reqwest` reads the installed default rather than deriving one from crate features. The trust store is the platform's, through `rustls-platform-verifier`, so the bundled-root-list rule is untouched.                                                                                                                                                                          |
| `mcp`                                                                                                                 | `rmcp`               | The MCP protocol, as a client. A source that speaks a wire needs a decoder for that wire, and a hand-written one is a bug per edge case. Default features are off because `server` is in them: a library that reaches servers compiles no server.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `openai`, `anthropic`                                                                                                 | `eventsource-stream` | Server-sent events are a wire format with edge cases (CRLF, multi-line `data:`, a boundary that spans reads), and parsing them by hand is a bug per edge case.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `openai`, `anthropic`                                                                                                 | `futures-util`       | `.next()` over the event stream `eventsource-stream` produces.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `openai`, `anthropic`, `mcp`, `sandbox-remote`, `sandbox-serve`                                                       | `base64`             | Inline media travels as a data URL, an answer's bytes arrive base64-encoded, and a sandbox page carries a chunk's bytes the same way — including an MCP block's payload, which has no other encoding on that wire.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-serve`                                                                  | `hyper`              | The HTTP/1.1 side of the egress proxy, and of the sandbox endpoint that answers the remote host. Reading a request, framing a body and relaying a `CONNECT` are a bug per edge case written by hand, and the decisions that keep the boundary — a token before a rule, a rule before an allow list, an allow list before a dial — are this crate's own either way. `http1` with the `client` and `server` it needs and nothing else: a sandbox is not spoken to over HTTP/2, and the default set carries machinery no host here runs. Behind `dep:`, so a build with no proxy carries no HTTP stack.                                                                                                                                                                                                      |
| `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-serve`                                                                  | `hyper-util`         | `TokioIo`, the adapter between hyper's IO traits and tokio's, which is what lets one proxy speak to the `UnixStream` a `bwrap` bridge forwards from and the `TcpStream` a `seatbelt` loopback or an upstream proxy is. `tokio` is the only part asked for; the client and server helpers `hyper-util` also carries are the ones this crate does not use.                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-serve`                                                                  | `http-body-util`     | The body adapters: `Limited` bounds the request body before anything is dialled, and `Full` is the page this proxy writes itself.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `openai`, `anthropic`, `sandbox-local`, `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-remote`, `sandbox-serve`, `mcp` | `tokio`              | For a driver, the `time` module: a stream that says nothing is a timeout, and hand-rolling that clock is a wheel the ecosystem already has. For the remote client, `time` is the backoff `wait` polls with. For the host: `process` and `io-util` for the pipes, `rt` for the tasks that drain them, `sync` for the wakeup a parked read waits on, `macros` for racing the child's exit against a kill, and `net` for the egress proxy that makes `AllowList` and `Proxy` real, over a Unix socket for `bwrap` and a loopback port for `seatbelt`. For the MCP source, `process` starts a server and `sync` is the lock its connection state sits behind. Cargo unifies features, so a build that enables only `openai` compiles the process machinery too — the cost of one crate serving five features. |
| `tracing`                                                                                                             | `tracing`            | The events this crate emits about its own work. Default features are off and `std` is on: the attribute macro and the `log` bridge are things a library does not need, and a subscriber is the application's. `dep:` keeps it out of a build that did not ask, so the core stays three crates.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |

`tests/core_dependencies.rs` keeps both halves honest: the required list is exactly the three above,
and every optional dependency must be named by a feature as `dep:`, so none can sit in the manifest
unreachable.

`tokio` is also a development dependency for `#[tokio::test]`. Two more are development-only, and
exist for one test: `tests/remote_tls.rs` needs a handshake it can observe rather than a client it can
build, so it terminates TLS on its own listener and mints the certificate that listener presents.

| Crate (dev)    | Why                                                                                                                                                                                                                   |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tokio-rustls` | The server half of `tests/remote_tls.rs`. Default features are off because that set links aws-lc-rs, and the test only needs the provider `rustls` already names.                                                     |
| `rcgen`        | The certificate that test presents and trusts. A committed fixture would be a key in the tree and an expiry date in the future; minting one per run keeps both out. Neither is a production dependency of this crate. |

Anything else arrives with an implementation, is named by a feature, and is compiled only when that
feature is on: there is no implementation in this crate that an always-on core build carries.

One host is a process host, not a sandbox: `local` declares every boundary it cannot keep as `false`,
and `Sandbox::open` therefore refuses a confinement it would only pretend to enforce. A host appears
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

**A `utils` module.** No such module exists. There is no rule for what would
belong in it, so nothing could be kept out. Small helpers stay with the type they
serve.

## Telemetry

An event exists for the one thing a return value cannot carry. `Refresh` reports what a refresh
changed, so there is no event for "three tools were added"; `Usage` reports what a call cost, so there
is no event for tokens; `Error::retry_after_millis` reports a host's delay, so there is no event for
it. What is left is the work nothing returns a value for:

- **A duration.** How long a model call, a listing, a tool call or a catalogue read took.
- **What crossed a wire.** The status, the byte count and the frame count of an answer.
- **A decision made before dispatch.** `driver.route`: which endpoint an option set selected, and for
  which model. It decides what a call costs, and no field of the answer names it.
- **Work that succeeded invisibly.** An MCP connection replaced and re-handshaken; output the log
  dropped to stay under its cap; a pump stopped by a reader that gave up on a tail; a session pruned
  from the table.

Three rules outrank convenience, and the fourth section below is how one of them is checked rather
than remembered:

1. **A fact a return value can carry is returned, not logged.** An event that repeats a returned value
   is a second copy of one fact, and the copy drifts.
2. **Nothing private is a field.** No request or response header, no body, no tool argument, no
   `EnvPolicy::inject` value, no `SessionSpec::argv`. A field is one of this crate's own value types,
   an enum, a number, a boolean, a duration or a byte count — and a secret cannot be spelled as one.
   `tests/telemetry.rs` drives the three paths that hold one (a credential in a header, a model's tool
   arguments, a session's environment and argv) and fails if the value appears in any captured event.
3. **There is no `error!`.** A failure a caller must handle is an `Err`; a failure logged instead is
   one nobody reads. `tests/no_error_level.rs` reads `src/` and fails on the call, so the rule is
   mechanical rather than aspirational.

The layer is `src/tracing.rs`: two macros, `event!` and `span!`. With the `tracing` feature on they
forward to `::tracing` — absolute, because the module is named after the crate — and with it off they
expand to nothing, a unit-span value and no clock read. Spans are `info_span!` values created where the
work starts rather than by `#[instrument]`: the attribute macro would put a procedural macro in every
build, and a hand-written span can carry a field the driver already computed.

## Errors

One `Error` type with four fields:

- `kind`: what a program branches on, as a closed set so a dashboard can group by it
- `field`: a dotted path into the request, so a caller can find the spot
- `message`: for a human
- `retry_after_millis`: how long to wait before a retry, when the failure names a
  delay. A caller reads a field instead of parsing a number out of `message`.

A failure the model must read is a `ToolResult` with `is_error` set. The text is
the recovery information, and the model reads content rather than status codes.

## Sandbox

A boundary has four independent dimensions: files, network, environment and
resources. A single ordered ladder cannot express the common case: writes under
`/srv`, no network, and four specific variables.

The seam is a **process session**, not a one-shot call: a backend implements "start,
read by cursor, write, signal, wait", and one-shot execution is what a caller does
to a session.

A mechanism is a factory ([`Backend`]) that opens a **session manager** for one
confinement, because a backend instance is built with its boundary and a call can
therefore not ask for a wider one. A manager owns one boundary and the sessions
inside it, and it is held behind an `Arc` because a handle is shared.
`Session::collect` is the one-shot view: read to the end, wait for the exit, and
close. It is provided rather than written by each backend, because the loop only
uses the session's own methods and there are two ways to get it wrong — a handle
that is never closed, a cursor that is never advanced — which every backend would
otherwise repeat.

A `Session` owns one process: its output cursor, its exit, and the handle that ends
it. The `SessionManager` is the caller's own handle: the caller opens it, holds it,
and closes it when the boundary is done. There is no tool-facing view of a manager
yet — no narrowed handle that offers only "start" — because a narrowed handle is a
capability, and purr-kit does not ship one until the handle it hands out is one that
stays closed. So a tool cannot reach a process at all for now.

A backend serves one confinement at a time and reports what it can enforce.
`Sandbox::open` checks the confinement against that report before it opens
anything, so a boundary the mechanism cannot keep is refused up front rather than
downgraded behind the caller's back: a policy that is quietly ignored looks exactly
like one that is enforced. The check lives in the sandbox rather than in each
backend, because a mechanism that forgot to ask would be indistinguishable from one
that asked and passed.

Four hosts ship, and what each declares is the point of it. The table below has three rows because
the fourth, `remote`, declares nothing of its own: its column is whatever the endpoint it connected
to reported. `sandbox::host::local` starts a real process, sets its working directory and an
allow-listed environment, reads the two output streams by cursor, writes its input and kills it. It reports `env_allow_list`, `signal` and `max_output_bytes` as
`true`, every confinement dimension as `false`, and `tty` as `false`: a pty is a kernel allocation,
not a flag on a pipe, so a session that asks for one is refused instead of being handed a pipe called
a terminal. A file boundary, a network posture and a memory, CPU or disk ceiling are refused where
the confinement is declared, which means a caller can run a command and cannot believe it is
contained.

`sandbox::host::bwrap` is the host that keeps the other boundaries. It turns each read root into a
`--ro-bind` and each write root into a `--bind`, starts a narrowed boundary from an empty root, and
requires `Confine::files.read` to cover the base runtime paths the command needs. The mount list is
built when the boundary is opened, so a read list that misses a base path is refused there rather
than at the first command. An empty read list is the whole host, read-only — `~/.ssh` included — and
an empty write list makes that whole host writable: `Files` says an empty list means all, and a host
that read it as "nothing" would be the silent downgrade the rule above forbids. `DenyAll` is a new
network namespace; `AllowList` and `Proxy` use that namespace too, with a host-side proxy reached
through a Unix socket and a `socat` loopback bridge, so the rules are applied before a dial rather
than claimed by a flag. `Default` leaves networking alone. `bwrap` is an external binary, and the
two proxy modes additionally require `socat` and a shell inside the boundary; `open` probes both and
refuses the mode with `Unsupported` when they are absent, because a boundary that cannot be built is
not run at half strength. The host is compiled only for a Linux target: the namespaces and mounts it
asks for are the kernel's, and a platform without them would carry a host that refuses every session
it was handed.

`sandbox::host::seatbelt` is the macOS host, and it draws its boundary the way the platform does:
`open` generates a profile — `(deny default)`, then one `(allow file-read* (subpath …))` per read root
and one `(allow file-write* (subpath …))` per write root — and hands it to `sandbox-exec -p` in front
of the session's own argv. An empty read list is the whole host read-only and an empty write list makes
it writable, the same reading `bwrap` gives them; a narrowed read list has to cover the base runtime
paths (`/usr`, `/bin`, `/sbin`, `/System`, `/Library`, `/private/etc`) or `open` refuses it, which is
what a profile that cannot start a process would otherwise discover at the first command. `DenyAll`
emits no network rule at all. `Default` emits `(allow network*)`, because a deny-default profile has
to say explicitly that it leaves the network alone — this is the one posture the host grants
wholesale rather than narrows, and a `Default` that also names an allow list or a proxy is refused
at `net`. `AllowList` and `Proxy` emit exactly one — `(remote ip "localhost:PORT")`
— and apply the policy in this crate's proxy, reached over a loopback port with a token drawn per
boundary, rather than in SBPL: a second implementation of `NetPolicy` in the profile language would
answer differently from the one `bwrap` runs, and macOS resolves names through `mDNSResponder`, so a
filter on the sandbox's own resolver would be a rule about a socket rather than a rule about a host.
`sandbox-exec` is deprecated in its 2017 manual page but has no replacement for an ordinary process,
so `open` runs two probes: `(allow default)` must let a read of `/private/etc/hosts` succeed, which
proves the binary starts and the policy language parses, and `(deny default)(allow process-exec)`
must refuse the same read, which proves the profile is enforced. A missing binary, a first run the
tool rejects (its stderr is in the message) and a second run that succeeds are alike `Unsupported`:
a policy that fails to parse must not read as a boundary that runs. No error text is matched, so a
host whose locale spells the refusal differently is not mistaken for one that did not refuse. The
host is compiled
only for macOS, because `sandbox-exec` is the platform's.

| Host       | Files                                                | Network                                                                                           | Environment | Resources                                | Sessions |
| ---------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ----------- | ---------------------------------------- | -------- |
| `local`    | none                                                 | none                                                                                              | allow-list  | output cap                               | signal   |
| `bwrap`    | read-only and writable mounts; no pty, no deadline   | `DenyAll`, `AllowList`, `Proxy`; no `socks5` upstream, no TLS interception                        | allow-list  | output cap; memory, CPU and disk refused | signal   |
| `seatbelt` | read-only and writable subpaths; no pty, no deadline | `Default` (wholesale), `DenyAll`, `AllowList`, `Proxy`; no `socks5` upstream, no TLS interception | allow-list  | output cap; memory, CPU and disk refused | signal   |

`remote` is absent from that table because it declares nothing of its own: its column is whatever the
endpoint answered, and `Sandbox::open` refuses a boundary that answer does not cover.

### The remote pair

`sandbox::host::remote` is the host whose boundary is somewhere else. It is the client half of the
protocol in `sandbox/proto`; `sandbox/serve` is the other half, where an `Endpoint` answers the routes
for one `Sandbox`. The promise is the `Backend`, `SessionManager` and `Session` seam and nothing
beyond it: a boundary opened, sessions started in it, output read by cursor, input written, an exit,
and a close.

What the pair does not promise is a decision rather than an omission, and each absence is named here
because a caller who assumed it is the one it would surprise:

- **A boundary does not outlive the connection that opened it.** It lives in the endpoint's memory,
  so a restart of the server loses it and a client that reconnects has to open another.
- **One identity does not reach another's boundary or sessions.** A boundary records the identity that
  opened it, a session belongs to its boundary's owner, and every route that names either answers
  `403` to another identity before the route's own rules run. `SessionManager::list` still answers
  with an empty list because the protocol has no route that lists sessions — the seam's own word for
  "no reliable source" rather than a claim that none is running. A start that outlives its boundary is
  refused and the process closed, rather than registered under the boundary that replaced it: a close
  removes its entry before awaiting, so an id can change hands while a process is being started, and
  what is compared is the manager that was authorized, not the id.
- **The wire is not a security boundary by itself.** The endpoint compares a bearer token when it is
  given one, and plain HTTP is refused off loopback because a token and a boundary request must not
  cross a network in the clear; TLS, if it is wanted, is the caller's, by handing `Endpoint::serve_as`
  a stream it wrapped itself. A Unix socket's peer credentials are likewise the server half's
  caller's business, because `serve_as` is given bytes and no peer. What the endpoint does keep is
  ownership: a connection serves as the `Identity` its caller named, and another identity's boundary
  is refused with `403` rather than hidden, because hiding it would be a second policy and `401` is
  the gateway's answer to a request that never reached here. A deployed endpoint is authenticated by
  the gateway in front of it; `Credential` is for a client on the same machine.
- **A pty, a deadline and a disk ceiling are still the far host's to refuse.** The protocol carries
  the same `SessionSpec` and `Confine` the in-process hosts take, so a session the endpoint's host
  cannot run is refused there, with the same `kind` a local caller would see.

The capabilities a `Remote` reports are the endpoint's own, fetched once when it connects: the
`Backend` trait asks for them synchronously and `Sandbox::open` asks before `open`, which is why
connecting is async and there is no `Remote::new`. A boundary is opened by POSTing the `Confine` the
caller passed, and the endpoint checks it twice — `can_enforce` before it opens anything, and
`narrows_to` against the boundary for every session it starts — because a check that only the caller
runs is a check an older caller can skip.

Ids are the endpoint's to assign when a request names none, and the caller's when it does; a second
boundary or session with a taken id is a conflict. A write is one request per write, which is what
makes it atomic at the seam: the body either arrived whole or it did not arrive, and nothing a caller
does afterwards can change what was written. Output is the same page the in-process hosts return —
chunks, the cursor past them, `dropped_before`, `tail_lost` and `eof` — and a page larger than one
answer's 64 KiB is refused by the encoder rather than split by the transport, because the reader's
cursor is the only thing that says what it has seen. `wait` polls the session's state with a short
backoff, because the seam has no watch channel to subscribe to over a wire.

The output cap is the one ceiling `local` keeps, because a log is a thing the host owns rather than
a thing the OS must enforce. The room is fixed when the session starts — the narrower of the
boundary's ceiling and the call's request, or a mebibyte by default — and past it the oldest chunk is
dropped, because a command that prints without limit must not decide how much memory the host holds.
The page a caller reads says where the output it can still read begins, so a reader whose cursor fell
behind is told what it missed rather than handed a gap that looks like the whole story; a reader that
keeps up is never told about a gap it does not have. `bwrap` keeps the same log for the same reason.

## Tools

A capability is a name **and** a type. The name is what a tool declares and what a
set is keyed by; the type is the one the application implemented `Capability` for, and
it is half of the declaration rather than something recovered when the value is read.
Both travel in one `CapabilitySlot`, so a tool states the type it reads instead of a
string that has to match one, and an assembly can tell "nothing is provided under that
name" from "that name is provided by another type". The type is what makes the second
answer possible at all: a name alone cannot say which type holds it, and the failure
that costs is a tool refused at call time for a capability the set says it has.
purr-kit ships **none** of these types: which
capabilities exist is the application's decision, because a capability is a handle into
the application's own world, and a crate that listed them would be inventing an
inventory it cannot see. An application adds one by implementing `Capability` for the
trait it defines, and that is the whole of it — the slot comes from that impl, so the
name is written once and a declaration cannot spell it differently.

A slot is a `const`: `Capability::SLOT` is `CapabilitySlot::of::<Self>()`, and
`needs()` answers with a borrowed slice of them, so declaring a capability allocates
nothing and a tool with no needs writes nothing at all. Identity is `TypeId`, compared
exactly, reached through a function that returns it because `TypeId::of` is not a
`const fn` on the toolchain this crate promises.

A tool declares the slots it needs and receives exactly those. The mechanism is the
type rather than a check: the binding handed to a tool is narrowed to the names
that tool declared, so an undeclared capability is absent from its view — an error
that names the gap — instead of a value that happened to be assembled nearby. A name
that is carried by another type is refused at assembly, and the error names both types:
that is a wrong provider rather than a missing one, and a message that called it absent
would send a reader looking for something they had already written.

The set owns and the binding borrows. `CapSet` holds one `Arc` per name, and the
binding handed to a tool holds references into that map, so a capability cannot be
kept past the call that granted it; a tool that needs one across calls clones the
`Arc` where that decision is visible. This is what stops a capability from
becoming a handle nobody can close: the thing that closes it is the caller
dropping the set, and there is nothing to leak in between.

A tool whose declared capability the caller cannot serve is refused before it runs,
rather than being handed an empty binding and answering as though the capability were
merely empty. `CapSet::unsatisfied` is the same fact at assembly — it is what
`Registry::unsatisfied` counts — and it keeps the three cases apart in one list: nothing
was provided under the name, another type carries it, or this call did not declare it.

One value per name is what makes the name a key, so `CapSet::provide` with another type
under a name stays an insert — the later value wins — and that is not the silence it
used to be. The set never describes a value it does not hold: every tool that declared
the replaced type is refused, with the type that holds the name in the message. A
`provide` that could fail would put a `?` on every assembly line to report what the
caller did on that line, and would leave the set holding a second value under one key,
which is the state the name exists to rule out.

A process capability is still missing, because the sandbox has no tool-facing handle
yet, so a tool running a command is deferred rather than ruled out — and an application
that decides otherwise writes that capability itself, which is now a thing it can do.

Running tools is the application's job, and `Registry` is what it runs them with: `call` for one
call, `call_batch` for the calls a model returned together. The batch is sequential and answers in
the order it was given, because a model's tool messages correspond to its calls; a call that cannot
run becomes a result with `is_error` set rather than an error for the batch, because failing the
whole batch would hide the calls that worked.

A registry is also where tools from elsewhere arrive. `Source` is that seam: it answers what it offers
right now, and `Registry::refresh` asks every source, in the order they were added, and swaps in the
whole snapshot it built. The crate ships one implementation — `Static`, a fixed list — and no client at
all: an MCP server, a plugin directory and a database are sources an application writes, with whatever
transport it already has below them.

A source's tool declares no capabilities. A capability, as the section above says, is a handle into
this process, and a tool that answers from somewhere else has nothing in this process to read it from;
the registry refuses a listing that declares one, and the previous listing keeps serving, rather than
narrowing a handle to a second process and calling the boundary held. That is a boundary rather than a
limitation: a source that needs a credential to reach its tools holds it below the seam, where the
transport lives.

The schedule of a refresh is the caller's. There is no timer, no watcher, no listener and no retry
here — a reconnect belongs to the transport below a source — because a library that owned a thread
would be owning a runtime, and "when does this turn's tool list become true" is a policy like every
other in this kit.

What is served is a snapshot, for the reason the catalogue has one: a refresh builds the next snapshot
outside any lock and swaps it in whole, so a source that takes a second delays the next prompt and
never a reader, and two reads in one turn answer from one list. A source that cannot be listed keeps
the tools it served before — a network blip must not erase a tool mid-conversation — and says so twice:
in `Refresh.failed` at the call, and in `Registry::status` until a later refresh replaces it. A source
that has never been listed reports `Listing::Never`, which is not the same fact as a source that
listed nothing. A clone of a registry copies that snapshot rather than sharing it: it starts out serving
the same tools, and the two are independent afterwards — sharing the cell would be sharing half a
registry, because a refresh rebuilds it from the source list the refreshing registry holds.

Name collisions are stated rather than left to whichever source was read first. The process's own
tools are the first contributor and the sources follow in the order they were added, and a later
contributor replaces an earlier one's tool of the same name — which is the rule `register` already
applies within the process's own list. A source therefore wins over a registered tool of the same name,
whichever of the two was added first, and a caller that wants a name a source offers to be somebody
else's filters it out of that source's `list`. A name that changes hands appears in both `removed` and
`added`, because what changed is which contributor answers to it.

A catalogue that outgrows a prompt has to be searchable, and `ToolIndex` is the seam: `search` takes a
`Query` and the definitions, and answers with names. What matching means is the implementation's
decision — a lexical ranker, an embedding store, a hand-written allow-list — for the reason a skill
catalogue's is: two stores answering one question under one trait must not each claim to be the answer.
The crate ships one, `Lexical`: Okapi BM25 over the name and the description, rebuilt from the slice it
is handed on every call. It holds nothing, so it adds no staleness of its own — an answer is a pure
function of the definitions it was given — and equally it cannot tell whether that slice is still the
one being served; a cache would keep answering with tools that are no longer there, which is the
failure the snapshot above exists to prevent, and an application that wants one owns its invalidation
and implements the trait. The registry gains no `search` of its own, because the index is derived from
`definitions()` and the caller is the one who knows when the prompt's tool list changed.

An empty query answers with every tool in name order — the order `definitions()` is already in — so
"show me what there is" and "find me something" cannot disagree, and a limit and an offset apply to
that order rather than to a different one. A query that matches nothing is an empty list rather than
the whole catalogue, and a tool found by its name outranks one found by its description, because the
name is what a caller types and the description is read second.

One field of a definition is the caller's rather than the tool's: the description a model reads to
decide whether to call it. `Described` wraps a tool and replaces that sentence, and nothing else — the
name, the input schema, `needs()` and `meta()` are the inner tool's own. The last two are forwarded
because a wrapper is not a place authority is granted: the registry narrows a binding to what a tool
declared, and the wrapper declares what the tool it wraps declares and hands over the binding it was
given. The name and the schema are deliberately not overridable. A schema is what an implementation
parses its arguments with, so a definition that disagreed with it would make the call protocol and the
implementation disagree at a place far from the cause; a name is the model's call target, the
registry's key and part of what a cached prompt prefix holds, so an override there would rename a tool
without renaming it. Two consequences follow, and both are the feature rather than a side effect: the
next refresh reports the tool as `changed`, because `Refresh` compares definitions by value — which is
also what invalidates that cached prefix — and a `Lexical` search reranks it, because a description is
half of what the index reads. Fitting a prompt budget and tuning retrieval are one operation seen from
two sides. An empty description is allowed and costs a tool its half of a search: it is found by its
name and by no term that says what it is for.

## Stability

Early. Module names and shapes may still move, and moving a type between modules
is a re-export. The seams are the parts least likely to change: a model call, a
tool call, a confinement.
