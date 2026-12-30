# Tools and their sources

<p align="center">
  <a href="tools.md">English</a> ·
  <a href="CN/tools.md">简体中文</a>
</p>

How capabilities are declared and granted, how a registry runs and refreshes tools, and
how an MCP server becomes a source.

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
`Registry::unsatisfied` counts — and it keeps the two facts apart in one list: nothing was
provided under the name, or another type carries it. A narrowed `CapView` reports a name it was
not permitted as unreachable, the same as an absence, because it can hand nothing out under it.

One value per name is what makes the name a key, so `CapSet::provide` with another type
under a name stays an insert — the later value wins — and that is not the silence it
used to be. The set never describes a value it does not hold: every tool that declared
the replaced type is refused, with the type that holds the name in the message. A
`provide` that could fail would put a `?` on every assembly line to report what the
caller did on that line, and would leave the set holding a second value under one key,
which is the state the name exists to rule out.

Process authority is deliberately application-defined. The sandbox supplies the manager seam but no
generic process capability: an application that lets a tool run commands wraps the operations it
intends to expose, implements `Capability` for that handle and owns its lifetime. `Binding` and
`CapSet` hand out no process capability unless the tool declares it and the caller provides it. This
does not constrain state an application builds into a tool itself: `examples/persona` deliberately
constructs a tool that owns its `Sandbox`, so that authority comes from application construction
rather than from a Registry grant.

Running tools is the application's job, and `Registry` is what it runs them with: `call` for one
call, `call_batch` for the calls a model returned together, and `call_with_progress` /
`call_batch_with_progress` when the caller wants the parts a tool reports while it runs (see
[Streaming progress](#streaming-progress)). The batch is sequential and answers in the order it was
given, because a model's tool messages correspond to its calls; a call that cannot run becomes a
result with `is_error` set rather than an error for the batch, because failing the whole batch would
hide the calls that worked. Every call in one batch resolves from the snapshot that was serving when
the batch began, so a refresh landing between two calls cannot mix two catalogues into one batch.

A registry is also where tools from elsewhere arrive. `Source` is that seam: it answers what it offers
right now, and `Registry::refresh` asks every source, in the order they were added, and swaps in the
whole snapshot it built. The crate ships two: `Static`, a fixed list, and `Mcp`, a server reached over
a transport the `mcp` feature brings. A plugin directory, a database or a second protocol are sources
an application writes, with whatever transport it already has below them.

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
`added`, because what changed is which contributor answers to it. A refresh report compares source
definitions by value, even when a source returns the same tool object, so a source whose definition
changed dynamically is still reported as `changed`; a tool registered through `register` or `extend`
is published immediately and is not read by a refresh, so a local tool whose definition is computed
dynamically is not reported as `changed`.

A catalogue that outgrows a prompt has to be searchable, and `ToolIndex` is the seam: `search` takes a
`Query` and the definitions, and answers with names. `search` is async so a remote index can await its
own I/O; an implementation owns its timeouts and retries, and the trait creates no runtime, thread or
background task. What matching means is the implementation's
decision — a lexical ranker, an embedding store, a hand-written allow-list — for the reason a skill
catalogue's is: two stores answering one question under one trait must not each claim to be the answer.
The crate ships one, `Lexical`: Okapi BM25 over the name and the description, rebuilt from the slice it
is handed on every call. Its `search` performs no I/O and ranks synchronously from the slice it was
handed, wrapped in a ready future; `Query`, `Document` and `Bm25` stay synchronous. It holds nothing, so it adds no staleness of its own — an answer is a pure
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
next refresh reports a source's wrapped tool as `changed`, because `Refresh` compares source
definitions by value — which is also what invalidates that cached prefix — and a `Lexical` search
reranks it, because a description is half of what the index reads. Fitting a prompt budget and tuning retrieval are one operation seen from
two sides. An empty description is allowed and costs a tool its half of a search: it is found by its
name and by no term that says what it is for.

## Streaming progress

A tool can report what it is doing while it runs. The payload is the existing `message::Part` — no
separate progress type — so prose is `Part::Text` and structured progress is `Part::Data`, for
example `{"stage":"download","percent":40}`. A sink can read the kind and value without parsing
prose.

Inside `execute`, a tool reads `binding.progress()`. `Progress::enabled` says whether a sink is
attached, and `Progress::emit(part)` hands one part to it. A binding without a sink — one built by
`Binding::new` or `Binding::empty`, and the one `Registry::call` and `Registry::call_batch` hand to
a tool — has `enabled()` false, and `emit` is a no-op. The handle borrows the binding, so it cannot
outlive the call.

A caller that wants progress implements `ToolProgressSink` and passes it to
`Registry::call_with_progress` for a single call or `Registry::call_batch_with_progress` for a
batch. `report(&self, tool, call_id, part)` receives the running tool's name, `call_id` as `Some`
with the batch call's id only for a batch dispatch (`None` for a single call), and the part. The
callback is synchronous and best-effort: it returns `()` and must return quickly, with no channel,
runtime or background task created here — a sink that wants to deliver elsewhere owns that
machinery. `Described` forwards the binding it was given, so wrapping a tool does not hide its
progress.

Progress is observational. It never enters a `Message`, `ToolResult.content` or a model request, is
not merged into the returned `Content`, and nothing is sent automatically when a tool succeeds. An
unknown tool or an unsatisfied capability is refused before the tool runs and produces no progress;
progress emitted before a tool fails is kept, while the call's failure is still an `Err` from
`call_with_progress` or a `ToolResult` with `is_error` set from `call_batch_with_progress`.

## An MCP server is a source

The Model Context Protocol is a wire for asking a server what tools it has and for calling one of them.
That is the shape `Source` already has — a name, and an async listing — so a server arrives here as a
source rather than as a second registry or a second kind of tool: `tool::Mcp` lists a server's tools as
this crate's tools, and calling one is a `tools/call` on the connection that listed it. All three
transports are one feature, `mcp`, because a feature in this crate is a capability and not a wire:
`Mcp::child` starts a server, `Mcp::stream` drives one over a pair of streams the caller opened, and
`Mcp::http` reaches one at a Streamable HTTP endpoint.

**Construction connects to nothing.** `child`, `stream` and `http` record where the server is and
return; the first `list` is what spawns, dials or initialises. This is the rule `Registry::add_source`
already keeps, and it is what lets an application assemble its registry before its runtime exists — the
tests hold that, by building all three outside one. It is also why the source's name is the caller's:
a report names a source before anything has been reached, so a name read out of a handshake would be a
name that does not exist yet.

**A caller may own the HTTP client.** `Mcp::http_with_client(name, url, client)` uses the supplied
`reqwest::Client`, so default headers can carry bearer or other authentication and the same client
can own TLS roots, proxies and redirect policy. A caller-built client using `rustls-no-provider` must
have its rustls `CryptoProvider` installed before the first TLS handshake; the application owns that
choice. `Mcp::http` keeps the default client. Neither form connects during construction; the source
still owns timeouts, reconnects and session-expiry rules, and its `Debug` form never prints the URL
or client configuration.

**A listing reconnects, and a call never retries.** A listing asks for the catalogue again, so it is
the one operation that can afford a handshake; a connection that has been lost is dropped and replaced
there, and nowhere else. A call does not: a tool may have mutated state, so whether to repeat one is
the caller's decision and not a transport's. A tool is bound to the connection that listed it, so a
call through a connection that has since died is `Err` — which a dispatcher turns into a
`ToolResult` with `is_error` — and the next refresh is what puts live tools in front of the model. A
source built from a pair of streams is the exception: its first connection attempt consumes the
pair, even when that attempt is cancelled, times out or fails, because a framed wire may already
have read part of a frame; a later listing reports that reconnecting such a source is impossible. A
source that must come back is one this process starts or reaches over the network, or a new source
built from a fresh pair.

**Connections and requests are bounded.** Every connect and handshake, every listing and every tool
call has a timeout — 30 seconds for a connect and 60 seconds for a request by default, configurable
through `Mcp::with_connect_timeout` and `Mcp::with_request_timeout` — so a server that never answers
becomes `Timeout` rather than a refresh that hangs forever. Cancellation is best-effort: a timed-out
request stops waiting and sends the protocol's cancellation where it can, but a call the server
already received may still execute, and this source never replays one. The state lock is not held
across a network wait, and a second listing waits behind the same bounded connect attempt. The HTTP
transport does not replay an expired session automatically: a call reports the failure, a listing
drops the old connection so the next refresh opens a new one, and responses are not cached, so every
listing asks the server again and a failure is an `Err` rather than a stale catalogue. An HTTP 401
or 403, with or without an authentication challenge, is `Denied`; a URL carrying a token is redacted
from transport error messages while a JSON-RPC error keeps the server's own prose.

**Content is mapped, or the call is refused.** A result's blocks become `Part`s — text as `Text`, an
inlined image or recording as `Image`/`Audio` with `MediaSource::Inline`, a resource's text as `Text`,
a `BlobResourceContents` by its media type as `Image`/`Audio`/`Video`/`File`, a link's URI as a `File`
by `MediaSource::Url` — and a result's `structuredContent` is appended as a `Part::Data`, because a
server that answered with only that would otherwise arrive as an empty result. The rule behind the
list is coverage rather than taste: a block this adapter does not map is an error naming it, never a
part dropped, because a dropped block reads to a model as "the tool returned nothing" and "nothing"
is an answer the server did not give. A block kind the protocol has not defined yet fails the result's
own decoding before the adapter sees it, so the refusal a caller reads in that case is `Unusable`
rather than `Unsupported`; the adapter's own arm for an unknown variant is the compiler's price for a
`non_exhaustive` enum, and the place a new block kind lands with an answer. A failed call's summary is
bounded to 1 KiB, cut on a UTF-8 boundary with an ellipsis, while media stays metadata rather than
inline bytes.

**Only `ResourceContents::BlobResourceContents` is classified by media type.** Classification uses the
MIME essence — the substring before `;`, trimmed and compared ASCII-case-insensitively: a concrete
`image/*` becomes `Part::Image`, a concrete `audio/*` becomes `Part::Audio` with `format: None` and
`duration_millis: None`, and a concrete `video/*` becomes `Part::Video`; the `MediaSource` keeps the
server's original `media_type` string rather than the lowercased or stripped essence. Everything else
stays `Part::File`: `application/pdf`, text bytes (including `text/*`), an unknown or missing media
type, and a wildcard such as `image/*` or an incomplete type. A missing MIME type is still
`application/octet-stream`, a text blob is never guessed to be UTF-8 and never becomes `Part::Text`,
and invalid base64 is still an explicit `Unusable` error rather than an empty `File`.

**A media part keeps no resource URI.** `Part::Image`, `Part::Audio` and `Part::Video` have no `name`
field, so a blob mapped to one of them does not carry the resource URI as a content field; the URI is
provenance, and `TextResourceContents` already drops its URI for the same reason. A non-media blob
that remains `Part::File` still uses the URI as `name`. Retaining a URI on media would be a separate
change to the public `Part` or `MediaSource` shape, not a field added quietly by this mapping.
`TextResourceContents` still becomes `Part::Text`, `ResourceLink` still becomes `Part::File` with
`MediaSource::Url`, and direct `ContentBlock::Image`/`ContentBlock::Audio` blocks together with
`structuredContent` keep their existing behaviour.

**The shape reaches image-capable tool results where a driver carries it.** With a concrete `image/*`
blob arriving as `Part::Image`, an MCP tool result already fits the OpenAI Responses tool output's
`input_image` block and the Anthropic `tool_result` image block, with no extra conversion at the MCP
boundary. That does not make every mapped kind portable: each driver still carries the parts it
supports, and DashScope's tool result still refuses an image part as `Unsupported`. This contract
settles the mapped result shape and does not claim every driver is wired through.

A tool a source lists declares no capability, and this source does not diverge from that: a capability
is a handle into this process, and a tool answering from another one cannot be given it.

**Progress is opt-in and observational.** When a call carries an enabled progress handle, the adapter
sends `tools/call` with a progress token, subscribes for the duration of the call to that connection's
notifications for the token, and maps each `notifications/progress` to a `Part::Data` whose media type
is `application/json` and whose JSON object always holds `progress`, adding `total` and `message` only
when the notification carried them. Each part carries the call's tool name and `call_id`, and never
enters the returned `Content`, a `ToolResult`, a `Message` or a model request. Progress is best-effort:
notifications that arrive before the subscription are held in a bounded queue, and a short bounded
drain after the response lets notifications already dispatched by the client handler arrive; concurrent
handler tasks can reorder them on a multi-thread runtime, and excess beyond the bounds or notifications
for a settled call are dropped rather than held without limit. A call without a sink — `Registry::call`,
`Registry::call_batch`, or a binding assembled without one — sends the same `tools/call` request without
subscribing and discards any progress the server sent. The call's request timeout bounds the whole wait,
and a timeout or a dropped call future sends the protocol's cancellation best-effort; progress already
emitted before a failure or timeout is kept, and the subscription is dropped when the call settles.
Each connection keeps its own progress hub, so a reconnected source cannot deliver a previous
connection's progress to a new tool. The client answers no prompts, resources, sampling, roots or
elicitation either — a client that answered those would be answering for the application.

`rmcp` is therefore never in the core: it is a protocol client, so it is behind `dep:` and a feature,
with its default feature set left off because that set includes `server`. A build that wants no MCP
client carries no MCP client, which is the same rule as a driver's.
