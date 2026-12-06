# purr-kit

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README_CN.md">简体中文</a>
</p>

> A little kit for agents with claws.

`purr-kit` is a Rust SDK for applications that build their own agents. It covers four
things: calling a model, describing and running a tool, confining what a tool may
touch, and offering reusable instructions.

There is no loop, no daemon, no storage and no session. The application owns the
conversation and decides when to call a model or run a tool.

One crate, with the core you always get and the implementations you opt into.
`default = []` means the core needs three dependencies; an implementation is a
feature name you write down, and one you do not write down is not in your dependency
graph. An implementation lives inside the capability it serves —
`inference/driver/`, `sandbox/host/`, `skill/index/` — so a driver binds a vendor and a
sandbox host binds a platform, and neither leaks into the other.

Nine implementations ship today: `skill-directory`, a catalogue read from a directory of
`SKILL.md` files; `openai`, a driver that answers a text turn over the OpenAI responses
surface, an image over its image endpoints, speech or a transcript over its audio ones, a batch of
documents into vectors over its embeddings endpoint, and typed questions into verdicts over its
decisions endpoint; `anthropic`, a driver that answers one conversation over
`POST /v1/messages`, whole or streamed, with tool calls and the thinking a replay needs;
`sandbox-local`, a sandbox host that starts a real process, gives it an allow-listed environment,
reads its output by cursor and kills it — and confines nothing, which it declares rather than
pretends; `sandbox-bwrap`, a second host that delegates read and write mounts, an empty root and a
network namespace to bubblewrap, and reaches `AllowList` and `Proxy` through a host-side proxy over
a Unix socket — a read or write list left empty is the whole host, read-only or writable, because
that is what `Files` says an empty list means; `sandbox-seatbelt`, a macOS host that hands the profile
`(deny default)` plus read and write subpaths to `sandbox-exec`, and reaches the same proxy over a
loopback port the profile allows and a token the boundary draws, because macOS has no `socat` bridge
to a Unix socket; and `mcp`, an MCP server reached as a source of tools over a child process, a pair
of streams or a Streamable HTTP endpoint; `sandbox-remote`, a sandbox host whose boundary is on the
far side of a connection, and `sandbox-serve`, the endpoint that puts one there — the two halves of
one HTTP/1.1 protocol, so a `Sandbox` opened on this machine and a `Sandbox` opened across a socket
are driven by the same code. Every one of them is a feature: an implementation binds
something outside this crate, and for the sandbox features and the MCP source that something
includes a runtime, so enabling one means being on tokio. `sandbox-bwrap` also needs the external
`bwrap` binary, and `AllowList` or `Proxy` additionally need `socat` inside the boundary; it compiles only
for a Linux target, because namespaces, mounts and `bwrap` itself are the kernel's.
`sandbox-seatbelt` needs the platform's `sandbox-exec`, probes it when a boundary is opened, and
compiles only for macOS: a build elsewhere carries no host rather than one that refuses every
session. `tracing` is the tenth feature and enables no implementation: it turns on the events this
crate emits about its own work, and a build without it expands every one of them to nothing.

## The modules

| Module      | What it holds                                                                                                                                                                                                                                                                                                                                  |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `error`     | One error shape, with a coordinate in the request.                                                                                                                                                                                                                                                                                             |
| `message`   | `Message`, `Content`, `Part`, `ToolCall`, `ToolResult`, `ToolName`, `ToolDefinition`.                                                                                                                                                                                                                                                          |
| `inference` | Model identity, capabilities and limits, call shapes, streaming, and the accounting attached to an answer.                                                                                                                                                                                                                                     |
| `sandbox`   | The boundary and its four dimensions, what a backend can enforce, and the sessions it runs. Behind `sandbox-serve` and `sandbox-remote`, the protocol one endpoint and one client speak, and the `Identity` an endpoint serves each connection as.                                                                                             |
| `tool`      | `Tool`, `Registry`, `Binding`, `CapSet`, `CapabilitySlot`: the half that executes. `ToolIndex`, `Lexical`: finding one in a catalogue too big for a prompt. `Source`, `Refresh`: where those tools come from. `Described`: a tool whose description the caller writes. `Mcp`: an MCP server as one of those sources, behind the `mcp` feature. |
| `search`    | `Query`, `Document`, `Bm25`: a question, a thing to rank, and Okapi BM25 over a name and a description.                                                                                                                                                                                                                                        |
| `skill`     | `Skill`, `SkillName`, `SkillMeta`, `SkillIndex`, `Sources`: small, discoverable instructions.                                                                                                                                                                                                                                                  |
| `tracing`   | The telemetry layer, crate-internal: the `event!` and `span!` macros, and the three rules that decide what may be one. Empty unless the `tracing` feature is on.                                                                                                                                                                               |

Dependencies point one way:

```text
error ← message ← inference ← tool
             ↖        sandbox ←┘
              ↖       skill  ←┘
                 search ←┘
```

Nothing except your own code depends on `tool`, so everything below it works
without it. `search` is below all of them and depends on nothing: it ranks a name and a
description, and does not know what they describe.

## Not included

No loop, no store, no session service, and no tool: a tool is your code, and this crate
runs one rather than shipping any. Two drivers ship — `openai`, serving several endpoints of one
vendor, and `anthropic`, serving the one endpoint that vendor is a conversation at — each behind a
feature, and their code lives in `inference/driver/` beside the traits they implement. Four sandbox hosts ship — `sandbox-local`, which starts a process and confines nothing;
`sandbox-bwrap`, which hands read and write roots and a network namespace to bubblewrap;
`sandbox-seatbelt`, which hands read and write subpaths to a macOS Seatbelt profile; and
`sandbox-remote`, which confines nothing itself and reports whatever the endpoint it connected to
reports — each behind its own feature like the rest, because a session needs a tokio runtime to run
on. One tool source ships too — `mcp`,
which reaches a server over a child process, a pair of streams or a Streamable HTTP endpoint and lists
its tools through the same `Source` seam an application's own sources use.

## Where a type goes

**Declarative types in `message`, executable code in `tool`.** `ToolDefinition` and
`ToolName` sit next to the messages because both are input the model reads. Keeping
them here also avoids a cycle: `inference` needs `ToolDefinition`, and a tool may
call a model, so naming it from `tool` would make the two modules depend on each
other.

**Dependencies point downward.** `inference` does not know who calls it, `sandbox`
does not know what a tool is, and `skill` does not know where it is mounted.

## Why there is no loop

How many turns to allow, whether tool calls run in parallel, when to stop: these
are application policy. Building the loop from `ModelRequest`, `GenerateResponse`
and `ToolResult` takes a few dozen lines. Every application answers those
questions differently.

## Read more

The full layout and the reasons behind it are in
[docs/architecture.md](https://github.com/purrworks/purr-kit/blob/main/docs/architecture.md),
and the changes between releases are in
[CHANGELOG.md](https://github.com/purrworks/purr-kit/blob/main/CHANGELOG.md).

## Status

`0.1.0-rc.1`, the first release candidate. Module names and shapes may still move
before `0.1.0`; moving a type between modules is a re-export.

Built by [purrworks](https://github.com/purrworks).
