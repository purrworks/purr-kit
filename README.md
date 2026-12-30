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

One crate, with the core you always get and the implementations you opt into. An implementation
lives inside the capability it serves — `inference/driver/`, `inference/router/`, `sandbox/host/`,
`sandbox/proto/` and `sandbox/serve/`, `skill/index/`, `tool/mcp/` — so a driver binds a vendor, a
routing policy binds a script, and a sandbox host binds a platform, and none leaks into another.

| Feature            | What it binds                                                             | What it adds                                                                                                                                                                                                                                                                    |
| ------------------ | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `skill-directory`  | a directory of `SKILL.md` files                                           | `skill::index::Directory`, a catalogue parsed from frontmatter and ranked by BM25, and `Live`, the same catalogue rebuilt outside a lock and swapped in whole                                                                                                                   |
| `router-lua`       | a Lua script, through a bundled Lua 5.4 VM                                | `inference::router::LuaPolicy`: a `RoutingPolicy` written in Lua with pure standard libraries only — no `os`, `io`, `package`, `debug`, protected calls, string pattern matching, file loading or network — returning provider, model and operation from a safe request summary |
| `openai`           | one vendor's HTTP endpoints                                               | `inference::driver::openai`: a text turn over the responses surface, whole or streamed, with user images and files and tool image results; images; speech and transcription; embeddings; decisions                                                                              |
| `anthropic`        | one vendor's conversation endpoint                                        | `inference::driver::anthropic`: `POST /v1/messages`, whole or streamed, with tool calls and the thinking a replay needs                                                                                                                                                         |
| `dashscope`        | one vendor's native `/api/v1` surface                                     | `inference::driver::dashscope`: native conversations (text or media, whole or streamed, with tools, reasoning, search and per-part media settings), synchronous images, Qwen-TTS and Qwen-Audio-TTS, short-audio transcription, and text or multimodal embeddings               |
| `minimax`          | one vendor's media surface                                                | `inference::driver::minimax`: H3 text-to-image and image edits with `ImagesOptions`, and T2A speech with `SpeechOptions`, whole or streamed; conversations stay with `anthropic`, and video is `Unsupported`                                                                    |
| `sandbox-local`    | a process on this machine                                                 | a host that starts a real process, gives it an allow-listed environment, reads its output by cursor and kills it — and confines nothing, which it declares rather than pretends                                                                                                 |
| `sandbox-bwrap`    | Linux namespaces, mounts and the `bwrap` binary                           | a host that delegates read and write mounts, an empty root and a network namespace to bubblewrap, and reaches `AllowList` and `Proxy` through a host-side proxy over a Unix socket; an empty read or write list is the whole host, read-only or writable                        |
| `sandbox-seatbelt` | a macOS Seatbelt profile applied by `sandbox-exec`                        | a host that hands `(deny default)` plus read and write subpaths to `sandbox-exec`, and reaches the same proxy over a loopback port and a token the boundary draws                                                                                                               |
| `sandbox-remote`   | a connection to an endpoint that serves a boundary                        | the client half of the remote pair: a `Backend`, `SessionManager` and `Session` whose work is requests on the far side of the connection                                                                                                                                        |
| `sandbox-serve`    | an accepted byte stream, over which it answers HTTP/1.1                   | the server half of the remote pair: `sandbox::serve::Endpoint`, the routes one `Sandbox` answers, each connection serving as one `Identity`                                                                                                                                     |
| `mcp`              | an MCP server, over a child process, a pair of streams or Streamable HTTP | `tool::Mcp`: a server's tools as a `Source`, a result mapped block by block or refused; `http_with_client` accepts a caller-owned `reqwest::Client` for authentication, TLS and proxy configuration                                                                             |
| `tracing`          | the `tracing` crate, with the subscriber left to the application          | the events this crate emits about its own work: a duration, what crossed a wire, a decision made before dispatch, and work that succeeded invisibly                                                                                                                             |

A feature is a name you write down: `default = []` means the core needs three dependencies, and an
implementation you do not name is not in your dependency graph at all.

`sandbox-bwrap` needs the external `bwrap` binary, and its `AllowList` and `Proxy` modes additionally
need `socat` and a shell inside the boundary; it compiles only for a Linux target. `sandbox-seatbelt`
needs the platform's `sandbox-exec`, probes it when a boundary is opened, and compiles only for macOS.
A build on the wrong platform carries no host rather than one that refuses every session.

`sandbox-serve` is the endpoint half rather than a host: it compiles the HTTP/1.1 server a
`sandbox-remote` host connects to, so a build that only calls models does not carry one. `tracing`
enables no implementation; it turns this crate's own events on, and a build without it emits none of
them, evaluates none of their fields and reads no clock for them.

## Quick start

Add the crate, one implementation feature and the runtime your application uses:

```toml
[dependencies]
purr-kit = { version = "0.1.0", features = ["openai"] }
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

This is one complete model call with `OPENAI_API_KEY` in the environment. Other drivers return the
same `Provider` door, and the application owns the conversation and any later tool round trip.

```rust
use purr_kit::inference::driver::openai::{Auth, Config, Driver, Extra};
use purr_kit::inference::{ModelRef, ModelRequest};
use purr_kit::Message;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let driver = Driver::new(Config::new(
        Auth::Bearer(std::env::var("OPENAI_API_KEY")?),
        Extra::default(),
    ))?;
    let response = driver
        .provider()
        .generate(
            &ModelRef::new("openai/gpt-5")?,
            ModelRequest {
                messages: vec![Message::user("Say hello in one sentence.")].into(),
                ..ModelRequest::default()
            },
        )
        .await?;
    println!("{}", response.message.content.as_text());
    Ok(())
}
```

See `examples/tools` for capability-scoped tools, `examples/router` for operation-aware routing and
`examples/persona` for an application-owned agent loop. Skills and sandbox examples are listed below.

## The modules

| Module      | What it holds                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `error`     | One error shape, with a coordinate in the request.                                                                                                                                                                                                                                                                                                                                                                                           |
| `message`   | `Message`, `Content`, `Part`, `ToolCall`, `ToolResult`, `ToolName`, `ToolDefinition`, `Citation`, `CitationLocation`, `TextRange`, `TimedSpan`, `TranscriptMeta`.                                                                                                                                                                                                                                                                            |
| `inference` | Model identity, capabilities, limits and lifecycle, call shapes, request measurement, streaming, the accounting attached to an answer, and the router that filters and ranks registered targets, classifies and selects one, and dispatches through the chosen provider.                                                                                                                                                                     |
| `sandbox`   | The boundary and its four dimensions, what a backend can enforce, and the sessions it runs. Behind `sandbox-serve` and `sandbox-remote`, the protocol one endpoint and one client speak, and the `Identity` an endpoint serves each connection as.                                                                                                                                                                                           |
| `tool`      | `Tool`, `Registry`, `Binding`, `CapSet`, `CapabilitySlot`: the half that executes. `Progress`, `ToolProgressSink`: parts a tool reports while it runs, outside the conversation. `ToolIndex`, `Lexical`: finding one in a catalogue too big for a prompt. `Source`, `Refresh`: where those tools come from. `Described`: a tool whose description the caller writes. `Mcp`: an MCP server as one of those sources, behind the `mcp` feature. |
| `search`    | `Query`, `Document`, `Bm25`: a question, a thing to rank, and Okapi BM25 over a name and a description.                                                                                                                                                                                                                                                                                                                                      |
| `skill`     | `Skill`, `SkillName`, `SkillMeta`, `SkillIndex`, `Sources`: small, discoverable instructions.                                                                                                                                                                                                                                                                                                                                                |
| `tracing`   | The telemetry layer, crate-internal: the `event!` and `span!` macros, and the three rules that decide what may be one. Disabled unless the `tracing` feature is on: no event, a unit span and no field evaluated.                                                                                                                                                                                                                            |

Routing hard-filters registered targets before the classifier or policy runs; a generation call's `RoutingPolicy` chooses its `Operation`, which is passed through the operation-aware `Provider`/`Generator` seam to a driver that declares its supported operations and accepted options per operation (direct operation-less `Provider` methods remain compatibility wrappers). A routed response must match the selected canonical model, declared output kinds and declared token limits; a target's `max_output_tokens` ceiling is installed only on `Chat` requests, never on image, speech or transcription request shapes. Request measurements are caller assertions — the crate neither counts tokens nor resolves URLs. Direct `Provider` calls do not gain the router's eligibility, model-catalog or response checks.

`Provider` groups optional generator, embedder and decider capabilities: `Provider::new` takes a generator, `Provider::from_embedder` and `Provider::from_decider` create providers that serve only those operations, and a valid generation request without a generator fails as `Unsupported` at `operation` after the existing request-shape validation (malformed requests stay `Invalid`). `SkillIndex` and `ToolIndex` are async so remote indexes can await their own I/O; the traits create no runtime, thread or background task, while local snapshots stay synchronous.

Dependencies point one way:

```text
error ← message ← inference ← tool
             ↖     ↙  sandbox ←┘
              ↖  search  skill ←┘
```

Nothing except your own code depends on `tool`, so everything below it works
without it. `search` is below all of them and depends on nothing: it ranks a name and a
description, and does not know what they describe.

## Not included

No loop, no store, no session service, and no tool: a tool is your code, and this crate
runs one rather than shipping any. Four drivers ship — `openai`, serving several endpoints of one
vendor, `anthropic`, serving the one endpoint that vendor is a conversation at, `dashscope`,
serving that vendor's native conversation, image, speech, transcription and embedding operations, and
`minimax`, serving that vendor's image generation and editing and its speech synthesis — each behind
a feature, and their code lives in `inference/driver/` beside the traits they implement. Four sandbox hosts ship — `sandbox-local`, which starts a process and confines nothing;
`sandbox-bwrap`, which hands read and write roots and a network namespace to bubblewrap;
`sandbox-seatbelt`, which hands read and write subpaths to a macOS Seatbelt profile; and
`sandbox-remote`, which confines nothing itself and reports whatever the endpoint it connected to
reports — each behind its own feature like the rest, because a session needs a tokio runtime to run
on. One tool source ships too — `mcp`,
which reaches a server over a child process, a pair of streams or a Streamable HTTP endpoint and lists
its tools through the same `Source` seam an application's own sources use.

Native assistant media replay is not part of the `openai` driver. When a response carries an
image, audio, video or file in an assistant message and the application wants the model to see that
media again, the application builds a new `Role::User` message carrying the needed `Part`; the
driver never reclassifies assistant media as user content or flattens it into text, and refuses it
as `Unsupported` at the exact coordinate. Even though the OpenAI schema permits some media blocks in
assistant input, this driver keeps that explicit application-layer contract. `Reasoning` replay
follows its own vendor-native `source`/`id`/`signature` rules, and an image returned by a tool
travels through a `Tool` message's `function_call_output`; neither is assistant media replay.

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

## Examples

Each directory under `examples/` is a program with its own README. The gate compiles every target, and
`make examples` also runs `tools`, `router`, `skills` and `persona`, which need neither a key nor a network. The
examples that need a live key or an external package are compiled but not run in the gate.

| Example                  | Command                                                                                                                               | What it shows                                                                                                                                                                                                                     |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `openai`                 | `cargo run --example openai --features openai`                                                                                        | A text turn, the tool round trip, a stream, an image, a synthesized clip, a transcript, two embeddings and a choice question; needs a live key.                                                                                   |
| `anthropic`              | `cargo run --example anthropic --features anthropic`                                                                                  | One endpoint, three calls: a text turn, the tool round trip, and a streamed answer assembled from its frames; needs a live key.                                                                                                   |
| `dashscope`              | `cargo run --example dashscope --features dashscope`                                                                                  | Independent calls: text, the tool round trip, a stream, native choices, an inline-image turn, embeddings, a generated image, TTS and ASR; needs a live key.                                                                       |
| `minimax`                | `cargo run --example minimax --features minimax`                                                                                      | A whole and a streamed H3 image, and a whole and a streamed T2A clip with subtitles; needs a live key.                                                                                                                            |
| `persona`                | `cargo run --example persona --features sandbox-local,skill-directory`                                                                | The acceptance example: a persona, three application-side tools and a four-step loop, run against a scripted provider with no key and no network.                                                                                 |
| `router`                 | `cargo run --example router`                                                                                                          | A mixed-provider router with scripted providers: target aliases, per-provider options projection, and an application-owned fallback.                                                                                              |
| `serve` + `serve-client` | `cargo run --example serve --features sandbox-local,sandbox-serve`, then `cargo run --example serve-client --features sandbox-remote` | One sandbox answered over a Unix socket, with an identity per peer, and a client that opens a boundary and runs a session over it. Add `-- --confined` to the client to ask for a boundary the server's host must keep or refuse. |
| `skills`                 | `cargo run --example skills --features skill-directory`                                                                               | A directory of `SKILL.md` files read into a catalogue: names, descriptions, warnings and where each body lives.                                                                                                                   |
| `tools`                  | `cargo run --example tools`                                                                                                           | Two tools and a registry with no feature: a capability declared by type, a gap found at assembly, a failed call turned into `is_error` content, and progress reported through a sink.                                             |
| `mcp`                    | `cargo run --example mcp --features mcp`                                                                                              | An MCP server started as a child process and its tools listed through a `Source`; needs Node.js and `npx` on `PATH`.                                                                                                              |

## Read more

The full layout and the reasons behind it are in
[docs/architecture.md](https://github.com/purrworks/purr-kit/blob/main/docs/architecture.md), which
points at the subsystem documents: [docs/sandbox.md](https://github.com/purrworks/purr-kit/blob/main/docs/sandbox.md),
[docs/tools.md](https://github.com/purrworks/purr-kit/blob/main/docs/tools.md),
[docs/skills.md](https://github.com/purrworks/purr-kit/blob/main/docs/skills.md) and
[docs/telemetry.md](https://github.com/purrworks/purr-kit/blob/main/docs/telemetry.md). The changes
between releases are in [CHANGELOG.md](https://github.com/purrworks/purr-kit/blob/main/CHANGELOG.md).

## Status

`0.1.0`, the first public release. Candidates before `0.1.0` may break compatibility.
Starting with `0.1.0`, the `0.1.x` line keeps public APIs and persisted wire shapes compatible;
breaking changes wait for `0.2.0` and are recorded in the changelog. The sandbox protocol also
carries an explicit version, so incompatible peers are refused rather than silently reinterpreted.

Built by [purrworks](https://github.com/purrworks).
