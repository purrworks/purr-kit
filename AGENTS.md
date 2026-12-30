# AGENTS.md

Instructions for an agent working in this repository. Read this before writing code, not after a
gate fails.

## What this repository is

`purr-kit` is a Rust library of building blocks for applications that build their own agents: messages,
model calls, tools, sandboxed execution and skills. It is a kit, not a runtime; the application owns
the conversation and decides when to call a model or run a tool.

`README.md` and `docs/architecture.md` describe the target tree, and `src/` is smaller than they
are. Check what exists before naming a path, and do not create a module just to make an import
resolve.

## Commands

```bash
make setup       # once per clone: prettier (pinned in package.json) and cargo-deny
make test        # the fast loop
make lint        # clippy, warnings as errors
make ci          # the gate: fmt-check, lint, test, doc, deny
make fmt         # write formatting (Rust, then documents)
```

`make ci` is the same set CI runs, so a local failure and a red pull request are the same fact.
`make setup` is required before the first one; skipping it makes the gate fail for a reason that is
not the change.

`cargo build` succeeding is not evidence of anything here: the lints carry the rules, and they only
apply to the targets clippy actually visited.

## Definition of done

1. `make ci` passes: no formatting diff, and no warning from any step.
2. Every new public item has a doc comment. `missing_docs` is a deny, so this is checked rather than
   remembered.
3. Every new behaviour has a test. A test that only proves the code compiles is not one; assert the
   rule the code exists to keep.

Green is a floor, not the definition. A change that reaches it by removing a test or relaxing a lint
is not done; see **Never**.

## Rules

Each of these is why a boundary sits where it does. `docs/architecture.md` carries the argument.

**Dependencies point downward.**

```text
error ← message ← inference ← tool
             ↖     ↙  sandbox ←┘
              ↖  search  skill ←┘
```

`message` must not name `inference` or `tool`; `inference` must not name `tool`: a tool may call a
model, so naming the definition from `tool` would make the two depend on each other. Only
application code depends on `tool`.

**Declarative types in `message`, executable code in `tool`.** `ToolDefinition` and `ToolName` sit
beside the messages because both are input a model reads.

**A tool receives the capabilities it declared, and nothing else.** An undeclared capability reads
as absent. Do not hand a tool a wider set because it is already assembled.

**Absence is not zero.** Optional counters stay `Option`. A missing measurement and a measured zero
are different facts.

**No silent downgrade.** A boundary a backend cannot enforce is an error where the instance is
built, never a weaker boundary that runs anyway.

## Dependencies, and why each is here

| Crate                                                                                                                                                                     | Why                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `serde`                                                                                                                                                                   | Every shape that travels has to be encodable.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `serde_json`                                                                                                                                                              | `ToolArguments` keeps the bytes the model sent; `Metadata::attributes` is one value per key.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `async-trait`                                                                                                                                                             | An `async fn` in a trait is not object-safe on the pinned toolchain, and `Provider` has to hold a `dyn Generator`. The alternative is writing `Pin<Box<dyn Future>>` in every driver.                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `tracing` (feature `tracing`)                                                                                                                                             | The events this crate emits about its own work, behind a feature so a build that did not ask carries none of it. Default features off and `std` on: the attribute macro and the `log` bridge are things a library does not need, and the subscriber is the application's. `src/tracing.rs` is the macro layer, and it is why this is a row rather than a "no dependency": with the feature off, `event!` and `span!` expand to nothing.                                                                                                                                                                                                                   |
| `tokio` (dev)                                                                                                                                                             | `#[tokio::test]` runs the async tests; `rt-multi-thread` and `signal` are `examples/serve`'s, where a listener accepts on a multi-thread runtime and stops on `SIGTERM`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `tokio-rustls` (dev)                                                                                                                                                      | The server half of `tests/remote_tls.rs`. A test that only builds a client proves nothing about a handshake, so the test terminates TLS itself and counts the connections that completed one. Development-only: the crate names it only under `[dev-dependencies]`, and its default set is off because that set links aws-lc-rs.                                                                                                                                                                                                                                                                                                                          |
| `rcgen` (dev)                                                                                                                                                             | The certificate `tests/remote_tls.rs` presents and trusts. A fixture certificate committed to the repository is a key in the tree and an expiry date in the future; minting one per run keeps both out. Development-only.                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `yaml_serde` (feature `skill-directory`)                                                                                                                                  | `SKILL.md` frontmatter is YAML, and parsing it is the one thing a directory index cannot leave to a caller. Behind `dep:`, so a build that does not enable the feature does not carry it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `mlua` (feature `router-lua`)                                                                                                                                             | The Lua 5.4 VM behind `LuaPolicy`. `vendored` builds the bundled Lua so no system Lua is required, `lua54` fixes the language, and `send` makes the VM and its handles `Send + Sync` so a `Router` can be shared across threads; default features are off so no async or serde bridge arrives. Behind `dep:`, so the core router carries no VM.                                                                                                                                                                                                                                                                                                           |
| `reqwest` (features `openai`, `anthropic`, `dashscope`, `minimax`, `mcp`, `sandbox-remote`)                                                                               | A vendor's HTTP surface, with default features off: the default set selects native-tls, and which TLS stack a binary links is the binary's decision. It is asked for `rustls-no-provider`, so the provider is whoever links one — see the `rustls` row. `mcp` reaches it through `rmcp/reqwest-tls-no-provider` rather than `rmcp/reqwest`, which would have enabled aws-lc-rs again, and `rmcp` names the same crate, so one HTTP stack is in a build rather than two.                                                                                                                                                                                   |
| `rustls` (features `openai`, `anthropic`, `dashscope`, `minimax`, `mcp`, `sandbox-remote`)                                                                                | The crypto provider, linked by this crate rather than chosen by `reqwest`. 0.13's `reqwest` has no ring feature — its `rustls` expands to aws-lc-rs, a C and CMake build that would land on every consumer's machine — so the manifest takes `rustls-no-provider` and names the provider itself: exactly one, ring, which is what 0.12 gave. `reqwest` reads the _installed_ default rather than deriving one from crate features, so `inference/driver/transport.rs` and `tool/mcp/transport.rs` each install it where they build their first client, ignoring the `Err` that means "someone got their first": a binary that pinned a provider keeps it. |
| `rmcp` (feature `mcp`)                                                                                                                                                    | The MCP protocol, as a client. A tool source that speaks a wire needs a decoder for that wire, and a hand-written one is a bug per edge case. Behind `dep:`, with default features off, because its default set includes `server`: a library that reaches servers compiles no server, and a caller who does not want an MCP client carries neither.                                                                                                                                                                                                                                                                                                       |
| `sse-stream` (features `openai`, `anthropic`, `dashscope`, `minimax`)                                                                                                     | Server-sent events have edge cases (CRLF, multi-line `data:`, a boundary across reads, a leading BOM split across reads); parsing them by hand is a bug per edge case. `rmcp` 3.x already resolves the same `^0.2.4` to 0.2.6, so the drivers and the MCP source share one parser; 0.3 would add a second copy until `rmcp` 4. Its parser strips a leading BOM natively on the first line only and parses fields strictly: unknown fields, lines without `:`, duplicate `event`/`id`/`retry` lines and unparsable `retry` values are errors rather than ignored. Its default feature set is empty, so this crate only decodes.                            |
| `futures-util` (features `openai`, `anthropic`, `dashscope`, `minimax`)                                                                                                   | `.next()` over the event stream that crate produces.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `base64` (features `openai`, `anthropic`, `dashscope`, `minimax`, `mcp`, `sandbox-remote`, `sandbox-serve`)                                                               | Inline media travels as a data URL, and an answer's bytes arrive base64-encoded — including an MCP block's, which is a payload with no other encoding.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `hyper` (features `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-serve`)                                                                                                   | The HTTP/1.1 side of the egress proxy and of the endpoint a remote boundary speaks to. Reading a request, framing a body and relaying a `CONNECT` are a bug per edge case written by hand, and the decisions that keep the boundary — a token before a rule, a rule before an allow list, an allow list before a dial — are this crate's own either way. `http1` with the `client` and `server` it needs and nothing else: a sandbox is not spoken to over HTTP/2. Behind `dep:`, so a build with no proxy carries no HTTP stack.                                                                                                                         |
| `hyper-util` (features `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-serve`)                                                                                              | `TokioIo`, the adapter between hyper's IO traits and tokio's, which is what lets one proxy speak to the `UnixStream` a `bwrap` bridge forwards from and the `TcpStream` a `seatbelt` loopback or an upstream proxy is. `tokio` is the only part asked for.                                                                                                                                                                                                                                                                                                                                                                                                |
| `http-body-util` (features `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-serve`)                                                                                          | The body adapters: `Limited` bounds the request body before anything is dialled, and `Full` is the page this proxy writes itself.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `tokio` (features `openai`, `anthropic`, `dashscope`, `minimax`, `sandbox-local`, `sandbox-bwrap`, `sandbox-seatbelt`, `sandbox-remote`, `sandbox-serve`, `mcp`, and dev) | For a driver, the `time` module: a stream that says nothing is a timeout. For a host, `process` and `io-util` drain the pipes, `rt` runs the tasks, `sync` wakes a parked read, and `macros` races the child's exit against a kill. For `sandbox-bwrap`'s `AllowList` and `Proxy`, `net` binds the Unix-socket egress proxy and dials its upstream. For the MCP source, `process` starts a server and `sync` is the lock its connection state sits behind. Also `#[tokio::test]`.                                                                                                                                                                         |

A dependency is a decision, so it is a row here and a line in `docs/architecture.md`, both languages.

## Errors

One `Error` type: `kind` for branching, `field` for locating the problem, `message` for a human, and
`retry_after_millis` for a delay a caller should honour. Do not add a second error type.

A failure the caller must handle is `Err`. A failure a _model_ must read is a `Content` with
`is_error` on the `ToolResult`: the text is the recovery information, and a model reads content, not
status codes. Adding a `kind` variant is a vocabulary change, so change the vocabulary deliberately.

## Ask first

- **A new dependency.** The set is in _Dependencies, and why each is here_; anything not listed there
  is absent on purpose, and adding it means adding a row.
- **A change to a public type's shape**, an `ErrorKind` variant, or moving a type between modules.
- **Raising `rust-version`, the edition, or the pinned toolchain.** Use the API that is available
  now instead of the one that would be convenient.
- **Editing the gate itself**: `Makefile`, `deny.toml`, `Cargo.toml` `[lints]`, `.github/`.

## The compiler decides what the toolchain has

An API you are not certain about is settled with a repro before it is designed around, not after it is
written: a five-line file compiled with `rustc +$(MSRV)` (the version `make msrv` uses) answers it, and a
stability attribute read in the standard library's source does not. Two proposals in this repository's
history rested on "that is a `const fn`" — one of them twice — and the pinned toolchain rejected both;
the compiler found them, review found neither. The same applies to a feature flag, a macro form or a
lint name: if the plan depends on it, one command decides it first.

## Never

- **Never make the gate pass by weakening it.** No deleting or `#[ignore]`-ing a test, no relaxing a
  lint, no `allow` in `deny.toml`, no `--no-verify`. If `make ci` fails for a reason unrelated to
  your change, say so rather than working around it.
- No `#[allow(...)]`. Use `#[expect(lint, reason = "...")]`, in tests too: a test module that calls
  `unwrap()` carries `#![expect(clippy::unwrap_used, reason = ...)]` rather than an `allow`.
- No `unwrap()` or `expect()` outside `#[cfg(test)]`. If a value truly cannot fail, construct it
  without a fallible call.
- No `unsafe`. It is `forbid`, so this is not a discussion.
- If a lint complains about dead code, delete the code. Do not annotate it.
- Do not add a loop, a store, a session or a daemon. Their absence is the design; an application that
  needs one writes it.
- Do not add a provider client to the core. A driver belongs in `inference/driver/` behind a feature,
  because a client that arrives whether or not a caller asked for it is a vendor interface in every
  build and in every audit.
- Do not create a `utils` module. Small helpers live with the type they serve.
- Do not make the crate async where it does not need to be. The seams are async; the data is not.
- Do not commit `.env`, keys, or anything under `docs/plans/`. `.gitignore` is a whitelist: a new
  file is invisible until a rule names it, so add the rule rather than `git add -f`.
- Do not force-push. `main` is protected and changes arrive by pull request.

## Tests

- Name the rule, not the function: `a_tool_receives_only_what_it_declared`, not `test_binding`.
- Prefer asserting the failure mode. A test that only checks the happy path documents nothing.
- A test that reads files (layering, schema snapshots) must also assert that it found something, so
  it cannot pass by reading nothing.
- Unit tests live in `#[cfg(test)] mod tests` beside the code. A claim about the crate rather than a
  function, such as the layering rule, goes in `tests/` as an integration test.

## Files and modules

- **`mod.rs` holds the front door, not the building.** A `mod.rs` holds the module doc, the `mod`
  lines, the `pub use` lines, and the one type the directory **is** — `openai::Driver`,
  `sandbox::host::local::Local` — declared there because that name is what the directory means. With
  it stay the `impl` blocks that are the reason it is the front door: its constructors, and its
  `Backend`/`Generator`/whatever trait impl. What may not live there is a second concept, another
  type's `impl` block, or anything a named file already owns — those get a file named after them, so
  a reader looking for "how a session is started" opens `session.rs` rather than reading nine hundred
  lines that begin with a doc comment. Naming the front-door type after the generic layer instead
  (`openai/driver.rs`) trades a clear name for a rule, and the rule loses.
- **The unit is a concept, not a line count.** Rust keeps modules and files separate on purpose, and
  the real encapsulation boundary is visibility: splitting one type's methods across files does not
  make them safer, it makes its fields `pub(super)`. So the test is "can this part be named by one
  noun, and does it change for one reason" — `manager.rs`, `session.rs`, `process.rs` pass it, a
  `helpers.rs` would not. Two types that are one vocabulary stay in one file: `Question`, `Candidate`
  and `Verdict` are `decision.rs`, and that is right. A file that grows past what one concept explains
  is a sign a second concept arrived; a file that is long because one concept is long is not.
- **A wrapper is named for the field it adds, not for the trait it impersonates.** The `-Tool` suffix
  belongs to the trait: `Described` wraps a tool and replaces the description a model reads, and an
  `OverrideTool` or a `DescriptionTool` would name the mechanism instead of what the caller gets.
- A private helper belongs in the file it serves. Only what more than one sibling imports earns its
  own module, and then it is named for what it is — `transport.rs`, `frames.rs`, `model.rs` — never
  for what it is not: there is no `utils`, and `common` is a name that says nothing about what is
  inside it.
- Tests for a module live in its own `#[cfg(test)] mod tests`, or in a `tests.rs` beside it when the
  module is a directory. They do not live in `mod.rs`. A test that needs a child module's private
  helper moves into that child rather than widening the helper: a boundary paid for by a test is a
  boundary the code does not need.

## Docs and comments

- A new module, or a new top-level type other modules import, is a change to the shape:
  `docs/architecture.md` first, in both languages, then the module tables in `README.md`,
  `README_CN.md` and `src/lib.rs`. A document that describes a tree nobody has is worse than no
  document.
- Comments say why. One sentence, sentence case, no emoji, no banner rules. `rustfmt.toml` owns
  layout and import order; do not restate them in prose.
- Every Markdown file here is formatted by prettier, including this one. Do not hand-align tables;
  `make fmt` does it.

A field, as it is written here:

```rust
/// How long to wait before a retry, when the failure names a delay.
///
/// A field, so a caller does not read a number out of `message`.
#[serde(default, skip_serializing_if = "Option::is_none")]
pub retry_after_millis: Option<u64>,
```

## Commits

`feat:` / `fix:` / `docs:` / `chore:`, then a lowercase sentence with no trailing period:
`docs: state the architecture, in both languages`. One milestone per pull request.
