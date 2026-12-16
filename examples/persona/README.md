# persona

The acceptance example for purr-kit: a working persona agent written entirely on the application
side.

```sh
cargo run --example persona --features sandbox-local,skill-directory
```

The example ships a fake provider and two fixture directories (`skills/` and `workspace/`), so it
needs no key and no network. It reads `SKILL.md` files (the format the `skills` example describes),
and the command tool fails with a clear error because the local host cannot enforce the boundary the
tool asks for — which is the point of the confinement section below.

Nothing in this directory calls a loop inside `purr-kit`, because there is no loop in `purr-kit`.
The example owns the conversation, builds each `ModelRequest`, calls a provider, and dispatches
whatever tool calls come back.

## A persona is data

`Persona` is a system message and a `Vec<Skill>` read through `Directory::open` and
`SkillIndex::list`. The prompt is assembled from those fields on the way into `ModelRequest`. Nothing
is generated for the persona and no code is compiled per skill: adding an instruction is adding a
directory to the catalogue.

## Tools are the application's

Three tools are registered here, not inside `purr-kit`:

- `read_file` declares the `files` capability and reads through the application's `Workspace` value.
  The path check is the capability's, so a tool cannot name a capability the application did not
  provide, and the check it does make is lexical: a symlink inside the workspace still resolves
  wherever it points.
- `ask_model` declares the `models` capability and calls the same provider the example runs on. It
  is a second name in the same set, so `read_file` cannot spend a model call and `ask_model` cannot
  read a file: the registry narrows each tool's binding to what it declared.
- `run_command` holds a `Sandbox` and asks it for a read-only, no-network boundary.

`Registry::definitions` is what the example sends as `ModelRequest.tools`; `Registry::call_batch` is
where a call becomes a result. Neither the tool definitions nor the dispatch live in the kit.

## The loop is four steps

The loop in `main` is written once, in this file:

1. Build a `ModelRequest` from the conversation and the tool definitions.
2. Call `Provider::generate` once with the model reference and that request.
3. Turn each `ToolCall` into a `ToolResult`, through `Registry::call_batch`.
4. Append the assistant turn and the tool results, then repeat.

The whole assistant message is appended, not just its text, because a provider may put reasoning
beside the call and expect it replayed. A tool failure is content with `is_error` set, so the next
request carries it exactly like a success.

## Confinement is explicit

`run_command` asks for `Files { read_only: true }` and `NetMode::DenyAll`. On the local host
`Sandbox::open` refuses a file boundary it cannot keep, and the tool returns that refusal as content
a model reads: no command ran, and nothing was quietly downgraded. A deployment whose host can
enforce the boundary replaces `Local` in `RunCommand::new` and names the runtime paths that host
needs in `files.read`; the tool, its capability and the loop do not change.

## No key required to run it

`Scripted` is a `Generator` that answers with a tool call when a tool is offered and with text
otherwise. The script is three `(name, arguments)` pairs; the conversation decides which one is
next, so the run is reproducible. Two things a real driver would force and this one does not: it
never reads `response.finish`, so a `FinishReason::Length` answer with no tool calls would be printed
as final, and its `Outcome` is the default rather than a measured one. To use a real provider, change the one line marked `real
provider` in `main`: build a driver's `Provider` and hand it to the capability and the loop. The
rest of the example does not change.
