# tools

Two tools defined by hand, and a registry that advertises, checks and calls them.

```sh
cargo run --example tools
```

It needs no key, no network and no feature: a tool and a registry are values.

## What a reader is meant to copy from it

**A capability is a name and a type, declared by the tool.** The example defines `Workspace` and
implements `Capability for dyn Workspace` with one name. The read tool's `needs()` answers with that
type's `SLOT`; the application provides a value with `CapSet::provide`. The registry narrows the
binding per call, so the read tool receives exactly the capability it declared and the mail tool —
which declared nothing — cannot reach the workspace even though the same `CapSet` holds it.

**A gap is found at assembly, not at the model's expense.** `Registry::unsatisfied` takes the set the
application built and names every tool it cannot serve. The example prints it once with an empty
`CapSet`, then calls the read tool anyway to show the same refusal from `Registry::call`: the tool
does not run with an empty binding, it is refused by name before it starts.

**A tool refuses its own inputs.** The path check is the tool's, made against the root the
capability gave it. It rejects an absolute path and any `..` component, so `../Cargo.toml` is
refused before anything is opened and `./notes.txt` is accepted. This is the example's check, not a sandbox: a
real deployment that must keep a path in a directory either resolves symlinks first or runs the read
inside a boundary that enforces it.

**A failure a model must read is content, not an `Err`.** `Tool::execute` returns `Result<Content>`,
and `Registry::call_batch` turns every failure into a `ToolResult` with `is_error: true` whose
content is the error text. The mail tool always fails; what the model receives is a sentence saying
what happened and what would make the call work. That is the recovery information, and it travels
the same path as a successful result. The example prints `is_error` and the content for all three
calls, so the two cases sit side by side.

One call in the batch asks for a path outside the workspace and one asks to send mail. Both answers
are `is_error=true`, and neither is an `Err` at the registry boundary: an `Err` there would hide the
results of the calls that did work and would not be something a model can read.

**Progress is observational.** The read tool reports a `Part` through `binding.progress().emit`
while it runs, and `PrintProgress` receives it through `Registry::call_with_progress`. The sink sees
the part as the tool works; the returned `Content` and the tool results stay unchanged, and progress
never becomes part of them.
