# mcp

Start an MCP server as a child process and call one of its tools through a registry.

```sh
cargo run --example mcp --features mcp
```

No server binary ships with this crate. The example runs exactly this command:

```sh
npx -y @modelcontextprotocol/server-filesystem /tmp
```

It needs Node.js and `npx` on `PATH` (on Windows the network search takes the `npx.cmd` that ships
beside it). The package is a reference filesystem server, it costs nothing, and the root it may touch
is `/tmp` on Unix and the working directory elsewhere. The package is **not** pinned: `npx -y` fetches
whatever the registry serves at that moment, so the version and the tool count in the output below are
one run's, not a promise. A machine without `npx` gets a refusal that
names the command and says what to install, not a panic:

```text
filesystem: could not be listed: Unavailable at mcp: filesystem could not be started: No such file or directory (os error 2)

This example starts a server with `npx -y @modelcontextprotocol/server-filesystem /tmp`. It needs Node.js and `npx` on PATH, and it downloads nothing that costs money.
Install Node.js, or change COMMAND at the top of the example.
```

## What a reader is meant to copy from it

**A source is provenance, not a registry.** `Mcp::child` records the name and the command and reaches
nothing. `Registry::add_source` is likewise passive: the status is `Listing::Never` until
`Registry::refresh` asks. The refresh is the only operation here that can take as long as a network
or a package download, so it is a call the application makes rather than something hidden in a
constructor.

**A failed listing is visible.** `Registry::status` distinguishes three facts that a missing tool
cannot: a source nobody asked (`Never`), a source that answered (`Succeeded`, with how many tools it
serves), and a source that could not be reached (`Failed`, with the error). The tools a failed source
served before are carried across the failure, so a blip does not erase a working catalogue.

**A source's tools declare no capability.** A capability is a handle into this process, and a tool
that answers from another process cannot be given one. The registry refuses such a listing rather
than narrowing the handle, which is why this example's `CapSet` is empty and every call still runs:
these tools reach the server's world, not this one.

Against a working server the run prints the source status, the 14 definitions the filesystem package
offers, and one harmless call:

```text
filesystem: listed, serving 14 tool(s)
...
example-1: is_error=false content="Allowed directories:\n/tmp"
```

The server logs its handshake to stderr, so those lines appear above the listing. They are the
server's, not this crate's.

**The call is the registry's.** `Registry::call_batch` turns a call into a result and a failure into
`ToolResult` content with `is_error` set, the same path an application's own tools take. The example
picks a tool that only reads, so the output does not depend on what is on disk.

The server package and its tool names are its own: a later version may offer a different set, and the
example prints whatever it lists before choosing a call. If none of the harmless names is offered, it
says so rather than guessing an argument shape.
