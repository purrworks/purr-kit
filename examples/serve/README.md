# serve

One sandbox answered over a Unix socket, with an identity for each peer.

```sh
cargo run --example serve --features sandbox-local,sandbox-serve
```

On Linux with bubblewrap installed, `sandbox-local,sandbox-bwrap,sandbox-serve` puts a real boundary
behind it; a build with `sandbox-local,sandbox-serve` alone runs the process unconfined, and its
capabilities say so.

Then, in another terminal, drive it with the client example:

```sh
cargo run --example serve-client --features sandbox-remote
```

```text
connected; the endpoint enforces filesystem bounds: false
over-the-wire
got: ping
exit: SessionExit { code: Some(0), signal: None, reason: Exited }
```

The client is the library's own `Remote` host over `RemoteTarget::uds`: it opens a boundary, starts a
session that reads one line, writes that line, and closes the boundary. Nothing it runs is a child of
the client process, which is the point of the pair.

## Asking for a boundary the host must enforce

`serve-client` takes `--confined`: instead of `Confine::default()` it asks for an explicit read list,
no write roots (`read_only`), and `NetMode::DenyAll`. The session then writes a probe into the temp
directory — a path in the read list and outside every write root — so what the client prints is the OS
refusing the write rather than the example claiming it would.

Against the bubblewrap host (`sandbox-local` stays in the list because it is a required feature of
the example; the `sandbox-bwrap` build is what serves with a real boundary):

```sh
cargo run --example serve --features sandbox-local,sandbox-bwrap,sandbox-serve
cargo run --example serve-client --features sandbox-remote -- --confined
```

```text
connected; the endpoint enforces filesystem bounds: true
requesting a read-only boundary with no network
over-the-wire
got: ping
write-refused
/bin/sh: line 1: /tmp/purr-write-probe: Read-only file system
exit: SessionExit { code: Some(0), signal: None, reason: Exited }
```

The read list names the runtime paths the shell needs plus the temp directory; the write list is
empty, so every root the caller named is mounted read-only, including the one the probe lands in. The
rest of the namespace is the boundary's own: `/` and `/dev` are fresh mounts inside it, so a write
there lands on nothing a caller can see, not on a host file. The session still exits zero: the
shell's `|| echo write-refused` handled the failed write, and the boundary is what refused it. The
two lines come from two pipes, so their order is the scheduler's, not the shell's.

Against the host that confines nothing, the same request is refused before a process exists:

```sh
cargo run --example serve --features sandbox-local,sandbox-serve
cargo run --example serve-client --features sandbox-remote -- --confined
```

```text
connected; the endpoint enforces filesystem bounds: false
requesting a read-only boundary with no network
the boundary was refused before it was sent: Unsupported: this sandbox backend cannot enforce a file boundary
```

That refusal is the crate's rule rather than a trick of the example: `Sandbox::open` checks the
backend's declared enforcement, and a host that cannot keep a file boundary does not run without one.

## What the example is for

The crate serves **one connection** and owns nothing around it. This file is the other half, written
out once so the division is visible:

- **Socket hygiene.** The directory is `0700` and the socket `0600`, set explicitly rather than left
  to a umask. A stale socket from a crash is removed before binding, and only if it really is a socket
  — an example must not become a way to delete somebody else's file.
- **The accept loop.** Each connection is served on its own task, so one slow client does not hold up
  the next.
- **Identity.** `Endpoint::serve` is handed bytes, so it cannot see a socket. The peer's uid is read
  here, at accept time, and becomes `Identity::Named("uid-…")`: two users on one socket get two
  identities, and neither can name the other's boundary. That is the whole of the ownership rule the
  endpoint enforces.
- **Shutdown.** On `SIGTERM` the loop stops accepting, the endpoint is dropped, and the socket is
  removed. That stops new boundaries; it does not stop the sessions already running. A child belongs
  to the host that started it, not to the accept loop, so this example leaves a long-running session
  to init when it stops. Reaping the process tree is a daemon's job, and this is not one.

## What it is not

Not a daemon. Configuration, logging, a service manager and an upgrade story belong to whatever runs
it, and a production deployment puts a gateway in front: the gateway authenticates the caller and
terminates TLS. `Credential` in the library is for a client on the same machine, not a substitute for
either.
