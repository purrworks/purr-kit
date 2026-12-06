# serve

One sandbox answered over a Unix socket, with an identity for each peer.

```sh
cargo run --example serve --features sandbox-local,sandbox-serve
```

On Linux with bubblewrap installed, `sandbox-bwrap,sandbox-serve` puts a real boundary behind it; the
host's `open` refuses where bubblewrap cannot enforce one rather than quietly running unconfined.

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
- **Shutdown.** On `SIGTERM` the loop stops accepting and the endpoint is dropped, which closes the
  boundaries it still holds. A session whose client never closes it is the endpoint's, so dropping is
  the end of it rather than a process left running.

## What it is not

Not a daemon. Configuration, logging, a service manager and an upgrade story belong to whatever runs
it, and a production deployment puts a gateway in front: the gateway authenticates the caller and
terminates TLS. `Credential` in the library is for a client on the same machine, not a substitute for
either.
