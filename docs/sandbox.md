# Sandbox and the remote pair

<p align="center">
  <a href="sandbox.md">English</a> ·
  <a href="CN/sandbox.md">简体中文</a>
</p>

What a boundary is, which hosts can keep one, how the remote pair carries it over a
connection, and where serving one begins.

## Sandbox

A boundary has four independent dimensions: files, network, environment and
resources. A single ordered ladder cannot express the common case: writes under
`/srv`, no network, and four specific variables.

The seam is a **process session**, not a one-shot call: a backend implements "start,
read by cursor, write, signal, wait", and one-shot execution is what a caller does
to a session.

A mechanism is a factory (`Backend`) that opens a **session manager** for one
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
and closes it when the boundary is done. purr-kit deliberately ships no generic process
capability: an application defines the capability a tool may receive, narrows the manager to the
operations it intends to expose and owns its lifetime. `Binding` grants no process capability by
default; an application can expose exactly the authority it intends through the existing
`Capability` seam. An application-constructed tool can also own a `Sandbox` directly, as
`examples/persona` demonstrates, and then the application rather than the Registry is responsible
for that authority.

A backend serves one confinement at a time and reports what it can enforce.
`Sandbox::open` checks the confinement against that report before it opens
anything, so a boundary the mechanism cannot keep is refused up front rather than
downgraded behind the caller's back: a policy that is quietly ignored looks exactly
like one that is enforced. Each in-process host repeats the same `can_enforce` check
inside its own `Backend::open` before it probes a binary or creates a manager. A
remote host relies on its endpoint's `Sandbox::open` to apply the same check before
opening the far side, so a conforming endpoint cannot be bypassed into a weaker
boundary either.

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

The output cap is the one ceiling `local` keeps, because a log is a thing the host owns rather than
a thing the OS must enforce. `Resources::max_output_bytes = None` means the host's one-mebibyte default
cap, not unbounded: the effective boundary ceiling is that default when the boundary leaves it unset,
and the room is fixed when the session starts as the narrower of that effective ceiling and the call's
request. A call naming a huge value such as `u64::MAX` is therefore refused as a widening by the
remote endpoint or capped at the default ceiling by a session manager, never allowed to raise an
undeclared boundary. Past the cap the oldest chunk is dropped, because a command that prints without
limit must not decide how much memory the host holds. The page a caller reads says where the output
it can still read begins, so a reader whose cursor fell behind is told what it missed rather than
handed a gap that looks like the whole story; a reader that keeps up is never told about a gap it
does not have. `bwrap` keeps the same log for the same reason.

### The remote pair

`sandbox::host::remote` is the host whose boundary is somewhere else. It is the client half of the
protocol in `sandbox/proto`; `sandbox/serve` is the other half, where an `Endpoint` answers the routes
for one `Sandbox`. The promise is the `Backend`, `SessionManager` and `Session` seam and nothing
beyond it: a boundary opened, sessions started in it, output read by cursor, input written, an exit,
and a close.

What the pair does and does not promise is a decision rather than an omission, and each limit is
named here because a caller who assumed it is the one it would surprise:

- **A boundary lives in the endpoint's process memory, not in the connection that opened it.** It
  outlives that connection, so a client that reconnects can use the existing boundary id; it does
  not outlive a restart of the endpoint process, which loses every boundary and makes the client
  open another.
- **One identity does not reach another's boundary or sessions.** A boundary records the identity that
  opened it, a session belongs to its boundary's owner, and a route naming an existing boundary or
  session answers `403` to another identity before the route's own rules run. Opening a boundary is
  the exception: `POST /v1/boundaries` with an id that is already open answers `409` to every caller,
  owner or not, because that id is a conflict rather than a way to reach the boundary behind it.
  `SessionManager::list` still answers with an empty list because the protocol has no route that
  lists sessions — the seam's own word for "no reliable source" rather than a claim that none is
  running. A start that outlives its boundary is refused and the process closed, rather than
  registered under the boundary that replaced it: a close removes its entry before awaiting, so an
  id can change hands while a process is being started, and what is compared is the manager that was
  authorized, not the id.
- **A session id belongs to its boundary.** Every session route names its boundary and session id
  (`/v1/boundaries/{boundary}/sessions/{id}/…`, with a start at
  `/v1/boundaries/{boundary}/sessions`), and the endpoint finds the session by id only when the
  boundary stamped on it is the one the route names, then checks the stamped owner and the manager
  that registered it. When an old session ends and another boundary reuses its id, the old
  boundary's manager and session handles still name the old boundary and answer `404` rather than
  reaching the new session. Protocol version 2 carries this shape; a version-1 client or endpoint is
  refused at the protocol header or capability report instead of being answered under the old
  global session routes.
- **The wire is not a security boundary by itself.** The endpoint compares a bearer token when it is
  given one, and plain HTTP is refused off loopback because a token and a boundary request must not
  cross a network in the clear; TLS, if it is wanted, is the caller's, by handing `Endpoint::serve_as`
  a stream it wrapped itself. A Unix socket's peer credentials are likewise the server half's
  caller's business, because `serve_as` is given bytes and no peer. What the endpoint does keep is
  ownership: a connection serves as the `Identity` its caller named, and a route naming another
  identity's boundary or session is refused with `403` rather than hidden, because hiding it would be
  a second policy and `401` is the gateway's answer to a request that never reached here. A deployed
  endpoint is authenticated by the gateway in front of it; `Credential` is for a client on the same
  machine.
- **A pty, a deadline and a disk ceiling are still the far host's to refuse.** The protocol carries
  the same `SessionSpec` and `Confine` the in-process hosts take, so a session the endpoint's host
  cannot run is refused there, with the same `kind` a local caller would see. `Enforcement::deadline`
  is the central gate for a boundary deadline; the hosts this crate ships leave it `false` and the
  central check refuses `ExecPolicy::timeout_millis` before opening anything.

The capabilities a `Remote` reports are the endpoint's own, fetched once when it connects: the
`Backend` trait asks for them synchronously and `Sandbox::open` asks before `open`, which is why
connecting is async and there is no `Remote::new`. A boundary is opened by POSTing the `Confine` the
caller passed, and the endpoint checks it twice — `can_enforce` before it opens anything, and
`narrows_to` against the boundary for every session it starts — because a check that only the caller
runs is a check an older caller can skip.

Ids are the endpoint's to assign when a request names none, and the caller's when it does; a second
boundary or session with a taken id is a conflict; for a boundary, every identity gets `409` at `id`.
A write is one request per write, which is what makes it atomic at the seam: the body either arrived
whole or it did not arrive, and nothing a caller does afterwards can change what was written. Output
is the same page the in-process hosts return — chunks, the cursor past them, `dropped_before`,
`tail_lost` and `eof` — and a page larger than one answer's 64 KiB is refused by the encoder rather
than split by the transport, because the reader's cursor is the only thing that says what it has
seen. `wait` polls the session's state with a short backoff, because the seam has no watch channel
to subscribe to over a wire. A wait that fails on the endpoint is recorded as a terminal `failure`
in the session state rather than left absent, so the client reports why the exit could not be
collected instead of polling a session that is no longer running forever. An ended session stays
readable through the output route until its client closes it; the endpoint bounds retained
tombstones to 64 and prunes the oldest endings past that so a client that never closes cannot hold
every log the endpoint produced.

## Serving one

An `Endpoint` serves one connection, not a listener: `Endpoint::serve_as` takes a stream the
caller accepted and the `Identity` its accept loop authenticated, and returns when that
connection ends. That connection ending does not end the endpoint: the boundaries and sessions opened
through it stay reachable from later connections until they are closed or the endpoint process ends.
The listener, the accept loop, TLS and signals are therefore the application's, and so is a Unix
socket's peer credentials, because the endpoint is given bytes and no peer. A deployed endpoint is
authenticated by the gateway in front of it; `Credential` is for a client on the same machine, by a
loopback token or a socket's peer credentials. `tests/remote_ownership.rs` pins the socket-peer
identity step and the rule that stopping the accept loop does not stop sessions already running.
[examples/serve](../examples/serve/) writes the accept loop out once: socket hygiene, one identity
per peer, and shutdown.
