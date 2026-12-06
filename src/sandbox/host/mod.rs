//! Implementations of [`Backend`](crate::sandbox::Backend) that bind a platform.
//!
//! A driver binds a vendor over a network; a host binds an operating system. That is why the code
//! sits in a directory of its own: this is where a kernel mechanism is named, and where a crate that
//! arrives behind a feature is allowed, because a platform's interface is not the core's.
//!
//! Nothing here is compiled unless a host's feature is on, and each host says which one at its own
//! `mod` line — the same arrangement `inference/driver` uses, so a reader who opens this file sees the
//! gate beside the host it belongs to rather than a level above it.
//!
//! Four hosts ship: `local`, behind `sandbox-local`; `bwrap`, behind `sandbox-bwrap`; `seatbelt`,
//! behind `sandbox-seatbelt`; and `remote`, behind `sandbox-remote`. The first three bind this
//! machine; `remote` binds one across a connection and confines nothing itself — the endpoint it
//! reaches owns the boundary, and it reports what it can keep in the capabilities it answers.
//!
//! `local` starts a real process and confines nothing. It is
//! not a sandbox and does not pretend to be one — every boundary it cannot keep is reported as
//! `false`, so `Sandbox::open` refuses a confinement rather than running without it. `bwrap`
//! delegates the boundary to bubblewrap: read and write
//! roots become mounts, `DenyAll` becomes a network namespace, and `AllowList` and `Proxy` become a
//! host-side proxy reached through a loopback-to-Unix `socat` bridge inside the sandbox. `seatbelt`
//! hands a generated Seatbelt profile to macOS `sandbox-exec`: read and write roots become
//! subpaths, `DenyAll` is the profile's own deny, and `AllowList` and `Proxy` reach the same proxy
//! over a loopback port the profile allows. The environment is the supervisor's allow-list.
//!
//! The feature is the cost of the runtime: a session is driven by tokio tasks on a runtime with its I/O
//! and time drivers enabled — I/O for the pipes, and time for the deadline the tail rule waits on — and
//! a caller who does not want a process host should not compile one. Enabling the feature also puts
//! tokio into the dependency graph, which is why it is a name a caller writes down rather than something
//! every build carries.
//!
//! What every host that confines by wrapping a command shares — the spawn, the pipes, the log by
//! cursor, the exit and the manager's lifecycle — sits in `supervisor` beside it, so a second host
//! supplies its claims and its wrapped argv rather than another copy of the process plumbing.

// The host binds a Linux kernel: namespaces, mounts and `bwrap` itself. The feature compiles it only
// there, so a build for another platform carries no host rather than one that refuses every session.
#[cfg(all(feature = "sandbox-bwrap", target_os = "linux"))]
pub mod bwrap;
#[cfg(feature = "sandbox-local")]
pub mod local;
// A host bound to no platform: it is the client half of the protocol, so the feature is the whole
// gate and the operating system does not enter into it.
#[cfg(feature = "sandbox-remote")]
pub mod remote;
// A host bound to one operating system is compiled only there: a build elsewhere carries no host
// rather than one that would refuse every session.
#[cfg(all(feature = "sandbox-seatbelt", target_os = "macos"))]
pub mod seatbelt;
// `local` uses the supervisor everywhere; `bwrap` and `seatbelt` only where each compiles, so the
// gate is the union of the hosts that do. A build with one of them off its platform therefore
// carries no process host at all, which is what keeps `-D warnings` from calling the unused one
// dead code.
#[cfg(any(
    feature = "sandbox-local",
    all(feature = "sandbox-bwrap", target_os = "linux"),
    all(feature = "sandbox-seatbelt", target_os = "macos")
))]
mod supervisor;
// The egress proxy belongs to whichever host confines by wrapping a command, and each of them
// supplies its own way in; `local` has neither, so the shared half is gated on the hosts that do.
#[cfg(any(
    all(feature = "sandbox-bwrap", target_os = "linux"),
    all(feature = "sandbox-seatbelt", target_os = "macos")
))]
mod proxy;
