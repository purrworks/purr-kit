//! The host behind `sandbox-seatbelt`: it draws the boundary with macOS `sandbox-exec`.
//!
//! A seatbelt session is still one process and two pipes, so the supervisor owns the spawn, the
//! log, the exit and the lifecycle. What this host supplies is the command prefix and the profile:
//! `sandbox-exec -p <profile> -- <argv>`, where the profile starts from `(deny default)` and then
//! allows the read roots, the write roots and at most one network address.
//!
//! `sandbox-exec` is deprecated — the man page has said so since 2017 — but it is the only way to
//! apply a profile to an ordinary CLI process: the C API's replacement is App Sandbox, which is a
//! property of a signed application bundle rather than of a command a caller hands in. Which is why
//! the profile travels as one inline string, and the binary is probed at [`Backend::open`].
//!
//! # What is enforced
//!
//! [`Enforcement::filesystem_bounds`](crate::sandbox::Enforcement::filesystem_bounds) is true for
//! both directions. The read roots and the write roots become `(allow file-read* ...)` and
//! `(allow file-write* ...)` over subtrees; everything else is denied. An empty read list means
//! "all", which is [`Files::read`](crate::sandbox::Files::read)'s documented default, and an empty
//! write list means every path the boundary can see is writable. The runtime paths in
//! [`Seatbelt::base_paths`] are also required to be covered by `Confine::files.read`: a narrowed
//! boundary cannot quietly gain `/usr` behind the caller's back, and a read list that omits a
//! runtime path is refused at `open` rather than at the first command.
//! [`Files::read_only`](crate::sandbox::Files::read_only) accepts the runtime reads without
//! accepting a single write.
//!
//! A root is written into the profile as the caller spelled it, and the kernel matches resolved
//! paths, so a root named through a symlink (macOS spells `/tmp` as `/private/tmp`) grants the
//! spelling rather than the target: the boundary under-grants, which fails closed, and a caller who
//! needs the real path can name it.
//!
//! The network posture has three enforceable modes, plus `Default`, which is the absence of one.
//! `DenyAll` emits no network rule, and a deny-default profile then permits no socket. `Default` is
//! the one posture this host grants wholesale — the profile emits `(allow network*)` — because a
//! deny-default profile has to say explicitly that it leaves the network alone; a `Default` that
//! also names allow-list rules or a proxy is refused at `net`, since asking for an absence and a
//! policy at once is not a posture. `AllowList` and `Proxy` emit exactly one
//! `(allow network-outbound (remote ip "localhost:PORT"))` and reach a host-side proxy on that
//! loopback port; the proxy applies `NetPolicy::rules` and `NetPolicy::allow_hosts` before dialing,
//! and `Proxy` then relays through the `http://` upstream in `NetPolicy::proxy`. A `https://` or
//! `socks5://` upstream is refused as `Unsupported` rather than misread as HTTP. The port is
//! guarded by a token drawn per boundary and carried as the proxy URL's userinfo, because a
//! loopback port is reachable by any process running as this user. In those two modes the host
//! itself sets `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY`, beside `Confine::env`'s
//! allow list rather than through it.
//!
//! # What it does not do
//!
//! It does not allocate a pty, does not impose a deadline, does not cap memory or disk, does not
//! confine Unix sockets, and does not terminate TLS for `CONNECT` traffic; those are refused by the
//! shared supervisor or by [`Enforcement::can_enforce`](crate::sandbox::Enforcement::can_enforce),
//! not silently dropped. It also grants no Mach service: `mach-lookup` is absent, so a command that
//! needs one is refused by the boundary rather than reaching it through a grant nobody chose, and a
//! set named service by service stays an open item for a macOS runner rather than a claim made here.
//! The environment allow-list and the output cap are the supervisor's, and
//! are declared as such. A client that ignores `HTTP_PROXY` reaches nothing, and a tunnelled
//! `CONNECT` is judged by host and port rather than by content.
//!
//! # The probe
//!
//! [`Backend::open`] runs `sandbox-exec` twice: once with `(allow default)`, which must let a read
//! of `/private/etc/hosts` succeed and so prove the binary starts and the policy language parses,
//! and once with `(deny default)(allow process-exec)`, which must refuse the same read and so prove
//! the profile is enforced. A boundary is handed out only when both answers are the expected ones:
//! a missing binary, a first run the tool rejects (its stderr is in the message), and a second run
//! that succeeds are each `Unsupported` at field `seatbelt`. No error text is matched, so a host
//! whose locale spells the refusal differently is not mistaken for one that did not refuse.

#[cfg(test)]
mod tests;

mod loopback;
mod profile;

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;

use profile::{Egress, Profile, default_base, default_binary, probe};

use super::supervisor::managed::Managed;
use super::supervisor::{Spawn, Supervisor};
use crate::error::{Error, Result};
use crate::sandbox::{Backend, BackendCapabilities, Confine, NetMode, SessionManager};
use loopback::Loopback;

/// A host that draws the boundary with macOS `sandbox-exec`.
///
/// The default uses `sandbox-exec` from `PATH` and the runtime paths reported by
/// [`Seatbelt::base_paths`]. A deployment that carries its own binary or a different runtime root
/// uses [`Seatbelt::binary`] and [`Seatbelt::base`].
pub struct Seatbelt {
    profile: Arc<Profile>,
}

impl Seatbelt {
    /// The host with the default binary and runtime paths.
    #[must_use]
    pub fn new() -> Self {
        Self {
            profile: Arc::new(Profile {
                binary: default_binary(),
                base: default_base(),
                egress: None,
            }),
        }
    }

    /// Use a `sandbox-exec` binary other than the one on `PATH`.
    #[must_use]
    pub fn binary(mut self, binary: impl Into<PathBuf>) -> Self {
        let mut profile = (*self.profile).clone();
        profile.binary = binary.into();
        self.profile = Arc::new(profile);
        self
    }

    /// Replace the runtime paths a narrowed read list has to cover.
    ///
    /// An application that narrows `Confine::files.read` must include every path in this list, so
    /// the list is readable before the boundary is built.
    #[must_use]
    pub fn base(mut self, base: impl IntoIterator<Item = PathBuf>) -> Self {
        let mut profile = (*self.profile).clone();
        profile.base = base.into_iter().collect();
        self.profile = Arc::new(profile);
        self
    }

    /// The runtime paths this host will require in `Confine::files.read`.
    #[must_use]
    pub fn base_paths(&self) -> &[PathBuf] {
        &self.profile.base
    }
}

impl Default for Seatbelt {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Backend for Seatbelt {
    fn capabilities(&self) -> BackendCapabilities {
        self.profile.capabilities()
    }

    async fn open(&self, confine: &Confine) -> Result<Arc<dyn SessionManager>> {
        // A direct `Backend::open` bypasses `Sandbox::open`, so the capability gate runs here too,
        // before the probe can touch an external binary and before a boundary could be handed out
        // weaker than its configuration claims.
        confine.validate()?;
        self.profile
            .capabilities()
            .enforcement
            .can_enforce(confine)?;
        // The probe and the supervisor both spawn tasks, and `tokio::spawn` outside a runtime
        // panics rather than failing. Checked first so this host answers what the local host
        // answers, at the point a caller can still choose another backend.
        if tokio::runtime::Handle::try_current().is_err() {
            return Err(Error::unsupported(
                "this host runs sessions on a tokio runtime, so it cannot be opened without one",
            )
            .at("runtime"));
        }
        // The profile is the boundary, so the read list is checked here as well as in `argv`: a
        // boundary that omits a runtime path is refused where the operator creates it, not on the
        // first command.
        let files = confine.files.normalized()?;
        self.profile.check_base(&files)?;
        probe(&self.profile.binary).await?;

        if matches!(confine.net.mode, NetMode::AllowList | NetMode::Proxy) {
            let proxy = Loopback::start(&confine.net).await?;
            let mut profile = (*self.profile).clone();
            profile.egress = Some(Egress { port: proxy.port() });
            // The proxy URL is the host's own injection, so it is set on the copy of the confine the
            // supervisor runs with: a caller that passes a parent variable of the same name is
            // overwritten rather than trusted.
            let mut confined = confine.clone();
            let url = proxy.url().to_owned();
            for name in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"] {
                confined.env.inject.insert(name.to_owned(), url.clone());
            }
            confined
                .env
                .inject
                .insert("NO_PROXY".to_owned(), "127.0.0.1,localhost".to_owned());
            let spawn: Arc<dyn Spawn> = Arc::new(profile);
            let inner = Supervisor::new(spawn).open(&confined).await?;
            return Ok(Arc::new(Managed::new(inner, proxy)));
        }

        let spawn: Arc<dyn Spawn> = Arc::clone(&self.profile) as Arc<dyn Spawn>;
        Supervisor::new(spawn).open(confine).await
    }
}
