//! The host behind `sandbox-bwrap`: it draws the boundary with bubblewrap.
//!
//! A bwrap session is still one process and two pipes, so the supervisor owns the spawn, the log,
//! the exit and the lifecycle. What this host supplies is the command prefix: read roots become
//! `--ro-bind`, write roots become `--bind`, a denied network becomes `--unshare-net`, and the
//! child runs in new pid, ipc and uts namespaces. `bwrap` is an external binary; the host probes it
//! once, at [`Backend::open`], before a boundary is handed out, and it builds the mount list there
//! too, so an invalid boundary is refused where the operator creates it rather than at the first
//! command.
//!
//! # What is enforced
//!
//! [`Enforcement::filesystem_bounds`](crate::sandbox::Enforcement::filesystem_bounds) is true for
//! both directions. A read list is a whitelist, not a suggestion: the base runtime paths the host
//! needs to start the command are also required to be covered by `Confine::files.read`, so a
//! narrowed boundary cannot quietly gain `/usr` behind the caller's back. An empty read list still
//! means "all", which is [`Files::read`](crate::sandbox::Files::read)'s documented default, and an empty write list means every
//! path the boundary can see is writable. Both are the whole host: the first exposes files such as
//! `~/.ssh` to the sandboxed command, and the second lets that command change them. A boundary meant
//! to be narrow names both lists; [`Files::read_only`](crate::sandbox::Files::read_only) keeps the root read-only without narrowing
//! what can be read.
//!
//! The network posture has three enforceable modes. `DenyAll` is a new network namespace with no
//! route out. `AllowList` and `Proxy` use the same namespace, but reach a host-side proxy through a
//! Unix socket bind-mounted into the sandbox; `socat` bridges the sandbox's loopback TCP to that
//! socket, and the proxy applies `NetPolicy::rules` and `NetPolicy::allow_hosts` before dialing. Each
//! boundary draws its own token and embeds it in the proxy URL handed to the sandbox; a request that
//! does not carry that token is refused, so another same-user sandbox cannot speak for the boundary.
//! `Proxy` then relays through the `http://` upstream in `NetPolicy::proxy`; an `https://` or
//! `socks5://` upstream is refused as `Unsupported` rather than misread as HTTP. `AllowList` and
//! `Proxy` require `socat` and a shell inside the boundary, probed at `open`; a host without them
//! refuses the mode instead of running without the boundary. In those two modes the host itself
//! sets `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY`, which are the host's own injection
//! beside `Confine::env`'s allow list rather than parent variables passing through it.
//!
//! # What it does not do
//!
//! It does not allocate a pty, does not impose a deadline, does not cap memory or disk, and does
//! not terminate TLS for `CONNECT` traffic. Those are refused by the shared supervisor or by
//! [`Enforcement::can_enforce`](crate::sandbox::Enforcement::can_enforce), not silently dropped. The environment allow-list and the output cap
//! are the supervisor's, and are declared as such.
//!
//! # The base runtime
//!
//! `bwrap --tmpfs /` starts from an empty root, and a command cannot run in an empty root. The
//! host therefore binds a small set of runtime paths read-only: `/usr`, `/bin`, `/lib`, `/lib64`,
//! `/etc` and `/nix/store` when they exist. [`Bwrap::base_paths`] reports the set, so an application
//! that narrows `Confine::files.read` can include exactly what the host will require. A base path
//! the read list does not cover is an error at [`Backend::open`], naming the path.

#[cfg(test)]
mod tests;

mod profile;
mod proxy;

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;

use profile::{Profile, default_base, probe, probe_tools};

use super::supervisor::managed::Managed;
use super::supervisor::{Spawn, Supervisor};
use crate::error::{Error, Result};
use crate::sandbox::{Backend, BackendCapabilities, Confine, NetMode, SessionManager};
use proxy::Proxy;

/// A host that draws the boundary with bubblewrap.
///
/// The default binds the runtime paths reported by [`Bwrap::base_paths`] read-only and uses `bwrap`
/// from `PATH`. A deployment that carries its own binary or a different runtime root uses
/// [`Bwrap::binary`] and [`Bwrap::base`].
pub struct Bwrap {
    profile: Arc<Profile>,
}

impl Bwrap {
    /// The host with the default binary and runtime paths.
    #[must_use]
    pub fn new() -> Self {
        Self {
            profile: Arc::new(Profile {
                binary: PathBuf::from("bwrap"),
                base: default_base(),
                proxy: None,
            }),
        }
    }

    /// Use a `bwrap` binary other than the one on `PATH`.
    #[must_use]
    pub fn binary(mut self, binary: impl Into<PathBuf>) -> Self {
        let mut profile = (*self.profile).clone();
        profile.binary = binary.into();
        self.profile = Arc::new(profile);
        self
    }

    /// Replace the runtime paths bound read-only before the session's own read roots.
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

impl Default for Bwrap {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Backend for Bwrap {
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
        // The mount list is the boundary, so it is built here as well as in `argv`: a read list
        // that does not cover a runtime path is refused where the boundary is created, not on
        // the first command. The same call also refuses a write set outside its read set.
        let files = confine.files.normalized()?;
        self.profile.mounts(&files)?;
        // bwrap binds each named root, and binding a root that does not exist fails when the session
        // starts. Refusing it at open names the field where the boundary was declared instead.
        for (field, roots) in [("files.read", &files.read), ("files.write", &files.write)] {
            if let Some(root) = roots
                .iter()
                .find(|root| !std::path::Path::new(root).exists())
            {
                return Err(Error::invalid(format!(
                    "Confine::{field} names {root:?}, which does not exist"
                ))
                .at(field));
            }
        }
        // The namespace probe is the same one a real session asks for, so a host that can start
        // bwrap but cannot open the namespaces fails here rather than on the first command.
        probe(&self.profile.binary, confine.net.mode).await?;

        if matches!(confine.net.mode, NetMode::AllowList | NetMode::Proxy) {
            // The bridge tools are probed inside the boundary the session will run in, not just
            // on the host: a `socat` the read list hides is not a `socat` this session can use.
            let tools = probe_tools(self.profile.as_ref(), confine).await?;
            let proxy = Proxy::start(&confine.net)?;
            let mut profile = (*self.profile).clone();
            profile.proxy = Some(proxy.endpoint(tools.socat, tools.shell));
            let spawn: Arc<dyn Spawn> = Arc::new(profile);
            let inner = Supervisor::new(spawn).open(confine).await?;
            return Ok(Arc::new(Managed::new(inner, proxy)));
        }

        let spawn: Arc<dyn Spawn> = Arc::clone(&self.profile) as Arc<dyn Spawn>;
        Supervisor::new(spawn).open(confine).await
    }
}
