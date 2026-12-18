//! The boundary a seatbelt session runs with: the SBPL profile, and the argv that applies it.
//!
//! `sandbox-exec` applies a profile to a command it then executes, so the whole boundary is one
//! string. It is built here, and it is built again for every session, because the file roots and the
//! network posture are the caller's.

use std::path::{Path, PathBuf};

use super::super::supervisor::Spawn;
use crate::error::{Error, Result};
use crate::sandbox::{
    BackendCapabilities, Confine, Enforcement, Files, NetMode, SessionFeatures, SessionSpec,
};

/// The paths a command needs before it can run on macOS at all.
///
/// `sandbox-exec` starts from a deny, so nothing is readable unless the profile says so: the system
/// libraries, the shell and the certificates live here.
pub(super) const DEFAULT_BASE: [&str; 6] = [
    "/usr",
    "/bin",
    "/sbin",
    "/System",
    "/Library",
    "/private/etc",
];

/// The rules every session gets, whatever the caller asked for.
///
/// A process cannot start without executing, forking and reading `sysctl`; these are the boundary
/// admitting that, not the caller's policy. They are deliberately short, and each is a statement
/// about macOS rather than about this crate — the file reads that a running process needs are
/// supposed to come from the read roots, including the base runtime set. No service is granted by
/// name: `mach-lookup` is absent because the commands this host runs start and finish without one,
/// and a session that does need one fails loudly rather than reaching it through a grant nobody
/// chose.
const RUNTIME: [&str; 5] = [
    "(allow process-exec)",
    "(allow process-fork)",
    "(allow signal (target self))",
    "(allow sysctl-read)",
    "(allow file-write-data (literal \"/dev/null\"))",
];

/// The loopback endpoint this boundary's egress leaves through.
#[derive(Debug, Clone, Copy)]
pub(super) struct Egress {
    pub(super) port: u16,
}

/// The host's half of the supervisor: its claims, and the profile it generates.
#[derive(Clone)]
pub(super) struct Profile {
    pub(super) binary: PathBuf,
    pub(super) base: Vec<PathBuf>,
    pub(super) egress: Option<Egress>,
}

impl Profile {
    /// What this host claims to enforce, before a process exists.
    pub(super) fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            enforcement: Enforcement {
                // The environment and the output cap are the supervisor's, not the profile's. The
                // file boundary is the profile; the network postures are a deny plus one loopback
                // address, with a host-side proxy behind it for the two that need one.
                env_allow_list: true,
                net_modes: vec![NetMode::DenyAll, NetMode::AllowList, NetMode::Proxy],
                max_output_bytes: true,
                filesystem_bounds: true,
                ..Enforcement::default()
            },
            features: SessionFeatures {
                signal: true,
                ..SessionFeatures::default()
            },
        }
    }

    /// Refuse a read list that does not cover a path a session cannot start without.
    ///
    /// Called from `open` and again from `policy`, so a narrowed boundary is refused where the
    /// operator creates it rather than on the first command.
    pub(super) fn check_base(&self, files: &Files) -> Result<()> {
        if files.read.is_empty() {
            return Ok(());
        }
        for base in &self.base {
            if !base.exists() {
                continue;
            }
            if !covered(&files.read, base) {
                return Err(Error::invalid(format!(
                    "Confine::files.read must cover the seatbelt runtime path {:?}",
                    base.display()
                ))
                .at("files.read"));
            }
        }
        Ok(())
    }

    /// The SBPL profile a session runs under.
    ///
    /// One policy, four network postures: `Default` grants networking wholesale with `(allow
    /// network*)`, because a deny-default profile has to say explicitly that it leaves the network
    /// alone. `DenyAll` emits no network rule and the deny then permits no socket at all, while
    /// `AllowList` and `Proxy` each emit exactly one address — the proxy's loopback port. The proxy
    /// applies `NetPolicy` there, so the two hosts share one implementation of what a boundary
    /// permits rather than one per transport.
    pub(super) fn policy(&self, files: &Files, mode: NetMode) -> Result<String> {
        self.check_base(files)?;

        let mut policy = String::from("(version 1)\n(deny default)\n");
        for rule in RUNTIME {
            policy.push_str(rule);
            policy.push('\n');
        }

        // A process reads the root directory itself on the way up, and a subpath grant for a read
        // root is not a grant for the directory above it: without this line a confine built from
        // the base paths lets nothing run, and every command dies of SIGABRT before its first line.
        policy.push_str("(allow file-read* (literal \"/\"))\n");

        if files.read.is_empty() {
            policy.push_str("(allow file-read* (subpath \"/\"))\n");
        } else {
            for read in &files.read {
                policy.push_str(&format!(
                    "(allow file-read* (subpath {}))\n",
                    literal(read, "files.read")?
                ));
            }
        }

        if !files.read_only {
            if files.write.is_empty() {
                policy.push_str("(allow file-write* (subpath \"/\"))\n");
            } else {
                for write in &files.write {
                    policy.push_str(&format!(
                        "(allow file-write* (subpath {}))\n",
                        literal(write, "files.write")?
                    ));
                }
            }
        }

        match mode {
            // Not a posture, the absence of one: the profile has to say the network is unrestricted,
            // because a deny-default profile would otherwise leave it entirely closed.
            NetMode::Default => policy.push_str("(allow network*)\n"),
            NetMode::DenyAll => {}
            NetMode::AllowList | NetMode::Proxy => {
                let egress = self.egress.ok_or_else(|| {
                    Error::unsupported(
                        "this seatbelt host has no egress proxy, so it cannot enforce this network mode",
                    )
                    .at("net.mode")
                })?;
                // `localhost` is the name the profile's own resolution rules use for the loopback
                // address; the port is bound by this process and by nothing else.
                policy.push_str(&format!(
                    "(allow network-outbound (remote ip \"localhost:{}\"))\n",
                    egress.port
                ));
            }
        }

        Ok(policy)
    }
}

impl Spawn for Profile {
    fn capabilities(&self) -> BackendCapabilities {
        Profile::capabilities(self)
    }

    fn argv(&self, spec: &SessionSpec, confine: &Confine) -> Result<Vec<String>> {
        if spec.argv.is_empty() {
            return Err(Error::invalid("a session needs a command").at("argv"));
        }
        confine.net.validate()?;
        let files = confine.files.normalized()?;
        let policy = self.policy(&files, confine.net.mode)?;

        let mut argv = vec![
            self.binary.to_string_lossy().into_owned(),
            "-p".to_owned(),
            policy,
            "--".to_owned(),
        ];
        argv.extend(spec.argv.iter().cloned());
        Ok(argv)
    }
}

pub(super) fn default_base() -> Vec<PathBuf> {
    DEFAULT_BASE
        .into_iter()
        .map(PathBuf::from)
        .filter(|path| path.exists())
        .collect()
}

/// Whether one of the roots covers `path` as a subtree.
fn covered(roots: &[String], path: &Path) -> bool {
    let path = path.to_string_lossy();
    roots.iter().any(|root| covers(root, &path))
}

/// Whether `parent` covers `child` as a subtree.
fn covers(parent: &str, child: &str) -> bool {
    child == parent
        || (child.starts_with(parent)
            && (parent.ends_with('/') || child.as_bytes().get(parent.len()) == Some(&b'/')))
}

/// A path as an SBPL string literal.
///
/// The profile is a language, so a path is data inside it: a quote or a backslash would end the
/// literal or escape the next character, and a control character has no spelling there at all.
fn literal(path: &str, field: &str) -> Result<String> {
    if path.chars().any(char::is_control) {
        return Err(Error::invalid(format!(
            "a sandbox path cannot carry a control character: {path:?}"
        ))
        .at(field));
    }
    Ok(format!(
        "\"{}\"",
        path.replace('\\', "\\\\").replace('"', "\\\"")
    ))
}

/// Find a program on this host and resolve its symlinks.
fn find_program(name: &str) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(path) = std::env::var_os("PATH") {
        candidates.extend(std::env::split_paths(&path).map(|dir| dir.join(name)));
    }
    for dir in ["/usr/bin", "/bin", "/usr/local/bin"] {
        candidates.push(PathBuf::from(dir).join(name));
    }
    candidates.into_iter().find_map(|candidate| {
        if !candidate.is_file() {
            return None;
        }
        Some(std::fs::canonicalize(&candidate).unwrap_or(candidate))
    })
}

/// The `sandbox-exec` this host uses when the operator names none.
pub(super) fn default_binary() -> PathBuf {
    find_program("sandbox-exec").unwrap_or_else(|| PathBuf::from("/usr/bin/sandbox-exec"))
}

/// Prove that a profile is applied here, by running one that must permit and one that must refuse.
///
/// A `sandbox-exec` on `PATH` is not a boundary: on a host where the profile is not applied — a
/// binary that is a stub, a policy language that no longer parses — the command reads the file and
/// the boundary is a claim. Two runs tell the cases apart without reading an error message, which a
/// host with another locale would spell differently. The first profile is `(allow default)` and the
/// read must succeed, which proves the binary starts and the policy language parses; the second is
/// `(deny default)(allow process-exec)` and the same read must fail, which proves the policy is
/// enforced.
///
/// The reader is `/bin/cat` and the file is `/private/etc/hosts`: both are always there, and the
/// file is one the host itself can read, so a read that succeeds under the deny means the profile
/// was ignored.
pub(super) async fn probe(binary: &Path) -> Result<()> {
    let permitted = run(binary, "(version 1)(allow default)")
        .await
        .map_err(|error| start_failure(&error))?;
    if !permitted.status.success() {
        return Err(Error::unsupported(format!(
            "sandbox-exec could not apply a profile on this host: {}",
            String::from_utf8_lossy(&permitted.stderr).trim()
        ))
        .at("seatbelt"));
    }

    let refused = run(binary, "(version 1)(deny default)(allow process-exec)")
        .await
        .map_err(|error| start_failure(&error))?;
    if refused.status.success() {
        return Err(Error::unsupported(
            "sandbox-exec ran a read the probe policy denies, so it is not applying the profile",
        )
        .at("seatbelt"));
    }

    Ok(())
}

/// Run one probe profile against a file the host itself can read.
async fn run(binary: &Path, policy: &str) -> std::io::Result<std::process::Output> {
    tokio::process::Command::new(binary)
        .arg("-p")
        .arg(policy)
        .arg("--")
        .arg("/bin/cat")
        .arg("/private/etc/hosts")
        .output()
        .await
}

/// A binary that cannot be started is the same failure whatever the profile says.
fn start_failure(error: &std::io::Error) -> Error {
    Error::unsupported(format!("sandbox-exec could not be started: {error}")).at("seatbelt")
}
