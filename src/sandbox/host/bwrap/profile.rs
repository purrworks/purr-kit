//! The boundary a bwrap session runs with: the mounts, the namespaces, and the argv.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use super::super::supervisor::Spawn;
use super::proxy::{PROXY_DIR, ProxyEndpoint};
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::files::clean;
use crate::sandbox::{
    BackendCapabilities, Confine, Enforcement, Files, NetMode, SessionFeatures, SessionSpec,
};

/// The paths a command needs before it can run in an otherwise empty root.
pub(super) const DEFAULT_BASE: [&str; 6] = ["/usr", "/bin", "/lib", "/lib64", "/etc", "/nix/store"];

/// How long the bridge waits for its own listener before the session is refused.
///
/// Two hundred attempts fifty milliseconds apart: long enough for a cold `socat` to bind, short
/// enough that a bridge which cannot start ends the session instead of hanging it.
const PROBE_RETRIES: u32 = 200;
const PROBE_INTERVAL: &str = "0.05";

/// The host's half of the supervisor: its claims, and the bwrap command line.
#[derive(Clone)]
pub(super) struct Profile {
    pub(super) binary: PathBuf,
    pub(super) base: Vec<PathBuf>,
    pub(super) proxy: Option<ProxyEndpoint>,
}

impl Profile {
    /// What this host claims to enforce, before a process exists.
    pub(super) fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            enforcement: Enforcement {
                // The environment and the output cap are the supervisor's, not bwrap's. The file
                // boundary is the mounts this host builds; the network postures are a new network
                // namespace, with a host-side proxy for the two that need one.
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

    /// The mounts a bwrap session gets, before the host adds the proxy's socket directory.
    ///
    /// A write root is bound after the read roots that cover it, so it is writable where the
    /// boundary says so and read-only everywhere else.
    pub(super) fn mounts(&self, files: &Files) -> Result<Vec<String>> {
        let mut argv = Vec::new();
        // An empty read list means "all", and an empty write list means all of it is writable. Those
        // are one mount of the host root, read-only or writable; a narrowed boundary starts from an
        // empty root and adds each root explicitly, after checking the runtime paths are among them.
        if files.read.is_empty() {
            let flag = if !files.read_only && files.write.is_empty() {
                "--bind"
            } else {
                "--ro-bind"
            };
            bind(&mut argv, flag, Path::new("/"));
        } else {
            argv.extend(["--tmpfs", "/"].map(str::to_owned));
            for base in &self.base {
                if !base.exists() {
                    continue;
                }
                if !covered(&files.read, base) {
                    return Err(Error::invalid(format!(
                        "Confine::files.read must cover the bwrap runtime path {:?}",
                        base.display()
                    ))
                    .at("files.read"));
                }
                bind(&mut argv, "--ro-bind", base);
            }
            for read in &files.read {
                bind(&mut argv, "--ro-bind", Path::new(read));
            }
        }

        if !files.read_only {
            // A write root is a bind like any other, including `/tmp`: a tmpfs over it would be a
            // write the boundary did not name, and would hide the host path the boundary did name.
            for write in &files.write {
                bind(&mut argv, "--bind", Path::new(write));
            }
        }

        argv.extend(["--proc", "/proc"].map(str::to_owned));
        argv.extend(["--dev", "/dev"].map(str::to_owned));
        Ok(argv)
    }
}

impl Spawn for Profile {
    fn capabilities(&self) -> BackendCapabilities {
        Profile::capabilities(self)
    }

    fn argv(&self, spec: &SessionSpec, confine: &Confine) -> Result<Vec<String>> {
        let files = confine.files.normalized()?;

        if spec.argv.is_empty() {
            return Err(Error::invalid("a session needs a command").at("argv"));
        }
        confine.net.validate()?;
        // `open` starts a proxy for the two modes that need one. A profile without it would be a
        // boundary this host forgot to build, so it is refused rather than run with no egress
        // boundary at all.
        if matches!(confine.net.mode, NetMode::AllowList | NetMode::Proxy) && self.proxy.is_none() {
            return Err(Error::unsupported(
                "this bwrap host has no egress proxy, so it cannot enforce this network mode",
            )
            .at("net.mode"));
        }

        let work_dir = match &spec.options.work_dir {
            Some(work_dir) => {
                if !Path::new(work_dir).is_absolute() {
                    return Err(Error::invalid(
                        "a bwrap session's working directory must be absolute",
                    )
                    .at("options.work_dir"));
                }
                // Cleaned before the roots are checked and passed cleaned to `--chdir`, so `..`
                // cannot pass a prefix check and then resolve outside the mounted roots.
                let work_dir = clean(work_dir);
                if !files.read.is_empty()
                    && !covered(&files.read, Path::new(&work_dir))
                    && !covered(&files.write, Path::new(&work_dir))
                {
                    return Err(Error::invalid(
                        "the working directory is outside this boundary's readable roots",
                    )
                    .at("options.work_dir"));
                }
                Some(work_dir)
            }
            None => None,
        };

        let mut argv = vec![self.binary.to_string_lossy().into_owned()];
        argv.extend(namespace_args(confine.net.mode));
        argv.extend(self.mounts(&files)?);

        // A profile that carries a proxy endpoint is only built for the two modes that use it. A
        // profile passed to `argv` for another mode must not gain the mount or the environment.
        let proxy = if matches!(confine.net.mode, NetMode::AllowList | NetMode::Proxy) {
            self.proxy.as_ref()
        } else {
            None
        };

        // The proxy's socket directory is the host's, not the caller's: it is mounted read-only so
        // a read-only boundary does not gain a writable hole. It is mounted after `--dev`, which is
        // the writable parent its mount point is created in.
        if let Some(proxy) = proxy {
            argv.push("--ro-bind".to_owned());
            argv.push(proxy.host_dir.to_string_lossy().into_owned());
            argv.push(PROXY_DIR.to_owned());
        }

        if let Some(work_dir) = work_dir {
            argv.push("--chdir".to_owned());
            argv.push(work_dir.clone());
        }

        match proxy {
            Some(proxy) => {
                for name in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"] {
                    argv.push("--setenv".to_owned());
                    argv.push(name.to_owned());
                    argv.push(proxy.url.clone());
                }
                argv.push("--setenv".to_owned());
                argv.push("NO_PROXY".to_owned());
                argv.push("127.0.0.1,localhost".to_owned());

                argv.push("--".to_owned());
                argv.push(proxy.shell.to_string_lossy().into_owned());
                argv.push("-c".to_owned());
                // A first request can reach the bridge before `socat` has bound the loopback port,
                // so the command starts only once the listener accepts. The probe is an empty
                // request: the proxy answers 400 and closes, which costs the origin nothing.
                // `socat`'s own retry is the wait, so the boundary needs no `sleep` and a bridge
                // that never binds ends the session with a message rather than spinning forever.
                argv.push(format!(
                    "{} TCP-LISTEN:{},bind=127.0.0.1,reuseaddr,fork UNIX-CONNECT:{} >/dev/null 2>&1 & \
                     {} -u /dev/null TCP:127.0.0.1:{},retry={PROBE_RETRIES},interval={PROBE_INTERVAL} 2>/dev/null \
                     || {{ echo 'purr-kit: the egress bridge did not start' >&2; exit 1; }}; exec \"$@\"",
                    shell_quote(&proxy.socat),
                    proxy.port,
                    shell_quote(Path::new(&proxy.socket)),
                    shell_quote(&proxy.socat),
                    proxy.port,
                ));
                argv.push("purr-kit-proxy".to_owned());
                // The bridge shell runs with the session's environment, which is empty, so its
                // `exec` would search a `PATH` that is not there. The host resolves a bare program
                // against its own `PATH` before it execs, so the bridge is handed that answer.
                argv.push(resolved(&spec.argv[0]));
                argv.extend(spec.argv.iter().skip(1).cloned());
            }
            None => {
                argv.push("--".to_owned());
                argv.extend(spec.argv.iter().cloned());
            }
        }
        Ok(argv)
    }
}

/// The path a bare program names on this host, or the name itself when it names nothing.
///
/// The lookup is the one the host's own spawn does for a program without a slash, made here because
/// the bridge shell cannot make it: its environment, and so its `PATH`, is the session's.
pub(super) fn resolved(program: &str) -> String {
    if program.contains('/') {
        return program.to_owned();
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    resolve_in(program, &path).map_or_else(
        || program.to_owned(),
        |found| found.to_string_lossy().into_owned(),
    )
}

/// Find `program` in a `PATH` value, as `execvp` would: the first executable file.
pub(super) fn resolve_in(program: &str, path: &OsStr) -> Option<PathBuf> {
    std::env::split_paths(path)
        .map(|dir| dir.join(program))
        .find(|candidate| is_executable(candidate))
}

/// Whether this host can execute `path` as a program.
///
/// `is_file` alone accepts a non-executable script, which `execvp` skips and a shell fails on. The
/// Unix executable bit is what the lookup checks, matching the spawn's own `execvp` search.
#[cfg(unix)]
pub(super) fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    path.is_file()
        && path
            .metadata()
            .is_ok_and(|metadata| metadata.permissions().mode() & 0o111 != 0)
}

/// Whether this host can execute `path` as a program.
#[cfg(not(unix))]
pub(super) fn is_executable(path: &Path) -> bool {
    path.is_file()
}

pub(super) fn default_base() -> Vec<PathBuf> {
    DEFAULT_BASE
        .into_iter()
        .map(PathBuf::from)
        .filter(|path| path.exists())
        .collect()
}

fn bind(argv: &mut Vec<String>, flag: &str, path: &Path) {
    let path = path.to_string_lossy().into_owned();
    argv.push(flag.to_owned());
    argv.push(path.clone());
    argv.push(path);
}

/// Whether one of the roots covers `path` as a subtree.
fn covered(roots: &[String], path: &Path) -> bool {
    let path = path.to_string_lossy();
    roots.iter().any(|root| {
        root == "/"
            || path == root.as_str()
            || (path.starts_with(root) && path.as_bytes().get(root.len()) == Some(&b'/'))
    })
}

/// The namespaces every bwrap session gets.
pub(super) fn namespace_args(mode: NetMode) -> Vec<String> {
    let mut argv: Vec<String> = [
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
    ]
    .map(str::to_owned)
    .to_vec();
    // `Default` leaves networking to the host. The three postures this host can enforce all need a
    // namespace, even when a host-side proxy is the only thing reachable inside it.
    if mode != NetMode::Default {
        argv.push("--unshare-net".to_owned());
    }
    argv.extend(["--cap-drop", "ALL"].map(str::to_owned));
    argv
}

/// Quote one path for the shell that starts the bridge.
pub(super) fn shell_quote(path: &Path) -> String {
    format!("'{}'", path.to_string_lossy().replace('\'', "'\\''"))
}

/// The bridge tools a proxy mode needs inside the sandbox.
pub(super) struct ProxyTools {
    pub(super) socat: PathBuf,
    pub(super) shell: PathBuf,
}

/// Prove that the sandbox can run `socat` and a shell before a session asks it to.
///
/// The check runs inside the same mounts the session will have, so a `socat` the read list hides is
/// refused here. That is the difference between a boundary and a hope: a host with the binary on
/// `PATH` but not inside the empty root cannot enforce `AllowList` or `Proxy`.
pub(super) async fn probe_tools(profile: &Profile, confine: &Confine) -> Result<ProxyTools> {
    let files = confine.files.normalized()?;
    let socat = find_program("socat").ok_or_else(|| {
        Error::unsupported(
            "allow-list and proxy network modes need the `socat` bridge, and this host has no socat on PATH",
        )
        .at("net.mode")
    })?;
    let shell = find_program("sh").unwrap_or_else(|| PathBuf::from("/bin/sh"));

    let mut command = tokio::process::Command::new(&profile.binary);
    command.args(namespace_args(confine.net.mode));
    command.args(profile.mounts(&files)?);
    command.arg("--");
    command.arg(&shell);
    command.arg("-c");
    command.arg(format!(
        "test -x {} && test -x {}",
        shell_quote(&shell),
        shell_quote(&socat)
    ));

    let output = command.output().await.map_err(|error| {
        Error::new(
            ErrorKind::Unavailable,
            format!("bwrap could not probe the egress bridge tools: {error}"),
        )
        .at("bwrap")
    })?;
    if output.status.success() {
        return Ok(ProxyTools { socat, shell });
    }
    Err(Error::unsupported(format!(
        "allow-list and proxy network modes need `socat` and a shell inside the sandbox, and this boundary cannot run them: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    ))
    .at("net.mode"))
}

/// Find a program on this host and resolve its symlinks.
///
/// A NixOS profile puts `socat` under `/run/current-system/sw/bin` and its target under `/nix/store`;
/// the base runtime binds the store, not `/run`, so the resolved path is the one the sandbox can
/// actually execute.
fn find_program(name: &str) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(path) = std::env::var_os("PATH") {
        candidates.extend(std::env::split_paths(&path).map(|dir| dir.join(name)));
    }
    for dir in [
        "/usr/bin",
        "/bin",
        "/usr/local/bin",
        "/run/current-system/sw/bin",
    ] {
        candidates.push(PathBuf::from(dir).join(name));
    }
    candidates.into_iter().find_map(|candidate| {
        if !is_executable(&candidate) {
            return None;
        }
        Some(std::fs::canonicalize(&candidate).unwrap_or(candidate))
    })
}

/// Prove that bwrap can actually open the namespaces this host asks for.
///
/// A binary on `PATH` is not enough: a container without user namespaces, a kernel that disables
/// them, or a setuid installation the host cannot use all answer `--version` and fail the first
/// session. The probe runs the same namespace flags as a real call, with the host root mounted
/// read-only, so `open` fails where an operator can act on it instead of on the first command.
///
/// It takes the mode and calls [`namespace_args`] rather than repeating the flags, so a flag added
/// to a session is a flag `open` has already run.
pub(super) async fn probe(binary: &Path, mode: NetMode) -> Result<()> {
    let mut command = tokio::process::Command::new(binary);
    command.args(namespace_args(mode));
    command.args([
        "--ro-bind",
        "/",
        "/",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--",
        "true",
    ]);

    let output = command.output().await.map_err(|error| {
        Error::new(
            ErrorKind::Unavailable,
            format!("bwrap could not be started: {error}"),
        )
        .at("bwrap")
    })?;
    if output.status.success() {
        return Ok(());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    Err(Error::new(
        ErrorKind::Unsupported,
        format!(
            "bwrap could not open a session on this host: {}",
            stderr.trim()
        ),
    )
    .at("bwrap"))
}
