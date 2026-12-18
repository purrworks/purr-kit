//! What the bwrap host promises before a process exists.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::path::PathBuf;

use super::profile::{Profile, is_executable, namespace_args, resolve_in, resolved, shell_quote};
use super::proxy::{PROXY_DIR, ProxyEndpoint};
use super::*;
use crate::error::ErrorKind;
use crate::sandbox::{Files, NetMode, NetPolicy, Resources, SessionSpec};

fn profile() -> Profile {
    Profile {
        binary: PathBuf::from("bwrap"),
        base: vec![PathBuf::from("/usr")],
        proxy: None,
    }
}

const PROXY_URL: &str = "http://0123456789abcdef0123456789abcdef@127.0.0.1:18080";

fn proxied() -> Profile {
    Profile {
        binary: PathBuf::from("bwrap"),
        base: vec![PathBuf::from("/usr")],
        proxy: Some(ProxyEndpoint {
            host_dir: PathBuf::from("/tmp/purr-kit-proxy"),
            socket: format!("{PROXY_DIR}/egress.sock"),
            port: 18_080,
            url: PROXY_URL.to_owned(),
            socat: PathBuf::from("/usr/bin/socat"),
            shell: PathBuf::from("/bin/sh"),
        }),
    }
}

fn spec(argv: &[&str]) -> SessionSpec {
    SessionSpec {
        id: "test".to_owned(),
        argv: argv.iter().map(|argument| (*argument).to_owned()).collect(),
        ..SessionSpec::default()
    }
}

fn confine(read: &[&str], write: &[&str], read_only: bool) -> Confine {
    Confine {
        files: Files {
            read: read.iter().map(|path| (*path).to_owned()).collect(),
            write: write.iter().map(|path| (*path).to_owned()).collect(),
            read_only,
        },
        ..Confine::default()
    }
}

fn has_pair(argv: &[String], flag: &str, path: &str) -> bool {
    argv.windows(3)
        .any(|window| window[0] == flag && window[1] == path && window[2] == path)
}

fn has_value(argv: &[String], flag: &str, value: &str) -> bool {
    argv.windows(2)
        .any(|window| window[0] == flag && window[1] == value)
}

fn has_bind(argv: &[String], flag: &str, source: &str, destination: &str) -> bool {
    argv.windows(3)
        .any(|window| window[0] == flag && window[1] == source && window[2] == destination)
}

fn has_env(argv: &[String], name: &str, value: &str) -> bool {
    argv.windows(3)
        .any(|window| window[0] == "--setenv" && window[1] == name && window[2] == value)
}

#[test]
fn a_write_root_is_a_writable_bind() {
    let argv = profile()
        .argv(
            &spec(&["sh"]),
            &confine(&["/usr", "/work"], &["/work"], false),
        )
        .unwrap();

    assert!(has_pair(&argv, "--bind", "/work"), "{argv:?}");
    assert!(has_pair(&argv, "--ro-bind", "/usr"), "{argv:?}");
}

#[test]
fn a_read_root_is_a_read_only_bind() {
    let argv = profile()
        .argv(
            &spec(&["sh"]),
            &confine(&["/usr", "/data", "/work"], &["/work"], false),
        )
        .unwrap();

    assert!(has_pair(&argv, "--ro-bind", "/data"), "{argv:?}");
    assert!(!has_pair(&argv, "--bind", "/data"), "{argv:?}");
}

#[test]
fn a_denied_network_unshares_it() {
    let mut confine = confine(&[], &[], false);
    confine.net = NetPolicy {
        mode: NetMode::DenyAll,
        ..NetPolicy::default()
    };

    let argv = profile().argv(&spec(&["sh"]), &confine).unwrap();

    assert!(argv.iter().any(|argument| argument == "--unshare-net"));
}

#[test]
fn an_allow_list_is_refused_rather_than_run_without_it() {
    let mut confine = confine(&[], &[], false);
    confine.net = NetPolicy {
        mode: NetMode::AllowList,
        ..NetPolicy::default()
    };

    let error = profile().argv(&spec(&["sh"]), &confine).unwrap_err();

    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("net.mode"));
}

#[test]
fn a_network_rule_without_a_mode_is_refused() {
    let mut confine = confine(&[], &[], false);
    confine.net = NetPolicy {
        allow_hosts: vec!["example.com".to_owned()],
        ..NetPolicy::default()
    };

    let error = profile().argv(&spec(&["sh"]), &confine).unwrap_err();

    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("net"));
}

#[test]
fn a_base_path_must_be_covered_by_the_read_list() {
    let error = profile()
        .argv(&spec(&["sh"]), &confine(&["/data"], &["/data"], false))
        .unwrap_err();

    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("files.read"));
    assert!(error.message.contains("/usr"), "{error}");
}

#[test]
fn a_base_path_that_does_not_exist_is_skipped() {
    let profile = Profile {
        binary: PathBuf::from("bwrap"),
        base: vec![PathBuf::from("/definitely/not/a/runtime")],
        proxy: None,
    };

    let argv = profile
        .argv(&spec(&["sh"]), &confine(&["/data"], &["/data"], false))
        .unwrap();

    assert!(
        !argv
            .iter()
            .any(|argument| argument == "/definitely/not/a/runtime")
    );
}

#[test]
fn a_workdir_must_be_absolute() {
    let mut spec = spec(&["sh"]);
    spec.options.work_dir = Some("relative".to_owned());

    let error = profile()
        .argv(&spec, &confine(&["/data"], &["/data"], false))
        .unwrap_err();

    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("options.work_dir"));
}

#[test]
fn a_workdir_outside_the_reads_is_refused() {
    let mut spec = spec(&["sh"]);
    spec.options.work_dir = Some("/etc".to_owned());

    let error = profile()
        .argv(&spec, &confine(&["/data"], &["/data"], false))
        .unwrap_err();

    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("options.work_dir"));
}

#[test]
fn a_workdir_that_escapes_the_reads_through_dot_dot_is_refused() {
    let mut spec = spec(&["sh"]);
    spec.options.work_dir = Some("/data/../etc".to_owned());

    let error = profile()
        .argv(&spec, &confine(&["/data"], &["/data"], false))
        .unwrap_err();

    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("options.work_dir"));
}

#[test]
fn a_workdir_inside_the_reads_is_passed_lexically_clean() {
    let profile = Profile {
        base: Vec::new(),
        ..profile()
    };
    let mut spec = spec(&["sh"]);
    spec.options.work_dir = Some("/data/sub/../work".to_owned());

    let argv = profile
        .argv(&spec, &confine(&["/data"], &["/data"], false))
        .unwrap();

    assert!(has_value(&argv, "--chdir", "/data/work"), "{argv:?}");
}

#[cfg(unix)]
#[test]
fn a_program_lookup_skips_a_file_without_an_executable_bit() {
    use std::os::unix::fs::PermissionsExt;

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("bwrap-exec-{}", std::process::id()));
    let first = dir.join("first");
    let second = dir.join("second");
    std::fs::create_dir_all(&first).unwrap();
    std::fs::create_dir_all(&second).unwrap();
    let plain = first.join("tool");
    let runnable = second.join("tool");
    std::fs::write(&plain, "#!/bin/sh\n").unwrap();
    std::fs::set_permissions(&plain, std::fs::Permissions::from_mode(0o644)).unwrap();
    std::fs::write(&runnable, "#!/bin/sh\n").unwrap();
    std::fs::set_permissions(&runnable, std::fs::Permissions::from_mode(0o755)).unwrap();

    assert!(
        !is_executable(&plain),
        "a non-executable file is not a program"
    );
    assert!(is_executable(&runnable));
    let path = std::env::join_paths([&first, &second]).unwrap();
    assert_eq!(resolve_in("tool", &path), Some(runnable));
    let only_plain = std::env::join_paths([&first]).unwrap();
    assert_eq!(resolve_in("tool", &only_plain), None);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_read_only_boundary_binds_the_whole_host_read_only() {
    let argv = profile()
        .argv(&spec(&["sh"]), &confine(&[], &[], true))
        .unwrap();

    assert!(has_pair(&argv, "--ro-bind", "/"), "{argv:?}");
    assert!(
        !argv.iter().any(|argument| argument == "--bind"),
        "{argv:?}"
    );
    // No tmpfs: a writable mount the boundary did not ask for is exactly what read-only forbids.
    assert!(
        !argv.iter().any(|argument| argument == "--tmpfs"),
        "{argv:?}"
    );
}

#[test]
fn an_empty_write_list_makes_the_whole_host_writable() {
    // `Files::write` empty means "all", so the mount is the read-only one with `--bind` instead.
    let argv = profile()
        .argv(&spec(&["sh"]), &confine(&[], &[], false))
        .unwrap();

    assert!(has_pair(&argv, "--bind", "/"), "{argv:?}");
    assert!(!has_pair(&argv, "--ro-bind", "/"), "{argv:?}");
}

#[test]
fn a_write_root_under_tmp_is_a_bind_not_a_tmpfs() {
    // No runtime paths, so the read list can be `/tmp` alone; the write root under it is the
    // boundary, and a tmpfs over `/tmp` would hide it.
    let profile = Profile {
        base: Vec::new(),
        ..profile()
    };
    let argv = profile
        .argv(&spec(&["sh"]), &confine(&["/tmp"], &["/tmp/work"], false))
        .unwrap();

    assert!(has_pair(&argv, "--ro-bind", "/tmp"), "{argv:?}");
    assert!(has_pair(&argv, "--bind", "/tmp/work"), "{argv:?}");
    // A tmpfs over `/tmp` would hide the very root this boundary named, and be a write nothing
    // declared.
    assert!(!has_value(&argv, "--tmpfs", "/tmp"), "{argv:?}");
}

#[test]
fn the_command_follows_a_double_dash() {
    let argv = profile()
        .argv(&spec(&["sh", "-c", "true"]), &confine(&[], &[], false))
        .unwrap();

    assert!(argv.windows(4).any(|window| {
        window[0] == "--" && window[1] == "sh" && window[2] == "-c" && window[3] == "true"
    }));
}

#[test]
fn the_network_postures_this_host_claims_are_the_three_it_can_keep() {
    let capabilities = profile().capabilities();

    assert_eq!(
        capabilities.enforcement.net_modes,
        vec![NetMode::DenyAll, NetMode::AllowList, NetMode::Proxy]
    );
    assert!(capabilities.enforcement.filesystem_bounds);
    assert!(capabilities.enforcement.env_allow_list);
    assert!(capabilities.enforcement.max_output_bytes);
}

#[test]
fn a_default_network_does_not_unshare_net() {
    let argv = profile()
        .argv(&spec(&["sh"]), &confine(&[], &[], false))
        .unwrap();

    assert!(!argv.iter().any(|argument| argument == "--unshare-net"));
    assert!(!argv.iter().any(|argument| argument == PROXY_DIR));
}

#[test]
fn an_allow_list_builds_the_loopback_bridge() {
    let mut confine = confine(&[], &[], false);
    confine.net = NetPolicy {
        mode: NetMode::AllowList,
        allow_hosts: vec!["example.com".to_owned()],
        ..NetPolicy::default()
    };

    let argv = proxied()
        .argv(&spec(&["sh", "-c", "true"]), &confine)
        .unwrap();

    assert!(argv.iter().any(|argument| argument == "--unshare-net"));
    assert!(
        has_bind(&argv, "--ro-bind", "/tmp/purr-kit-proxy", PROXY_DIR),
        "{argv:?}"
    );
    assert!(has_env(&argv, "HTTP_PROXY", PROXY_URL));
    assert!(has_env(&argv, "HTTPS_PROXY", PROXY_URL));
    assert!(has_env(&argv, "ALL_PROXY", PROXY_URL));
    assert!(has_env(&argv, "NO_PROXY", "127.0.0.1,localhost"));

    let script = argv
        .iter()
        .find(|argument| argument.contains("TCP-LISTEN:18080"))
        .unwrap_or_else(|| panic!("no bridge script in {argv:?}"));
    assert!(script.contains(&format!("UNIX-CONNECT:'{PROXY_DIR}/egress.sock'")));
    assert!(script.contains("exec \"$@\""));
    assert!(script.contains("socat"));
    assert!(
        script.contains("retry="),
        "the bridge waits with socat's own retry: {script}"
    );
    assert!(
        !script.contains("sleep"),
        "a narrowed boundary has no `sleep` to wait with: {script}"
    );
    assert!(
        argv.windows(4).any(|window| {
            window[0] == "purr-kit-proxy"
                && window[1] == resolved("sh")
                && window[2] == "-c"
                && window[3] == "true"
        }),
        "the original argv follows the bridge's positional arguments: {argv:?}"
    );
}

#[test]
fn a_bare_program_is_resolved_the_way_the_spawn_would_resolve_it() {
    assert_eq!(resolved("/usr/bin/thing"), "/usr/bin/thing");
    assert_eq!(
        resolved("purr-kit-not-a-program"),
        "purr-kit-not-a-program",
        "a name nothing answers keeps the failure for the exec to report"
    );
}

#[test]
fn a_proxy_mode_builds_the_loopback_bridge() {
    let mut confine = confine(&[], &[], false);
    confine.net = NetPolicy {
        mode: NetMode::Proxy,
        proxy: Some("http://proxy.example:3128".to_owned()),
        ..NetPolicy::default()
    };

    let argv = proxied().argv(&spec(&["sh"]), &confine).unwrap();

    assert!(argv.iter().any(|argument| argument == "--unshare-net"));
    assert!(has_bind(
        &argv,
        "--ro-bind",
        "/tmp/purr-kit-proxy",
        PROXY_DIR
    ));
    assert!(has_env(&argv, "HTTP_PROXY", PROXY_URL));
}

#[test]
fn an_allow_list_without_an_upstream_proxy_is_refused() {
    let mut confine = confine(&[], &[], false);
    confine.net = NetPolicy {
        mode: NetMode::AllowList,
        proxy: Some("http://proxy.example:3128".to_owned()),
        ..NetPolicy::default()
    };

    let error = proxied().argv(&spec(&["sh"]), &confine).unwrap_err();

    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("net.proxy"));
}

#[test]
fn a_proxy_mode_without_an_upstream_is_refused() {
    let mut confine = confine(&[], &[], false);
    confine.net = NetPolicy {
        mode: NetMode::Proxy,
        ..NetPolicy::default()
    };

    let error = proxied().argv(&spec(&["sh"]), &confine).unwrap_err();

    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("net.proxy"));
}

#[test]
fn a_denied_network_has_no_proxy_mount() {
    let mut confine = confine(&[], &[], false);
    confine.net = NetPolicy {
        mode: NetMode::DenyAll,
        ..NetPolicy::default()
    };

    let argv = proxied().argv(&spec(&["sh"]), &confine).unwrap();

    assert!(argv.iter().any(|argument| argument == "--unshare-net"));
    assert!(!argv.iter().any(|argument| argument == PROXY_DIR));
    assert!(!argv.iter().any(|argument| argument == "--setenv"));
}

#[test]
fn the_runtime_paths_are_visible_before_a_boundary_is_built() {
    let host = Bwrap::new();

    assert!(!host.base_paths().is_empty());
    assert!(host.base_paths().iter().all(|path| path.is_absolute()));
}

#[test]
fn a_boundary_without_a_runtime_is_refused_rather_than_panicking() {
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use crate::sandbox::Sandbox;

    // The probe and the supervisor both spawn tasks, and `tokio::spawn` outside a runtime panics
    // rather than failing, so a host that did not check would take the caller's process down instead
    // of answering. Polled once with a no-op waker, which is enough: the refusal is the first thing
    // `open` does.
    let sandbox = Sandbox::new(Bwrap::new());
    let confine = Confine::default();
    let mut open = pin!(sandbox.open(&confine));
    let mut context = Context::from_waker(Waker::noop());
    match open.as_mut().poll(&mut context) {
        Poll::Ready(Err(error)) => {
            assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
            assert_eq!(error.field.as_deref(), Some("runtime"), "{error:?}");
        }
        Poll::Ready(Ok(_)) => panic!("a boundary was opened without a runtime"),
        Poll::Pending => panic!("open parked instead of refusing a missing runtime"),
    }
}

#[tokio::test]
async fn a_direct_bwrap_open_refuses_an_enforcement_it_cannot_keep() {
    use crate::sandbox::Backend;

    // A direct call skips `Sandbox::open`; the capability gate must still run, and before the probe
    // so an unsupported boundary reports its own dimension rather than a missing binary.
    let host = Bwrap::new().binary("/purr-kit-definitely-missing-bwrap");
    let Err(error) = host
        .open(&Confine {
            resources: Resources {
                memory_bytes: Some(1 << 30),
                ..Resources::default()
            },
            ..Confine::default()
        })
        .await
    else {
        panic!("a direct bwrap open must refuse a memory ceiling it cannot enforce");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert!(error.message.contains("memory ceiling"), "{error}");

    let Err(error) = host
        .open(&Confine {
            exec: crate::sandbox::ExecPolicy {
                timeout_millis: Some(1_000),
                ..crate::sandbox::ExecPolicy::default()
            },
            ..Confine::default()
        })
        .await
    else {
        panic!("a direct bwrap open must refuse a deadline it cannot enforce");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("exec.timeout_millis"));
}

#[tokio::test]
async fn an_open_boundary_validates_its_mounts_before_it_probes() {
    use crate::sandbox::Backend;

    // `/` always exists, so the mount list is invalid whatever runtime paths this machine carries;
    // and it is checked before the probe, so the error is the mount's rather than the binary's.
    let host = Bwrap::new().base([PathBuf::from("/")]);
    let Err(error) = host.open(&confine(&["/data"], &["/data"], false)).await else {
        panic!("an invalid mount list must be refused at open");
    };

    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("files.read"), "{error:?}");
}

#[tokio::test]
async fn a_root_that_does_not_exist_is_refused_at_open_before_the_probe() {
    use crate::sandbox::Backend;

    // No base paths, so coverage succeeds and the existence check is what answers; no real bwrap is
    // needed because the refusal is before the probe.
    let host = Bwrap::new().base([]);
    let missing = "/purr-kit-definitely-missing-root";
    let Err(error) = host.open(&confine(&[missing], &[missing], false)).await else {
        panic!("a nonexistent bind root was accepted");
    };
    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("files.read"), "{error:?}");
}

#[tokio::test]
async fn the_probe_asks_for_the_namespaces_a_session_will_get() {
    use std::os::unix::fs::PermissionsExt;

    use crate::sandbox::Backend;

    // A fake `bwrap` that records the command line the probe ran: `open` only reads a binary's exit
    // status, so what it asked for is visible only from the binary's own side. A flag that reached
    // the session but not the probe would be a flag nobody tested against this host's kernel.
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("bwrap-probe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let record = dir.join("argv");
    let binary = dir.join("bwrap");
    std::fs::write(
        &binary,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > {}\n",
            shell_quote(&record)
        ),
    )
    .unwrap();
    std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();

    let host = Bwrap::new().binary(binary);
    let denied = Confine {
        net: NetPolicy {
            mode: NetMode::DenyAll,
            ..NetPolicy::default()
        },
        files: Files {
            read_only: true,
            ..Files::default()
        },
        ..Confine::default()
    };
    host.open(&denied).await.unwrap();

    let recorded: Vec<String> = std::fs::read_to_string(&record)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    let namespaces = namespace_args(NetMode::DenyAll);
    assert_eq!(
        &recorded[..namespaces.len()],
        &namespaces[..],
        "the probe ran: {recorded:?}"
    );
    assert!(
        recorded.contains(&"--unshare-net".to_owned()),
        "a denied network was probed without its namespace: {recorded:?}"
    );
    assert!(has_pair(&recorded, "--ro-bind", "/"), "{recorded:?}");

    std::fs::remove_dir_all(&dir).unwrap();
}
