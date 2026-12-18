//! The rules the seatbelt profile exists to keep, asserted over the text it generates.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::path::{Path, PathBuf};

use super::profile::{Egress, Profile, default_base, probe};
use crate::error::ErrorKind;
use crate::sandbox::{Confine, Files, NetMode, NetPolicy, SessionSpec};

use super::Seatbelt;

fn profile(egress: Option<Egress>) -> Profile {
    Profile {
        binary: PathBuf::from("/usr/bin/sandbox-exec"),
        base: vec![PathBuf::from("/usr")],
        egress,
    }
}

/// A read list that covers the base runtime path without reading anything else.
fn narrowed() -> Files {
    Files {
        read: vec!["/usr".to_owned()],
        write: Vec::new(),
        read_only: true,
    }
}

#[test]
fn a_denied_network_emits_no_outbound_rule() {
    let policy = profile(None).policy(&narrowed(), NetMode::DenyAll).unwrap();
    assert!(policy.contains("(deny default)"), "{policy}");
    assert!(
        !policy.contains("network-outbound"),
        "a denied network must be the deny rather than a filter: {policy}"
    );
}

#[test]
fn a_narrowed_read_list_never_names_the_whole_host() {
    let policy = profile(None).policy(&narrowed(), NetMode::DenyAll).unwrap();
    assert!(
        policy.contains("(allow file-read* (subpath \"/usr\"))"),
        "{policy}"
    );
    assert!(
        !policy.contains("(subpath \"/\")"),
        "a narrowed read list must not widen to the host root: {policy}"
    );
    assert!(
        !policy.contains("file-write*"),
        "a read-only boundary must not permit a write: {policy}"
    );
}

#[test]
fn an_empty_read_list_reads_the_whole_host() {
    let files = Files {
        read_only: true,
        ..Files::default()
    };
    let policy = profile(None).policy(&files, NetMode::DenyAll).unwrap();
    assert!(
        policy.contains("(allow file-read* (subpath \"/\"))"),
        "{policy}"
    );
}

#[test]
fn the_root_directory_is_readable_even_when_the_read_list_is_narrowed() {
    // A process reads `/` itself on the way to the paths it was granted, and a subpath rule is not
    // a rule for the directory above it: without the literal the command dies before its first line.
    let policy = profile(None).policy(&narrowed(), NetMode::DenyAll).unwrap();
    assert!(
        policy.contains("(allow file-read* (literal \"/\"))"),
        "{policy}"
    );
}

#[test]
fn an_empty_write_list_writes_the_whole_host() {
    let files = Files::default();
    let policy = profile(None).policy(&files, NetMode::DenyAll).unwrap();
    assert!(
        policy.contains("(allow file-write* (subpath \"/\"))"),
        "{policy}"
    );
}

#[test]
fn a_read_list_that_omits_a_runtime_path_is_refused() {
    let scratch = std::env::temp_dir();
    let host = Profile {
        binary: PathBuf::from("/usr/bin/sandbox-exec"),
        base: vec![scratch.clone()],
        egress: None,
    };
    let error = host.policy(&narrowed(), NetMode::DenyAll).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("files.read"));
    assert!(
        error.message.contains(&scratch.display().to_string()),
        "the error must name the path that is not covered: {}",
        error.message
    );
}

#[test]
fn an_allow_list_names_exactly_one_loopback_address() {
    let egress = Egress { port: 43_211 };
    let policy = profile(Some(egress))
        .policy(&narrowed(), NetMode::AllowList)
        .unwrap();
    assert_eq!(policy.matches("network-outbound").count(), 1, "{policy}");
    assert!(
        policy.contains("(remote ip \"localhost:43211\")"),
        "{policy}"
    );
}

#[test]
fn a_proxy_mode_names_the_same_single_address() {
    let egress = Egress { port: 43_211 };
    let policy = profile(Some(egress))
        .policy(&narrowed(), NetMode::Proxy)
        .unwrap();
    assert_eq!(policy.matches("network-outbound").count(), 1, "{policy}");
    assert!(
        policy.contains("(remote ip \"localhost:43211\")"),
        "{policy}"
    );
}

#[test]
fn a_boundary_without_a_proxy_refuses_an_allow_list() {
    let error = profile(None)
        .policy(&narrowed(), NetMode::AllowList)
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("net.mode"));
}

#[test]
fn a_control_character_in_a_path_is_refused() {
    let files = Files {
        read: vec!["/usr".to_owned(), "/tmp/a\u{7}b".to_owned()],
        write: Vec::new(),
        read_only: true,
    };
    let error = profile(None).policy(&files, NetMode::DenyAll).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("files.read"));
}

#[test]
fn a_quote_in_a_path_is_escaped_rather_than_ending_the_literal() {
    let files = Files {
        read: vec!["/usr".to_owned(), "/tmp/a\"b\\c".to_owned()],
        write: Vec::new(),
        read_only: true,
    };
    let policy = profile(None).policy(&files, NetMode::DenyAll).unwrap();
    assert!(
        policy.contains("(subpath \"/tmp/a\\\"b\\\\c\")"),
        "a quote and a backslash must arrive escaped: {policy}"
    );
}

#[test]
fn the_default_network_posture_grants_networking_wholesale() {
    let policy = profile(None).policy(&narrowed(), NetMode::Default).unwrap();
    assert!(policy.contains("(allow network*)"), "{policy}");
    assert!(
        !policy.contains("network-outbound"),
        "Default is the absence of a posture, not a narrowing: {policy}"
    );
}

#[test]
fn a_default_network_that_names_an_allow_list_is_refused() {
    let net = NetPolicy {
        mode: NetMode::Default,
        allow_hosts: vec!["example.com".to_owned()],
        ..NetPolicy::default()
    };
    let error = net.validate().unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("net"));
}

#[test]
fn the_argv_applies_the_profile_inline_before_the_command() {
    let host = profile(None);
    let spec = SessionSpec {
        argv: vec!["/bin/echo".to_owned(), "ok".to_owned()],
        ..SessionSpec::default()
    };
    // The default confine now runs with no network posture, and the profile says so wholesale.
    let confine = Confine {
        net: NetPolicy {
            mode: NetMode::Default,
            ..NetPolicy::default()
        },
        ..Confine::default()
    };
    let argv = crate::sandbox::host::supervisor::Spawn::argv(&host, &spec, &confine).unwrap();
    assert_eq!(argv[0], "/usr/bin/sandbox-exec");
    assert_eq!(argv[1], "-p");
    assert!(argv[2].contains("(deny default)"), "{}", argv[2]);
    assert_eq!(argv[3], "--");
    assert_eq!(argv[4..], ["/bin/echo".to_owned(), "ok".to_owned()]);
}

#[test]
fn an_empty_command_is_refused() {
    let error = crate::sandbox::host::supervisor::Spawn::argv(
        &profile(None),
        &SessionSpec::default(),
        &Confine::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("argv"));
}

#[test]
fn the_base_paths_reported_are_the_ones_a_read_list_must_cover() {
    let host = Seatbelt::new().base(vec![PathBuf::from("/usr")]);
    assert_eq!(host.base_paths(), [PathBuf::from("/usr")]);
    assert!(
        !default_base().iter().any(|path| !path.exists()),
        "the default base must name paths this host has"
    );
}

/// A stand-in for `sandbox-exec`, since what is asserted is how this host reads its answer.
struct Fake(PathBuf);

impl Fake {
    fn new(body: &str) -> Self {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicU32, Ordering};

        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "purr-kit-sandbox-exec-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, body).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        Self(path)
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[tokio::test]
async fn a_direct_seatbelt_open_refuses_an_enforcement_it_cannot_keep() {
    use crate::sandbox::{Backend, Resources};

    let host = Seatbelt::new().binary("/purr-kit-definitely-missing-sandbox-exec");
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
        panic!("a direct seatbelt open must refuse a memory ceiling it cannot enforce");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert!(error.message.contains("memory ceiling"), "{error}");
}

#[tokio::test]
async fn a_missing_sandbox_exec_is_unsupported() {
    let error = probe(Path::new("/nonexistent/sandbox-exec"))
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("seatbelt"));
}

#[tokio::test]
async fn a_policy_the_tool_rejects_is_unsupported() {
    let tool = Fake::new("#!/bin/sh\necho 'sandbox-exec: profile syntax error' >&2\nexit 65\n");
    let error = probe(&tool.0).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("seatbelt"));
    assert!(
        error.message.contains("could not apply a profile"),
        "a rejected policy must read as a host that cannot apply one: {}",
        error.message
    );
    assert!(
        error.message.contains("profile syntax error"),
        "the first run's stderr must be in the message: {}",
        error.message
    );
}

#[tokio::test]
async fn a_stub_that_ignores_the_profile_is_caught_by_the_second_run() {
    let tool = Fake::new("#!/bin/sh\nexit 0\n");
    let error = probe(&tool.0).await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(error.field.as_deref(), Some("seatbelt"));
    assert!(
        error.message.contains("is not applying the profile"),
        "a read the policy denies must not be admitted as a boundary: {}",
        error.message
    );
}

#[tokio::test]
async fn a_probe_that_permits_then_refuses_lets_the_boundary_through() {
    let tool = Fake::new(
        "#!/bin/sh\ncase \"$2\" in \"(version 1)(allow default)\") exit 0;; esac\nexit 1\n",
    );
    assert!(probe(&tool.0).await.is_ok());
}
