//! The supervisor's own gate, asserted without going through `Sandbox`.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::sync::Arc;

use super::{Spawn, Supervisor};
use crate::error::{ErrorKind, Result};
use crate::sandbox::{
    Backend, BackendCapabilities, Confine, Enforcement, Files, SessionFeatures, SessionSpec,
};

/// A spawn with no confinement, like the local host, so the supervisor itself decides what is
/// enforceable.
struct Plain;

impl Spawn for Plain {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            enforcement: Enforcement {
                env_allow_list: true,
                max_output_bytes: true,
                ..Enforcement::default()
            },
            features: SessionFeatures {
                signal: true,
                ..SessionFeatures::default()
            },
        }
    }

    fn argv(&self, spec: &SessionSpec, _confine: &Confine) -> Result<Vec<String>> {
        Ok(spec.argv.clone())
    }
}

#[tokio::test]
async fn a_direct_supervisor_open_refuses_a_boundary_its_spawn_cannot_keep() {
    let supervisor = Supervisor::new(Arc::new(Plain));
    let Err(error) = supervisor
        .open(&Confine {
            files: Files::read_only(),
            ..Confine::default()
        })
        .await
    else {
        panic!("a direct supervisor open must refuse a boundary its spawn cannot enforce");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert!(error.message.contains("file boundary"), "{error}");
}

#[cfg(unix)]
#[tokio::test]
async fn a_session_listing_never_shows_the_wrappers_token() {
    struct Wrapped;

    impl Spawn for Wrapped {
        fn capabilities(&self) -> BackendCapabilities {
            Plain.capabilities()
        }

        fn argv(&self, spec: &SessionSpec, _confine: &Confine) -> Result<Vec<String>> {
            let mut argv = spec.argv.clone();
            argv.push("--proxy-token".to_owned());
            argv.push("boundary-secret-token".to_owned());
            Ok(argv)
        }
    }

    let sleep = std::env::var_os("PATH")
        .and_then(|path| {
            std::env::split_paths(&path)
                .map(|dir| dir.join("sleep"))
                .find(|candidate| candidate.is_file())
        })
        .or_else(|| {
            ["/bin", "/usr/bin"]
                .into_iter()
                .map(|dir| std::path::Path::new(dir).join("sleep"))
                .find(|candidate| candidate.is_file())
        })
        .map_or_else(
            || "sleep".to_owned(),
            |path| path.to_string_lossy().into_owned(),
        );

    let manager = Supervisor::new(Arc::new(Wrapped))
        .open(&Confine::default())
        .await
        .unwrap();
    let spec = SessionSpec {
        id: "listed".to_owned(),
        argv: vec![sleep, "30".to_owned()],
        ..SessionSpec::default()
    };
    let session = manager.start(spec.clone()).await.unwrap();
    assert!(session.pid().is_some(), "the wrapped command did not start");

    let listed = manager.list().await.unwrap();
    assert_eq!(listed.len(), 1, "{listed:?}");
    assert_eq!(
        listed[0].argv, spec.argv,
        "a listing reports the caller's argv, not the wrapped launch command"
    );
    let printed = format!("{listed:?}");
    assert!(
        !printed.contains("boundary-secret-token"),
        "the wrapper's token leaked into a listing: {printed}"
    );
    manager.close().await.unwrap();
}
