//! Serve one sandbox over a Unix socket, with an identity per peer.
//!
//! Run with `cargo run --example serve --features sandbox-local,sandbox-serve`. A build with
//! `sandbox-local,sandbox-bwrap,sandbox-serve` serves with bubblewrap instead of `Local`, which is
//! what makes the client's `--confined` request enforceable. This is an example and not a daemon:
//! the accept loop, the socket's hygiene and shutdown belong to whoever runs it, which is the
//! division `sandbox::serve` keeps. A production deployment puts a gateway in front of it, and that
//! gateway is what authenticates a caller.

#[cfg(unix)]
mod unix {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    // The module is gated on Linux as well as the feature, so a macOS build with `--all-features`
    // has the feature on and no `Bwrap` to name. The example follows the same condition.
    #[cfg(all(feature = "sandbox-bwrap", target_os = "linux"))]
    use purr_kit::sandbox::host::bwrap::Bwrap;
    #[cfg(not(all(feature = "sandbox-bwrap", target_os = "linux")))]
    use purr_kit::sandbox::host::local::Local;
    use purr_kit::sandbox::serve::{Endpoint, Identity};
    use purr_kit::sandbox::{Backend, Sandbox};
    use tokio::net::{UnixListener, UnixStream};

    pub(super) async fn run() -> Result<(), Box<dyn std::error::Error>> {
        let socket = directory().join("sandbox.sock");
        let listener = bind(&socket)?;

        // `Local` runs a process on this machine and confines nothing. A build that enables
        // `sandbox-bwrap` serves with a real boundary instead, and its `open` is where a host without
        // bubblewrap is refused rather than quietly unconfined.
        #[cfg(all(feature = "sandbox-bwrap", target_os = "linux"))]
        let sandbox = Sandbox::new(Bwrap::new());
        #[cfg(not(all(feature = "sandbox-bwrap", target_os = "linux")))]
        let sandbox = Sandbox::new(Local::new());
        // The capabilities are the host's own, so an operator sees what a client will be told before
        // any boundary is opened. `filesystem_bounds` is what the mechanism can enforce, not a probe of
        // this machine: bubblewrap is checked when the first boundary is opened.
        println!(
            "serving on {} (filesystem bounds: {})",
            socket.display(),
            sandbox.capabilities().enforcement.filesystem_bounds
        );
        let endpoint = Arc::new(Endpoint::new(sandbox));

        let mut signals =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        loop {
            tokio::select! {
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { continue };
                    let endpoint = Arc::clone(&endpoint);
                    tokio::spawn(async move {
                        if let Err(error) = serve_peer(&endpoint, stream).await {
                            eprintln!("a connection ended: {error}");
                        }
                    });
                }
                _ = signals.recv() => {
                    println!("SIGTERM: no more connections; sessions already started keep running");
                    break;
                }
            }
        }
        // The accept loop stopping is what makes "no new boundary" true from here on. Dropping the
        // endpoint does not end a session that is already running: the child belongs to the host, not
        // to this accept loop, so stopping here leaves it to init. An operator that wants the process
        // tree to go with the endpoint has to reap it, which is one of the things that makes this an
        // example rather than a daemon. The socket file is removed so the next start does not have to
        // be the one that cleans up after this one.
        drop(endpoint);
        let _ = std::fs::remove_file(&socket);
        Ok(())
    }

    /// Where the socket lives: one directory, private to this user.
    fn directory() -> PathBuf {
        std::env::temp_dir().join("purr-kit-serve")
    }

    /// Bind the socket, removing a stale one left by a crash, with the directory and the file private.
    fn bind(socket: &Path) -> std::io::Result<UnixListener> {
        use std::os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt};

        if let Some(parent) = socket.parent() {
            let mut builder = std::fs::DirBuilder::new();
            builder.recursive(true).mode(0o700).create(parent)?;
            std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))?;
        }
        if let Ok(metadata) = std::fs::symlink_metadata(socket) {
            // Only a socket is removed: a stale file is what a crash leaves, and deleting anything
            // else would make starting this example a way to destroy somebody else's data.
            if !metadata.file_type().is_socket() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!(
                        "{} exists and is not a socket; not removing it",
                        socket.display()
                    ),
                ));
            }
            std::fs::remove_file(socket)?;
        }
        let listener = UnixListener::bind(socket)?;
        std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600))?;
        Ok(listener)
    }

    /// Serve one peer, under the identity its uid names.
    ///
    /// This is the whole of the ownership story: `serve` is handed bytes and cannot see a socket, so
    /// the peer's credential is read here, where the connection was accepted. Two users on one socket
    /// then get two identities, and neither can name the other's boundary.
    async fn serve_peer<B: Backend + 'static>(
        endpoint: &Arc<Endpoint<B>>,
        stream: UnixStream,
    ) -> purr_kit::error::Result<()> {
        // Refused rather than shared: `Anonymous` for every peer whose credential could not be read
        // would put them all in one identity, and one of them could name the other's boundary.
        let credential = stream.peer_cred().map_err(|error| {
            purr_kit::error::Error::denied(format!(
                "the peer's uid could not be read, so this connection has no identity: {error}"
            ))
            .at("peer")
        })?;
        let identity = Identity::Named(format!("uid-{}", credential.uid()));
        endpoint.serve_as(stream, identity).await
    }
}

#[cfg(unix)]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    unix::run().await
}

/// The socket is a Unix transport, so a Windows build of the examples has nothing to demonstrate.
#[cfg(not(unix))]
fn main() {
    eprintln!("the serve example listens on a Unix socket; build it on Unix");
}
