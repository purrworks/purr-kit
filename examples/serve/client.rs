//! Drive the serve example as a client, over the socket it is listening on.
//!
//! Start `cargo run --example serve --features sandbox-local,sandbox-serve` first, then run this with
//! `--features sandbox-remote`. What it demonstrates is the pair: the boundary is opened on the far
//! side of a connection, and the process it starts is not a child of this one.
//!
//! `--confined` asks for a read-only boundary with no egress instead of `Confine::default()`. Against
//! a `bwrap` endpoint the write probe below is refused by the OS; against `local` the endpoint
//! refuses to open a boundary it cannot enforce.

#[cfg(unix)]
mod unix {
    use std::path::Path;

    use purr_kit::sandbox::host::remote::{Remote, RemoteTarget};
    use purr_kit::sandbox::proto::Credential;
    use purr_kit::sandbox::{Confine, Files, NetMode, NetPolicy, Sandbox, SessionSpec};

    /// What the default session runs: two lines, and no write.
    const DEFAULT_SCRIPT: &str = "echo over-the-wire; read line; echo \"got: $line\"";

    /// The same session, plus a write that the read-only boundary must refuse.
    ///
    /// The probe lands in the temp directory, which is in the read list and outside every write root,
    /// so a boundary that says "read this, write nothing" is what the OS has to enforce here.
    fn confined_script() -> String {
        let probe = std::env::temp_dir().join("purr-write-probe");
        format!(
            "echo over-the-wire; read line; echo \"got: $line\"; echo nope > {} 2>&1 || echo write-refused",
            probe.display()
        )
    }

    /// The boundary `--confined` asks for.
    ///
    /// The read list is explicit because a narrowed bwrap boundary refuses to add runtime paths
    /// behind the caller's back: the paths a shell needs are named here, and one absent from this
    /// machine is not named. The empty write list and `read_only` are the same fact — none of these
    /// roots is writable, and the probe below lands in one of them — and `DenyAll` is a network
    /// namespace with no route out.
    ///
    /// The six paths are the host's base list (`sandbox::host::bwrap::profile`'s `DEFAULT_BASE`);
    /// they are copied rather than imported because naming it needs the `sandbox-bwrap` feature. A
    /// runtime path that list gains and this one does not is refused by the host, not ignored.
    fn read_only_boundary() -> Confine {
        let mut read: Vec<String> = ["/usr", "/bin", "/lib", "/lib64", "/etc", "/nix/store"]
            .into_iter()
            .filter(|path| Path::new(path).exists())
            .map(str::to_owned)
            .collect();
        read.push(std::env::temp_dir().to_string_lossy().into_owned());
        Confine {
            files: Files {
                read,
                write: Vec::new(),
                read_only: true,
            },
            net: NetPolicy {
                mode: NetMode::DenyAll,
                ..NetPolicy::default()
            },
            ..Confine::default()
        }
    }

    pub(super) async fn run() -> Result<(), Box<dyn std::error::Error>> {
        let mut socket = std::env::temp_dir()
            .join("purr-kit-serve/sandbox.sock")
            .to_string_lossy()
            .into_owned();
        let mut confined = false;
        for argument in std::env::args().skip(1) {
            if argument == "--confined" {
                confined = true;
            } else {
                socket = argument;
            }
        }

        // `Credential::None` because the socket's file mode and the peer's uid are the proof here;
        // behind a gateway, authentication would have happened before this request was forwarded.
        let remote = Remote::connect(RemoteTarget::uds(socket), Credential::None).await?;
        let sandbox = Sandbox::new(remote);
        println!(
            "connected; the endpoint enforces filesystem bounds: {}",
            sandbox.capabilities().enforcement.filesystem_bounds
        );

        // A boundary is the caller's request, and the host either enforces it or refuses it. There
        // is no wider run behind a narrower request, so a refusal here is the answer rather than a
        // fallback.
        let confine = if confined {
            println!("requesting a read-only boundary with no network");
            read_only_boundary()
        } else {
            Confine::default()
        };
        let manager = if confined {
            match sandbox.open(&confine).await {
                Ok(manager) => manager,
                Err(error) => {
                    // Refused here, from the enforcement the endpoint declared when it answered the
                    // first request: the boundary is never sent, which is why this says so.
                    eprintln!("the boundary was refused before it was sent: {error}");
                    return Ok(());
                }
            }
        } else {
            sandbox.open(&confine).await?
        };

        // `/bin/sh` rather than `sh` in the confined run: a narrowed boundary has no host `PATH`, so
        // the shell is named by a path the read list covers.
        let shell = if confined { "/bin/sh" } else { "sh" };
        let script = if confined {
            confined_script()
        } else {
            DEFAULT_SCRIPT.to_owned()
        };
        let session = manager
            .start(SessionSpec {
                id: "hello".to_owned(),
                argv: vec![shell.to_owned(), "-c".to_owned(), script],
                stdin: true,
                ..SessionSpec::default()
            })
            .await?;

        // A write is one request, so a REPL is a sequence of these rather than a stream held open.
        session.write(b"ping\n").await?;
        let (exit, output) = session.collect().await?;
        for chunk in &output.chunks {
            print!("{}", String::from_utf8_lossy(&chunk.bytes));
        }
        println!("exit: {exit:?}");

        // Closing the manager is what closes the boundary on the far side; dropping it would leave
        // the endpoint holding a boundary whose process outlives this client.
        manager.close().await?;
        Ok(())
    }
}

#[cfg(unix)]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    unix::run().await
}

#[cfg(not(unix))]
fn main() {
    eprintln!("the serve example listens on a Unix socket; build its client on Unix too");
}
