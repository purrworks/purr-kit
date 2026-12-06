//! Drive the serve example as a client, over the socket it is listening on.
//!
//! Start `cargo run --example serve --features sandbox-local,sandbox-serve` first, then run this with
//! `--features sandbox-remote`. What it demonstrates is the pair: the boundary is opened on the far
//! side of a connection, and the process it starts is not a child of this one.

#[cfg(unix)]
mod unix {
    use purr_kit::sandbox::host::remote::{Remote, RemoteTarget};
    use purr_kit::sandbox::proto::Credential;
    use purr_kit::sandbox::{Confine, Sandbox, SessionSpec};

    pub async fn run() -> Result<(), Box<dyn std::error::Error>> {
        let socket = std::env::args()
            .nth(1)
            .unwrap_or_else(|| "/tmp/purr-kit-serve/sandbox.sock".to_owned());
        // `Credential::None` because the socket's file mode and the peer's uid are the proof here;
        // behind a gateway, authentication would have happened before this request was forwarded.
        let remote = Remote::connect(RemoteTarget::uds(socket), Credential::None).await?;
        let sandbox = Sandbox::new(remote);
        println!(
            "connected; the endpoint enforces filesystem bounds: {}",
            sandbox.capabilities().enforcement.filesystem_bounds
        );

        let manager = sandbox.open(&Confine::default()).await?;
        let session = manager
            .start(SessionSpec {
                id: "hello".to_owned(),
                argv: vec![
                    "sh".to_owned(),
                    "-c".to_owned(),
                    "echo over-the-wire; read line; echo \"got: $line\"".to_owned(),
                ],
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
