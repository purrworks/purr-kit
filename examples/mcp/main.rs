//! Start an MCP server as a child process and use its tools through a registry.
//!
//! Run with `cargo run --example mcp --features mcp`. No server binary ships with this crate: the
//! command below is a public one, it costs nothing, and it needs Node.js on `PATH`. A machine
//! without it gets a refusal naming the command rather than a panic.

use std::sync::Arc;

use purr_kit::message::{ToolArguments, ToolCall, ToolName};
use purr_kit::tool::{CapSet, Listing, Mcp, Registry, Source};

/// The server this example starts.
///
/// `@modelcontextprotocol/server-filesystem` is a reference server that exposes a directory tree as
/// tools. The last argument is the root it is allowed to touch.
///
/// `npx` is a shell script on Unix and `npx.cmd` on Windows, and `CreateProcessW` appends only
/// `.exe`, so the name has to change with the platform or a machine with Node installed still reads
/// "could not be started". The package is not pinned: the run uses whatever the registry serves,
/// which is worth knowing before running somebody else's example.
#[cfg(windows)]
const NPX: &str = "npx.cmd";
#[cfg(not(windows))]
const NPX: &str = "npx";

/// The root the server may touch, one every Unix has.
#[cfg(unix)]
const ROOT: &str = "/tmp";
#[cfg(not(unix))]
const ROOT: &str = ".";

/// Tools that answer without changing anything, in the order this example prefers them.
const HARMLESS: [(&str, &str); 2] = [
    ("list_allowed_directories", "{}"),
    ("list_directory", r#"{"path":"/tmp"}"#),
];

fn command() -> tokio::process::Command {
    let mut command = tokio::process::Command::new(NPX);
    command.args(["-y", "@modelcontextprotocol/server-filesystem", ROOT]);
    command
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = Registry::new();
    // Construction records where the server is and reaches nothing. The first refresh is what
    // starts the process and performs the handshake, which is why the status after it is a fact.
    registry.add_source(Arc::new(Mcp::child("filesystem", command())) as Arc<dyn Source>);

    let refresh = registry.refresh().await;
    for status in registry.status() {
        match &status.listing {
            Listing::Never => println!("{}: never listed", status.source),
            Listing::Succeeded => println!(
                "{}: listed, serving {} tool(s)",
                status.source, status.tools
            ),
            Listing::Failed(error) => {
                println!("{}: could not be listed: {error}", status.source);
            }
        }
    }

    if !refresh.failed.is_empty() {
        eprintln!();
        eprintln!(
            "This example starts a server with `{NPX} -y @modelcontextprotocol/server-filesystem {ROOT}`. It needs Node.js and `npx` on PATH, and it downloads nothing that costs money."
        );
        eprintln!("Install Node.js, or change NPX and ROOT at the top of the example.");
        return Ok(());
    }

    // What the model would be offered. A source's tools are advertised with no capability: they are
    // handles into another process, and a capability is a handle into this one.
    println!("definitions:");
    for definition in registry.definitions() {
        println!("  {}: {}", definition.name, definition.description);
    }

    // One harmless call, when the server offers one. A file server's listing tool reads; a tool that
    // mutates state would make the example's output depend on what was on disk.
    let offered = registry.definitions();
    let Some((name, arguments)) = HARMLESS.iter().find(|(name, _)| {
        offered
            .iter()
            .any(|definition| definition.name.as_str() == *name)
    }) else {
        println!("no harmless tool to call; the server offered none of: {HARMLESS:?}");
        return Ok(());
    };

    let call = ToolCall {
        id: "example-1".to_owned(),
        name: ToolName::new(*name)?,
        arguments: ToolArguments::new(arguments)?,
    };
    let capabilities = CapSet::new();
    let results = registry.call_batch(&[call], &capabilities.view()).await;
    for result in results {
        println!(
            "{}: is_error={} content={:?}",
            result.call_id,
            result.is_error,
            result.content.as_text()
        );
    }
    Ok(())
}
