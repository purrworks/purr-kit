//! Two tools by hand: one reads a file through a capability it declared, one fails the way a model
//! can read.
//!
//! Run with `cargo run --example tools`. It needs no network and no feature: a tool is a value, and
//! a registry is a value, so nothing here reaches a provider.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use purr_kit::error::{Error, ErrorKind, Result};
use purr_kit::message::{Content, Part, ToolArguments, ToolCall, ToolDefinition, ToolName};
use purr_kit::tool::{
    Binding, CapSet, Capability, CapabilitySlot, Registry, Tool, ToolProgressSink,
};
use serde::Deserialize;
use serde_json::json;

/// A directory a tool is allowed to read.
///
/// The slot is the name and this type, so a tool declares what it reads by writing the type rather
/// than a string that has to match one somewhere else.
trait Workspace: Send + Sync {
    fn root(&self) -> &Path;
}

impl Capability for dyn Workspace {
    const NAME: &'static str = "example/workspace";
}

/// The value behind the capability: one directory, chosen by the application.
struct Root(PathBuf);

impl Workspace for Root {
    fn root(&self) -> &Path {
        &self.0
    }
}

/// One tool, defined by hand: read a file inside the workspace.
struct ReadFile {
    name: ToolName,
}

impl ReadFile {
    fn new() -> Result<Self> {
        Ok(Self {
            name: ToolName::new("read_file")?,
        })
    }
}

#[derive(Deserialize)]
struct ReadFileArgs {
    path: String,
}

#[async_trait]
impl Tool for ReadFile {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description:
                "Read a UTF-8 file inside the workspace. The path is relative to its root."
                    .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "A path relative to the workspace root"
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
        }
    }

    fn needs(&self) -> &'static [CapabilitySlot] {
        &[<dyn Workspace as Capability>::SLOT]
    }

    async fn execute(&self, binding: Binding<'_>, arguments: &ToolArguments) -> Result<Content> {
        let ReadFileArgs { path } = arguments.decode()?;
        // The capability is how a tool reads the world: it declared this one, so the registry hands
        // it exactly this and nothing else.
        let root = binding.get::<dyn Workspace>()?.root().to_path_buf();
        let relative = Path::new(&path);
        // A lexical check, because a path is refused before anything is opened. It is not a sandbox:
        // a symlink inside the workspace still resolves wherever it points, which the README says.
        if relative.is_absolute()
            || relative
                .components()
                .any(|component| !matches!(component, Component::Normal(_) | Component::CurDir))
        {
            return Err(Error::denied(format!(
                "{path:?} leaves the workspace at {}; pass a relative path inside it",
                root.display()
            ))
            .at("path"));
        }
        // Progress is observational: it is handed to the caller's sink while the work runs and never
        // becomes part of the tool's result.
        binding.progress().emit(Part::Text {
            text: format!("reading {path}"),
            citations: Vec::new(),
            transcript: None,
        });
        let text = std::fs::read_to_string(root.join(relative)).map_err(|error| {
            Error::new(
                ErrorKind::NotFound,
                format!("cannot read {path:?} in the workspace: {error}"),
            )
            .at("path")
        })?;
        Ok(Content::text(text))
    }
}

/// A second tool, defined by hand: it fails every time, on purpose.
///
/// The message is written for a model, not for a log: it says what happened, what not to do, and
/// what would make the call succeed. `Tool::execute` returns this as an `Err`; the registry turns
/// that into a `ToolResult` with `is_error: true`, which is content a model reads. The model never
/// sees an `Err`.
struct SendEmail {
    name: ToolName,
}

impl SendEmail {
    fn new() -> Result<Self> {
        Ok(Self {
            name: ToolName::new("send_email")?,
        })
    }
}

#[derive(Deserialize)]
struct SendEmailArgs {
    to: String,
    body: String,
}

#[async_trait]
impl Tool for SendEmail {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: "Send an email. This application has no relay, so every call fails."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "to": { "type": "string" },
                    "body": { "type": "string" }
                },
                "required": ["to", "body"],
                "additionalProperties": false
            }),
        }
    }

    async fn execute(&self, _binding: Binding<'_>, arguments: &ToolArguments) -> Result<Content> {
        // Decoded for the same reason a real tool would: the arguments are the tool's own type, and
        // a shape the model got wrong is a failure it can fix rather than a panic here.
        let SendEmailArgs { to, body } = arguments.decode()?;
        Err(Error::unsupported(format!(
            "no mail relay is configured, so the message to {to:?} ({} bytes) was not sent. Do not retry: tell the user the deployment needs a relay before this tool can work.",
            body.len()
        ))
        .at("relay"))
    }
}

/// A progress sink that prints each part as the tool reports it.
struct PrintProgress;

impl ToolProgressSink for PrintProgress {
    fn report(&self, tool: &ToolName, call_id: Option<&str>, part: Part) {
        match call_id {
            Some(id) => println!("  progress {tool} [{id}]: {part:?}"),
            None => println!("  progress {tool}: {part:?}"),
        }
    }
}

/// One call, as a model would produce it.
fn call(id: &str, name: &str, arguments: &str) -> Result<ToolCall> {
    Ok(ToolCall {
        id: id.to_owned(),
        name: ToolName::new(name)?,
        arguments: ToolArguments::new(arguments)?,
    })
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut registry = Registry::new();
    registry.extend([
        Arc::new(ReadFile::new()?) as Arc<dyn Tool>,
        Arc::new(SendEmail::new()?) as Arc<dyn Tool>,
    ]);

    // What a model is offered: both tools, sorted by name, with the schema it calls with.
    println!("definitions:");
    for definition in registry.definitions() {
        println!("  {}: {}", definition.name, definition.description);
    }

    // Both tools are advertised, and the empty set can serve neither one that declared a need.
    // Asking at assembly is how a deployment gap is found once instead of once per failed call.
    let empty = CapSet::new();
    let unbound = registry.unsatisfied(&empty);
    print!("unsatisfied with an empty CapSet:");
    for name in &unbound {
        print!(" {name}");
    }
    println!();

    let name = ToolName::new("read_file")?;
    let outside = call("unbound", "read_file", r#"{"path":"notes.txt"}"#)?;
    match registry
        .call(&name, &empty.view(), &outside.arguments)
        .await
    {
        Ok(content) => println!("unbound call unexpectedly ran: {:?}", content.as_text()),
        Err(error) => println!("unbound call: {error}"),
    }

    // The real capability: one root the application chose. Providing it is what turns "advertised"
    // into "servable".
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/tools/workspace");
    let mut capabilities = CapSet::new();
    capabilities.provide::<dyn Workspace>(Arc::new(Root(root)));
    println!(
        "unsatisfied with the workspace: {}",
        registry.unsatisfied(&capabilities).len()
    );

    // A single call with a progress sink: the tool emits a Part while it runs and the sink prints
    // it. The returned content is only the tool's result; progress never joins it.
    println!("with progress:");
    let observed = call("observed", "read_file", r#"{"path":"notes.txt"}"#)?;
    match registry
        .call_with_progress(
            &observed.name,
            &capabilities.view(),
            &observed.arguments,
            &PrintProgress,
        )
        .await
    {
        Ok(content) => println!("  result: {:?}", content.as_text()),
        Err(error) => println!("  failed: {error}"),
    }

    // Every call is answered, in order. The registry narrows each tool's binding to what it
    // declared, so `send_email` cannot reach the workspace even though this call view holds it.
    let calls = [
        call("inside", "read_file", r#"{"path":"notes.txt"}"#)?,
        call("outside", "read_file", r#"{"path":"../Cargo.toml"}"#)?,
        call(
            "mail",
            "send_email",
            r#"{"to":"agent@example.invalid","body":"hello"}"#,
        )?,
    ];
    let results = registry.call_batch(&calls, &capabilities.view()).await;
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
