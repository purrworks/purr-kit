//! A persona agent, written entirely on the application side.
//!
//! Run with `cargo run --example persona --features sandbox-local,skill-directory`. No key and no
//! network: the provider below is a script, and swapping it for a driver is the one line marked
//! `real provider` in `main`.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use purr_kit::error::{Error, ErrorKind, Result};
use purr_kit::inference::{
    FinishReason, GenerateResponse, Generator, ModelRef, ModelRequest, Outcome, Provider, Stream,
};
use purr_kit::message::{
    Content, Message, Part, Role, ToolArguments, ToolCall, ToolDefinition, ToolName,
};
use purr_kit::sandbox::host::local::Local;
use purr_kit::sandbox::{Confine, Files as SandboxFiles, NetMode, NetPolicy, Sandbox, SessionSpec};
use purr_kit::skill::index::Directory;
use purr_kit::skill::{Skill, SkillIndex};
use purr_kit::tool::{Binding, CapSet, Capability, CapabilitySlot, Registry, Tool};
use serde::Deserialize;
use serde_json::json;

/// How many turns the loop may take. The script answers in four; a bound is what keeps a wrong
/// provider from turning an example into a loop the reader has to kill.
const MAX_TURNS: usize = 6;

/// The model the fake provider reports, and the one a real driver would name.
const MODEL: &str = "fake/persona";

/// What the user asks for. The fake walks the scripted tools and then answers.
const TASK: &str =
    "Read the workspace note, ask the model why a persona is data, then try the confined command.";

/// The provider's script: one call per tool, in this order, with the arguments each one needs.
///
/// A script is data, like the persona: it is what this example uses instead of a key. A real driver
/// would read the conversation and decide, which is exactly the part this stands in for.
const SCRIPT: [(&str, &str); 3] = [
    ("read_file", r#"{"path":"hello.txt"}"#),
    ("ask_model", r#"{"question":"Why is a persona data?"}"#),
    (
        "run_command",
        r#"{"command":"echo this would run if the host could enforce the boundary"}"#,
    ),
];

/// A persona: a system message and the skills the catalogue offered.
///
/// Both are values. Nothing is generated for the persona and no code is compiled per skill; the
/// prompt is assembled from these fields on the way into `ModelRequest`.
struct Persona {
    system: String,
    skills: Vec<Skill>,
}

impl Persona {
    /// The system message: who the agent is, and the catalogue a prompt would render.
    fn system_message(&self) -> String {
        let mut text = self.system.clone();
        text.push_str("\n\nSkills you may use (name: description):\n");
        for skill in &self.skills {
            text.push_str(&format!("- {}: {}\n", skill.name, skill.description));
        }
        text.push_str(
            "\nUse a tool when it answers the question; otherwise answer in one or two sentences.",
        );
        text
    }
}

/// A file capability: the directory this application lets a tool read.
///
/// The tool declares the capability, and the application decides what is behind it. The path check
/// lives here because the capability is the thing that owns the root.
trait Files: Send + Sync {
    fn read(&self, path: &str) -> Result<String>;
}

impl Capability for dyn Files {
    /// Namespaced like `tools`'s `example/workspace`: a capability name is a key in one set, and a
    /// bare `files` collides with the next application that registers one.
    const NAME: &'static str = "example/files";
}

struct Workspace {
    root: PathBuf,
}

impl Files for Workspace {
    fn read(&self, path: &str) -> Result<String> {
        let relative = Path::new(path);
        // Rooted and parent components are refused before anything is opened. This is the example's
        // own check; an application that must keep a path in a directory uses a sandbox for it.
        if relative.is_absolute()
            || relative
                .components()
                .any(|component| !matches!(component, Component::Normal(_) | Component::CurDir))
        {
            return Err(Error::denied(format!(
                "{path:?} leaves the workspace at {}",
                self.root.display()
            ))
            .at("path"));
        }
        std::fs::read_to_string(self.root.join(relative)).map_err(|error| {
            Error::new(
                ErrorKind::NotFound,
                format!("cannot read {path:?} in the workspace: {error}"),
            )
            .at("path")
        })
    }
}

/// A model capability: the provider a tool may call.
///
/// It is a second name in the same set as `files`, so the tool that asks for `models` cannot read a
/// file and the tool that asks for `files` cannot spend a model call.
struct Models {
    provider: Provider,
}

impl Capability for Models {
    const NAME: &'static str = "example/models";
}

/// Read a file through the capability the application provided.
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
            description: "Read a UTF-8 file inside the workspace.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"],
                "additionalProperties": false
            }),
        }
    }

    fn needs(&self) -> &'static [CapabilitySlot] {
        &[<dyn Files as Capability>::SLOT]
    }

    async fn execute(&self, binding: Binding<'_>, arguments: &ToolArguments) -> Result<Content> {
        let ReadFileArgs { path } = arguments.decode()?;
        Ok(Content::text(binding.get::<dyn Files>()?.read(&path)?))
    }
}

/// Ask a model a question through the `models` capability.
struct AskModel {
    name: ToolName,
}

impl AskModel {
    fn new() -> Result<Self> {
        Ok(Self {
            name: ToolName::new("ask_model")?,
        })
    }
}

#[derive(Deserialize)]
struct AskModelArgs {
    question: String,
}

#[async_trait]
impl Tool for AskModel {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: "Ask a model a question and return its answer.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": { "question": { "type": "string" } },
                "required": ["question"],
                "additionalProperties": false
            }),
        }
    }

    fn needs(&self) -> &'static [CapabilitySlot] {
        &[<Models as Capability>::SLOT]
    }

    async fn execute(&self, binding: Binding<'_>, arguments: &ToolArguments) -> Result<Content> {
        let AskModelArgs { question } = arguments.decode()?;
        let models = binding.get::<Models>()?;
        // No tools on this request: the fake answers with text when nothing is offered, and a real
        // model would do the same because the call was made to get an answer, not to dispatch.
        let response = models
            .provider
            .generate(
                &ModelRef::new(MODEL)?,
                ModelRequest {
                    messages: vec![Message::user(question)].into(),
                    ..ModelRequest::default()
                },
            )
            .await?;
        Ok(Content::text(response.message.content.as_text()))
    }
}

/// Run a command through a sandbox, or fail with a message a model can read.
///
/// The boundary is the application's request and the host either keeps it or refuses. On the `local`
/// host `Sandbox::open` refuses a file boundary, and that refusal is the answer: a tool must not run
/// unconfined and call it confined.
struct RunCommand {
    name: ToolName,
    root: PathBuf,
    sandbox: Sandbox<Local>,
}

impl RunCommand {
    fn new(root: PathBuf) -> Result<Self> {
        Ok(Self {
            name: ToolName::new("run_command")?,
            root,
            sandbox: Sandbox::new(Local::new()),
        })
    }
}

#[derive(Deserialize)]
struct RunCommandArgs {
    command: String,
}

#[async_trait]
impl Tool for RunCommand {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: "Run a shell command under a read-only, no-network boundary.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": { "command": { "type": "string" } },
                "required": ["command"],
                "additionalProperties": false
            }),
        }
    }

    async fn execute(&self, _binding: Binding<'_>, arguments: &ToolArguments) -> Result<Content> {
        let RunCommandArgs { command } = arguments.decode()?;
        let confine = Confine {
            files: SandboxFiles {
                read: vec![self.root.display().to_string()],
                write: Vec::new(),
                read_only: true,
            },
            net: NetPolicy {
                mode: NetMode::DenyAll,
                ..NetPolicy::default()
            },
            ..Confine::default()
        };
        let manager = self.sandbox.open(&confine).await.map_err(|error| {
            Error::unsupported(format!(
                "run_command asks for a read-only boundary with no network, and this host cannot enforce it, so no command ran: {error}"
            ))
            .at("sandbox")
        })?;
        let session = match manager
            .start(SessionSpec {
                id: "persona-command".to_owned(),
                argv: vec!["sh".to_owned(), "-c".to_owned(), command],
                ..SessionSpec::default()
            })
            .await
        {
            Ok(session) => session,
            Err(error) => {
                let _ = manager.close().await;
                return Err(error);
            }
        };
        let (exit, output) = session.collect().await?;
        manager.close().await?;
        let mut text = String::new();
        for chunk in &output.chunks {
            text.push_str(&String::from_utf8_lossy(&chunk.bytes));
        }
        Ok(Content::text(format!("{text}exit: {exit:?}")))
    }
}

/// The provider the example ships: it calls the script, then answers with text.
///
/// "A tool call when a tool is offered, text otherwise" is the whole rule. Which tool it calls is
/// decided by what the conversation already contains, so the script is exactly reproducible.
struct Scripted;

#[async_trait]
impl Generator for Scripted {
    async fn generate(&self, _model: &ModelRef, request: ModelRequest) -> Result<GenerateResponse> {
        let called: Vec<String> = request
            .messages
            .iter()
            .flat_map(|message| message.content.tool_calls())
            .map(|call| call.name.as_str().to_owned())
            .collect();
        let next = SCRIPT.iter().find(|(name, _)| {
            !called.iter().any(|called| called == name)
                && request
                    .tools
                    .iter()
                    .any(|definition| definition.name.as_str() == *name)
        });

        let message = match next {
            Some((name, arguments)) => Message {
                role: Role::Assistant,
                content: Content::new([Part::ToolCall {
                    call: ToolCall {
                        id: format!("call-{}", called.len() + 1),
                        name: ToolName::new(*name)?,
                        arguments: ToolArguments::new(arguments)?,
                    },
                }]),
                metadata: None,
            },
            None => Message::assistant(text_for(&request)),
        };
        let finish = if message.content.tool_calls().is_empty() {
            FinishReason::Stop
        } else {
            FinishReason::ToolCalls
        };
        Ok(GenerateResponse {
            model: ModelRef::new(MODEL)?,
            message,
            finish,
            outcome: Outcome::default(),
            warnings: Vec::new(),
        })
    }

    async fn generate_stream(
        &self,
        _model: &ModelRef,
        _request: ModelRequest,
    ) -> Result<Box<dyn Stream>> {
        Err(Error::unsupported("the scripted provider answers whole calls only").at("stream"))
    }
}

/// What the fake says when the script is done.
fn text_for(request: &ModelRequest) -> String {
    if request.tools.is_empty() {
        return "A persona is data: a system message and a skill catalogue, assembled by the application. No code is generated for it.".to_owned();
    }
    let results = request
        .messages
        .iter()
        .flat_map(|message| &message.content.0)
        .filter(|part| matches!(part, Part::ToolResult { .. }))
        .count();
    format!(
        "The persona's tools answered {results} call(s). The command's refusal is the boundary talking, not a missing tool."
    )
}

/// One tool name, built once at assembly.
fn tool(tool: impl Tool + 'static) -> Arc<dyn Tool> {
    Arc::new(tool)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/persona");

    // 1 of 4 (before the loop): a persona is data read from a directory.
    let catalogue = Directory::open(fixtures.join("skills"))?;
    let persona = Persona {
        system: "You are a careful release assistant. You prefer a command that was confined to one that ran.".to_owned(),
        skills: catalogue.list().await?,
    };
    println!("persona system message:\n{}\n", persona.system_message());
    println!("skills in the catalogue (through SkillIndex):");
    for skill in &persona.skills {
        println!(
            "  {}: {} ({})",
            skill.name,
            skill.description,
            skill.entry()
        );
    }

    // The fake provider. The one line to change for a real deployment is the `Provider::new` line.
    // real provider: replace the next line with a driver's `.provider()`.
    let provider = Provider::new(Arc::new(Scripted));

    // 2 of 4: tools are the application's, registered here and nowhere inside purr-kit.
    let workspace = fixtures.join("workspace");
    let mut registry = Registry::new();
    registry.extend([
        tool(ReadFile::new()?),
        tool(AskModel::new()?),
        tool(RunCommand::new(workspace.clone())?),
    ]);

    let mut capabilities = CapSet::new();
    capabilities.provide::<dyn Files>(Arc::new(Workspace {
        root: workspace.clone(),
    }));
    capabilities.provide::<Models>(Arc::new(Models {
        provider: provider.clone(),
    }));

    println!("\ntools offered:");
    for definition in registry.definitions() {
        println!("  {}: {}", definition.name, definition.description);
    }
    println!(
        "unsatisfied needs: {:?}",
        registry.unsatisfied(&capabilities)
    );

    // The conversation is the application's: a system message, the task, and every turn the loop
    // adds after this point.
    let mut messages = vec![
        Message::system(persona.system_message()),
        Message::user(TASK),
    ];
    println!("\nuser: {TASK}");

    let mut turns = 0_usize;
    loop {
        turns += 1;
        if turns > MAX_TURNS {
            return Err(format!("the scripted loop did not finish in {MAX_TURNS} turns").into());
        }

        // Step 1: build the request from the conversation, the catalogue, and the tools serving now.
        let request = ModelRequest {
            messages: messages.clone().into(),
            tools: registry.definitions().into(),
            ..ModelRequest::default()
        };

        // Step 2: call the provider once.
        let response = provider.generate(&ModelRef::new(MODEL)?, request).await?;
        let calls: Vec<ToolCall> = response
            .message
            .content
            .tool_calls()
            .into_iter()
            .cloned()
            .collect();
        let answer = response.message.content.as_text();
        println!(
            "\nturn {turns}: {}",
            if calls.is_empty() {
                "text".to_owned()
            } else {
                format!("{} tool call(s)", calls.len())
            }
        );
        // The whole assistant turn is kept, not just the text: a provider may put reasoning beside
        // the call and expect it replayed.
        messages.push(response.message);
        if calls.is_empty() {
            println!("assistant: {answer}");
            break;
        }

        // Step 3: every call becomes a result. The registry narrows each tool to its declared needs
        // and turns a failure into content with `is_error` set.
        let results = registry.call_batch(&calls, &capabilities.view()).await;

        // Step 4: append the results and go round. A tool message answers the call it names, so the
        // next request is well formed.
        for (call, result) in calls.iter().zip(results) {
            println!(
                "  {} -> is_error={} content={:?}",
                call.name,
                result.is_error,
                result.content.as_text()
            );
            messages.push(Message {
                role: Role::Tool,
                content: Content::new([Part::ToolResult { result }]),
                metadata: None,
            });
        }
    }
    Ok(())
}
