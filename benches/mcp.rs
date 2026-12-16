//! What the MCP adapter costs, at the sizes a server actually has.
//!
//! A plain `main` rather than a criterion harness, for the reason `benches/tool.rs` gives: the rows
//! that decide whether this code is acceptable are four, and a dependency to print them would be the
//! largest thing in the crate.
//!
//! Run with `cargo bench --features mcp --bench mcp`.
//!
//! The wire is a `tokio::io::duplex` pair with an `rmcp` server on the other end, so a row is this
//! crate's own cost — the JSON-RPC frames the SDK writes and reads, plus the mapping this adapter does.
//! A `fork`+`exec` or a socket is deliberately **not** in the loop: both are the machine's scheduling
//! and the platform's network stack, and neither is what a caller waiting on `Registry::refresh`
//! spends its time on once a server is up. `benches/log.rs` draws the same line around its fixture.
//!
//! What the rows are, and what dominates:
//!
//! - `list, 10 tools` and `list, 100 tools` differ only in how many tools the server lists, so the
//!   difference between them is the per-tool cost of mapping a listing: one `ToolName` validation, one
//!   description copy and one JSON Schema copy. The constant part — the `tools/list` round trip and the
//!   `Vec` of results — is what the two rows share.
//! - `decode 100 tools from the wire` is the same listing decoded with no round trip and no mapping, so
//!   it is what the SDK costs on its own. **The mapping dominates a large listing**: the wire is one
//!   constant for a hundred tools, and the rest of `list, 100 tools` is this adapter copying each
//!   tool's name, description and schema. That is the row to look at before adding work per tool.
//! - `call, short text` is one `tools/call` from a connected connection: the argument object in, one
//!   `ContentBlock::Text` out, and the mapping of that block to a `Part`. It is the cost a turn pays
//!   once per tool call a model asks for, and — with nothing in the payload — it is also the round
//!   trip's own floor.
//! - `call, 64 KiB text` is the same row with a payload 64 KiB larger, so it is what copying a result
//!   costs: the SDK's JSON decode allocates a `String` and the mapping clones it into a `Part::Text`.
//!   **The payload dominates here**, and almost all of it is those two copies rather than the frame.
//!
//! Numbers belong in a pull request, not in this file: a benchmark measures the machine it runs on.

#![expect(
    clippy::expect_used,
    reason = "a benchmark that cannot build its fixture has no number to report"
)]

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use purr_kit::message::ToolArguments;
use purr_kit::tool::{Binding, CapSet, Mcp, Source};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ListToolsResult,
    PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::RequestContext;
use rmcp::{ErrorData, RoleServer, ServerHandler, ServiceExt};

/// Bytes the large answer carries. 64 KiB is past a `String`'s small-size path and past a page, so a
/// copy of it is a copy the allocator does something about.
const LARGE: usize = 64 * 1024;

/// A server whose tool set is a size, and whose one call answers with a text of a size.
struct Server {
    tools: usize,
    text: String,
}

/// The listing a server of this size sends, as the wire carries it.
fn listing(tools: usize) -> ListToolsResult {
    let schema: rmcp::model::JsonObject =
        serde_json::from_str(r#"{"type":"object","properties":{"text":{"type":"string"}}}"#)
            .expect("a schema");
    let tools = (0..tools)
        .map(|index| {
            Tool::new(
                format!("tool-{index:04}"),
                format!("Does thing {index} with documents and tables for a project"),
                schema.clone(),
            )
        })
        .collect();
    ListToolsResult::with_all_items(tools)
}

impl ServerHandler for Server {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(listing(self.tools))
    }

    async fn call_tool(
        &self,
        _request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        Ok(CallToolResult::success(vec![ContentBlock::text(self.text.clone())]).into())
    }
}

/// A source, connected, with the tool its server lists.
///
/// Setup is awaited once, outside every measurement: a row replays a connected source, and connecting
/// per sample would measure the handshake instead of the row.
async fn connected(tools: usize, text: String) -> (Mcp, Arc<dyn purr_kit::tool::Tool>) {
    let (client, server_side) = tokio::io::duplex(1 << 20);
    let (reader, writer) = tokio::io::split(client);
    let source = Mcp::stream("bench", reader, writer);

    let (server_reader, server_writer) = tokio::io::split(server_side);
    // The server runs for as long as the fixture does; the runtime it is on ends with this function's
    // caller, which is the whole process.
    let server = Server { tools, text };
    tokio::spawn(async move {
        if let Ok(running) = server.serve((server_reader, server_writer)).await {
            let _ = running.waiting().await;
        }
    });

    let listed = source.list().await.expect("a listing");
    assert_eq!(listed.len(), tools, "the fixture's tool count");
    (source, Arc::clone(&listed[0]))
}

/// The median of a few runs: a single sample on a shared machine measures the machine.
fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort();
    samples[samples.len() / 2]
}

fn time<T>(runs: usize, mut work: impl FnMut() -> T) -> Duration {
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        black_box(work());
        samples.push(start.elapsed());
    }
    median(samples)
}

fn report(label: &str, elapsed: Duration) {
    println!("{label:<46} {:>10.1} µs", elapsed.as_secs_f64() * 1e6);
}

fn main() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");

    let caps = CapSet::new();

    for tools in [10, 100] {
        let (source, _tool) = runtime.block_on(connected(tools, "hello".to_owned()));
        report(
            &format!("list, {tools} tools"),
            time(100, || {
                black_box(runtime.block_on(source.list())).expect("a listing")
            }),
        );
    }

    // The wire on its own: the same listing the 100-tool row carries, decoded from JSON with no round
    // trip and no mapping. `list, 100 tools` minus this is what the round trip and the mapping cost
    // together, and this on its own is the floor under any MCP client.
    let wire = serde_json::to_string(&listing(100)).expect("the listing as JSON");
    report(
        "decode 100 tools from the wire",
        time(100, || {
            serde_json::from_str::<ListToolsResult>(&wire).expect("a listing")
        }),
    );

    for (label, text) in [
        ("call, short text".to_owned(), "hello".to_owned()),
        ("call, 64 KiB text".to_owned(), "x".repeat(LARGE)),
    ] {
        let (_source, tool) = runtime.block_on(connected(1, text));
        let binding = Binding::new(caps.view());
        report(
            &label,
            time(100, || {
                let content = runtime
                    .block_on(tool.execute(binding.clone(), &ToolArguments::empty()))
                    .expect("a call");
                assert!(!content.is_empty(), "the answer has content");
                content
            }),
        );
    }
}
