//! An MCP image reaches the drivers that carry tool images, and DashScope still refuses it.
//!
//! `src/tool/mcp/tests.rs` pins the blob-to-part mapping and each driver's tests pin its own tool
//! result shape; this test drives the handoff an application performs between them, over a real MCP
//! server on a duplex pair, so the composition is asserted rather than assumed.

#![cfg(all(
    feature = "mcp",
    feature = "openai",
    feature = "anthropic",
    feature = "dashscope"
))]
#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::sync::Arc;

use purr_kit::error::ErrorKind;
use purr_kit::inference::driver::Auth;
use purr_kit::inference::driver::anthropic::messages_body_for_bench;
use purr_kit::inference::driver::dashscope::{Config as DashScopeConfig, DashScope, Endpoint};
use purr_kit::inference::driver::openai::responses_body_for_bench;
use purr_kit::inference::{ModelRef, ModelRequest};
use purr_kit::message::{
    Content, MediaSource, Message, Part, Role, ToolArguments, ToolCall, ToolName, ToolResult,
};
use purr_kit::tool::{Binding, CapSet, Mcp, Source};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, JsonObject,
    ListToolsResult, PaginatedRequestParams, ResourceContents, ServerCapabilities, ServerConfig,
    Tool as ListedTool,
};
use rmcp::service::RequestContext;
use rmcp::{ErrorData, RoleServer, ServerHandler, ServiceExt};
use serde_json::json;

/// A server whose only tool answers with one inline image blob.
struct ImageServer;

fn schema() -> JsonObject {
    serde_json::from_value(json!({
        "type": "object",
        "properties": {},
    }))
    .unwrap()
}

impl ServerHandler for ImageServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult::with_all_items(vec![ListedTool::new(
            "screenshot",
            "Return one screenshot",
            schema(),
        )]))
    }

    async fn call_tool(
        &self,
        _request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        Ok(CallToolResult::success(vec![ContentBlock::resource(
            ResourceContents::BlobResourceContents {
                uri: "file:///tmp/picture.png".to_owned(),
                mime_type: Some("image/png".to_owned()),
                blob: "aGVsbG8=".to_owned(),
                meta: None,
            },
        )])
        .into())
    }
}

/// The conversation a model sees after it called the MCP tool once.
fn replay_request(content: Content) -> ModelRequest {
    let call_id = "call_1";
    let call = ToolCall {
        id: call_id.to_owned(),
        name: ToolName::new("screenshot").unwrap(),
        arguments: ToolArguments::empty(),
    };
    ModelRequest {
        messages: Arc::from([
            Message::user("take a screenshot"),
            Message {
                role: Role::Assistant,
                content: Content::new([Part::ToolCall { call }]),
                metadata: None,
            },
            Message {
                role: Role::Tool,
                content: Content::new([Part::ToolResult {
                    result: ToolResult::ok(call_id, content),
                }]),
                metadata: None,
            },
        ]),
        ..ModelRequest::default()
    }
}

#[tokio::test]
async fn an_mcp_image_blob_reaches_openai_and_anthropic_and_dashscope_refuses_it() {
    let (client, server_side) = tokio::io::duplex(1 << 16);
    let (reader, writer) = tokio::io::split(client);
    let (server_reader, server_writer) = tokio::io::split(server_side);
    let server = tokio::spawn(async move {
        if let Ok(running) = ImageServer.serve((server_reader, server_writer)).await {
            let _ = running.waiting().await;
        }
    });

    let source = Mcp::stream("images", reader, writer);
    let tools = source.list().await.unwrap();
    let screenshot = tools
        .iter()
        .find(|tool| tool.definition().name.as_str() == "screenshot")
        .unwrap();
    let caps = CapSet::new();
    let content = screenshot
        .execute(Binding::new(caps.view()), &ToolArguments::empty())
        .await
        .unwrap();
    assert_eq!(
        content,
        Content::new([Part::Image {
            source: MediaSource::Inline {
                media_type: "image/png".to_owned(),
                bytes: b"hello".to_vec(),
            },
        }]),
        "the MCP image blob arrives as the inline image part the drivers take"
    );
    drop(tools);
    drop(source);
    server.abort();

    let request = replay_request(content);

    let openai = responses_body_for_bench(&ModelRef::new("openai/gpt-5").unwrap(), &request);
    let openai_tool = openai["input"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "function_call_output")
        .unwrap();
    assert_eq!(openai_tool["call_id"], "call_1");
    assert_eq!(
        openai_tool["output"],
        json!([{
            "type": "input_image",
            "image_url": "data:image/png;base64,aGVsbG8=",
        }])
    );

    let anthropic = messages_body_for_bench(
        &ModelRef::new("anthropic/claude-sonnet-4-5").unwrap(),
        &request,
    );
    let tool_result = &anthropic["messages"][2]["content"][0];
    assert_eq!(tool_result["type"], "tool_result");
    assert_eq!(tool_result["tool_use_id"], "call_1");
    assert_eq!(
        tool_result["content"],
        json!([{
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "aGVsbG8=",
            },
        }])
    );

    let dashscope = DashScope::new(DashScopeConfig {
        endpoint: Endpoint::Custom {
            base_url: "http://127.0.0.1:1".to_owned(),
        },
        auth: Auth::Bearer("k".to_owned()),
        ..DashScopeConfig::default()
    })
    .unwrap();
    let error = dashscope
        .provider()
        .generate(&ModelRef::new("dashscope/qwen3-vl-plus").unwrap(), request)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
    assert_eq!(
        error.field.as_deref(),
        Some("messages[2].content[0].content[0]"),
        "{error:?}"
    );
}
