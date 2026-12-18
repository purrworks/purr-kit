//! One tool a server listed, as this crate's [`Tool`].
//!
//! A listing is mapped whole — every tool, in the order the server gave them — so a tool here is the
//! smallest thing that can answer a call: the definition a model reads, and the peer of the connection
//! that listed it. Nothing else lives on it, which is why a call never reconnects: the connection is
//! a fact this value was built with, not a lookup it performs.

use std::time::Duration;

use async_trait::async_trait;
use rmcp::RoleClient;
use rmcp::model::{CallToolRequestParams, JsonObject};
use rmcp::service::Peer;

use crate::error::{Error, ErrorKind, Result};
use crate::message::{Content, ToolArguments, ToolDefinition, ToolName};
use crate::tracing::event;

use crate::tool::{Binding, Tool};

use super::content;
use super::error;

/// A tool that answers over an MCP connection.
pub(super) struct Remote {
    definition: ToolDefinition,
    peer: Peer<RoleClient>,
    timeout: Duration,
}

impl Remote {
    /// Map one listed tool, named for the caller and refusing a name this crate cannot carry.
    ///
    /// The description and the schema travel as the server wrote them: `input_schema` is the server's
    /// JSON Schema object, copied rather than reinterpreted, because a model reads the schema the tool
    /// will actually be called with. A tool whose name is not one this crate can hand a provider is
    /// refused by name instead of being skipped — a listing is mapped whole or it is an `Err`.
    pub(super) fn new(
        peer: &Peer<RoleClient>,
        listed: rmcp::model::Tool,
        timeout: Duration,
    ) -> Result<Self> {
        let name = ToolName::new(listed.name.as_ref()).map_err(|error| error.at("tool.name"))?;
        let description = listed
            .description
            .as_deref()
            .map(str::to_owned)
            .unwrap_or_default();
        Ok(Self {
            definition: ToolDefinition {
                name,
                description,
                input_schema: serde_json::Value::Object(listed.input_schema.as_ref().clone()),
            },
            peer: peer.clone(),
            timeout,
        })
    }
}

#[async_trait]
impl Tool for Remote {
    fn definition(&self) -> ToolDefinition {
        self.definition.clone()
    }

    /// No capability, for the reason a listing may declare none: a capability is a handle into this
    /// process, and this tool answers from another one.
    ///
    /// MCP progress notifications are not connected to the binding's sink yet, so this tool reports no
    /// progress even when the call carries one.
    async fn execute(&self, _binding: Binding<'_>, arguments: &ToolArguments) -> Result<Content> {
        let arguments = arguments.decode::<JsonObject>()?;
        let request = CallToolRequestParams::new(self.definition.name.as_str().to_owned())
            .with_arguments(arguments);
        // rmcp's high-level call helper takes no per-request timeout option; dropping its future
        // sends the protocol's cancellation, so the bound wraps the whole call here.
        let result = tokio::time::timeout(self.timeout, self.peer.call_tool(request))
            .await
            .map_err(|_| error::call_timeout(self.definition.name.as_str(), self.timeout))?
            .map_err(|error| error::call(self.definition.name.as_str(), &error))?;

        // A remote call's failure becomes prose inside a conversation: the model reads it, and the
        // operator sees neither the failure nor the fact that the call reached the server at all.
        event!(
            debug,
            blocks = crate::tracing::display(result.content.len()),
            kind = if result.is_error == Some(true) {
                "error"
            } else {
                "content"
            },
            "mcp.result"
        );

        // A result the server marked as an error is the failure the model must read. The whole content
        // is summarized rather than its text alone, so an image-only or structured-only error still
        // says what the server sent instead of reading as silence. The kind is `Denied`, this crate's
        // kind for a tool's own refusal: the tool answered and refused the action, which is not a
        // transport failure the dispatcher should retry.
        let content = content::parts(&result)?;
        if result.is_error == Some(true) {
            let message = content::summary(&content);
            return Err(Error::new(
                ErrorKind::Denied,
                if message.is_empty() {
                    format!("{} failed and said nothing about it", self.definition.name)
                } else {
                    message
                },
            )
            .at("tool"));
        }
        Ok(content)
    }
}
