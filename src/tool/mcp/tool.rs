//! One tool a server listed, as this crate's [`Tool`].
//!
//! A listing is mapped whole — every tool, in the order the server gave them — so a tool here is the
//! smallest thing that can answer a call: the definition a model reads, and the peer of the connection
//! that listed it. Nothing else lives on it, which is why a call never reconnects: the connection is
//! a fact this value was built with, not a lookup it performs.

use std::time::Duration;

use async_trait::async_trait;
use futures_util::{FutureExt, StreamExt};
use rmcp::RoleClient;
use rmcp::handler::client::progress::ProgressDispatcher;
use rmcp::model::{
    CallToolRequestParams, CallToolResult, ClientRequest, JsonObject, ProgressNotificationParam,
    Request, ServerResult,
};
use rmcp::service::{Peer, PeerRequestOptions, ServiceError};

use crate::error::{Error, ErrorKind, Result};
use crate::message::{Content, Part, ToolArguments, ToolDefinition, ToolName};
use crate::tracing::event;

use crate::tool::{Binding, Progress, Tool};

use super::content;
use super::error;

/// A tool that answers over an MCP connection.
pub(super) struct Remote {
    definition: ToolDefinition,
    peer: Peer<RoleClient>,
    progress: ProgressDispatcher,
    timeout: Duration,
}

impl Remote {
    /// Map one listed tool, named for the caller and refusing a name this crate cannot carry.
    ///
    /// The description and the schema travel as the server wrote them: `input_schema` is the server's
    /// JSON Schema object, copied rather than reinterpreted, because a model reads the schema the tool
    /// will actually be called with. The dispatcher comes from the connection that listed the tool so
    /// its progress tokens stay scoped to that connection. A tool whose name is not one this crate can
    /// hand a provider is refused by name instead of being skipped — a listing is mapped whole or it is
    /// an `Err`.
    pub(super) fn new(
        peer: &Peer<RoleClient>,
        progress: &ProgressDispatcher,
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
            progress: progress.clone(),
            timeout,
        })
    }

    /// Map a failure of the progress-aware call path to this crate's vocabulary.
    fn failure(&self, error: ServiceError) -> Error {
        match error {
            ServiceError::Timeout { .. } => {
                error::call_timeout(self.definition.name.as_str(), self.timeout)
            }
            other => error::call(self.definition.name.as_str(), &other),
        }
    }

    /// Send `tools/call` and consume progress notifications for its token until the response arrives.
    ///
    /// The request's own timeout sends the protocol's cancellation when it fires, and dropping the
    /// subscriber unregisters the token once no response is still owed.
    async fn call_with_progress(
        &self,
        request: CallToolRequestParams,
        progress: &Progress<'_>,
    ) -> Result<CallToolResult> {
        let handle = self
            .peer
            .send_cancellable_request(
                ClientRequest::CallToolRequest(Request::new(request)),
                PeerRequestOptions::with_timeout(self.timeout),
            )
            .await
            .map_err(|error| self.failure(error))?;
        let mut subscriber = self.progress.subscribe(handle.progress_token.clone()).await;
        let response = handle.await_response();
        tokio::pin!(response);
        let mut progress_open = true;
        let response = loop {
            tokio::select! {
                result = &mut response => break result,
                notification = subscriber.next(), if progress_open => match notification {
                    Some(notification) => progress.emit(progress_part(notification)),
                    None => progress_open = false,
                },
            }
        };
        // A notification sent before the response can already be queued when the response wins the
        // select; drain what is buffered before unsubscribing so none is lost.
        while let Some(Some(notification)) = subscriber.next().now_or_never() {
            progress.emit(progress_part(notification));
        }
        drop(subscriber);
        let result = response.map_err(|error| self.failure(error))?;
        match result {
            ServerResult::CallToolResult(result) => Ok(result),
            _ => Err(self.failure(ServiceError::UnexpectedResponse)),
        }
    }
}

/// Map one progress notification to the structured part a sink receives.
///
/// `progress` is always present; `total` and `message` are added only when the server sent them.
/// `serde_json::Value::from` turns a non-finite float into `null` because JSON has no such number;
/// the wire decoder only accepts finite JSON numbers, so that path cannot panic.
pub(super) fn progress_part(notification: ProgressNotificationParam) -> Part {
    let mut value = serde_json::Map::new();
    value.insert(
        "progress".to_owned(),
        serde_json::Value::from(notification.progress),
    );
    if let Some(total) = notification.total {
        value.insert("total".to_owned(), serde_json::Value::from(total));
    }
    if let Some(message) = notification.message {
        value.insert("message".to_owned(), serde_json::Value::String(message));
    }
    Part::Data {
        media_type: Some("application/json".to_owned()),
        value: serde_json::Value::Object(value),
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
    /// When the binding carries a progress sink, each `notifications/progress` received while
    /// `tools/call` runs is emitted as a `Part::Data` through `binding.progress()`. A call without a
    /// sink takes the direct `call_tool` path and subscribes to nothing.
    async fn execute(&self, binding: Binding<'_>, arguments: &ToolArguments) -> Result<Content> {
        let arguments = arguments.decode::<JsonObject>()?;
        let request = CallToolRequestParams::new(self.definition.name.as_str().to_owned())
            .with_arguments(arguments);
        let progress = binding.progress();
        let result = if progress.enabled() {
            self.call_with_progress(request, &progress).await?
        } else {
            // rmcp's high-level call helper takes no per-request timeout option; dropping its future
            // sends the protocol's cancellation, so the bound wraps the whole call here.
            tokio::time::timeout(self.timeout, self.peer.call_tool(request))
                .await
                .map_err(|_| error::call_timeout(self.definition.name.as_str(), self.timeout))?
                .map_err(|error| error::call(self.definition.name.as_str(), &error))?
        };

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
