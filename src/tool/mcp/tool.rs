//! One tool a server listed, as this crate's [`Tool`].
//!
//! A listing is mapped whole — every tool, in the order the server gave them — so a tool here is the
//! smallest thing that can answer a call: the definition a model reads, and the peer of the connection
//! that listed it. Nothing else lives on it, which is why a call never reconnects: the connection is
//! a fact this value was built with, not a lookup it performs.

use std::time::Duration;

use async_trait::async_trait;
use rmcp::RoleClient;
use rmcp::model::{
    CallToolRequestParams, CallToolResult, CancelledNotification, CancelledNotificationParam,
    ClientRequest, JsonObject, ProgressNotificationParam, ProgressToken, Request, RequestId,
    ServerResult,
};
use rmcp::service::{Peer, PeerRequestOptions, ServiceError};

use crate::error::{Error, ErrorKind, Result};
use crate::message::{Content, Part, ToolArguments, ToolDefinition, ToolName};
use crate::tracing::event;

use crate::tool::{Binding, Progress, Tool};

use super::content;
use super::error;
use super::progress::{ProgressHub, ProgressSubscription};

/// How long after a response the handler tasks that were already spawned for earlier progress
/// notifications are given to deliver into the subscription before it is dropped.
const PROGRESS_DRAIN_GRACE: Duration = Duration::from_millis(25);

/// Sends the MCP cancellation notification when a call future is dropped before its response.
///
/// `RequestHandle::await_response` has no drop guard of its own, while rmcp's high-level `call_tool`
/// arms one. The progress path sends the request itself, so it owns the same best-effort guarantee:
/// dropping the future wakes a task that queues the notification on the peer.
struct CancelOnDrop {
    peer: Peer<RoleClient>,
    request_id: RequestId,
    armed: bool,
}

impl CancelOnDrop {
    fn new(peer: Peer<RoleClient>, request_id: RequestId) -> Self {
        Self {
            peer,
            request_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let peer = self.peer.clone();
        let request_id = self.request_id.clone();
        handle.spawn(async move {
            let notification = CancelledNotification::new(CancelledNotificationParam::new(
                Some(request_id),
                Some("request abandoned by the caller".to_owned()),
            ));
            let _ = peer.send_notification(notification.into()).await;
        });
    }
}

/// Removes one call's progress token from the connection hub on every exit path.
struct CloseProgressOnDrop {
    hub: ProgressHub,
    token: ProgressToken,
}

impl Drop for CloseProgressOnDrop {
    fn drop(&mut self) {
        self.hub.finish(&self.token);
    }
}

/// A tool that answers over an MCP connection.
pub(super) struct Remote {
    definition: ToolDefinition,
    peer: Peer<RoleClient>,
    progress: ProgressHub,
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
        progress: &ProgressHub,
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

    /// Send `tools/call` and, when a sink is attached, consume progress notifications for its token.
    ///
    /// The timeout wraps the whole wait, and dropping the future sends the protocol's cancellation
    /// best-effort. Early notifications are buffered by `ProgressHub` until this call subscribes, and
    /// the subscription is kept briefly after the response so notifications already spawned by the
    /// service can drain before the token is unregistered, in scheduler-dependent order. Without a
    /// sink the same request path runs with no subscriber and discards any notifications the server
    /// still sent.
    async fn call_with_progress(
        &self,
        request: CallToolRequestParams,
        progress: &Progress<'_>,
    ) -> Result<CallToolResult> {
        let handle = self
            .peer
            .send_cancellable_request(
                ClientRequest::CallToolRequest(Request::new(request)),
                PeerRequestOptions::no_options(),
            )
            .await
            .map_err(|error| self.failure(error))?;
        let token = handle.progress_token.clone();
        let _cleanup = CloseProgressOnDrop {
            hub: self.progress.clone(),
            token: token.clone(),
        };
        let mut cancel = CancelOnDrop::new(handle.peer.clone(), handle.id.clone());
        let mut subscriber = progress.enabled().then(|| self.progress.subscribe(token));
        let response = handle.await_response();
        tokio::pin!(response);
        let deadline = tokio::time::sleep(self.timeout);
        tokio::pin!(deadline);
        let mut progress_open = subscriber.is_some();
        let result = loop {
            tokio::select! {
                result = &mut response => {
                    cancel.disarm();
                    break result;
                }
                () = &mut deadline => {
                    return Err(error::call_timeout(
                        self.definition.name.as_str(),
                        self.timeout,
                    ));
                }
                notification = async {
                    match subscriber.as_mut() {
                        Some(subscriber) => subscriber.recv().await,
                        None => std::future::pending().await,
                    }
                }, if progress_open => match notification {
                    Some(notification) => {
                        if progress.enabled() {
                            progress.emit(progress_part(notification));
                        }
                    }
                    None => progress_open = false,
                },
            }
        };
        if let Some(subscriber) = subscriber.as_mut() {
            drain_progress(subscriber, progress).await;
        }
        drop(subscriber);
        let result = result.map_err(|error| self.failure(error))?;
        call_result(result).map_err(|error| self.failure(error))
    }
}

/// Drain notifications that the service had already spawned before the response arrived.
///
/// The handler task is created before the response is processed, but it runs on the runtime
/// independently of this call's future. Give it a few scheduler turns and a short bounded grace to
/// reach the subscription, then let the subscriber drop unregister the token.
async fn drain_progress(subscriber: &mut ProgressSubscription, progress: &Progress<'_>) {
    let deadline = tokio::time::Instant::now() + PROGRESS_DRAIN_GRACE;
    loop {
        while let Some(notification) = subscriber.try_recv() {
            progress.emit(progress_part(notification));
        }
        tokio::task::yield_now().await;
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        match tokio::time::timeout(remaining, subscriber.recv()).await {
            Ok(Some(notification)) => progress.emit(progress_part(notification)),
            _ => break,
        }
    }
}

/// Map a completed `tools/call` response the way rmcp's direct `call_tool` helper does.
pub(super) fn call_result(
    result: ServerResult,
) -> std::result::Result<CallToolResult, ServiceError> {
    match result {
        ServerResult::CallToolResult(result) => Ok(result),
        ServerResult::EmptyResult(_) | ServerResult::TaskAckResult(_) => {
            Ok(CallToolResult::default())
        }
        ServerResult::CustomResult(custom) => {
            let meta_only = custom
                .0
                .as_object()
                .is_some_and(|map| map.keys().all(|key| key == "_meta"));
            if meta_only {
                Ok(CallToolResult::default())
            } else {
                Err(ServiceError::UnexpectedResponse)
            }
        }
        _ => Err(ServiceError::UnexpectedResponse),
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
        let result = self.call_with_progress(request, &progress).await?;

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
