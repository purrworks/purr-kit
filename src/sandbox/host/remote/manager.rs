//! The far side's sessions, as one boundary the client holds open.

use std::sync::Arc;

use async_trait::async_trait;

use super::session::ClientSession;
use super::wire::Wire;
use crate::error::{ErrorKind, Result};
use crate::sandbox::proto::SessionRequest;
use crate::sandbox::{Session, SessionInfo, SessionManager, SessionSpec};

/// The sessions started through one boundary, kept by the id the endpoint gave the boundary.
///
/// Every request names the boundary as well as the session id, because an id may be reused by
/// another boundary after this session ends. A handle therefore cannot reach a session that reused
/// an id elsewhere, even when both boundaries belong to the same identity.
///
/// The boundary lives on the endpoint until it is closed, so a client that drops this handle
/// without [`SessionManager::close`] leaves the far side holding a boundary whose process and
/// socket outlive the connection that opened them. Closing is the call that ends them.
pub(super) struct Manager {
    wire: Arc<Wire>,
    boundary: String,
}

impl Manager {
    pub(super) fn new(wire: Arc<Wire>, boundary: String) -> Self {
        Self { wire, boundary }
    }
}

#[async_trait]
impl SessionManager for Manager {
    async fn start(&self, spec: SessionSpec) -> Result<Box<dyn Session>> {
        let answer = self
            .wire
            .start(&self.boundary, &SessionRequest { spec })
            .await?;
        Ok(Box::new(ClientSession::new(
            Arc::clone(&self.wire),
            self.boundary.clone(),
            answer,
        )))
    }

    /// No sessions, because the protocol has no route that lists them.
    ///
    /// The seam says an empty list is "no reliable source", which is exactly the truth here: the
    /// client tracks the handles it was given and cannot ask the endpoint for the rest.
    async fn list(&self) -> Result<Vec<SessionInfo>> {
        Ok(Vec::new())
    }

    async fn terminate(&self, id: &str) -> Result<()> {
        self.wire.terminate(&self.boundary, id).await
    }

    /// Close is idempotent: an endpoint that no longer knows this boundary has reached the state
    /// this call exists to reach, whether the caller is closing twice or retrying after a dropped
    /// answer.
    async fn close(&self) -> Result<()> {
        match self.wire.close_boundary(&self.boundary).await {
            Ok(()) => Ok(()),
            Err(error) if error.kind == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }
}
