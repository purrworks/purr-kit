//! One session on the far side, driven by requests.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;

use super::wire::Wire;
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::proto::SessionAnswer;
use crate::sandbox::{Session, SessionExit, SessionOutput};

/// How long the first poll for an exit waits, and how long any later one may.
const WAIT_FIRST: Duration = Duration::from_millis(25);
const WAIT_LAST: Duration = Duration::from_millis(500);

/// A session the endpoint runs, as a handle that names it.
pub(super) struct ClientSession {
    wire: Arc<Wire>,
    boundary: String,
    id: String,
    pid: Option<u32>,
}

impl ClientSession {
    pub(super) fn new(wire: Arc<Wire>, boundary: String, answer: SessionAnswer) -> Self {
        Self {
            wire,
            boundary,
            id: answer.id,
            pid: answer.pid,
        }
    }
}

#[async_trait]
impl Session for ClientSession {
    fn id(&self) -> &str {
        &self.id
    }

    fn pid(&self) -> Option<u32> {
        self.pid
    }

    async fn read(&self, after_seq: u64, max_bytes: usize) -> Result<SessionOutput> {
        self.wire
            .output(&self.boundary, &self.id, after_seq, max_bytes)
            .await?
            .decode()
    }

    async fn write(&self, bytes: &[u8]) -> Result<()> {
        self.wire.write(&self.boundary, &self.id, bytes).await
    }

    async fn close_input(&self) -> Result<()> {
        self.wire.close_input(&self.boundary, &self.id).await
    }

    async fn terminate(&self) -> Result<()> {
        self.wire.terminate(&self.boundary, &self.id).await
    }

    /// Wait by asking, because the seam has no watch channel.
    ///
    /// A local session is signalled when its process exits; over a wire the exit is a value the
    /// endpoint reports, and this handle has nothing to subscribe to. So the state is polled with a
    /// short backoff: the first answers come fast enough that a short-lived command is seen as short,
    /// and the delay doubles to a ceiling so an idle session costs a handful of requests a second.
    ///
    /// It has no deadline, because a session has none: waiting is the seam's word for "until it
    /// ends", and a caller that wants a bound puts one around the call. Each request is bounded on its
    /// own, so a stalled connection is an error rather than a wait that never returns.
    async fn wait(&self) -> Result<SessionExit> {
        let mut delay = WAIT_FIRST;
        loop {
            let state = self.wire.state(&self.boundary, &self.id).await?;
            if let Some(exit) = state.exit {
                return Ok(exit);
            }
            if let Some(failure) = state.failure {
                return Err(failure.into_error());
            }
            if !state.running {
                return Err(Error::new(
                    ErrorKind::Internal,
                    format!(
                        "the endpoint reports session {:?} as stopped and carries no exit",
                        self.id
                    ),
                )
                .at("exit"));
            }
            tokio::time::sleep(delay).await;
            delay = (delay * 2).min(WAIT_LAST);
        }
    }

    /// Close by deleting, and read an already-absent session as closed.
    ///
    /// The endpoint keeps a session only until it is deleted, so a second close — or a retry after a
    /// connection that dropped mid-answer — finds nothing left. That is the state this call exists to
    /// reach, not a failure to reach it.
    async fn close(&self) -> Result<()> {
        match self.wire.close_session(&self.boundary, &self.id).await {
            Ok(()) => Ok(()),
            Err(error) if error.kind == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }
}
