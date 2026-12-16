use serde::{Deserialize, Serialize};

use crate::sandbox::{SessionExit, SessionSpec};

/// A request to start a session inside an open boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRequest {
    /// The boundary the session runs in.
    pub boundary: String,
    /// What to run; a spec that widens the boundary is refused rather than narrowed.
    pub spec: SessionSpec,
}

/// The answer to a session start.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionAnswer {
    /// The id the session is addressed by.
    pub id: String,
    /// Its process id, when the host has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
}

/// A session's current state, which is all `wait` needs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionState {
    /// Its id.
    pub id: String,
    /// Its process id, when the host has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    /// Whether it is still running, as of this answer.
    #[serde(default)]
    pub running: bool,
    /// How it ended, once it has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit: Option<SessionExit>,
    /// Why the exit could not be collected, when the host's wait failed.
    ///
    /// A failed wait is a terminal state rather than "still running": the session is not
    /// running a wait that can ever answer, and a client polling for an exit would otherwise
    /// poll forever.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<super::Failure>,
}
