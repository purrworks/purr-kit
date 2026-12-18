use super::*;
use crate::error::Result;
use serde::{Deserialize, Serialize};

/// What a backend instance is built to enforce.
///
/// Fixed when the instance is created, because a backend serves exactly one
/// session — so "the policy of this call" and "the policy of this session" are the
/// same thing, and a per-call field would re-open what it means to run a narrower
/// call inside a wider boundary.
///
/// Resources are the one exception: [`Resources::narrowed_to`] lets a call ask for less.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Confine {
    /// The file boundary.
    #[serde(default)]
    pub files: Files,
    /// The egress posture.
    #[serde(default)]
    pub net: NetPolicy,
    /// Which environment the child sees.
    #[serde(default)]
    pub env: EnvPolicy,
    /// How a command may be run.
    #[serde(default)]
    pub exec: ExecPolicy,
    /// The ceiling for one command.
    #[serde(default)]
    pub resources: Resources,
}

impl Confine {
    /// Validate every dimension at once.
    pub fn validate(&self) -> Result<()> {
        self.files.normalized().map(|_| ())?;
        self.net.validate()
    }

    /// Whether `next` confines at least as tightly as `self`.
    ///
    /// The only direction a configuration change may move. An output cap left unset is the host's
    /// default ceiling, so a larger explicit cap widens rather than narrows.
    #[must_use]
    pub fn narrows_to(&self, next: &Self) -> bool {
        self.files.narrows_to(&next.files)
            && self.net.narrows_to(&next.net)
            && self.env.narrows_to(&next.env)
            && self.exec.narrows_to(&next.exec)
            && self.resources.narrows_to(&next.resources)
    }
}

// ---------------------------------------------------------------------------
// What a backend can enforce
// ---------------------------------------------------------------------------
