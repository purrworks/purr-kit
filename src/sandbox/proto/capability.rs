use serde::{Deserialize, Serialize};

use super::PROTOCOL_VERSION;
use crate::sandbox::{BackendCapabilities, Enforcement, SessionFeatures};

/// What the server can enforce, as `GET /v1/capabilities` answers it.
///
/// Fetched before anything is opened because [`crate::sandbox::Sandbox::open`] checks the boundary
/// against these synchronously; the protocol version is checked first, since a report from another
/// version is not a report this client can branch on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityReport {
    /// The wire version the server speaks.
    pub protocol: u32,
    /// Which implementation answered: a name for a human, never a thing to branch on.
    pub host: String,
    /// What the backend can enforce.
    #[serde(default)]
    pub enforcement: Enforcement,
    /// Which session features exist.
    #[serde(default)]
    pub features: SessionFeatures,
}

impl CapabilityReport {
    /// The report a server at this version publishes for these capabilities.
    #[must_use]
    pub fn new(host: impl Into<String>, capabilities: BackendCapabilities) -> Self {
        Self {
            protocol: PROTOCOL_VERSION,
            host: host.into(),
            enforcement: capabilities.enforcement,
            features: capabilities.features,
        }
    }

    /// The two halves a [`crate::sandbox::Backend`] reports, for a client that stores what it read.
    #[must_use]
    pub fn backend_capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            enforcement: self.enforcement.clone(),
            features: self.features,
        }
    }
}
