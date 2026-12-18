use serde::{Deserialize, Serialize};

use crate::sandbox::Confine;

/// A request to open a boundary on the server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryRequest {
    /// What the boundary enforces; the server re-checks that it can.
    pub confine: Confine,
    /// The id to store it under; the server assigns one when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

/// The id a boundary was stored under.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryAnswer {
    /// The id every session route is scoped under.
    pub id: String,
}
