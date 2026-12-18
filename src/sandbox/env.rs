use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Which host environment the child may see.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EnvPolicy {
    /// Variables passed through. Empty means none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allow: Vec<String>,
    /// Values the policy injects.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inject: BTreeMap<String, String>,
}

impl EnvPolicy {
    /// Whether `next` exposes no more than `self` does.
    ///
    /// An injected variable that stays allowed in `next` must stay injected at the same value:
    /// dropping the injection would expose the host's variable instead.
    #[must_use]
    pub fn narrows_to(&self, next: &Self) -> bool {
        let allows_no_more = next.allow.iter().all(|name| self.allow.contains(name));
        let injects_no_more = next
            .inject
            .iter()
            .all(|(key, value)| self.inject.get(key) == Some(value));
        let overrides_stay = self
            .inject
            .iter()
            .all(|(key, value)| !next.allow.contains(key) || next.inject.get(key) == Some(value));
        allows_no_more && injects_no_more && overrides_stay
    }
}
