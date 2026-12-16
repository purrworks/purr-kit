use super::files::subset_or_all;
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// The network posture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NetMode {
    /// Leaves networking to the host: not a posture, the absence of one.
    #[default]
    Default,
    /// Traffic goes through `proxy`.
    Proxy,
    /// Only the listed destinations.
    AllowList,
    /// Nothing outbound.
    DenyAll,
}

impl NetMode {
    /// How strict this posture is. Higher is stricter.
    ///
    /// Spelled out rather than taken from the declaration order: relying on that order would make a
    /// reordering of the variants a silent semantic change.
    fn rank(self) -> u8 {
        match self {
            Self::Default => 0,
            Self::Proxy => 1,
            Self::AllowList => 2,
            Self::DenyAll => 3,
        }
    }
}

/// A rule's verdict.
///
/// `Deny` is the zero value and is never omitted from a document: a dropped deny
/// rule would invert the policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NetAction {
    /// Refuse it.
    #[default]
    Deny,
    /// Allow it.
    Allow,
}

/// One ordered network rule. The first match wins.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetRule {
    /// The verdict.
    #[serde(default)]
    pub action: NetAction,
    /// A hostname suffix or an exact IP literal.
    pub host: String,
    /// One port; absent matches any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    /// Attached to a deny rule so the model can read what was blocked and why.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// TLS interception for `CONNECT` traffic.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Mitm {
    /// Whether interception is on.
    #[serde(default)]
    pub enabled: bool,
    /// Read bodies, not just headers.
    #[serde(default)]
    pub inspect_bodies: bool,
    /// Cap on an inspected body; absent means the backend's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_body_bytes: Option<u64>,
    /// Destinations to intercept.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hosts: Vec<String>,
    /// Destinations never to intercept.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude_hosts: Vec<String>,
}

/// The outbound posture and its allow-lists.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct NetPolicy {
    /// What the backend enforces.
    #[serde(default)]
    pub mode: NetMode,
    /// Hostname suffixes and exact IPs, optionally `:port`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allow_hosts: Vec<String>,
    /// Ordered rules, first match wins.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rules: Vec<NetRule>,
    /// The URL traffic is routed through when the mode is [`NetMode::Proxy`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proxy: Option<String>,
    /// Local sockets a sandboxed process may reach.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unix_sockets: Vec<String>,
    /// TLS interception.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mitm: Option<Mitm>,
}

impl NetPolicy {
    /// Check the policy's rules against its mode.
    ///
    /// A rule, allow-list entry or proxy that the mode cannot enforce is refused here rather than
    /// silently ignored: a `Default` posture that carries rules asks for the absence of a policy and
    /// a policy at once, `DenyAll` cannot also carry rules, `AllowList` has no upstream proxy, and
    /// `Proxy` needs one.
    ///
    /// # Errors
    ///
    /// The mode and the rules, allow-list or proxy contradict each other.
    pub fn validate(&self) -> Result<()> {
        let listed = !self.allow_hosts.is_empty() || !self.rules.is_empty();
        match self.mode {
            NetMode::Default => {
                if listed || self.proxy.is_some() {
                    return Err(Error::unsupported(
                        "network rules, an allow list or a proxy need a network mode",
                    )
                    .at("net"));
                }
            }
            NetMode::DenyAll => {
                if listed || self.proxy.is_some() {
                    return Err(Error::invalid(
                        "a denied network cannot also carry allow-list rules or a proxy",
                    )
                    .at("net"));
                }
            }
            NetMode::AllowList => {
                if self.proxy.is_some() {
                    return Err(
                        Error::invalid("an allow-list network cannot also name a proxy")
                            .at("net.proxy"),
                    );
                }
            }
            NetMode::Proxy => {
                if self.proxy.is_none() {
                    return Err(Error::invalid("proxy mode needs net.proxy").at("net.proxy"));
                }
            }
        }
        Ok(())
    }

    /// Whether `next` grants no more egress than `self` does.
    #[must_use]
    pub fn narrows_to(&self, next: &Self) -> bool {
        // A stricter posture is a higher rank; `Default` is the widest of all.
        next.mode.rank() >= self.mode.rank()
            && subset_or_all(&self.allow_hosts, &next.allow_hosts)
            && subset_or_all(&self.unix_sockets, &next.unix_sockets)
            && match (&self.mitm, &next.mitm) {
                // Turning interception on narrows; turning it off widens.
                (None, _) => true,
                (Some(_), None) => false,
                (Some(before), Some(after)) => !before.enabled || after.enabled,
            }
    }
}

#[cfg(test)]
mod tests {
    use super::NetMode;

    #[test]
    fn a_stricter_posture_narrows_regardless_of_declaration_order() {
        assert!(NetMode::DenyAll.rank() > NetMode::AllowList.rank());
        assert!(NetMode::AllowList.rank() > NetMode::Proxy.rank());
        assert!(NetMode::Proxy.rank() > NetMode::Default.rank());
    }
}
