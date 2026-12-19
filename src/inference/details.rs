use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::message::PartKind;

/// How long a cache write is kept for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CacheTtl {
    /// Five minutes.
    #[serde(rename = "5m")]
    FiveMinutes,
    /// One hour.
    #[serde(rename = "1h")]
    OneHour,
}

/// The half of one call's account that is not summed by a budget accumulator.
///
/// It has no `add`: a caller that wants to accumulate a breakdown does so explicitly, because a
/// breakdown and a price have no provider-independent sum semantics. "Breakdown" is the operative
/// word — `cache_writes` is additive and still lives here, because summing it per TTL is a decision
/// about which question is being answered, not a default.
///
/// That is why [`OutputTokenUsage`] is a field here while its counterpart
/// [`InputTokenUsage`] sits on [`Usage`], and why a field that moves between the two has changed
/// what it promises. Everything below is discarded by [`Usage::add_meter`], so it survives a
/// [`Usage::fold`] only if the caller writes the fold itself.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Details {
    /// Input tokens per content kind.
    ///
    /// Keyed by [`PartKind`] rather than by a narrower "modality" list: a provider that reports
    /// reasoning or tool-call tokens has no bucket to put them in otherwise, and a second vocabulary
    /// would let a new kind be counted by neither.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub input_kinds: BTreeMap<PartKind, u64>,
    /// Output tokens per content kind.
    ///
    /// Buckets may **overlap**: a reasoning bucket can sit inside the text bucket, because
    /// [`ReasoningAccounting::IncludedInOutput`] is the common default. So [`Usage::validate`] bounds
    /// each key against the total and not their sum — a breakdown that summed to the total would
    /// reject a legitimate report from a provider that counts both.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub output_kinds: BTreeMap<PartKind, u64>,
    /// Cache writes per TTL.
    ///
    /// The TTL bins are disjoint, so [`Usage::validate`] bounds their sum by the prompt total.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cache_writes: BTreeMap<CacheTtl, u64>,
    /// Output-side detail.
    ///
    /// `output_tokens` is the generated total; when reasoning is `Additional` (or `Unknown`), response
    /// limit checks count reported reasoning tokens beside the total rather than assuming inclusion.
    #[serde(default)]
    pub output: OutputTokenUsage,
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]
mod tests {
    use super::*;

    #[test]
    fn a_breakdown_counts_the_kinds_a_provider_can_actually_report() {
        // The map is keyed by `PartKind` so that a provider reporting reasoning or tool-call tokens
        // has a bucket. If the key were a narrower "modality" enum, those two facts would have to be
        // folded into `text`, which is the folding this crate refuses elsewhere.
        let mut details = Details::default();
        details.input_kinds.insert(PartKind::ToolResult, 40);
        details.output_kinds.insert(PartKind::Reasoning, 12);

        let json = serde_json::to_string(&details).unwrap();
        assert!(json.contains("\"tool_result\":40"), "{json}");
        assert!(json.contains("\"reasoning\":12"), "{json}");

        // A round trip keeps the kinds distinct rather than collapsing them into one bucket.
        let back: Details = serde_json::from_str(&json).unwrap();
        assert_eq!(back, details);
        assert_eq!(back.output_kinds.len(), 1);
    }
}
