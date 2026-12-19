use super::*;
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// What one call used.
///
/// Totals are **inclusive**: the cache buckets are disjoint subsets of `input_tokens`, and each
/// per-kind bucket is a subset of its side's total. Per-kind buckets may overlap with each other —
/// reasoning can sit inside text — so [`Usage::validate`] bounds every key on its own rather than
/// their sum. Under-reporting means the rest is unattributed; over-reporting is a contradiction,
/// which is what `validate` rejects.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt tokens. Always normalized by the driver, so it is not optional.
    #[serde(default)]
    pub input_tokens: u64,
    /// Generated tokens.
    #[serde(default)]
    pub output_tokens: u64,
    /// Non-token meters, keyed so a new meter is a new kind rather than another
    /// field. This is the answer to "an image has no token bound".
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub work: BTreeMap<WorkKind, u64>,
    /// The cache split of `input_tokens`.
    #[serde(default)]
    pub input: InputTokenUsage,
    /// The breakdowns that cannot be summed across calls.
    #[serde(default)]
    pub details: Details,
    /// The provider's own price. A price is not a meter: [`Usage::add_meter`]
    /// never touches it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub billing: Option<Billing>,
}

/// A non-token meter.
///
/// The unit is part of the name, so values of different kinds never mix even
/// though they share a representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WorkKind {
    /// Images generated.
    #[serde(rename = "images.generated")]
    ImagesGenerated,
    /// Videos generated.
    #[serde(rename = "videos.generated")]
    VideosGenerated,
    /// Characters sent to a speech surface.
    #[serde(rename = "characters.input")]
    InputCharacters,
    /// Billed audio duration, in milliseconds.
    ///
    /// Billed, not measured: a provider charges whole seconds (and often a minimum), so a 0.3s clip
    /// can come back as 1000. A caller that wants how long the audio actually is reads the media
    /// itself — this field says what the call was charged for, which is what a meter is for.
    #[serde(rename = "audio.duration_ms")]
    AudioDurationMillis,
    /// Billed video duration, in milliseconds.
    ///
    /// The same rule as [`Self::AudioDurationMillis`]: what the provider charged, not necessarily how
    /// long the clip plays.
    #[serde(rename = "video.duration_ms")]
    VideoDurationMillis,
}

/// The cache split of the prompt total.
///
/// Every bucket is a subset of the inclusive total, so they sum to at most
/// `input_tokens`. A driver whose wire counts exclusively normalizes on the way
/// in — Anthropic's `input_tokens` excludes cached tokens, so its canonical total
/// is `input_tokens + cache_read + cache_write`.
///
/// Its sibling [`OutputTokenUsage`] describes the other side but lives in [`Details`]
/// instead of here. Between *these two types* the placement is **summability**: [`Usage::add_meter`]
/// sums the fields of [`Usage`] and drops everything in [`Details`]. These three buckets add up across
/// calls; reasoning tokens do not, because whether they are already inside `output_tokens` is a
/// per-provider fact.
///
/// Summability is necessary but not sufficient for a place in [`Usage`]. `Details::cache_writes` is
/// additive and still lives in `Details`, because a per-TTL breakdown is a breakdown — the answer to
/// "which cache tier did this call pay for" — and a total without its tiers is what a budget
/// accumulator needs, not what an invoice does. The rule is that a field in [`Usage`] is summed
/// *without a decision*; a field whose summing would require one lives in `Details`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct InputTokenUsage {
    /// Read from the provider's cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_tokens: Option<u64>,
    /// Written to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u64>,
    /// Neither read nor written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncached_tokens: Option<u64>,
}

/// Whether reasoning tokens are counted inside the output total.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningAccounting {
    /// `reasoning_tokens` is a subset of `output_tokens`.
    #[default]
    IncludedInOutput,
    /// The provider accounts for reasoning **besides** the output total.
    Additional,
    /// A count was reported, but its inclusion is undocumented. Kept rather
    /// than dropped: a number whose meaning is unknown is still evidence. Response limit checks count
    /// it conservatively as additional rather than assuming it is already inside `output_tokens`.
    Unknown,
}

/// Output-side detail whose sum semantics depend on the provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OutputTokenUsage {
    /// Reasoning tokens, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
    /// How those tokens relate to the output total.
    #[serde(default)]
    pub reasoning_accounting: ReasoningAccounting,
}

impl Usage {
    /// Prompt plus generated tokens. Derived, so it can never disagree with its
    /// parts.
    #[must_use]
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }

    /// One meter, or `None` when it was not reported.
    ///
    /// Absence is not zero: a call that reported an images meter of `0` returns `Some(0)`, while a
    /// call that reported no images meter returns `None`. A counter read through this method can
    /// therefore tell a measured zero from a missing measurement.
    #[must_use]
    pub fn work_value(&self, kind: WorkKind) -> Option<u64> {
        self.work.get(&kind).copied()
    }

    /// Sum the meters a budget accumulator sums.
    ///
    /// Token totals, the input-side cache counters and the typed work meters —
    /// and deliberately **not** `details` or `billing`: a breakdown and a price
    /// have no provider-independent sum, and a price describes one call rather
    /// than an amount to add up.
    ///
    /// A work meter survives only when both sides reported it: an absent meter is
    /// unknown rather than zero, so adding it as zero would turn an unknown into a
    /// measured total.
    #[must_use]
    pub fn add_meter(&self, other: &Self) -> Self {
        let mut work = BTreeMap::new();
        for (kind, value) in &self.work {
            if let Some(other) = other.work.get(kind) {
                work.insert(*kind, value.saturating_add(*other));
            }
        }
        Self {
            input_tokens: self.input_tokens.saturating_add(other.input_tokens),
            output_tokens: self.output_tokens.saturating_add(other.output_tokens),
            work,
            input: InputTokenUsage {
                cache_read_tokens: sum_options(
                    self.input.cache_read_tokens,
                    other.input.cache_read_tokens,
                ),
                cache_write_tokens: sum_options(
                    self.input.cache_write_tokens,
                    other.input.cache_write_tokens,
                ),
                uncached_tokens: sum_options(
                    self.input.uncached_tokens,
                    other.input.uncached_tokens,
                ),
            },
            // A breakdown and a price are not meters.
            details: Details::default(),
            billing: None,
        }
    }

    /// Fold another report in, price included.
    ///
    /// An unknown price stays unknown unless **both** sides reported one, in the
    /// same currency and scale: one known half does not make an unknown whole
    /// known, and a currency conversion is not this type's decision. Two reported
    /// prices that cannot be added — a currency or scale mismatch, or an integer
    /// overflow — are refused rather than silently turned into no price.
    ///
    /// # Errors
    ///
    /// Both sides reported a price and the two cannot be added: mismatched currency
    /// or scale, or units that overflow `i64`. The error is
    /// [`ErrorKind::Invalid`](crate::ErrorKind::Invalid) at `billing.cost`.
    pub fn fold(&self, other: &Self) -> Result<Self> {
        let mut total = self.add_meter(other);
        total.billing = match (&self.billing, &other.billing) {
            (Some(mine), Some(theirs)) => Some(Billing {
                input_tokens: sum_options(mine.input_tokens, theirs.input_tokens),
                output_tokens: sum_options(mine.output_tokens, theirs.output_tokens),
                cost: match (&mine.cost, &theirs.cost) {
                    (Some(a), Some(b)) => Some(a.checked_add(b).ok_or_else(|| {
                        if a.currency != b.currency || a.scale != b.scale {
                            Error::invalid(format!(
                                "cannot add a price in {} at scale {} to one in {} at scale {}",
                                a.currency, a.scale, b.currency, b.scale
                            ))
                        } else {
                            Error::invalid(format!(
                                "adding prices in {} at scale {} overflows the integer unit range",
                                a.currency, a.scale
                            ))
                        }
                        .at("billing.cost")
                    })?),
                    _ => None,
                },
            }),
            _ => None,
        };
        Ok(total)
    }

    /// The consistency rules, run where a response is validated rather than on
    /// every read.
    ///
    /// Two shapes: a bucket may not exceed the total it is a subset of, and a
    /// breakdown may not exceed its total either. Over-reporting is a
    /// contradiction; under-reporting is merely unattributed. A sum that would
    /// overflow `u64` is refused rather than saturated.
    pub fn validate(&self) -> Result<()> {
        if self.input_tokens.checked_add(self.output_tokens).is_none() {
            return Err(Error::invalid(format!(
                "prompt tokens ({}) and generated tokens ({}) overflow the total",
                self.input_tokens, self.output_tokens
            )));
        }
        // Not `sum_options`: an unknown half must not hide a known bucket. Summing two meters keeps
        // an unknown, but checking a bound only needs the parts that were reported. The sum is in
        // `u128` because saturating at `u64::MAX` would let an over-report equal the total.
        let cache_sum = known_sum(
            self.input.cache_read_tokens,
            self.input.cache_write_tokens,
            self.input.uncached_tokens,
        );
        if cache_sum > u128::from(self.input_tokens) {
            return Err(Error::invalid(format!(
                "cache and uncached input tokens ({cache_sum}) exceed the prompt total ({})",
                self.input_tokens
            )));
        }
        let writes_sum = self
            .details
            .cache_writes
            .values()
            .try_fold(0u128, |sum, value| sum.checked_add(u128::from(*value)))
            .ok_or_else(|| Error::invalid("cache write breakdown overflows the prompt total"))?;
        if writes_sum > u128::from(self.input_tokens) {
            return Err(Error::invalid(format!(
                "cache write breakdown ({writes_sum}) exceeds the prompt total ({})",
                self.input_tokens
            )));
        }
        for (kind, count) in &self.details.input_kinds {
            if *count > self.input_tokens {
                return Err(Error::invalid(format!(
                    "{kind:?} input tokens ({count}) exceed the prompt total ({})",
                    self.input_tokens
                )));
            }
        }
        for (kind, count) in &self.details.output_kinds {
            if *count > self.output_tokens {
                return Err(Error::invalid(format!(
                    "{kind:?} output tokens ({count}) exceed the generated total ({})",
                    self.output_tokens
                )));
            }
        }
        if self.details.output.reasoning_accounting == ReasoningAccounting::IncludedInOutput
            && self
                .details
                .output
                .reasoning_tokens
                .is_some_and(|tokens| tokens > self.output_tokens)
        {
            return Err(Error::invalid(
                "reasoning tokens exceed the generated total they are declared to be inside",
            ));
        }
        Ok(())
    }
}

/// The sum of what was reported, treating an unreported half as absent rather than unknown.
///
/// [`sum_options`] keeps an unknown half unknown because adding an unknown as zero is a quieter
/// lie. That rule is right for a total and wrong for a bound: a cache bucket that *was* reported and
/// exceeds the prompt total is a contradiction whether or not its sibling was reported.
fn known_sum(left: Option<u64>, middle: Option<u64>, right: Option<u64>) -> u128 {
    u128::from(left.unwrap_or(0)) + u128::from(middle.unwrap_or(0)) + u128::from(right.unwrap_or(0))
}

fn sum_options(left: Option<u64>, right: Option<u64>) -> Option<u64> {
    match (left, right) {
        (Some(a), Some(b)) => Some(a.saturating_add(b)),
        // One unknown half keeps the whole unknown: adding an unknown as zero is
        // the same lie told more quietly.
        _ => None,
    }
}
