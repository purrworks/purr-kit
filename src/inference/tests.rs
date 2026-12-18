#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use super::*;
use crate::message::PartKind;

fn billed(input: u64, output: u64, micros: i64) -> Usage {
    Usage {
        input_tokens: input,
        output_tokens: output,
        billing: Some(Billing {
            input_tokens: Some(input),
            output_tokens: Some(output),
            cost: Some(Money::micro_usd(micros)),
        }),
        ..Usage::default()
    }
}

#[test]
fn total_tokens_is_input_plus_output() {
    let usage = Usage {
        input_tokens: 100,
        output_tokens: 50,
        ..Usage::default()
    };
    assert_eq!(usage.total_tokens(), 150);
}

#[test]
fn add_meter_sums_meters_and_drops_the_price() {
    let total = billed(100, 50, 10).add_meter(&billed(20, 5, 3));
    assert_eq!(total.input_tokens, 120);
    assert_eq!(total.output_tokens, 55);
    assert!(
        total.billing.is_none(),
        "a price is not a meter, and add_meter must not invent one"
    );
}

#[test]
fn add_meter_sums_the_cache_split_and_drops_the_breakdowns() {
    // The line between `Usage` and `Details` is what `add_meter` does to each: the cache split is
    // summed, the breakdowns are discarded. Both halves are asserted, because a change to either
    // would leave the other looking correct.
    let one = Usage {
        input: InputTokenUsage {
            cache_read_tokens: Some(40),
            cache_write_tokens: Some(2),
            uncached_tokens: None,
        },
        details: Details {
            input_kinds: [(PartKind::Image, 11)].into_iter().collect(),
            cache_writes: [(CacheTtl::FiveMinutes, 2)].into_iter().collect(),
            ..Details::default()
        },
        ..billed(100, 0, 0)
    };
    let total = one.add_meter(&one);

    assert_eq!(total.input.cache_read_tokens, Some(80), "a meter is summed");
    assert_eq!(
        total.input.uncached_tokens, None,
        "an unreported value stays unreported"
    );
    assert_eq!(
        total.details,
        Details::default(),
        "a breakdown is not a meter, and add_meter must not resurrect one"
    );
}

#[test]
fn fold_keeps_an_unreported_price_unreported() {
    let total = Usage::default().fold(&billed(20, 5, 3)).unwrap();
    assert!(
        total.billing.is_none(),
        "one reported half does not make an unknown whole known"
    );
}

#[test]
fn fold_adds_two_prices_in_the_same_money() {
    let total = billed(10, 1, 7).fold(&billed(10, 1, 5)).unwrap();
    assert_eq!(
        total.billing.and_then(|billing| billing.cost),
        Some(Money::micro_usd(12))
    );
}

#[test]
fn fold_refuses_prices_that_cannot_be_added_instead_of_dropping_the_cost() {
    let eur = Usage {
        input_tokens: 1,
        billing: Some(Billing {
            input_tokens: None,
            output_tokens: None,
            cost: Some(Money {
                currency: "EUR".to_owned(),
                units: 10,
                scale: 6,
            }),
        }),
        ..Usage::default()
    };
    let error = billed(1, 0, 10).fold(&eur).unwrap_err();
    assert_eq!(error.kind, crate::error::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("billing.cost"));

    let coarse = Usage {
        input_tokens: 1,
        billing: Some(Billing {
            input_tokens: None,
            output_tokens: None,
            cost: Some(Money {
                currency: "USD".to_owned(),
                units: 1,
                scale: 2,
            }),
        }),
        ..Usage::default()
    };
    let error = billed(1, 0, 10).fold(&coarse).unwrap_err();
    assert_eq!(error.kind, crate::error::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("billing.cost"));

    let error = billed(1, 0, i64::MAX).fold(&billed(1, 0, 1)).unwrap_err();
    assert_eq!(error.kind, crate::error::ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("billing.cost"));
    assert!(error.message.contains("overflow"), "{error:?}");
}

#[test]
fn a_price_in_another_currency_or_scale_is_refused_rather_than_converted() {
    let usd = Money::micro_usd(100);
    let eur = Money {
        currency: "EUR".to_owned(),
        units: 100,
        scale: 6,
    };
    assert!(usd.checked_add(&eur).is_none());
    let coarse = Money {
        currency: "USD".to_owned(),
        units: 1,
        scale: 2,
    };
    assert!(
        usd.checked_add(&coarse).is_none(),
        "a different scale is a different unit"
    );
}

#[test]
fn a_meter_of_zero_is_reported_and_an_absent_one_is_not() {
    let mut usage = Usage::default();
    usage.work.insert(WorkKind::ImagesGenerated, 0);
    assert_eq!(usage.work_value(WorkKind::ImagesGenerated), Some(0));
    assert_eq!(
        usage.work_value(WorkKind::VideosGenerated),
        None,
        "an unreported meter is absent, not a measured zero"
    );
    assert!(usage.work.contains_key(&WorkKind::ImagesGenerated));
    assert!(!usage.work.contains_key(&WorkKind::VideosGenerated));
}

#[test]
fn add_meter_keeps_one_unknown_bucket_unknown() {
    let left = Usage {
        input_tokens: 10,
        input: InputTokenUsage {
            cache_read_tokens: Some(4),
            ..InputTokenUsage::default()
        },
        ..Usage::default()
    };
    let right = Usage {
        input_tokens: 10,
        input: InputTokenUsage {
            cache_read_tokens: None,
            ..InputTokenUsage::default()
        },
        ..Usage::default()
    };
    let total = left.add_meter(&right);
    assert_eq!(
        total.input.cache_read_tokens, None,
        "an unknown bucket must not become zero"
    );
    assert_eq!(total.input_tokens, 20);
}

#[test]
fn add_meter_keeps_an_unknown_work_meter_unknown() {
    let left = Usage {
        work: [(WorkKind::ImagesGenerated, 3)].into_iter().collect(),
        ..Usage::default()
    };
    let right = Usage {
        work: [
            (WorkKind::ImagesGenerated, 2),
            (WorkKind::VideosGenerated, 4),
        ]
        .into_iter()
        .collect(),
        ..Usage::default()
    };
    let total = left.add_meter(&right);
    assert_eq!(total.work_value(WorkKind::ImagesGenerated), Some(5));
    assert_eq!(
        total.work_value(WorkKind::VideosGenerated),
        None,
        "a meter one side never reported is unknown, not zero plus four"
    );
    assert!(!total.work.contains_key(&WorkKind::VideosGenerated));

    let neither = Usage::default().add_meter(&Usage::default());
    assert!(neither.work.is_empty());
}

#[test]
fn a_measured_zero_survives_when_both_sides_reported_it() {
    let zero = Usage {
        work: [(WorkKind::ImagesGenerated, 0)].into_iter().collect(),
        ..Usage::default()
    };
    assert_eq!(
        zero.add_meter(&zero).work_value(WorkKind::ImagesGenerated),
        Some(0)
    );
}

#[test]
fn uncached_tokens_are_part_of_the_bounded_input_bucket_sum() {
    let usage = Usage {
        input_tokens: 10,
        input: InputTokenUsage {
            cache_read_tokens: Some(3),
            cache_write_tokens: Some(2),
            uncached_tokens: Some(6),
        },
        ..Usage::default()
    };
    let error = usage.validate().unwrap_err();
    assert_eq!(error.kind, crate::error::ErrorKind::Invalid);
    assert!(error.message.contains("cache and uncached"), "{error}");

    let fitting = Usage {
        input_tokens: 10,
        input: InputTokenUsage {
            cache_read_tokens: Some(3),
            cache_write_tokens: Some(2),
            uncached_tokens: Some(5),
        },
        ..Usage::default()
    };
    fitting.validate().unwrap();
}

#[test]
fn cache_bucket_sums_that_overflow_u64_are_refused_rather_than_saturated() {
    let usage = Usage {
        input_tokens: u64::MAX,
        input: InputTokenUsage {
            cache_read_tokens: Some(u64::MAX),
            cache_write_tokens: Some(1),
            uncached_tokens: None,
        },
        ..Usage::default()
    };
    let error = usage.validate().unwrap_err();
    assert_eq!(error.kind, crate::error::ErrorKind::Invalid);
    assert!(error.message.contains("cache and uncached"), "{error}");

    let exact = Usage {
        input_tokens: u64::MAX,
        input: InputTokenUsage {
            cache_read_tokens: Some(u64::MAX),
            cache_write_tokens: Some(0),
            uncached_tokens: None,
        },
        ..Usage::default()
    };
    assert_eq!(exact.validate(), Ok(()));
}

#[test]
fn a_cache_write_breakdown_that_overflows_u64_is_refused_rather_than_saturated() {
    let usage = Usage {
        input_tokens: u64::MAX,
        details: Details {
            cache_writes: [(CacheTtl::FiveMinutes, u64::MAX), (CacheTtl::OneHour, 1)]
                .into_iter()
                .collect(),
            ..Details::default()
        },
        ..Usage::default()
    };
    let error = usage.validate().unwrap_err();
    assert_eq!(error.kind, crate::error::ErrorKind::Invalid);
    assert!(error.message.contains("cache write breakdown"), "{error}");
}

#[test]
fn a_total_that_overflows_u64_is_refused_rather_than_saturated() {
    let usage = Usage {
        input_tokens: u64::MAX,
        output_tokens: 1,
        ..Usage::default()
    };
    let error = usage.validate().unwrap_err();
    assert_eq!(error.kind, crate::error::ErrorKind::Invalid);
    assert!(error.message.contains("overflow"), "{error}");
}

#[test]
fn a_cache_write_breakdown_may_not_exceed_the_prompt_total() {
    let usage = Usage {
        input_tokens: 10,
        details: Details {
            cache_writes: [(CacheTtl::FiveMinutes, 6), (CacheTtl::OneHour, 5)]
                .into_iter()
                .collect(),
            ..Details::default()
        },
        ..Usage::default()
    };
    let error = usage.validate().unwrap_err();
    assert_eq!(error.kind, crate::error::ErrorKind::Invalid);
    assert!(error.message.contains("cache write breakdown"), "{error}");

    let fitting = Usage {
        input_tokens: 10,
        details: Details {
            cache_writes: [(CacheTtl::FiveMinutes, 10)].into_iter().collect(),
            ..Details::default()
        },
        ..Usage::default()
    };
    fitting.validate().unwrap();
}

#[test]
fn cache_buckets_may_not_exceed_the_prompt_total() {
    let usage = Usage {
        input_tokens: 5,
        input: InputTokenUsage {
            cache_read_tokens: Some(4),
            cache_write_tokens: Some(4),
            uncached_tokens: None,
        },
        ..Usage::default()
    };
    assert!(usage.validate().is_err());
}

#[test]
fn one_reported_cache_bucket_is_still_checked_against_the_total() {
    let usage = Usage {
        input_tokens: 1,
        input: InputTokenUsage {
            cache_read_tokens: Some(10),
            cache_write_tokens: None,
            uncached_tokens: None,
        },
        ..Usage::default()
    };
    assert!(
        usage.validate().is_err(),
        "an unreported sibling must not hide a bucket that exceeds the total"
    );
}

#[test]
fn a_breakdown_may_not_exceed_its_total() {
    let usage = Usage {
        input_tokens: 10,
        details: Details {
            input_kinds: [(PartKind::Image, 11)].into_iter().collect(),
            ..Details::default()
        },
        ..Usage::default()
    };
    assert!(usage.validate().is_err());
}

#[test]
fn an_output_breakdown_may_not_exceed_its_total() {
    // The input side is covered above and the output side was not, so a regression there would have
    // had a passing neighbour. Reasoning is the natural key to test with: it is the one bucket a
    // provider reports on the output side without it being a media part.
    let usage = Usage {
        output_tokens: 10,
        details: Details {
            output_kinds: [(PartKind::Reasoning, 11)].into_iter().collect(),
            ..Details::default()
        },
        ..Usage::default()
    };
    let error = usage.validate().unwrap_err();
    assert_eq!(error.kind, crate::error::ErrorKind::Invalid);
}

#[test]
fn one_output_breakdown_does_not_bound_its_neighbours() {
    // Buckets may overlap — reasoning sat inside text — so the check is per key, not a sum. This test
    // is the control for the one above: without it, summing the buckets would look like a fix.
    let usage = Usage {
        output_tokens: 10,
        details: Details {
            output_kinds: [(PartKind::Text, 10), (PartKind::Reasoning, 10)]
                .into_iter()
                .collect(),
            ..Details::default()
        },
        ..Usage::default()
    };
    usage.validate().unwrap();
}

#[test]
fn reasoning_inside_the_output_total_cannot_exceed_it() {
    let usage = Usage {
        output_tokens: 10,
        details: Details {
            output: OutputTokenUsage {
                reasoning_tokens: Some(11),
                reasoning_accounting: ReasoningAccounting::IncludedInOutput,
            },
            ..Details::default()
        },
        ..Usage::default()
    };
    assert!(usage.validate().is_err());

    let additional = Usage {
        output_tokens: 10,
        details: Details {
            output: OutputTokenUsage {
                reasoning_tokens: Some(11),
                reasoning_accounting: ReasoningAccounting::Additional,
            },
            ..Details::default()
        },
        ..Usage::default()
    };
    assert!(
        additional.validate().is_ok(),
        "reasoning accounted separately may exceed the output total"
    );
}

#[test]
fn checked_add_refuses_to_overflow_rather_than_saturating() {
    assert!(
        Money::micro_usd(i64::MAX)
            .checked_add(&Money::micro_usd(1))
            .is_none()
    );
    assert!(
        Money::micro_usd(i64::MIN)
            .checked_add(&Money::micro_usd(-1))
            .is_none()
    );
    assert_eq!(
        Money::micro_usd(i64::MAX - 1).checked_add(&Money::micro_usd(1)),
        Some(Money::micro_usd(i64::MAX))
    );
}

#[test]
fn an_outcome_carries_both_halves() {
    let outcome = Outcome {
        receipt: Receipt {
            request_id: None,
            response_id: Some("resp_1".to_owned()),
        },
        usage: billed(1, 2, 3),
    };
    let json = serde_json::to_string(&outcome).unwrap();
    let back: Outcome = serde_json::from_str(&json).unwrap();
    assert_eq!(back, outcome);
}
