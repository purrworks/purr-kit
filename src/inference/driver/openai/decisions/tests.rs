//! What the decision route promises, asserted without spending a network call.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use serde_json::{Value, json};

use super::*;
use crate::error::ErrorKind;
use crate::inference::driver::Auth;
use crate::inference::driver::openai::Config;
use crate::inference::driver::openai::{PromptCacheMode, PromptCacheTtl};
use crate::inference::{
    Candidate, DecisionRequest, ModelRef, Probability, ProviderOptions, Question, QuestionKind,
    Usage, Verdict,
};
use crate::message::{Content, MediaSource, Part};

fn config() -> Config {
    Config::new(Auth::Bearer("k".to_owned()), Default::default())
}

fn model() -> ModelRef {
    ModelRef::new("openai/gpt-6-luna").unwrap()
}

fn question(kind: QuestionKind) -> Question {
    Question {
        name: format!("{kind:?}").to_lowercase(),
        kind,
        text: "what does this input say?".to_owned(),
        choices: match kind {
            QuestionKind::Choice => vec!["refund".to_owned(), "replace".to_owned()],
            QuestionKind::Predicate | QuestionKind::Score => Vec::new(),
        },
        levels: match kind {
            QuestionKind::Score => vec!["low".to_owned(), "medium".to_owned(), "high".to_owned()],
            QuestionKind::Predicate | QuestionKind::Choice => Vec::new(),
        },
    }
}

fn questions() -> Vec<Question> {
    vec![
        question(QuestionKind::Predicate),
        question(QuestionKind::Choice),
        question(QuestionKind::Score),
    ]
}

fn request(questions: Vec<Question>) -> DecisionRequest {
    DecisionRequest {
        input: Content::text("a customer asked for a refund"),
        questions,
        ..DecisionRequest::default()
    }
}

fn parse_body(
    body: &Value,
    questions: &[Question],
) -> crate::error::Result<crate::inference::DecisionResponse> {
    parse(body, "openai", &model(), questions, None)
}

fn predicate_answer(probability: f64) -> Value {
    json!({"type": "predicate", "name": "predicate", "probability": probability})
}

#[test]
fn the_id_names_the_endpoint() {
    assert_eq!(DecisionsOptions::ID, "openai/decisions");
}

#[test]
fn the_body_carries_the_model_input_and_each_questions_own_shape() {
    let prepared = build(
        &model(),
        &request(questions()),
        &config(),
        &DecisionsOptions::default(),
    )
    .unwrap();
    assert_eq!(
        prepared.body,
        json!({
            "model": "gpt-6-luna",
            "input": "a customer asked for a refund",
            "questions": [
                {
                    "type": "predicate",
                    "name": "predicate",
                    "instructions": "what does this input say?"
                },
                {
                    "type": "choice",
                    "name": "choice",
                    "instructions": "what does this input say?",
                    "choices": [{"value": "refund"}, {"value": "replace"}]
                },
                {
                    "type": "score",
                    "name": "score",
                    "instructions": "what does this input say?",
                    "levels": [{"label": "low"}, {"label": "medium"}, {"label": "high"}]
                }
            ]
        })
    );
    assert_eq!(prepared.model, model());
}

#[test]
fn safety_and_prompt_cache_options_ride_along_only_when_named() {
    let options = DecisionsOptions {
        safety_identifier: Some("user-1".to_owned()),
        prompt_cache_key: Some("cache-1".to_owned()),
        prompt_cache_ttl: Some(PromptCacheTtl::ThirtyMinutes),
        prompt_cache_mode: Some(PromptCacheMode::Explicit),
    };
    let prepared = build(&model(), &request(questions()), &config(), &options).unwrap();
    assert_eq!(prepared.body["safety_identifier"], "user-1");
    assert_eq!(prepared.body["prompt_cache_key"], "cache-1");
    assert_eq!(
        prepared.body["prompt_cache_options"],
        json!({"ttl": "30m", "mode": "explicit"})
    );
}

#[test]
fn a_non_text_input_part_is_refused_at_its_coordinate() {
    let mut request = request(questions());
    request.input = Content::new([
        Part::Text {
            text: "some text".to_owned(),
            citations: Vec::new(),
            transcript: None,
        },
        Part::Image {
            source: MediaSource::Inline {
                media_type: "image/png".to_owned(),
                bytes: vec![1, 2, 3],
            },
        },
    ]);
    let error = build(&model(), &request, &config(), &DecisionsOptions::default()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("input[1]"));
}

#[test]
fn an_empty_question_batch_is_refused_before_it_reaches_the_wire() {
    let error = build(
        &model(),
        &request(Vec::new()),
        &config(),
        &DecisionsOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("questions"));
}

#[test]
fn a_batch_beyond_the_wire_limit_is_refused_before_it_reaches_the_wire() {
    let too_many = vec![question(QuestionKind::Predicate); 401];
    let error = build(
        &model(),
        &request(too_many),
        &config(),
        &DecisionsOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("questions"));
}

#[test]
fn a_choice_question_with_one_choice_is_refused_at_its_choices() {
    let mut questions = questions();
    questions[1].choices.truncate(1);
    let error = build(
        &model(),
        &request(questions),
        &config(),
        &DecisionsOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("questions[1].choices"));
}

#[test]
fn a_choice_question_with_duplicate_choices_is_refused_before_the_wire() {
    let mut questions = questions();
    questions[1].choices[1] = "refund".to_owned();
    let error = build(
        &model(),
        &request(questions),
        &config(),
        &DecisionsOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("questions[1].choices"));
}

#[test]
fn a_score_question_with_no_levels_is_refused_at_its_levels() {
    let mut questions = questions();
    questions[2].levels.clear();
    let error = build(
        &model(),
        &request(questions),
        &config(),
        &DecisionsOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("questions[2].levels"));
}

#[test]
fn a_boolean_choice_is_a_contradiction_not_a_label_to_coerce() {
    let body = json!({
        "answers": [{
            "type": "choice",
            "name": "choice",
            "choice": true
        }]
    });
    let error = parse_body(&body, &[question(QuestionKind::Choice)]).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("answers[0]"));
}

#[test]
fn a_boolean_candidate_is_a_contradiction_not_a_label_to_coerce() {
    let body = json!({
        "answers": [{
            "type": "choice",
            "name": "choice",
            "choice": "refund",
            "probabilities": [{"value": true, "probability": 1.0}]
        }]
    });
    let error = parse_body(&body, &[question(QuestionKind::Choice)]).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("answers[0]"));
}

#[test]
fn an_out_of_range_probability_is_refused_rather_than_clamped() {
    for value in [-0.01, 1.01] {
        let body = json!({"answers": [predicate_answer(value)]});
        let error = parse_body(&body, &[question(QuestionKind::Predicate)]).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{value}");
        assert_eq!(error.field.as_deref(), Some("answers[0]"), "{value}");
    }
}

#[test]
fn a_probability_rounds_to_the_exact_parts_per_million() {
    let body = json!({"answers": [predicate_answer(0.95)]});
    let parsed = parse_body(&body, &[question(QuestionKind::Predicate)]).unwrap();
    assert_eq!(
        parsed.verdicts,
        vec![Verdict::Predicate {
            p_true: Probability::from_parts(950_000).unwrap()
        }]
    );
}

#[test]
fn reported_probabilities_become_candidates_and_confidence_survives() {
    let body = json!({
        "answers": [{
            "type": "choice",
            "name": "choice",
            "choice": "refund",
            "confidence": 0.88,
            "probabilities": [
                {"value": "refund", "probability": 0.88},
                {"value": "replace", "probability": 0.12}
            ]
        }]
    });
    let parsed = parse_body(&body, &[question(QuestionKind::Choice)]).unwrap();
    assert_eq!(
        parsed.verdicts,
        vec![Verdict::Choice {
            choice: "refund".to_owned(),
            confidence: Probability::from_parts(880_000),
            candidates: vec![
                Candidate {
                    label: "refund".to_owned(),
                    probability: Probability::from_parts(880_000).unwrap(),
                },
                Candidate {
                    label: "replace".to_owned(),
                    probability: Probability::from_parts(120_000).unwrap(),
                }
            ]
        }]
    );
}

#[test]
fn absent_choice_measurements_stay_absent_and_empty() {
    let body = json!({
        "answers": [{"type": "choice", "name": "choice", "choice": "refund"}]
    });
    let parsed = parse_body(&body, &[question(QuestionKind::Choice)]).unwrap();
    assert_eq!(
        parsed.verdicts,
        vec![Verdict::Choice {
            choice: "refund".to_owned(),
            confidence: None,
            candidates: Vec::new(),
        }]
    );
}

#[test]
fn a_score_and_its_level_distribution_survive_without_inventing_absent_confidence() {
    let body = json!({
        "answers": [{
            "type": "score",
            "name": "score",
            "score": 0.5,
            "probabilities": [
                {"value": 1, "label": "medium", "probability": 1.0}
            ]
        }]
    });
    let parsed = parse_body(&body, &[question(QuestionKind::Score)]).unwrap();
    assert_eq!(
        parsed.verdicts,
        vec![Verdict::Score {
            value: Probability::from_parts(500_000).unwrap(),
            confidence: None,
            candidates: vec![Candidate {
                label: "medium".to_owned(),
                probability: Probability::CERTAIN,
            }]
        }]
    );
}

#[test]
fn a_refusal_has_no_reason_because_the_wire_stated_none() {
    let body = json!({"answers": [{"type": "refusal", "name": "predicate"}]});
    let parsed = parse_body(&body, &[question(QuestionKind::Predicate)]).unwrap();
    assert_eq!(parsed.verdicts, vec![Verdict::Refused { reason: None }]);
}

#[test]
fn an_unknown_answer_type_is_refused_rather_than_skipped() {
    let body = json!({"answers": [{"type": "ranking", "name": "predicate"}]});
    let error = parse_body(&body, &[question(QuestionKind::Predicate)]).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("answers[0]"));
}

#[test]
fn a_short_answers_array_is_refused_at_answers() {
    let body = json!({"answers": [predicate_answer(0.5)]});
    let error = parse_body(&body, &questions()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("answers"));
}

#[test]
fn an_answer_under_another_questions_name_is_refused_at_the_name() {
    let body = json!({"answers": [{"type": "predicate", "name": null, "probability": 0.5}]});
    let error = parse_body(&body, &[question(QuestionKind::Predicate)]).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("answers[0].name"));
}

#[test]
fn missing_usage_stays_unreported_rather_than_becoming_a_zero_bill() {
    let body = json!({"answers": [predicate_answer(0.5)]});
    let parsed = parse_body(&body, &[question(QuestionKind::Predicate)]).unwrap();
    assert_eq!(parsed.outcome.usage, Usage::default());
}

#[test]
fn usage_keeps_cache_buckets_inside_the_inclusive_input_total() {
    let body = json!({
        "answers": [predicate_answer(0.5)],
        "usage": {
            "input_tokens": 36,
            "input_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 6},
            "output_tokens": 4,
            "output_tokens_details": {"reasoning_tokens": 2}
        }
    });
    let parsed = parse_body(&body, &[question(QuestionKind::Predicate)]).unwrap();
    let usage = parsed.outcome.usage;
    assert_eq!(usage.input_tokens, 36);
    assert_eq!(usage.output_tokens, 4);
    assert_eq!(usage.input.cache_read_tokens, Some(10));
    assert_eq!(usage.input.cache_write_tokens, Some(6));
    assert_eq!(usage.input.uncached_tokens, Some(20));
    assert_eq!(usage.details.output.reasoning_tokens, Some(2));
}

#[test]
fn the_answering_model_is_the_one_the_body_named() {
    let body = json!({
        "model": "gpt-6-luna-2026-11-30",
        "answers": [predicate_answer(0.5)]
    });
    let parsed = parse_body(&body, &[question(QuestionKind::Predicate)]).unwrap();
    assert_eq!(parsed.model.as_str(), "openai/gpt-6-luna-2026-11-30");
}

#[test]
fn a_body_that_names_no_model_falls_back_to_the_one_the_call_named() {
    let body = json!({"answers": [predicate_answer(0.5)]});
    let parsed = parse_body(&body, &[question(QuestionKind::Predicate)]).unwrap();
    assert_eq!(parsed.model, model());
}

#[test]
fn a_model_from_another_vendor_is_refused_at_the_model() {
    let wrong = ModelRef::new("azure/gpt-6-luna").unwrap();
    let error = build(
        &wrong,
        &request(questions()),
        &config(),
        &DecisionsOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("model"));
}
