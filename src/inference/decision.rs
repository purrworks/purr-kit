use serde::{Deserialize, Serialize};

use super::Outcome;
use super::{ModelRef, Options, RequestMeasurement};
use crate::error::{Error, Result};
use crate::message::Content;

/// What shape one answer takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuestionKind {
    /// Yes or no; the answer carries P(true).
    Predicate,
    /// Pick one of the declared choices.
    Choice,
    /// A position on the ordered levels the caller declared.
    Score,
}

/// One question in a batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Question {
    /// Identifies the question; callers use this to correlate their input with the answer order.
    pub name: String,
    /// What shape the answer takes.
    pub kind: QuestionKind,
    /// The question text.
    pub text: String,
    /// The choices for [`QuestionKind::Choice`].
    ///
    /// A choice question with no choices is refused before dispatch: it offers nothing to choose
    /// from. (An empty [`Question::levels`] on a score question is different: it constrains nothing.)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<String>,
    /// The ordered levels for [`QuestionKind::Score`].
    ///
    /// Ordered, which is what separates a level from a choice: a score is a position between the
    /// first level and the last. Empty means the caller declared none, and then nothing constrains
    /// the labels a verdict reports back.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levels: Vec<String>,
}

/// A probability held as parts per million.
///
/// Not an `f32`: probabilities are compared, stored and carried across languages. `1_000_000`
/// is certainty and `0` is impossibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(try_from = "u32")]
pub struct Probability(u32);

impl Probability {
    /// Certainty.
    pub const CERTAIN: Self = Self(1_000_000);
    /// Impossibility.
    pub const NEVER: Self = Self(0);

    /// From parts per million, or `None` above certainty.
    #[must_use]
    pub fn from_parts(parts: u32) -> Option<Self> {
        (parts <= 1_000_000).then_some(Self(parts))
    }

    /// The parts per million.
    #[must_use]
    pub fn parts(self) -> u32 {
        self.0
    }
}

impl TryFrom<u32> for Probability {
    type Error = Error;

    fn try_from(parts: u32) -> Result<Self> {
        Self::from_parts(parts)
            .ok_or_else(|| Error::invalid("a probability must be between 0 and 1,000,000 parts"))
    }
}

/// One label a model weighed, and how likely it thought it was.
///
/// The verdict's choice or score is the winner; this is the field it won. Carried because a caller
/// that audits a decision needs to see how close the runner-up came, and because a driver that
/// dropped it would be reporting a confidence nobody measured.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Candidate {
    /// The label, as the question offered it.
    pub label: String,
    /// How likely the model considered it.
    pub probability: Probability,
}

/// One question's verdict.
///
/// Named a verdict rather than a decision because a *decision* is what the model class
/// ([`Decider`](super::Decider)) does, and one question does not receive the whole of it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Verdict {
    /// P(true).
    Predicate {
        /// How likely "yes" is.
        p_true: Probability,
    },
    /// The chosen label.
    Choice {
        /// One of the question's declared choices.
        choice: String,
        /// How sure the model was, when the provider says.
        ///
        /// A field rather than a number folded into `choice`: a caller that routes on confidence
        /// should read one, not parse one out of a label.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<Probability>,
        /// Every choice the model weighed, in the provider's order.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        candidates: Vec<Candidate>,
    },
    /// A position on the declared scale, normalized to 0..=1.
    Score {
        /// Where on the scale.
        value: Probability,
        /// How sure the model was, when the provider says.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<Probability>,
        /// Every level the model weighed, in the provider's order.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        candidates: Vec<Candidate>,
    },
    /// The model declined to answer this question.
    Refused {
        /// Why, when the provider says why.
        ///
        /// `None` is a refusal with no stated reason, which is what some wires carry. Inventing a
        /// sentence would put words in the model's mouth.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
}

/// One batch of questions put to a decision model.
#[derive(Debug, Clone, Default)]
pub struct DecisionRequest {
    /// What the questions are about.
    pub input: Content,
    /// The questions, answered in order.
    pub questions: Vec<Question>,
    /// A driver's own options, typed by the driver.
    pub options: Options,
    /// The caller's measurement of this request.
    ///
    /// Ignored by drivers; the router uses it only when a target declares the corresponding limit.
    pub measurement: RequestMeasurement,
}

/// The verdicts, in question order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionResponse {
    /// Which model answered.
    ///
    /// A routed call requires this to equal the selected target's model reference exactly; a
    /// provider alias must be registered as the canonical model reference the provider returns.
    pub model: ModelRef,
    /// One verdict per question.
    pub verdicts: Vec<Verdict>,
    /// Which model answered, and what the batch spent.
    pub outcome: Outcome,
}

impl DecisionResponse {
    /// Check the accounting, and check every verdict against the question it answers.
    ///
    /// Counting alone would let a driver answer a choice question with a label it never offered, or
    /// answer a predicate question with a score. Both are contradictions of the same kind the
    /// accounting check rejects, and both are cheap to catch here because the questions are in hand.
    ///
    /// The same rule covers a verdict's candidates: a distribution over labels the question did not
    /// offer describes a different question. A question that declared no levels constrains nothing,
    /// because an empty list is the caller saying "I did not say what the scale is".
    ///
    /// # Errors
    ///
    /// A broken breakdown, a different number of verdicts than questions, a verdict of the wrong shape
    /// for its question, or a label the question did not offer.
    pub fn validate(&self, questions: &[Question]) -> crate::error::Result<()> {
        self.outcome.validate()?;
        if self.verdicts.len() != questions.len() {
            return Err(crate::error::Error::new(
                crate::ErrorKind::Unusable,
                format!(
                    "{} questions were answered {} times",
                    questions.len(),
                    self.verdicts.len()
                ),
            )
            .at("verdicts"));
        }

        for (index, (question, verdict)) in questions.iter().zip(&self.verdicts).enumerate() {
            let at = format!("verdicts[{index}]");
            match (question.kind, verdict) {
                // A refusal answers any question: a model that declines has still answered.
                (_, Verdict::Refused { .. }) => {}
                (QuestionKind::Predicate, Verdict::Predicate { .. }) => {}
                (QuestionKind::Score, Verdict::Score { candidates, .. }) => {
                    check_candidates(&question.levels, candidates, question, &at)?;
                }
                (
                    QuestionKind::Choice,
                    Verdict::Choice {
                        choice, candidates, ..
                    },
                ) => {
                    if !question.choices.iter().any(|offered| offered == choice) {
                        return Err(crate::error::Error::new(
                            crate::ErrorKind::Unusable,
                            format!(
                                "question {:?} was answered with {choice:?}, which it did not offer",
                                question.name
                            ),
                        )
                        .at(at));
                    }
                    check_candidates(&question.choices, candidates, question, &at)?;
                }
                (kind, _) => {
                    return Err(crate::error::Error::new(
                        crate::ErrorKind::Unusable,
                        format!(
                            "question {:?} is a {kind:?} and got another shape of verdict",
                            question.name
                        ),
                    )
                    .at(at));
                }
            }
        }
        Ok(())
    }
}

/// Check the questions a decision request asks before it is sent.
///
/// The only shape a driver cannot answer at all is a choice question with no choices. A score
/// question with no levels is a different fact — the caller declared no scale, so its verdict is
/// unconstrained — while a choice question with nothing to choose from would make every verdict
/// wrong.
pub(crate) fn validate_questions(questions: &[Question]) -> Result<()> {
    for (index, question) in questions.iter().enumerate() {
        if question.kind == QuestionKind::Choice && question.choices.is_empty() {
            return Err(
                Error::invalid("a choice question needs at least one choice to answer")
                    .at(format!("questions[{index}].choices")),
            );
        }
    }
    Ok(())
}

/// Refuse a weighed label the question never offered.
///
/// An undeclared list constrains nothing, for the same reason an empty `Capabilities::inputs`
/// filters nothing: absence is not a claim.
fn check_candidates(
    offered: &[String],
    candidates: &[Candidate],
    question: &Question,
    at: &str,
) -> crate::error::Result<()> {
    if offered.is_empty() {
        return Ok(());
    }
    for candidate in candidates {
        if !offered.iter().any(|label| label == &candidate.label) {
            return Err(crate::error::Error::new(
                crate::ErrorKind::Unusable,
                format!(
                    "question {:?} weighed {:?}, which it did not offer",
                    question.name, candidate.label
                ),
            )
            .at(at));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[test]
    fn probability_is_a_bounded_integer_on_the_wire() {
        assert_eq!(Probability::from_parts(1_000_001), None);
        assert_eq!(
            serde_json::to_string(&Probability::CERTAIN).unwrap(),
            "1000000"
        );
        assert!(serde_json::from_str::<Probability>("1000001").is_err());
    }

    #[test]
    fn typed_answers_round_trip_without_losing_refusals() {
        let response = DecisionResponse {
            model: ModelRef::new("openai/judge-1").unwrap(),
            verdicts: vec![
                Verdict::Predicate {
                    p_true: Probability::from_parts(750_000).unwrap(),
                },
                Verdict::Refused {
                    reason: Some("not enough evidence".to_owned()),
                },
            ],
            outcome: Outcome::default(),
        };
        let json = serde_json::to_string(&response).unwrap();
        let decoded: DecisionResponse = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, response);
    }

    #[test]
    fn a_reported_distribution_survives_the_wire() {
        // The field a verdict won and the field it beat are different facts, and a caller auditing a
        // decision needs both: dropping the runner-up is dropping the only evidence of how close it was.
        let verdict = Verdict::Choice {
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
                },
            ],
        };
        let json = serde_json::to_string(&verdict).unwrap();
        assert!(json.contains(r#""candidates"#), "{json}");
        assert!(json.contains(r#""confidence":880000"#), "{json}");
        let decoded: Verdict = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, verdict);
    }

    #[test]
    fn a_refusal_without_a_stated_reason_is_not_a_refusal_we_invented_one_for() {
        // Some wires say only that the model declined. A sentence here would be ours, quoted as
        // though it were the model's.
        let verdict = Verdict::Refused { reason: None };
        let json = serde_json::to_string(&verdict).unwrap();
        assert!(!json.contains("reason"), "{json}");
        let decoded: Verdict = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, verdict);
    }

    #[test]
    fn a_level_is_optional_because_a_serialized_question_from_before_it_had_one_still_decodes() {
        let json = r#"{"name":"tone","kind":"score","text":"how angry?"}"#;
        let question: Question = serde_json::from_str(json).unwrap();
        assert!(question.levels.is_empty());
        assert!(question.choices.is_empty());
    }

    fn one_question(kind: QuestionKind) -> Vec<Question> {
        vec![Question {
            name: "tone".to_owned(),
            kind,
            text: "how angry is this message?".to_owned(),
            choices: vec!["calm".to_owned(), "angry".to_owned()],
            levels: vec!["cold".to_owned(), "neutral".to_owned(), "hot".to_owned()],
        }]
    }

    fn answering(verdict: Verdict) -> DecisionResponse {
        DecisionResponse {
            model: ModelRef::new("openai/judge-1").unwrap(),
            verdicts: vec![verdict],
            outcome: Outcome::default(),
        }
    }

    #[test]
    fn a_candidate_the_question_never_offered_is_refused() {
        // A distribution over labels nobody asked about describes a different question.
        let response = answering(Verdict::Choice {
            choice: "calm".to_owned(),
            confidence: None,
            candidates: vec![Candidate {
                label: "smug".to_owned(),
                probability: Probability::from_parts(10_000).unwrap(),
            }],
        });
        let error = response
            .validate(&one_question(QuestionKind::Choice))
            .unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("verdicts[0]"));
        assert!(error.message.contains("smug"), "{error:?}");
    }

    #[test]
    fn a_level_the_score_question_never_declared_is_refused() {
        let response = answering(Verdict::Score {
            value: Probability::from_parts(600_000).unwrap(),
            confidence: None,
            candidates: vec![Candidate {
                label: "lukewarm".to_owned(),
                probability: Probability::from_parts(600_000).unwrap(),
            }],
        });
        let error = response
            .validate(&one_question(QuestionKind::Score))
            .unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Unusable);
        assert!(error.message.contains("lukewarm"), "{error:?}");
    }

    #[test]
    fn an_undeclared_scale_constrains_nothing() {
        // An empty list is the caller saying "I did not say what the scale is", which is the same
        // reading an empty `Capabilities::inputs` gets.
        let questions = vec![Question {
            name: "tone".to_owned(),
            kind: QuestionKind::Score,
            text: "how angry is this message?".to_owned(),
            choices: Vec::new(),
            levels: Vec::new(),
        }];
        let response = answering(Verdict::Score {
            value: Probability::from_parts(600_000).unwrap(),
            confidence: Probability::from_parts(700_000),
            candidates: vec![Candidate {
                label: "whatever the provider called it".to_owned(),
                probability: Probability::from_parts(600_000).unwrap(),
            }],
        });
        response.validate(&questions).unwrap();
    }

    #[test]
    fn a_choice_question_with_no_choices_is_refused_before_dispatch() {
        let questions = vec![Question {
            name: "kind".to_owned(),
            kind: QuestionKind::Choice,
            text: "which one?".to_owned(),
            choices: Vec::new(),
            levels: Vec::new(),
        }];
        let error = validate_questions(&questions).unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("questions[0].choices"));
    }

    #[test]
    fn a_declared_level_passes_when_the_verdict_names_it() {
        let response = answering(Verdict::Score {
            value: Probability::from_parts(900_000).unwrap(),
            confidence: Some(Probability::from_parts(900_000).unwrap()),
            candidates: vec![Candidate {
                label: "hot".to_owned(),
                probability: Probability::from_parts(900_000).unwrap(),
            }],
        });
        response
            .validate(&one_question(QuestionKind::Score))
            .unwrap();
    }
}
