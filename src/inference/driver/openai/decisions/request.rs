//! A batch of typed questions, and the body that carries it.

use std::collections::HashSet;

use serde_json::{Map, Value, json};

use super::options::DecisionsOptions;
use crate::error::{Error, Result};
use crate::inference::driver::openai::config::Config;
use crate::inference::driver::openai::responses::{PromptCacheMode, PromptCacheTtl};
use crate::inference::{DecisionRequest, ModelRef, QuestionKind};
use crate::message::Part;

/// A request body, ready to send, and the model the call resolved to.
#[derive(Debug)]
pub(crate) struct PreparedDecisions {
    /// The JSON body.
    pub body: Value,
    /// The model reference the call resolved to, for an answer that names none.
    pub model: ModelRef,
}

/// Build the body for one batch, refusing a shape the endpoint would reject.
pub(crate) fn build(
    model: &ModelRef,
    request: &DecisionRequest,
    config: &Config,
    options: &DecisionsOptions,
) -> Result<PreparedDecisions> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    if request.questions.is_empty() || request.questions.len() > 400 {
        return Err(
            Error::invalid("a decision call needs between 1 and 400 questions").at("questions"),
        );
    }
    for (index, part) in request.input.0.iter().enumerate() {
        if !matches!(part, Part::Text { .. }) {
            // This call sends the string form of the input; dropping a non-text part would ask about
            // something other than the content the caller supplied.
            return Err(Error::unsupported(format!(
                "this decision call takes text input, not a {:?} part",
                part.kind()
            ))
            .at(format!("input[{index}]")));
        }
    }

    let mut questions = Vec::with_capacity(request.questions.len());
    for (index, question) in request.questions.iter().enumerate() {
        let mut wire = Map::new();
        wire.insert(
            "type".to_owned(),
            json!(match question.kind {
                QuestionKind::Predicate => "predicate",
                QuestionKind::Choice => "choice",
                QuestionKind::Score => "score",
            }),
        );
        wire.insert("name".to_owned(), json!(question.name));
        wire.insert("instructions".to_owned(), json!(question.text));
        match question.kind {
            QuestionKind::Predicate => {}
            QuestionKind::Choice => {
                let unique: HashSet<_> = question.choices.iter().collect();
                if !(2..=255).contains(&question.choices.len())
                    || unique.len() != question.choices.len()
                {
                    return Err(Error::invalid(
                        "a choice question needs between 2 and 255 unique choices",
                    )
                    .at(format!("questions[{index}].choices")));
                }
                wire.insert(
                    "choices".to_owned(),
                    Value::Array(
                        question
                            .choices
                            .iter()
                            .map(|choice| json!({"value": choice}))
                            .collect(),
                    ),
                );
            }
            QuestionKind::Score => {
                if !(2..=10).contains(&question.levels.len()) {
                    return Err(
                        Error::invalid("a score question needs between 2 and 10 levels")
                            .at(format!("questions[{index}].levels")),
                    );
                }
                wire.insert(
                    "levels".to_owned(),
                    Value::Array(
                        question
                            .levels
                            .iter()
                            .map(|level| json!({"label": level}))
                            .collect(),
                    ),
                );
            }
        }
        questions.push(Value::Object(wire));
    }

    let mut body = Map::new();
    body.insert("model".to_owned(), json!(model.name()));
    body.insert("input".to_owned(), json!(request.input.as_text()));
    body.insert("questions".to_owned(), Value::Array(questions));
    if let Some(identifier) = &options.safety_identifier {
        body.insert("safety_identifier".to_owned(), json!(identifier));
    }
    if let Some(key) = &options.prompt_cache_key {
        body.insert("prompt_cache_key".to_owned(), json!(key));
    }
    let mut cache = Map::new();
    if let Some(ttl) = options.prompt_cache_ttl {
        cache.insert(
            "ttl".to_owned(),
            json!(match ttl {
                PromptCacheTtl::ThirtyMinutes => "30m",
            }),
        );
    }
    if let Some(mode) = options.prompt_cache_mode {
        cache.insert(
            "mode".to_owned(),
            json!(match mode {
                PromptCacheMode::Implicit => "implicit",
                PromptCacheMode::Explicit => "explicit",
            }),
        );
    }
    if !cache.is_empty() {
        body.insert("prompt_cache_options".to_owned(), Value::Object(cache));
    }
    Ok(PreparedDecisions {
        body: Value::Object(body),
        model: model.clone(),
    })
}
