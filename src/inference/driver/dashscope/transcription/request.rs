//! A [`ModelRequest`] and a [`Config`], turned into one short-audio transcription body.
//!
//! The request is one optional system context followed by one user turn carrying exactly one audio
//! part. Anything else is a conversation, an image edit or an unsupported shape, and none of those
//! belongs on this operation.

use serde_json::{Map, Value, json};

use super::options::TranscriptionOptions;
use crate::error::{Error, Result};
use crate::inference::driver::dashscope::config::{Config, Resource};
use crate::inference::driver::dashscope::media;
use crate::inference::driver::dashscope::request::Prepared;
use crate::inference::{Field, ModelRef, ModelRequest, ProviderOptions, Warning};
use crate::message::{Part, Role};

/// The fields this driver owns inside `asr_options`.
const ASR_FIELDS: &[&str] = &["language", "enable_itn", "incremental_output"];

/// Build one transcription request.
pub(crate) fn build(
    model: &ModelRef,
    request: &ModelRequest,
    config: &Config,
    streaming: bool,
) -> Result<Prepared> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    let (messages, warnings) = messages(request)?;
    let options = request
        .options
        .get::<TranscriptionOptions>()
        .cloned()
        .unwrap_or_default();
    let mut asr = Map::new();
    if let Some(language) = &options.language {
        asr.insert("language".to_owned(), json!(language));
    }
    if let Some(itn) = options.enable_itn {
        asr.insert("enable_itn".to_owned(), json!(itn));
    }
    for (key, value) in &options.additional_parameters {
        if ASR_FIELDS.contains(&key.as_str()) {
            return Err(Error::invalid(format!(
                "{key:?} is a parameter this driver owns, and an extension may not replace it"
            ))
            .at(format!(
                "options.{}.additional_parameters.{key}",
                TranscriptionOptions::ID
            )));
        }
        asr.insert(key.clone(), value.clone());
    }
    let mut parameters = Map::new();
    // This driver reads the conversation's message result shape, whole or streamed; the default
    // text shape carries neither annotations nor a message to accumulate.
    parameters.insert("result_format".to_owned(), json!("message"));
    if streaming {
        parameters.insert("incremental_output".to_owned(), json!(true));
    }
    if !asr.is_empty() {
        parameters.insert("asr_options".to_owned(), Value::Object(asr));
    }
    Ok(Prepared {
        resource: Resource::Generation,
        body: json!({
            "model": model.name(),
            "input": {"messages": messages},
            "parameters": Value::Object(parameters),
        }),
        model: model.clone(),
        warnings,
    })
}

/// The system context and the one audio turn.
fn messages(request: &ModelRequest) -> Result<(Vec<Value>, Vec<Warning>)> {
    if request.instructions.is_some() {
        return Err(Error::invalid("a transcription has no instructions field").at("instructions"));
    }
    if !request.tools.is_empty() {
        return Err(Error::invalid("a transcription offers no tools").at("tools"));
    }
    if request.max_output_tokens.is_some() {
        return Err(Error::invalid("a transcription has no token ceiling").at("max_output_tokens"));
    }
    let (context, user) = match request.messages.as_ref() {
        [user] => (None, user),
        [context, user] => (Some(context), user),
        _ => {
            return Err(Error::invalid(
                "a transcription takes one optional system context and one audio turn",
            )
            .at("messages"));
        }
    };
    let user_index = usize::from(context.is_some());
    let mut messages = Vec::with_capacity(2);
    let mut warnings = Vec::new();
    if let Some(context) = context {
        if context.role != Role::System {
            return Err(Error::invalid(
                "the leading transcription context must be a system message",
            )
            .at("messages[0]"));
        }
        if context.content.0.is_empty() {
            return Err(Error::invalid("a transcription context cannot be empty").at("messages[0]"));
        }
        let mut content = Vec::with_capacity(context.content.0.len());
        for (index, part) in context.content.0.iter().enumerate() {
            match part {
                Part::Text {
                    text, citations, ..
                } => {
                    if !citations.is_empty() {
                        let at = format!("messages[0].content[{index}]");
                        warnings.push(Warning {
                            field: Field::Messages,
                            code: "citations_not_replayable".to_owned(),
                            message: format!(
                                "{at} carries {} citation(s) that this wire's system context has no \
                                 citations field to replay, so only its text was sent",
                                citations.len()
                            ),
                        });
                    }
                    content.push(json!({"text": text}));
                }
                other => {
                    return Err(Error::unsupported(format!(
                        "the transcription context is text, not a {:?} part",
                        other.kind()
                    ))
                    .at(format!("messages[0].content[{index}]")));
                }
            }
        }
        messages.push(json!({"role": "system", "content": content}));
    }
    if user.role != Role::User {
        return Err(Error::invalid("a transcription ends with one user turn").at("messages"));
    }
    if user.content.0.len() != 1 {
        return Err(Error::invalid(
            "a transcription user turn carries exactly one audio part and nothing else",
        )
        .at(format!("messages[{user_index}].content")));
    }
    let Part::Audio { source, .. } = &user.content.0[0] else {
        return Err(
            Error::invalid("a transcription user turn carries exactly one audio part")
                .at(format!("messages[{user_index}].content[0]")),
        );
    };
    messages.push(json!({
        "role": "user",
        "content": [{"audio": media::wire_string(source)}],
    }));
    Ok((messages, warnings))
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use serde_json::json;

    use super::*;
    use crate::ErrorKind;
    use crate::inference::driver::Auth;
    use crate::message::{Citation, CitationLocation, Content, MediaSource};

    fn model() -> ModelRef {
        ModelRef::new("dashscope/qwen3-asr-flash").unwrap()
    }

    fn config() -> Config {
        Config::new(Auth::Bearer("k".to_owned()), Default::default())
    }

    fn audio() -> Part {
        Part::Audio {
            source: MediaSource::Inline {
                media_type: "audio/wav".to_owned(),
                bytes: vec![1, 2, 3],
            },
            format: None,
            duration_millis: None,
            subtitles: None,
        }
    }

    fn request(
        messages: Vec<crate::message::Message>,
        options: TranscriptionOptions,
    ) -> ModelRequest {
        let mut request = ModelRequest {
            messages: messages.into(),
            ..ModelRequest::default()
        };
        request.options.insert(options);
        request
    }

    #[test]
    fn an_audio_turn_becomes_one_audio_message_and_asr_options() {
        let request = request(
            vec![crate::message::Message {
                role: Role::User,
                content: Content::new([audio()]),
                metadata: None,
            }],
            TranscriptionOptions {
                language: Some("en".to_owned()),
                enable_itn: Some(true),
                ..TranscriptionOptions::default()
            },
        );
        let prepared = build(&model(), &request, &config(), false).unwrap();
        assert_eq!(prepared.resource, Resource::Generation);
        assert_eq!(
            prepared.body["input"]["messages"][0]["content"][0]["audio"],
            "data:audio/wav;base64,AQID"
        );
        assert_eq!(prepared.body["parameters"]["result_format"], "message");
        assert_eq!(prepared.body["parameters"]["asr_options"]["language"], "en");
        assert_eq!(
            prepared.body["parameters"]["asr_options"]["enable_itn"],
            true
        );
        assert!(
            prepared.body["parameters"]["asr_options"]
                .get("incremental_output")
                .is_none()
        );
    }

    #[test]
    fn a_system_context_is_kept_before_the_audio_turn() {
        let request = request(
            vec![
                crate::message::Message::system("This is a meeting about cats."),
                crate::message::Message {
                    role: Role::User,
                    content: Content::new([audio()]),
                    metadata: None,
                },
            ],
            TranscriptionOptions {
                enable_itn: Some(false),
                ..TranscriptionOptions::default()
            },
        );
        let prepared = build(&model(), &request, &config(), true).unwrap();
        assert_eq!(prepared.body["input"]["messages"][0]["role"], "system");
        assert_eq!(prepared.body["input"]["messages"][1]["role"], "user");
        assert_eq!(prepared.body["parameters"]["result_format"], "message");
        assert_eq!(prepared.body["parameters"]["incremental_output"], true);
        assert_eq!(
            prepared.body["parameters"]["asr_options"]["enable_itn"],
            false
        );
        assert!(
            prepared.body["parameters"]["asr_options"]
                .get("incremental_output")
                .is_none()
        );
    }

    #[test]
    fn only_one_audio_part_without_other_media_is_accepted() {
        let audio_and_text = request(
            vec![crate::message::Message {
                role: Role::User,
                content: Content::new([
                    audio(),
                    Part::Text {
                        text: "extra".to_owned(),
                        citations: Vec::new(),
                        transcript: None,
                    },
                ]),
                metadata: None,
            }],
            TranscriptionOptions::default(),
        );
        let error = build(&model(), &audio_and_text, &config(), false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.field.as_deref().unwrap().contains("content"));

        let image = request(
            vec![crate::message::Message {
                role: Role::User,
                content: Content::new([Part::Image {
                    source: MediaSource::Url {
                        media_type: "image/png".to_owned(),
                        url: "https://example.com/a.png".to_owned(),
                    },
                }]),
                metadata: None,
            }],
            TranscriptionOptions::default(),
        );
        assert_eq!(
            build(&model(), &image, &config(), false).unwrap_err().kind,
            ErrorKind::Invalid
        );
    }

    #[test]
    fn history_tools_and_instructions_are_refused() {
        let history = request(
            vec![
                crate::message::Message::user("earlier"),
                crate::message::Message {
                    role: Role::User,
                    content: Content::new([audio()]),
                    metadata: None,
                },
            ],
            TranscriptionOptions::default(),
        );
        assert_eq!(
            build(&model(), &history, &config(), false)
                .unwrap_err()
                .field
                .as_deref(),
            Some("messages[0]")
        );

        let mut tools = request(
            vec![crate::message::Message {
                role: Role::User,
                content: Content::new([audio()]),
                metadata: None,
            }],
            TranscriptionOptions::default(),
        );
        tools.tools = std::sync::Arc::from([crate::message::ToolDefinition {
            name: crate::message::ToolName::new("read").unwrap(),
            description: "read".to_owned(),
            input_schema: json!({"type": "object"}),
        }]);
        assert_eq!(
            build(&model(), &tools, &config(), false)
                .unwrap_err()
                .field
                .as_deref(),
            Some("tools")
        );

        let mut instructions = request(
            vec![crate::message::Message {
                role: Role::User,
                content: Content::new([audio()]),
                metadata: None,
            }],
            TranscriptionOptions::default(),
        );
        instructions.instructions = Some(std::sync::Arc::new(Content::text("be terse")));
        assert_eq!(
            build(&model(), &instructions, &config(), false)
                .unwrap_err()
                .field
                .as_deref(),
            Some("instructions")
        );
    }

    #[test]
    fn an_extension_collision_is_refused() {
        let request = request(
            vec![crate::message::Message {
                role: Role::User,
                content: Content::new([audio()]),
                metadata: None,
            }],
            TranscriptionOptions {
                additional_parameters: std::collections::BTreeMap::from([(
                    "language".to_owned(),
                    json!("en"),
                )]),
                ..TranscriptionOptions::default()
            },
        );
        let error = build(&model(), &request, &config(), false).unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/transcription.additional_parameters.language")
        );
    }

    #[test]
    fn citations_in_the_system_context_warn_at_their_coordinate() {
        let citation = |text: &str| Citation {
            span: None,
            cited_text: Some(text.to_owned()),
            location: CitationLocation::DocumentChars {
                document_index: 0,
                document_title: None,
                file_id: None,
                start_char_index: 0,
                end_char_index: 1,
            },
            source: Some("dashscope".to_owned()),
        };
        let request = request(
            vec![
                crate::message::Message {
                    role: Role::System,
                    content: Content::new([
                        Part::Text {
                            text: "plain ".to_owned(),
                            citations: Vec::new(),
                            transcript: None,
                        },
                        Part::Text {
                            text: "one".to_owned(),
                            citations: vec![citation("a")],
                            transcript: None,
                        },
                        Part::Text {
                            text: " two".to_owned(),
                            citations: vec![citation("b"), citation("c")],
                            transcript: None,
                        },
                    ]),
                    metadata: None,
                },
                crate::message::Message {
                    role: Role::User,
                    content: Content::new([audio()]),
                    metadata: None,
                },
            ],
            TranscriptionOptions::default(),
        );
        let prepared = build(&model(), &request, &config(), false).unwrap();
        assert_eq!(prepared.body["input"]["messages"][0]["role"], "system");
        assert_eq!(
            prepared.body["input"]["messages"][0]["content"],
            json!([{"text": "plain "}, {"text": "one"}, {"text": " two"}])
        );
        assert_eq!(prepared.body["input"]["messages"][1]["role"], "user");
        assert_eq!(prepared.warnings.len(), 2, "{:?}", prepared.warnings);
        for (warning, at, count) in [
            (&prepared.warnings[0], "messages[0].content[1]", 1),
            (&prepared.warnings[1], "messages[0].content[2]", 2),
        ] {
            assert_eq!(warning.field, Field::Messages);
            assert_eq!(warning.code, "citations_not_replayable");
            assert!(warning.message.contains(at), "{warning:?}");
            assert!(
                warning.message.contains(&format!("{count} citation")),
                "{warning:?}"
            );
        }
    }

    #[test]
    fn a_model_from_another_vendor_is_refused() {
        let wrong = ModelRef::new("openai/qwen3-asr-flash").unwrap();
        let error = build(
            &wrong,
            &request(Vec::new(), TranscriptionOptions::default()),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("model"));
    }
}
