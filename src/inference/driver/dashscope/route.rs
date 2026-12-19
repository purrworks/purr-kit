//! Which native operation a call names.
//!
//! Four generation operations, and one of them is the ordinary conversation: conversation, images,
//! speech and transcription. The options a caller typed select the operation, never a model name and
//! never the media one request happens to carry. The operation then decides which resource receives
//! the body; conversation, images and synchronous transcription share the multimodal-generation
//! resource, while speech can name the conversation resource (Qwen-TTS) or the SpeechSynthesizer
//! resource (Qwen-Audio-TTS).

use super::GenerationOptions;
use super::audio::SpeechOptions;
use super::images::ImagesOptions;
use super::transcription::TranscriptionOptions;
use crate::error::{Error, Result};
use crate::inference::{ModelRequest, Operation, ProviderOptions, accept};
use crate::message::PartKind;

/// The generation operations this driver's generator serves.
pub(super) const ACCEPTS: &[&str] = &[
    GenerationOptions::ID,
    ImagesOptions::ID,
    SpeechOptions::ID,
    TranscriptionOptions::ID,
];

/// Per-operation accepted option sets.
pub(super) const CONVERSATION_ACCEPTS: &[&str] = &[GenerationOptions::ID];
pub(super) const IMAGE_ACCEPTS: &[&str] = &[ImagesOptions::ID];
pub(super) const SPEECH_ACCEPTS: &[&str] = &[SpeechOptions::ID];
pub(super) const TRANSCRIPTION_ACCEPTS: &[&str] = &[TranscriptionOptions::ID];

/// Which operation a call names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Route {
    /// The ordinary conversation, over `Resource::Generation`.
    Conversation,
    /// Synchronous image generation or editing, over `Resource::Generation`.
    Images,
    /// Qwen-TTS over `Resource::Generation` or Qwen-Audio-TTS over `Resource::SpeechSynthesizer`.
    Speech,
    /// Synchronous short-audio transcription, over `Resource::Generation`.
    Transcription,
}

/// Read the operation out of a request, and refuse a call whose shape contradicts it.
pub(super) fn route(request: &ModelRequest) -> Result<Route> {
    let conversation = request.options.contains(GenerationOptions::ID);
    let images = request.options.contains(ImagesOptions::ID);
    let speech = request.options.contains(SpeechOptions::ID);
    let transcription = request.options.contains(TranscriptionOptions::ID);
    let named = usize::from(conversation)
        + usize::from(images)
        + usize::from(speech)
        + usize::from(transcription);
    if named > 1 {
        return Err(Error::invalid(
            "this call names two generation routes: its options belong to two operations, and only \
             one of them can run",
        )
        .at("options"));
    }

    let route = if images {
        Route::Images
    } else if speech {
        Route::Speech
    } else if transcription {
        Route::Transcription
    } else {
        Route::Conversation
    };
    produces(request.output, route)?;
    Ok(route)
}

/// Which operation one selected generation operation names, validating its options first.
///
/// Unlike [`route`], this never infers a route from model names and never falls back to the
/// conversation resource when an operation's own options are missing or contradictory.
pub(super) fn route_for(operation: Operation, request: &ModelRequest) -> Result<Route> {
    crate::inference::provider::operation_output(operation, request)?;
    match operation {
        Operation::Chat => {
            accept(&request.options, CONVERSATION_ACCEPTS)?;
            Ok(Route::Conversation)
        }
        Operation::Image => {
            accept(&request.options, IMAGE_ACCEPTS)?;
            require_option::<ImagesOptions>(&request.options, operation)?;
            Ok(Route::Images)
        }
        Operation::Speech => {
            accept(&request.options, SPEECH_ACCEPTS)?;
            require_option::<SpeechOptions>(&request.options, operation)?;
            Ok(Route::Speech)
        }
        Operation::Transcribe => {
            accept(&request.options, TRANSCRIPTION_ACCEPTS)?;
            require_option::<TranscriptionOptions>(&request.options, operation)?;
            Ok(Route::Transcription)
        }
        Operation::Video => {
            Err(Error::unsupported("this driver does not answer with video").at("operation"))
        }
        Operation::Embed | Operation::Decide => Err(Error::unsupported(format!(
            "operation {operation:?} is not a generation operation"
        ))
        .at("operation")),
    }
}

fn require_option<T: ProviderOptions>(
    options: &crate::inference::Options,
    operation: Operation,
) -> Result<()> {
    if options.get::<T>().is_some() {
        return Ok(());
    }
    Err(Error::invalid(format!(
        "the {operation:?} operation requires the {} option set",
        T::ID
    ))
    .at(format!("options.{}", T::ID)))
}

/// Refuse a generation call that asks for several choices.
///
/// Only the conversation route has choices. A canonical
/// [`GenerateResponse`](crate::inference::GenerateResponse) has one assistant message, so keeping only
/// the first of several choices would discard answers the caller paid for. `n = 0` is refused too.
pub(super) fn single_choice(request: &ModelRequest) -> Result<()> {
    let n = request
        .options
        .get::<GenerationOptions>()
        .and_then(|options| options.n);
    if let Some(n) = n
        && n != 1
    {
        return Err(Error::invalid(format!(
            "a canonical call carries one assistant turn, and n = {n} asks for several: use \
             generate_native"
        ))
        .at(format!("options.{}.n", GenerationOptions::ID)));
    }
    Ok(())
}

/// Check what a call asked to produce against what its operation produces.
fn produces(output: Option<PartKind>, route: Route) -> Result<()> {
    let shape = match route {
        Route::Conversation | Route::Transcription => PartKind::Text,
        Route::Images => PartKind::Image,
        Route::Speech => PartKind::Audio,
    };
    match output {
        None => Ok(()),
        Some(
            kind @ (PartKind::File
            | PartKind::Data
            | PartKind::ToolCall
            | PartKind::ToolResult
            | PartKind::Reasoning),
        ) => Err(Error::invalid(format!(
            "{kind:?} is not an output shape a generation request can ask for"
        ))
        .at("output")),
        Some(PartKind::Video) => {
            Err(Error::unsupported("this driver does not answer with video").at("output"))
        }
        Some(named) if named != shape => Err(Error::invalid(format!(
            "{named:?} is not what the {route:?} operation produces: it produces {shape:?}"
        ))
        .at("output")),
        Some(_) => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;
    use crate::inference::Options;

    fn request() -> ModelRequest {
        ModelRequest::default()
    }

    #[test]
    fn one_option_id_is_accepted_for_each_operation() {
        assert_eq!(
            ACCEPTS,
            &[
                "dashscope/generation",
                "dashscope/images",
                "dashscope/speech",
                "dashscope/transcription"
            ]
        );
        assert!(!ACCEPTS.contains(&"dashscope/multimodal-generation"));
        assert!(!ACCEPTS.contains(&"dashscope/text-embedding"));
    }

    #[test]
    fn no_options_is_the_conversation_route() {
        assert_eq!(route(&request()).unwrap(), Route::Conversation);
    }

    #[test]
    fn each_generation_options_type_selects_its_operation() {
        let mut conversation = request();
        conversation.options.insert(GenerationOptions::default());
        assert_eq!(route(&conversation).unwrap(), Route::Conversation);

        let mut images = request();
        images.options.insert(ImagesOptions::default());
        assert_eq!(route(&images).unwrap(), Route::Images);

        let mut speech = request();
        speech.options.insert(SpeechOptions::qwen_tts("Cherry"));
        assert_eq!(route(&speech).unwrap(), Route::Speech);

        let mut transcription = request();
        transcription
            .options
            .insert(TranscriptionOptions::default());
        assert_eq!(route(&transcription).unwrap(), Route::Transcription);
    }

    #[test]
    fn two_generation_operations_are_refused_by_field() {
        let mut request = request();
        request.options.insert(GenerationOptions::default());
        request.options.insert(ImagesOptions::default());
        let error = route(&request).unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Invalid);
        assert_eq!(error.field.as_deref(), Some("options"));
    }

    #[test]
    fn an_image_without_image_options_is_refused_rather_than_guessed() {
        let request = ModelRequest {
            output: Some(PartKind::Image),
            ..request()
        };
        let error = route(&request).unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Invalid);
        assert_eq!(error.field.as_deref(), Some("output"));
    }

    #[test]
    fn an_audio_output_without_speech_options_is_refused() {
        let request = ModelRequest {
            output: Some(PartKind::Audio),
            ..request()
        };
        let error = route(&request).unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Invalid);
    }

    #[test]
    fn a_video_output_is_unsupported_with_the_reason_why() {
        let request = ModelRequest {
            output: Some(PartKind::Video),
            ..request()
        };
        let error = route(&request).unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Unsupported);
        assert!(error.message.contains("video"), "{error:?}");
    }

    #[test]
    fn operation_routes_require_their_own_options_and_never_fall_back() {
        assert_eq!(
            route_for(Operation::Chat, &request()).unwrap(),
            Route::Conversation
        );
        let mut conversation = request();
        conversation.options.insert(GenerationOptions::default());
        assert_eq!(
            route_for(Operation::Chat, &conversation).unwrap(),
            Route::Conversation
        );
        let mut contradictory = request();
        contradictory.options.insert(ImagesOptions::default());
        let error = route_for(Operation::Chat, &contradictory).unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Invalid);
        assert_eq!(error.field.as_deref(), Some("options.dashscope/images"));
        assert_eq!(route(&contradictory).unwrap(), Route::Images);

        let mut image = ModelRequest {
            output: Some(PartKind::Image),
            ..request()
        };
        let error = route_for(Operation::Image, &image).unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Invalid);
        assert_eq!(error.field.as_deref(), Some("options.dashscope/images"));
        image.options.insert(ImagesOptions::default());
        assert_eq!(route_for(Operation::Image, &image).unwrap(), Route::Images);

        let mut speech = ModelRequest {
            output: Some(PartKind::Audio),
            ..request()
        };
        let error = route_for(Operation::Speech, &speech).unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Invalid);
        assert_eq!(error.field.as_deref(), Some("options.dashscope/speech"));
        speech.options.insert(SpeechOptions::qwen_tts("Cherry"));
        assert_eq!(
            route_for(Operation::Speech, &speech).unwrap(),
            Route::Speech
        );

        let error = route_for(Operation::Transcribe, &request()).unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Invalid);
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/transcription")
        );
        let mut transcription = request();
        transcription
            .options
            .insert(TranscriptionOptions::default());
        assert_eq!(
            route_for(Operation::Transcribe, &transcription).unwrap(),
            Route::Transcription
        );

        let error = route_for(Operation::Video, &request()).unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Unsupported);
        assert_eq!(error.field.as_deref(), Some("operation"));
    }

    #[test]
    fn a_non_shape_part_kind_is_not_an_output_a_generation_call_can_ask_for() {
        for output in [
            PartKind::File,
            PartKind::Data,
            PartKind::ToolCall,
            PartKind::ToolResult,
            PartKind::Reasoning,
        ] {
            let request = ModelRequest {
                output: Some(output),
                ..request()
            };
            let error = route(&request).unwrap_err();
            assert_eq!(error.kind, ErrorKindValue::Invalid, "{output:?}");
            assert_eq!(error.field.as_deref(), Some("output"), "{output:?}");
        }
    }

    #[test]
    fn an_option_and_an_output_that_disagree_are_refused() {
        let mut image_request = ModelRequest {
            output: Some(PartKind::Text),
            ..request()
        };
        image_request.options.insert(ImagesOptions::default());
        let error = route(&image_request).unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Invalid);
        assert_eq!(error.field.as_deref(), Some("output"));

        let mut audio_request = ModelRequest {
            output: Some(PartKind::Audio),
            ..request()
        };
        audio_request
            .options
            .insert(TranscriptionOptions::default());
        let error = route(&audio_request).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("output"));
    }

    #[test]
    fn a_canonical_conversation_refuses_several_choices_before_it_is_sent() {
        let mut text = request();
        text.options.insert(GenerationOptions {
            n: Some(2),
            ..GenerationOptions::default()
        });
        let error = single_choice(&text).unwrap_err();
        assert_eq!(error.kind, ErrorKindValue::Invalid);
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/generation.n")
        );

        let mut zero = request();
        zero.options.insert(GenerationOptions {
            n: Some(0),
            ..GenerationOptions::default()
        });
        let error = single_choice(&zero).unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/generation.n")
        );
    }

    #[test]
    fn one_choice_or_no_choice_passes_the_canonical_check() {
        assert!(single_choice(&request()).is_ok());

        let mut request = request();
        request.options.insert(GenerationOptions {
            n: Some(1),
            ..GenerationOptions::default()
        });
        assert!(single_choice(&request).is_ok());
    }

    #[test]
    fn the_empty_option_set_is_still_the_conversation_default() {
        assert!(Options::new().is_empty());
        assert_eq!(route(&request()).unwrap(), Route::Conversation);
    }

    use crate::ErrorKind as ErrorKindValue;
}
