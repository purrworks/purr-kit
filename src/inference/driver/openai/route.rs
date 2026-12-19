//! Which endpoint a call names.
//!
//! The options a caller typed are what select a route, so the decision is a concept of its own: it has
//! one reason to change — a route added or retired — and it is the half of a driver a test can pin
//! without a socket.

use super::{
    AudioSpeechOptions, AudioTranscriptionOptions, DecisionsOptions, EmbeddingsOptions,
    ImageEditOptions, ImagesOptions, ResponsesOptions, audio, images,
};
use crate::error::{Error, Result};
use crate::inference::{ModelRequest, Operation, ProviderOptions, accept};
use crate::message::PartKind;

/// Which of this driver's routes a call names.
///
/// The options a caller typed are what select a route; `output` is checked against them rather than
/// read as a hint, because a call that asks for an image and carries text options cannot be honoured
/// either way, and guessing which half to believe is how a driver spends money on the wrong model.
pub(super) fn route(request: &ModelRequest) -> Result<Route> {
    let image = images::named(request)?;
    let audio = audio::named(request)?;
    let text = request.options.get::<ResponsesOptions>().is_some();
    let named = usize::from(image.is_some()) + usize::from(audio.is_some()) + usize::from(text);
    if named > 1 {
        return Err(Error::invalid(
            "this call names two routes: its options belong to two operations, and only one of them \
             can run",
        )
        .at("options"));
    }
    match (image, audio) {
        (Some(image), _) => {
            produces(request.output, PartKind::Image)?;
            Ok(match image {
                images::Named::Generate => Route::Images,
                images::Named::Edit => Route::Edits,
            })
        }
        (None, Some(audio)) => {
            produces(request.output, audio.output())?;
            Ok(match audio {
                audio::Named::Speech => Route::Speech,
                audio::Named::Transcription => Route::Transcription,
            })
        }
        (None, None) if text => {
            produces(request.output, PartKind::Text)?;
            Ok(Route::Text)
        }
        // Options alone name the route: `output: None` is "the caller did not say", not "text".
        (None, None) => match request.output {
            Some(PartKind::Image) => Err(Error::invalid(
                "an image output needs image options: this driver does not pick a model for you",
            )
            .at("output")),
            Some(PartKind::Audio) => Err(Error::invalid(
                "an audio output needs speech options: this driver does not pick a voice for you",
            )
            .at("output")),
            Some(PartKind::Video) => {
                Err(Error::unsupported("this driver does not answer with video").at("output"))
            }
            Some(PartKind::Text) | None => Ok(Route::Text),
            Some(kind) => Err(Error::invalid(format!(
                "{kind:?} is not an output shape a generation request can ask for"
            ))
            .at("output")),
        },
    }
}

/// Which route one selected generation operation names.
///
/// Unlike [`route`], this reads the operation the router selected, validates the options against
/// that operation, and never falls back to another route when the options are missing or name a
/// different operation.
pub(super) fn route_for(operation: Operation, request: &ModelRequest) -> Result<Route> {
    crate::inference::provider::operation_output(operation, request)?;
    match operation {
        Operation::Chat => {
            accept(&request.options, CHAT_ACCEPTS)?;
            Ok(Route::Text)
        }
        Operation::Transcribe => {
            accept(&request.options, TRANSCRIPTION_ACCEPTS)?;
            require_option::<AudioTranscriptionOptions>(&request.options, operation)?;
            Ok(Route::Transcription)
        }
        Operation::Speech => {
            accept(&request.options, SPEECH_ACCEPTS)?;
            require_option::<AudioSpeechOptions>(&request.options, operation)?;
            Ok(Route::Speech)
        }
        Operation::Image => {
            accept(&request.options, IMAGE_ACCEPTS)?;
            match images::named(request)? {
                Some(images::Named::Generate) => Ok(Route::Images),
                Some(images::Named::Edit) => Ok(Route::Edits),
                None => Err(Error::invalid(format!(
                    "image generation requires the {} or {} option set",
                    ImagesOptions::ID,
                    ImageEditOptions::ID
                ))
                .at("options")),
            }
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

/// Refuse an operation whose required option set is absent.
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

/// Check what a call asked to produce against what the route it named produces.
///
/// `None` agrees with everything: saying nothing about the shape is not saying `Text`, and the
/// options already said what the call is.
fn produces(output: Option<PartKind>, shape: PartKind) -> Result<()> {
    match output {
        Some(named) if named != shape => Err(Error::invalid(format!(
            "{named:?} is not what these options produce: they name the {shape:?} route"
        ))
        .at("output")),
        Some(_) | None => Ok(()),
    }
}

/// The routes this driver's generator serves.
pub(super) const ACCEPTS: &[&str] = &[
    ResponsesOptions::ID,
    ImagesOptions::ID,
    ImageEditOptions::ID,
    AudioSpeechOptions::ID,
    AudioTranscriptionOptions::ID,
];

/// The option sets accepted for each generation operation.
pub(super) const CHAT_ACCEPTS: &[&str] = &[ResponsesOptions::ID];
pub(super) const IMAGE_ACCEPTS: &[&str] = &[ImagesOptions::ID, ImageEditOptions::ID];
pub(super) const SPEECH_ACCEPTS: &[&str] = &[AudioSpeechOptions::ID];
pub(super) const TRANSCRIPTION_ACCEPTS: &[&str] = &[AudioTranscriptionOptions::ID];

/// The options this driver's embedder serves.
///
/// Not in [`ACCEPTS`]: an embedding is not a generation call, so a request carrying these options is
/// one the generator must still refuse.
pub(super) const EMBED_ACCEPTS: &[&str] = &[EmbeddingsOptions::ID];

/// The options this driver's decider serves.
///
/// Separate from both generation and embeddings: a batch of questions has its own request and door.
pub(super) const DECISION_ACCEPTS: &[&str] = &[DecisionsOptions::ID];

/// One route, chosen before dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Route {
    /// A text turn, over `POST /responses`.
    Text,
    /// A generation, over `POST /images/generations`.
    Images,
    /// An edit, over `POST /images/edits`.
    Edits,
    /// Speech, over `POST /audio/speech`.
    Speech,
    /// A transcript, over `POST /audio/transcriptions`.
    Transcription,
}
