//! One sentence into a body, and one recording into a form.
//!
//! Both endpoints take a single input, and a [`ModelRequest`] carries a conversation. The rule is
//! therefore strict rather than clever: one user message, and exactly the one thing that endpoint
//! consumes in it. The alternative to refusing a second message, a media part, or a text part is a
//! flattening rule the caller cannot see in the request — and this crate's answer to a shape a wire
//! has no field for is an error naming the coordinate, not a quieter request.

use serde_json::{Map, Value, json};

use super::options::{
    AudioSpeechOptions, AudioTranscriptionOptions, TranscriptionResponseFormat, Voice,
};
use crate::error::{Error, Result};
use crate::inference::driver::openai::config::Config;
use crate::inference::{ModelRef, ModelRequest, ProviderOptions};
use crate::message::{MediaSource, Message, Part, Role};

/// A speech body, and the sentence it was built from.
pub(crate) struct PreparedSpeech {
    /// The JSON body.
    pub body: Value,
    /// The model the call resolved to, because the answer does not name one.
    pub model: ModelRef,
    /// What was sent, so the character meter can be read from the text rather than guessed.
    pub prompt: String,
}

/// A transcription form.
pub(crate) struct PreparedTranscription {
    /// The multipart body.
    pub form: reqwest::multipart::Form,
    /// The model the call resolved to, because the answer does not name one.
    pub model: ModelRef,
}

/// The one sentence a speech call takes, out of the caller's messages.
///
/// One user message, and only prose in it: this wire has a `string` where a conversation would be,
/// so anything else is refused where it was written.
fn prompt_of(messages: &[Message]) -> Result<String> {
    let [message] = messages else {
        return Err(Error::invalid(
            "a speech call synthesizes one string, and this one carries several messages",
        )
        .at("messages"));
    };
    if message.role != Role::User {
        return Err(Error::invalid("a speech call takes one user message").at("messages[0]"));
    }
    let mut prompt = String::new();
    for (index, part) in message.content.0.iter().enumerate() {
        match part {
            Part::Text { text, .. } => prompt.push_str(text),
            other => {
                return Err(Error::unsupported(format!(
                    "speech synthesizes a string, not a {:?} part",
                    other.kind()
                ))
                .at(format!("messages[0].content[{index}]")));
            }
        }
    }
    if prompt.is_empty() {
        return Err(Error::invalid("a speech call needs something to say").at("messages[0]"));
    }
    Ok(prompt)
}

/// Build the body for a speech call.
pub(crate) fn speech_request(
    model: &ModelRef,
    request: &ModelRequest,
    config: &Config,
    options: &AudioSpeechOptions,
) -> Result<PreparedSpeech> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    if let Voice::Custom(id) = &options.voice
        && id.is_empty()
    {
        return Err(Error::invalid("a custom voice id cannot be empty")
            .at(format!("options.{}.voice", AudioSpeechOptions::ID)));
    }
    if let Some(speed) = options.speed
        && (!speed.is_finite() || !(0.25..=4.0).contains(&speed))
    {
        return Err(
            Error::invalid("speed must be a finite number between 0.25 and 4.0")
                .at(format!("options.{}.speed", AudioSpeechOptions::ID)),
        );
    }
    let prompt = prompt_of(&request.messages)?;
    let mut body = Map::new();
    body.insert("model".to_owned(), json!(model.name()));
    body.insert("input".to_owned(), json!(prompt));
    body.insert("voice".to_owned(), voice_body(&options.voice));
    if let Some(format) = options.response_format {
        body.insert("response_format".to_owned(), json!(format.wire()));
    }
    if let Some(speed) = options.speed {
        body.insert("speed".to_owned(), json!(speed));
    }
    if let Some(instructions) = &options.instructions {
        body.insert("instructions".to_owned(), json!(instructions));
    }
    // The other spelling, `sse`, wraps these same bytes in JSON fragments for a streaming client;
    // this driver reads the clip whole, so it asks for the bytes and not the envelope.
    body.insert("stream_format".to_owned(), json!("audio"));
    Ok(PreparedSpeech {
        body: Value::Object(body),
        model: model.clone(),
        prompt,
    })
}

/// The wire form of a voice: a built-in name, or the `{id}` object a custom one travels in.
fn voice_body(voice: &Voice) -> Value {
    match voice {
        Voice::Alloy => json!("alloy"),
        Voice::Ash => json!("ash"),
        Voice::Ballad => json!("ballad"),
        Voice::Coral => json!("coral"),
        Voice::Echo => json!("echo"),
        Voice::Fable => json!("fable"),
        Voice::Onyx => json!("onyx"),
        Voice::Nova => json!("nova"),
        Voice::Sage => json!("sage"),
        Voice::Shimmer => json!("shimmer"),
        Voice::Verse => json!("verse"),
        Voice::Marin => json!("marin"),
        Voice::Cedar => json!("cedar"),
        Voice::Custom(id) => json!({ "id": id }),
    }
}

/// The one recording a transcription takes, ready to be the `file` part.
///
/// The payload is borrowed up to this point: an `Arc<[Message]>` keeps the conversation alive, so
/// the caller's buffer is not cloned per route — a real recording is megabytes. `reqwest` needs a
/// `'static` body and is handed an owned copy here, at the one place that cost is unavoidable.
#[derive(Debug)]
pub(crate) struct Recording<'a> {
    /// The payload.
    pub bytes: &'a [u8],
    /// The media type the caller declared, sent verbatim.
    pub media_type: &'a str,
    /// The name the part carries: the wire reads the container from it.
    pub file_name: &'static str,
}

/// The one recording a transcription takes, out of the caller's messages.
///
/// One user message and exactly one audio part. A URL is refused rather than fetched, because
/// downloading it would be a second network door this crate does not open, and a text part is
/// refused rather than dropped: this wire's prompt is a field of the options, not a message.
pub(crate) fn recording_of(messages: &[Message]) -> Result<Recording<'_>> {
    let [message] = messages else {
        return Err(Error::invalid(
            "a transcription takes one user message carrying its recording",
        )
        .at("messages"));
    };
    if message.role != Role::User {
        return Err(Error::invalid("a transcription takes one user message").at("messages[0]"));
    }
    let mut recording: Option<Recording> = None;
    for (index, part) in message.content.0.iter().enumerate() {
        let at = format!("messages[0].content[{index}]");
        let Part::Audio { source, .. } = part else {
            return Err(Error::unsupported(format!(
                "a transcription takes a recording, not a {:?} part",
                part.kind()
            ))
            .at(at));
        };
        let (bytes, media_type) = match source {
            MediaSource::Inline { media_type, bytes } => {
                if bytes.is_empty() {
                    return Err(
                        Error::invalid("a transcription recording carries no audio bytes")
                            .at(at.clone()),
                    );
                }
                (bytes.as_slice(), media_type.as_str())
            }
            MediaSource::Url { .. } => {
                return Err(Error::unsupported(
                    "a transcription uploads bytes; fetching a URL would be a second network door \
                     this crate does not open",
                )
                .at(at));
            }
        };
        if recording.is_some() {
            return Err(Error::invalid(
                "a transcription takes one recording, and this message carries a second",
            )
            .at(at));
        }
        let file_name = file_name(media_type).ok_or_else(|| {
            Error::unsupported(format!(
                "this wire transcribes flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav or webm, and \
                 {media_type:?} is none of them"
            ))
            .at(at.clone())
        })?;
        recording = Some(Recording {
            bytes,
            media_type,
            file_name,
        });
    }
    recording.ok_or_else(|| Error::invalid("a transcription needs a recording").at("messages[0]"))
}

/// Build the multipart body for a transcription.
pub(crate) fn transcription_request(
    model: &ModelRef,
    request: &ModelRequest,
    config: &Config,
    options: &AudioTranscriptionOptions,
) -> Result<PreparedTranscription> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    // Only the verbose shape carries timestamps, and the driver can see that before spending a
    // request on it: asking for them in `json` is a pair the provider refuses.
    if !options.timestamp_granularities.is_empty()
        && !matches!(
            options.response_format,
            Some(TranscriptionResponseFormat::VerboseJson)
        )
    {
        return Err(Error::invalid(
            "timestamps are only reported by the verbose_json shape: set response_format to \
             TranscriptionResponseFormat::VerboseJson, or drop the granularities",
        )
        .at("options.openai/audio-transcription.timestamp_granularities"));
    }
    if let Some(temperature) = options.temperature
        && (!temperature.is_finite() || !(0.0..=1.0).contains(&temperature))
    {
        return Err(
            Error::invalid("temperature must be a finite number between 0 and 1").at(format!(
                "options.{}.temperature",
                AudioTranscriptionOptions::ID
            )),
        );
    }
    let recording = recording_of(&request.messages)?;
    let file = reqwest::multipart::Part::bytes(recording.bytes.to_owned())
        .file_name(recording.file_name.to_owned())
        .mime_str(recording.media_type)
        .map_err(|_| {
            Error::invalid(format!("{:?} is not a media type", recording.media_type))
                .at("messages[0]")
        })?;
    let mut form = reqwest::multipart::Form::new()
        .text("model", model.name().to_owned())
        .part("file", file);
    if let Some(language) = &options.language {
        form = form.text("language", language.clone());
    }
    // A list is a repeated field on this wire, spelled with the brackets its other array fields use.
    for language in &options.languages {
        form = form.text("languages[]", language.clone());
    }
    for keyword in &options.keywords {
        form = form.text("keywords[]", keyword.clone());
    }
    if let Some(prompt) = &options.prompt {
        form = form.text("prompt", prompt.clone());
    }
    if let Some(format) = options.response_format {
        form = form.text("response_format", format.wire());
    }
    if let Some(temperature) = options.temperature {
        form = form.text("temperature", temperature.to_string());
    }
    for granularity in &options.timestamp_granularities {
        form = form.text("timestamp_granularities[]", granularity.wire());
    }
    Ok(PreparedTranscription {
        form,
        model: model.clone(),
    })
}

/// The file name a multipart part must carry, from the media type it declares.
///
/// `None` when the wire accepts no such container. A made-up extension would send a container the
/// provider refuses, so the refusal happens here, where the media type was written down.
fn file_name(media_type: &str) -> Option<&'static str> {
    // A media type is case-insensitive and may carry parameters; neither changes the container.
    let essence = media_type
        .split(';')
        .next()
        .unwrap_or(media_type)
        .trim()
        .to_ascii_lowercase();
    Some(match essence.as_str() {
        "audio/flac" | "audio/x-flac" => "audio.flac",
        "audio/mpeg" | "audio/mp3" => "audio.mp3",
        "audio/mpga" => "audio.mpga",
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => "audio.m4a",
        "audio/ogg" | "audio/opus" => "audio.ogg",
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => "audio.wav",
        "audio/webm" => "audio.webm",
        _ => return None,
    })
}
