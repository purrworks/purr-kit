//! A [`ModelRequest`] and a [`Config`], turned into one T2A v2 body.
//!
//! T2A takes exactly one user turn with exactly one text part. Everything else — instructions,
//! tools, history, media — is refused before a request exists, because the endpoint has no field for
//! it and a driver that dropped it would be silently synthesizing something else.

use serde_json::{Map, Value, json};

use super::options::{
    AudioFormat, AudioSetting, SpeechOptions, SpeechOutputFormat, VoiceModify, VoiceSetting,
};
use crate::error::{Error, Result};
use crate::inference::driver::minimax::Prepared;
use crate::inference::driver::minimax::config::{Config, Resource};
use crate::inference::{ModelRef, ModelRequest, ProviderOptions};
use crate::message::{Part, Role};

/// The exclusive character bound: a call carries fewer than this many characters, and the vendor
/// recommends streaming above 3,000.
const TEXT_LIMIT: usize = 10_000;

/// The sample rates the vendor documents.
const SAMPLE_RATES: [u32; 6] = [8_000, 16_000, 22_050, 24_000, 32_000, 44_100];

/// The bit rates the vendor documents for MP3.
const BITRATES: [u32; 4] = [32_000, 64_000, 128_000, 256_000];

/// The fields this driver owns on the speech resource.
const OWNED: &[&str] = &[
    "model",
    "text",
    "stream",
    "voice_setting",
    "audio_setting",
    "pronunciation_dict",
    "language_boost",
    "voice_modify",
    "subtitle_enable",
    "subtitle_type",
    "output_format",
];

/// One speech request, with the facts its answer reader needs.
#[derive(Debug)]
pub(crate) struct PreparedSpeech {
    /// What the transport sends.
    pub(crate) prepared: Prepared,
    /// The requested container, when the caller named one.
    pub(crate) format: Option<String>,
    /// How the audio is expected back.
    pub(crate) output_format: SpeechOutputFormat,
}

/// Build one speech request.
pub(crate) fn build(
    model: &ModelRef,
    request: &ModelRequest,
    config: &Config,
    streaming: bool,
) -> Result<PreparedSpeech> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    let text = text_of(request)?;
    let options = request
        .options
        .get::<SpeechOptions>()
        .cloned()
        .ok_or_else(|| Error::invalid("a speech call needs its own options").at("options"))?;
    let characters = text.chars().count();
    if characters >= TEXT_LIMIT {
        return Err(Error::invalid(format!(
            "a speech request carries fewer than {TEXT_LIMIT} characters, and this text has \
             {characters}"
        ))
        .at("messages[0].content[0]"));
    }
    let output_format = match options.output_format {
        Some(SpeechOutputFormat::Url) if streaming => {
            return Err(
                Error::invalid("a streamed speech call carries hex bytes, not a URL")
                    .at(format!("options.{}.output_format", SpeechOptions::ID)),
            );
        }
        Some(format) => format,
        None => SpeechOutputFormat::Hex,
    };
    if options.subtitle_type.is_some() && options.subtitle_enable != Some(true) {
        return Err(Error::invalid(
            "a subtitle type is meaningful only when subtitles are enabled",
        )
        .at(format!("options.{}.subtitle_type", SpeechOptions::ID)));
    }
    if options.subtitle_type == Some(super::options::SubtitleType::WordStreaming) && !streaming {
        return Err(Error::invalid(
            "word_streaming subtitles are delivered only by a streamed call",
        )
        .at(format!("options.{}.subtitle_type", SpeechOptions::ID)));
    }

    let mut body = Map::new();
    body.insert("model".to_owned(), json!(model.name()));
    body.insert("text".to_owned(), json!(text));
    if streaming {
        body.insert("stream".to_owned(), json!(true));
    }
    body.insert(
        "voice_setting".to_owned(),
        voice_setting(&options.voice_setting)?,
    );
    if let Some(setting) = &options.audio_setting
        && let Some(value) = audio_setting(setting)?
    {
        body.insert("audio_setting".to_owned(), value);
    }
    if let Some(dictionary) = &options.pronunciation_dict {
        if dictionary.tone.is_empty() {
            return Err(
                Error::invalid("a pronunciation dictionary with no rules says nothing")
                    .at(format!("options.{}.pronunciation_dict", SpeechOptions::ID)),
            );
        }
        if dictionary.tone.iter().any(|rule| rule.trim().is_empty()) {
            return Err(
                Error::invalid("a pronunciation rule cannot be empty").at(format!(
                    "options.{}.pronunciation_dict.tone",
                    SpeechOptions::ID
                )),
            );
        }
        body.insert(
            "pronunciation_dict".to_owned(),
            json!({"tone": dictionary.tone}),
        );
    }
    if let Some(boost) = &options.language_boost {
        body.insert("language_boost".to_owned(), json!(boost.as_str()));
    }
    if let Some(modify) = &options.voice_modify
        && let Some(value) = voice_modify(modify)?
    {
        body.insert("voice_modify".to_owned(), value);
    }
    if let Some(enable) = options.subtitle_enable {
        body.insert("subtitle_enable".to_owned(), json!(enable));
    }
    if let Some(subtitle) = options.subtitle_type {
        body.insert("subtitle_type".to_owned(), json!(subtitle.as_str()));
    }
    body.insert("output_format".to_owned(), json!(output_format.as_str()));
    for (key, value) in &options.additional_parameters {
        if OWNED.contains(&key.as_str()) {
            return Err(Error::invalid(format!(
                "{key:?} is a field this driver owns, and an extension may not replace it"
            ))
            .at(format!(
                "options.{}.additional_parameters.{key}",
                SpeechOptions::ID
            )));
        }
        body.insert(key.clone(), value.clone());
    }

    Ok(PreparedSpeech {
        prepared: Prepared::from_value(Resource::Speech, Value::Object(body), model.clone())?,
        format: options
            .audio_setting
            .as_ref()
            .and_then(|setting| setting.format)
            .map(|format| format.as_str().to_owned()),
        output_format,
    })
}

/// The voice object, with the required id and only the prosody the caller set.
fn voice_setting(setting: &VoiceSetting) -> Result<Value> {
    if setting.voice_id.trim().is_empty() {
        return Err(Error::invalid("a speech voice cannot be empty").at(format!(
            "options.{}.voice_setting.voice_id",
            SpeechOptions::ID
        )));
    }
    let mut voice = Map::new();
    voice.insert("voice_id".to_owned(), json!(setting.voice_id));
    if let Some(speed) = setting.speed {
        finite(speed, 0.5, 2.0, "speed")?;
        voice.insert("speed".to_owned(), float(speed));
    }
    if let Some(volume) = setting.vol {
        if !volume.is_finite() || volume <= 0.0 || volume > 10.0 {
            return Err(Error::invalid("vol must be finite in (0, 10]")
                .at(format!("options.{}.voice_setting.vol", SpeechOptions::ID)));
        }
        voice.insert("vol".to_owned(), float(volume));
    }
    if let Some(pitch) = setting.pitch {
        if !(-12..=12).contains(&pitch) {
            return Err(Error::invalid("pitch is an integer in -12..=12")
                .at(format!("options.{}.voice_setting.pitch", SpeechOptions::ID)));
        }
        voice.insert("pitch".to_owned(), json!(pitch));
    }
    if let Some(emotion) = setting.emotion {
        voice.insert("emotion".to_owned(), json!(emotion.as_str()));
    }
    Ok(Value::Object(voice))
}

/// The audio object, or `None` when the caller set nothing in it.
fn audio_setting(setting: &AudioSetting) -> Result<Option<Value>> {
    let mut audio = Map::new();
    if let Some(rate) = setting.sample_rate {
        if !SAMPLE_RATES.contains(&rate) {
            return Err(Error::invalid(format!(
                "sample_rate must be one of {SAMPLE_RATES:?}, got {rate}"
            ))
            .at(format!(
                "options.{}.audio_setting.sample_rate",
                SpeechOptions::ID
            )));
        }
        audio.insert("sample_rate".to_owned(), json!(rate));
    }
    if let Some(bitrate) = setting.bitrate {
        if !BITRATES.contains(&bitrate) {
            return Err(Error::invalid(format!(
                "bitrate must be one of {BITRATES:?}, got {bitrate}"
            ))
            .at(format!(
                "options.{}.audio_setting.bitrate",
                SpeechOptions::ID
            )));
        }
        if setting
            .format
            .is_some_and(|format| format != AudioFormat::Mp3)
        {
            return Err(
                Error::invalid("bitrate applies only to the MP3 container").at(format!(
                    "options.{}.audio_setting.bitrate",
                    SpeechOptions::ID
                )),
            );
        }
        audio.insert("bitrate".to_owned(), json!(bitrate));
    }
    if let Some(format) = setting.format {
        audio.insert("format".to_owned(), json!(format.as_str()));
    }
    if let Some(channel) = setting.channel {
        if !matches!(channel, 1 | 2) {
            return Err(
                Error::invalid("channel is 1 for mono or 2 for stereo").at(format!(
                    "options.{}.audio_setting.channel",
                    SpeechOptions::ID
                )),
            );
        }
        audio.insert("channel".to_owned(), json!(channel));
    }
    Ok((!audio.is_empty()).then_some(Value::Object(audio)))
}

/// The voice-effects object, or `None` when the caller set nothing in it.
fn voice_modify(modify: &VoiceModify) -> Result<Option<Value>> {
    let mut value = Map::new();
    for (key, field) in [
        ("pitch", modify.pitch),
        ("intensity", modify.intensity),
        ("timbre", modify.timbre),
    ] {
        if let Some(field) = field {
            if !(-100..=100).contains(&field) {
                return Err(Error::invalid(format!("{key} is an integer in -100..=100"))
                    .at(format!("options.{}.voice_modify.{key}", SpeechOptions::ID)));
            }
            value.insert(key.to_owned(), json!(field));
        }
    }
    if let Some(effect) = modify.sound_effects {
        value.insert("sound_effects".to_owned(), json!(effect.as_str()));
    }
    Ok((!value.is_empty()).then_some(Value::Object(value)))
}

/// A finite float in a closed range.
fn finite(value: f32, low: f32, high: f32, key: &str) -> Result<()> {
    if !value.is_finite() || !(low..=high).contains(&value) {
        return Err(
            Error::invalid(format!("{key} must be finite in {low}..={high}"))
                .at(format!("options.{}.voice_setting.{key}", SpeechOptions::ID)),
        );
    }
    Ok(())
}

/// A finite `f32` as the shortest JSON number it can be written as.
fn float(value: f32) -> Value {
    match value.to_string().parse::<serde_json::Number>() {
        Ok(number) => Value::Number(number),
        Err(_) => json!(value),
    }
}

/// The one user turn's text, checked before the body is built.
fn text_of(request: &ModelRequest) -> Result<String> {
    if request.instructions.is_some() {
        return Err(
            Error::invalid("a speech operation has no instructions field").at("instructions"),
        );
    }
    if !request.tools.is_empty() {
        return Err(Error::invalid("a speech operation offers no tools").at("tools"));
    }
    if request.max_output_tokens.is_some() {
        return Err(
            Error::invalid("a speech operation has no token ceiling").at("max_output_tokens")
        );
    }
    if request.messages.len() != 1 {
        return Err(Error::invalid(
            "a speech operation takes exactly one user message, with no history",
        )
        .at("messages"));
    }
    let message = &request.messages[0];
    if message.role != Role::User {
        return Err(Error::invalid("a speech operation takes one user message").at("messages[0]"));
    }
    if message.content.0.len() != 1 {
        return Err(
            Error::invalid("a speech operation takes exactly one text part and no media")
                .at("messages[0].content"),
        );
    }
    match &message.content.0[0] {
        Part::Text { text, .. } if !text.trim().is_empty() => Ok(text.clone()),
        Part::Text { .. } => Err(Error::invalid("speech text cannot be empty or whitespace")
            .at("messages[0].content[0]")),
        other => Err(Error::unsupported(format!(
            "a speech operation takes text, not a {:?} part",
            other.kind()
        ))
        .at("messages[0].content[0]")),
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;
    use crate::ErrorKind;
    use crate::inference::driver::Auth;
    use crate::message::{Content, MediaSource};

    fn model() -> ModelRef {
        ModelRef::new("minimax/speech-2.8-hd").unwrap()
    }

    fn config() -> Config {
        Config::new(Auth::Bearer("k".to_owned()), Default::default())
    }

    fn request(text: &str, options: SpeechOptions) -> ModelRequest {
        let mut request = ModelRequest {
            messages: std::sync::Arc::from([crate::message::Message::user(text)]),
            ..ModelRequest::default()
        };
        request.options.insert(options);
        request
    }

    fn full() -> SpeechOptions {
        SpeechOptions {
            voice_setting: VoiceSetting {
                voice_id: "English_Graceful_Lady".to_owned(),
                speed: Some(0.9),
                vol: Some(1.5),
                pitch: Some(2),
                emotion: Some(super::super::options::Emotion::Calm),
            },
            audio_setting: Some(AudioSetting {
                sample_rate: Some(32_000),
                bitrate: Some(128_000),
                format: Some(AudioFormat::Mp3),
                channel: Some(1),
            }),
            pronunciation_dict: Some(super::super::options::PronunciationDict::new([
                "omg/oh my god",
            ])),
            language_boost: Some(super::super::options::LanguageBoost::auto()),
            voice_modify: Some(VoiceModify {
                pitch: Some(10),
                intensity: Some(-5),
                timbre: Some(20),
                sound_effects: Some(super::super::options::SoundEffect::Robotic),
            }),
            subtitle_enable: Some(true),
            subtitle_type: Some(super::super::options::SubtitleType::Sentence),
            output_format: Some(SpeechOutputFormat::Url),
            additional_parameters: std::collections::BTreeMap::from([(
                "stream_options".to_owned(),
                json!({"exclude_aggregated_audio": true}),
            )]),
        }
    }

    fn body(prepared: &PreparedSpeech) -> Value {
        serde_json::from_slice(&prepared.prepared.body).unwrap()
    }

    #[test]
    fn a_whole_request_posts_the_typed_groups_without_a_stream_flag() {
        let prepared = build(&model(), &request("say this", full()), &config(), false).unwrap();
        assert_eq!(prepared.prepared.resource, Resource::Speech);
        let body = body(&prepared);
        assert_eq!(body["model"], "speech-2.8-hd");
        assert_eq!(body["text"], "say this");
        assert!(body.get("stream").is_none());
        assert_eq!(body["voice_setting"]["voice_id"], "English_Graceful_Lady");
        assert_eq!(body["voice_setting"]["speed"], 0.9);
        assert_eq!(body["voice_setting"]["vol"], 1.5);
        assert_eq!(body["voice_setting"]["pitch"], 2);
        assert_eq!(body["voice_setting"]["emotion"], "calm");
        assert_eq!(body["audio_setting"]["sample_rate"], 32_000);
        assert_eq!(body["audio_setting"]["bitrate"], 128_000);
        assert_eq!(body["audio_setting"]["format"], "mp3");
        assert_eq!(body["audio_setting"]["channel"], 1);
        assert_eq!(body["pronunciation_dict"]["tone"][0], "omg/oh my god");
        assert_eq!(body["language_boost"], "auto");
        assert_eq!(body["voice_modify"]["pitch"], 10);
        assert_eq!(body["voice_modify"]["sound_effects"], "robotic");
        assert_eq!(body["subtitle_enable"], true);
        assert_eq!(body["subtitle_type"], "sentence");
        assert_eq!(body["output_format"], "url");
        assert_eq!(body["stream_options"]["exclude_aggregated_audio"], true);
        assert_eq!(prepared.output_format, SpeechOutputFormat::Url);
        assert_eq!(prepared.format.as_deref(), Some("mp3"));
    }

    #[test]
    fn a_stream_always_asks_for_hex_and_sets_the_stream_flag() {
        let mut options = SpeechOptions::new("voice");
        options.subtitle_enable = Some(true);
        options.subtitle_type = Some(super::super::options::SubtitleType::WordStreaming);
        let prepared = build(&model(), &request("say this", options), &config(), true).unwrap();
        let body = body(&prepared);
        assert_eq!(body["stream"], true);
        assert_eq!(body["output_format"], "hex");
        assert_eq!(body["subtitle_type"], "word_streaming");
    }

    #[test]
    fn a_stream_cannot_ask_for_a_url_and_a_whole_call_cannot_use_word_streaming() {
        let mut url = SpeechOptions::new("voice");
        url.output_format = Some(SpeechOutputFormat::Url);
        let error = build(&model(), &request("say this", url), &config(), true).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.field.as_deref().unwrap().ends_with("output_format"));

        let mut streaming = SpeechOptions::new("voice");
        streaming.subtitle_enable = Some(true);
        streaming.subtitle_type = Some(super::super::options::SubtitleType::WordStreaming);
        let error = build(&model(), &request("say this", streaming), &config(), false).unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("subtitle_type"));
    }

    #[test]
    fn a_subtitle_type_without_subtitles_is_refused() {
        let mut options = SpeechOptions::new("voice");
        options.subtitle_type = Some(super::super::options::SubtitleType::Sentence);
        let error = build(&model(), &request("say this", options), &config(), false).unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("subtitle_type"));

        let mut disabled = SpeechOptions::new("voice");
        disabled.subtitle_enable = Some(false);
        disabled.subtitle_type = Some(super::super::options::SubtitleType::Word);
        let error = build(&model(), &request("say this", disabled), &config(), false).unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("subtitle_type"));
    }

    #[test]
    fn text_empty_voice_history_media_and_length_are_checked() {
        let empty = build(
            &model(),
            &request("   ", SpeechOptions::new("voice")),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(empty.kind, ErrorKind::Invalid);

        let voice = build(
            &model(),
            &request("say this", SpeechOptions::new(" ")),
            &config(),
            false,
        )
        .unwrap_err();
        assert!(voice.field.as_deref().unwrap().ends_with("voice_id"));

        let long = "a".repeat(TEXT_LIMIT);
        let error = build(
            &model(),
            &request(&long, SpeechOptions::new("voice")),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));

        let mut history = request("say this", SpeechOptions::new("voice"));
        history.messages = std::sync::Arc::from([
            crate::message::Message::user("earlier"),
            crate::message::Message::user("say this"),
        ]);
        assert_eq!(
            build(&model(), &history, &config(), false)
                .unwrap_err()
                .field
                .as_deref(),
            Some("messages")
        );

        let mut tools = request("say this", SpeechOptions::new("voice"));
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

        let mut media = request("say this", SpeechOptions::new("voice"));
        media.messages = std::sync::Arc::from([crate::message::Message {
            role: Role::User,
            content: Content::new([Part::Audio {
                source: MediaSource::Url {
                    media_type: "audio/mpeg".to_owned(),
                    url: "https://example.com/a.mp3".to_owned(),
                },
                format: None,
                duration_millis: None,
                subtitles: None,
            }]),
            metadata: None,
        }]);
        assert_eq!(
            build(&model(), &media, &config(), false).unwrap_err().kind,
            ErrorKind::Unsupported
        );
    }

    #[test]
    fn voice_audio_and_modification_ranges_are_checked() {
        for mutate in [
            |options: &mut SpeechOptions| options.voice_setting.speed = Some(2.5),
            |options: &mut SpeechOptions| options.voice_setting.vol = Some(0.0),
            |options: &mut SpeechOptions| options.voice_setting.pitch = Some(13),
            |options: &mut SpeechOptions| {
                options.audio_setting = Some(AudioSetting {
                    sample_rate: Some(11_000),
                    ..AudioSetting::default()
                });
            },
            |options: &mut SpeechOptions| {
                options.audio_setting = Some(AudioSetting {
                    sample_rate: Some(9_000),
                    ..AudioSetting::default()
                });
            },
            |options: &mut SpeechOptions| {
                options.audio_setting = Some(AudioSetting {
                    bitrate: Some(48_000),
                    ..AudioSetting::default()
                });
            },
            |options: &mut SpeechOptions| {
                options.audio_setting = Some(AudioSetting {
                    bitrate: Some(128_000),
                    format: Some(AudioFormat::Wav),
                    ..AudioSetting::default()
                });
            },
            |options: &mut SpeechOptions| {
                options.audio_setting = Some(AudioSetting {
                    channel: Some(3),
                    ..AudioSetting::default()
                });
            },
            |options: &mut SpeechOptions| {
                options.voice_modify = Some(VoiceModify {
                    pitch: Some(101),
                    ..VoiceModify::default()
                });
            },
        ] {
            let mut options = SpeechOptions::new("voice");
            mutate(&mut options);
            let error =
                build(&model(), &request("say this", options), &config(), false).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid);
        }
    }

    #[test]
    fn an_extension_collision_is_refused_and_an_unowned_extension_is_sent() {
        let mut options = SpeechOptions::new("voice");
        options
            .additional_parameters
            .insert("voice_setting".to_owned(), json!({}));
        let error = build(&model(), &request("say this", options), &config(), false).unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("options.minimax/speech.additional_parameters.voice_setting")
        );

        let mut options = SpeechOptions::new("voice");
        options
            .additional_parameters
            .insert("timbre_weights".to_owned(), json!([]));
        let prepared = build(&model(), &request("say this", options), &config(), false).unwrap();
        assert_eq!(body(&prepared)["timbre_weights"], json!([]));
    }

    #[test]
    fn a_missing_options_value_is_refused_by_the_options_field() {
        let mut request = request("say this", SpeechOptions::new("voice"));
        let options = crate::inference::Options::new();
        request.options = options;
        let error = build(&model(), &request, &config(), false).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("options"));
    }

    #[test]
    fn a_model_from_another_vendor_is_refused() {
        let wrong = ModelRef::new("openai/speech-2.8-hd").unwrap();
        let error = build(
            &wrong,
            &request("say this", SpeechOptions::new("voice")),
            &config(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("model"));
    }
}
