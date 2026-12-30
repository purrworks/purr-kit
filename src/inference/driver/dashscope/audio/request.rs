//! A [`ModelRequest`] and a [`Config`], turned into one speech-synthesis body.
//!
//! Both dialects take exactly one user turn with exactly one text part, and both put every speech
//! field inside `input`. Qwen-TTS carries only a text, voice and language type; Qwen-Audio-TTS adds
//! its own format, prosody and hot-fix fields. A field from one dialect never travels in the other.

use serde_json::{Map, Value, json};

use super::options::{AudioFormat, AudioTtsOptions, HotFix, QwenTtsOptions, SpeechOptions};
use crate::error::{Error, Result};
use crate::inference::driver::dashscope::config::{Config, Resource};
use crate::inference::driver::dashscope::request::Prepared;
use crate::inference::{ModelRef, ModelRequest, ProviderOptions};
use crate::message::{Part, Role};

/// The most text Qwen-TTS accepts in one call.
const QWEN_TTS_CHARACTER_LIMIT: usize = 600;

/// The sample rates Qwen-Audio-TTS documents.
const SAMPLE_RATES: [u32; 7] = [8_000, 12_000, 16_000, 22_050, 24_000, 44_100, 48_000];

/// The sample rates Qwen-Audio-TTS documents for Opus.
const OPUS_SAMPLE_RATES: [u32; 5] = [8_000, 12_000, 16_000, 24_000, 48_000];

/// The input fields Qwen-Audio-TTS owns.
const AUDIO_INPUT_FIELDS: &[&str] = &[
    "text",
    "voice",
    "format",
    "sample_rate",
    "bit_rate",
    "volume",
    "rate",
    "pitch",
    "enable_ssml",
    "word_timestamp_enabled",
    "seed",
    "language_hints",
    "instruction",
    "hot_fix",
    "enable_markdown_filter",
];

/// One speech request, with the facts its stream assembler needs.
#[derive(Debug)]
pub(crate) struct PreparedSpeech {
    /// What the transport sends.
    pub(crate) prepared: Prepared,
    /// The requested container, when the caller named one.
    pub(crate) format: Option<AudioFormat>,
    /// Whether word timestamps were requested.
    pub(crate) word_timestamps: bool,
}

/// Build one speech request.
pub(crate) fn build(
    model: &ModelRef,
    request: &ModelRequest,
    config: &Config,
) -> Result<PreparedSpeech> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    let text = text_of(request)?;
    let options = request
        .options
        .get::<SpeechOptions>()
        .cloned()
        .ok_or_else(|| Error::invalid("a speech call needs its own options").at("options"))?;
    if options.voice().is_empty() {
        return Err(Error::invalid("a speech voice cannot be empty")
            .at(format!("options.{}.voice", SpeechOptions::ID)));
    }
    match options {
        SpeechOptions::QwenTts(options) => qwen(model.clone(), text, options),
        SpeechOptions::AudioTts(options) => audio(model.clone(), text, options),
    }
}

/// The Qwen-TTS body: `{model, input: {text, voice, language_type}}`.
fn qwen(model: ModelRef, text: String, options: QwenTtsOptions) -> Result<PreparedSpeech> {
    let characters = text.chars().count();
    if characters > QWEN_TTS_CHARACTER_LIMIT {
        return Err(Error::invalid(format!(
            "Qwen-TTS accepts at most {QWEN_TTS_CHARACTER_LIMIT} characters, and this text has \
             {characters}"
        ))
        .at("messages[0].content[0]"));
    }
    let mut input = Map::new();
    input.insert("text".to_owned(), json!(text));
    input.insert("voice".to_owned(), json!(options.voice));
    if let Some(language) = options.language_type {
        input.insert("language_type".to_owned(), json!(language));
    }
    Ok(PreparedSpeech {
        prepared: Prepared {
            resource: Resource::Generation,
            body: json!({"model": model.name(), "input": Value::Object(input)}),
            model,
            warnings: Vec::new(),
        },
        format: None,
        word_timestamps: false,
    })
}

/// The Qwen-Audio-TTS body: every speech field is inside `input`.
fn audio(model: ModelRef, text: String, options: AudioTtsOptions) -> Result<PreparedSpeech> {
    let mut input = Map::new();
    input.insert("text".to_owned(), json!(text));
    input.insert("voice".to_owned(), json!(options.voice));
    if let Some(format) = options.format {
        input.insert("format".to_owned(), json!(format.as_str()));
    }
    if options.format == Some(AudioFormat::Opus) && options.sample_rate.is_none() {
        return Err(Error::invalid(format!(
            "Opus requires one of the sample rates {OPUS_SAMPLE_RATES:?}"
        ))
        .at(format!("options.{}.sample_rate", SpeechOptions::ID)));
    }
    if let Some(rate) = options.sample_rate {
        if !SAMPLE_RATES.contains(&rate) {
            return Err(Error::invalid(format!(
                "sample_rate must be one of {SAMPLE_RATES:?}, got {rate}"
            ))
            .at(format!("options.{}.sample_rate", SpeechOptions::ID)));
        }
        if options.format == Some(AudioFormat::Opus) && !OPUS_SAMPLE_RATES.contains(&rate) {
            return Err(Error::invalid(format!(
                "Opus sample_rate must be one of {OPUS_SAMPLE_RATES:?}, got {rate}"
            ))
            .at(format!("options.{}.sample_rate", SpeechOptions::ID)));
        }
        input.insert("sample_rate".to_owned(), json!(rate));
    }
    if let Some(rate) = options.bit_rate {
        if options.format != Some(AudioFormat::Opus) {
            return Err(
                Error::invalid("bit_rate is meaningful only for the Opus format")
                    .at(format!("options.{}.bit_rate", SpeechOptions::ID)),
            );
        }
        if !(6..=510).contains(&rate) {
            return Err(
                Error::invalid("bit_rate is in kilobits per second, 6..=510")
                    .at(format!("options.{}.bit_rate", SpeechOptions::ID)),
            );
        }
        input.insert("bit_rate".to_owned(), json!(rate));
    }
    if let Some(volume) = options.volume {
        if volume > 100 {
            return Err(Error::invalid("volume is an integer in 0..=100")
                .at(format!("options.{}.volume", SpeechOptions::ID)));
        }
        input.insert("volume".to_owned(), json!(volume));
    }
    for (key, value) in [("rate", options.rate), ("pitch", options.pitch)] {
        if let Some(value) = value {
            if !value.is_finite() || !(0.5..=2.0).contains(&value) {
                return Err(Error::invalid(format!("{key} must be finite in 0.5..=2.0"))
                    .at(format!("options.{}.{key}", SpeechOptions::ID)));
            }
            input.insert(key.to_owned(), float(value));
        }
    }
    if let Some(ssml) = options.enable_ssml {
        input.insert("enable_ssml".to_owned(), json!(ssml));
    }
    if let Some(instruction) = options.instruction {
        input.insert("instruction".to_owned(), json!(instruction));
    }
    if !options.language_hints.is_empty() {
        input.insert("language_hints".to_owned(), json!(options.language_hints));
    }
    if let Some(hot_fix) = &options.hot_fix {
        input.insert("hot_fix".to_owned(), hot_fix_value(hot_fix)?);
    }
    if let Some(filter) = options.enable_markdown_filter {
        input.insert("enable_markdown_filter".to_owned(), json!(filter));
    }
    if let Some(timestamps) = options.word_timestamp_enabled {
        input.insert("word_timestamp_enabled".to_owned(), json!(timestamps));
    }
    if let Some(seed) = options.seed {
        input.insert("seed".to_owned(), json!(seed));
    }
    for (key, value) in &options.additional_parameters {
        if AUDIO_INPUT_FIELDS.contains(&key.as_str()) {
            return Err(Error::invalid(format!(
                "{key:?} is a field this driver owns, and an extension may not replace it"
            ))
            .at(format!(
                "options.{}.additional_parameters.{key}",
                SpeechOptions::ID
            )));
        }
        input.insert(key.clone(), value.clone());
    }
    Ok(PreparedSpeech {
        prepared: Prepared {
            resource: Resource::SpeechSynthesizer,
            body: json!({"model": model.name(), "input": Value::Object(input)}),
            model,
            warnings: Vec::new(),
        },
        format: options.format,
        word_timestamps: options.word_timestamp_enabled == Some(true),
    })
}

/// The hot-fix object, with each mapping as an array of single-entry objects.
fn hot_fix_value(hot_fix: &HotFix) -> Result<Value> {
    let pronunciation: Vec<Value> = hot_fix
        .pronunciation
        .iter()
        .map(|(from, to)| json!({from: to}))
        .collect();
    let replace: Vec<Value> = hot_fix
        .replace
        .iter()
        .map(|(from, to)| json!({from: to}))
        .collect();
    Ok(json!({"pronunciation": pronunciation, "replace": replace}))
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
        Part::Text { text, .. } if !text.is_empty() => Ok(text.clone()),
        Part::Text { .. } => {
            Err(Error::invalid("speech text cannot be empty").at("messages[0].content[0]"))
        }
        other => Err(Error::unsupported(format!(
            "a speech operation takes text, not a {:?} part",
            other.kind()
        ))
        .at("messages[0].content[0]")),
    }
}

/// A finite `f32` as the shortest JSON number it can be written as.
fn float(value: f32) -> Value {
    match value.to_string().parse::<serde_json::Number>() {
        Ok(number) => Value::Number(number),
        Err(_) => json!(value),
    }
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
    use crate::message::Content;

    fn model() -> ModelRef {
        ModelRef::new("dashscope/qwen-tts").unwrap()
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

    #[test]
    fn qwen_tts_puts_text_voice_and_language_inside_input() {
        let mut options = QwenTtsOptions::new("Cherry");
        options.language_type = Some("Chinese".to_owned());
        let prepared = build(
            &model(),
            &request("say this", SpeechOptions::QwenTts(options)),
            &config(),
        )
        .unwrap();
        assert_eq!(prepared.prepared.resource, Resource::Generation);
        assert_eq!(prepared.prepared.body["input"]["text"], "say this");
        assert_eq!(prepared.prepared.body["input"]["voice"], "Cherry");
        assert_eq!(prepared.prepared.body["input"]["language_type"], "Chinese");
        assert!(prepared.prepared.body["input"]["messages"].is_null());
        assert!(prepared.prepared.body.get("parameters").is_none());
    }

    #[test]
    fn audio_tts_puts_every_speech_field_inside_input() {
        let options = AudioTtsOptions {
            format: Some(AudioFormat::Opus),
            sample_rate: Some(48_000),
            bit_rate: Some(128),
            volume: Some(80),
            rate: Some(0.9),
            pitch: Some(1.1),
            enable_ssml: Some(false),
            instruction: Some("whisper".to_owned()),
            language_hints: vec!["en".to_owned()],
            hot_fix: Some(HotFix {
                pronunciation: std::collections::BTreeMap::from([(
                    "purr".to_owned(),
                    "purr kit".to_owned(),
                )]),
                replace: std::collections::BTreeMap::from([(
                    "kit".to_owned(),
                    "toolkit".to_owned(),
                )]),
            }),
            enable_markdown_filter: Some(true),
            word_timestamp_enabled: Some(true),
            seed: Some(3),
            ..AudioTtsOptions::new("Ethan")
        };
        let prepared = build(
            &model(),
            &request("<speak>say this</speak>", SpeechOptions::AudioTts(options)),
            &config(),
        )
        .unwrap();
        assert_eq!(prepared.prepared.resource, Resource::SpeechSynthesizer);
        let input = &prepared.prepared.body["input"];
        assert_eq!(input["text"], "<speak>say this</speak>");
        assert_eq!(input["voice"], "Ethan");
        assert_eq!(input["format"], "opus");
        assert_eq!(input["sample_rate"], 48_000);
        assert_eq!(input["bit_rate"], 128);
        assert_eq!(input["volume"], 80);
        assert_eq!(input["rate"], 0.9);
        assert_eq!(input["pitch"], 1.1);
        assert_eq!(input["enable_ssml"], false);
        assert_eq!(input["instruction"], "whisper");
        assert_eq!(input["language_hints"][0], "en");
        assert_eq!(input["hot_fix"]["pronunciation"][0]["purr"], "purr kit");
        assert_eq!(input["hot_fix"]["replace"][0]["kit"], "toolkit");
        assert_eq!(input["enable_markdown_filter"], true);
        assert_eq!(input["word_timestamp_enabled"], true);
        assert_eq!(input["seed"], 3);
        assert!(prepared.prepared.body.get("parameters").is_none());
        assert!(prepared.word_timestamps);
    }

    #[test]
    fn qwen_tts_refuses_text_over_its_character_limit() {
        let text = "a".repeat(601);
        let error = build(
            &model(),
            &request(&text, SpeechOptions::qwen_tts("Cherry")),
            &config(),
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("messages[0].content[0]"));
    }

    #[test]
    fn an_empty_voice_and_a_non_text_turn_are_refused() {
        let error = build(
            &model(),
            &request("speak", SpeechOptions::qwen_tts("")),
            &config(),
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.field.as_deref().unwrap().ends_with("voice"));

        let mut request = request("speak", SpeechOptions::qwen_tts("Cherry"));
        request.messages = std::sync::Arc::from([crate::message::Message {
            role: Role::User,
            content: Content::new([Part::Audio {
                source: crate::message::MediaSource::Url {
                    media_type: "audio/mpeg".to_owned(),
                    url: "https://example.com/a.mp3".to_owned(),
                },
                format: None,
                duration_millis: None,
                subtitles: None,
            }]),
            metadata: None,
        }]);
        let error = build(&model(), &request, &config()).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
    }

    #[test]
    fn history_tools_and_instructions_are_refused() {
        let mut history = request("speak", SpeechOptions::qwen_tts("Cherry"));
        history.messages = std::sync::Arc::from([
            crate::message::Message::user("earlier"),
            crate::message::Message::user("speak"),
        ]);
        assert_eq!(
            build(&model(), &history, &config())
                .unwrap_err()
                .field
                .as_deref(),
            Some("messages")
        );

        let mut tools = request("speak", SpeechOptions::qwen_tts("Cherry"));
        tools.tools = std::sync::Arc::from([crate::message::ToolDefinition {
            name: crate::message::ToolName::new("read").unwrap(),
            description: "read".to_owned(),
            input_schema: json!({"type": "object"}),
        }]);
        assert_eq!(
            build(&model(), &tools, &config())
                .unwrap_err()
                .field
                .as_deref(),
            Some("tools")
        );

        let mut instructions = request("speak", SpeechOptions::qwen_tts("Cherry"));
        instructions.instructions = Some(std::sync::Arc::new(Content::text("be terse")));
        assert_eq!(
            build(&model(), &instructions, &config())
                .unwrap_err()
                .field
                .as_deref(),
            Some("instructions")
        );
    }

    #[test]
    fn audio_tts_ranges_and_opus_are_checked() {
        let mut options = AudioTtsOptions::new("Ethan");
        options.sample_rate = Some(11_000);
        let error = build(
            &model(),
            &request("speak", SpeechOptions::AudioTts(options)),
            &config(),
        )
        .unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("sample_rate"));

        let mut options = AudioTtsOptions::new("Ethan");
        options.format = Some(AudioFormat::Opus);
        options.sample_rate = Some(22_050);
        let error = build(
            &model(),
            &request("speak", SpeechOptions::AudioTts(options)),
            &config(),
        )
        .unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("sample_rate"));

        let mut options = AudioTtsOptions::new("Ethan");
        options.format = Some(AudioFormat::Opus);
        options.sample_rate = Some(48_000);
        options.bit_rate = Some(5);
        let error = build(
            &model(),
            &request("speak", SpeechOptions::AudioTts(options)),
            &config(),
        )
        .unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("bit_rate"));

        let mut options = AudioTtsOptions::new("Ethan");
        options.volume = Some(101);
        let error = build(
            &model(),
            &request("speak", SpeechOptions::AudioTts(options)),
            &config(),
        )
        .unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("volume"));

        let mut options = AudioTtsOptions::new("Ethan");
        options.rate = Some(0.4);
        let error = build(
            &model(),
            &request("speak", SpeechOptions::AudioTts(options)),
            &config(),
        )
        .unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("rate"));

        let mut options = AudioTtsOptions::new("Ethan");
        options.pitch = Some(2.1);
        let error = build(
            &model(),
            &request("speak", SpeechOptions::AudioTts(options)),
            &config(),
        )
        .unwrap_err();
        assert!(error.field.as_deref().unwrap().ends_with("pitch"));
    }

    #[test]
    fn opus_accepts_its_documented_sample_rates_only() {
        for rate in [8_000, 12_000, 16_000, 24_000, 48_000] {
            let mut options = AudioTtsOptions::new("Ethan");
            options.format = Some(AudioFormat::Opus);
            options.sample_rate = Some(rate);
            let prepared = build(
                &model(),
                &request("speak", SpeechOptions::AudioTts(options)),
                &config(),
            )
            .unwrap();
            assert_eq!(prepared.prepared.body["input"]["sample_rate"], rate);
        }
        for rate in [22_050, 44_100] {
            let mut options = AudioTtsOptions::new("Ethan");
            options.format = Some(AudioFormat::Opus);
            options.sample_rate = Some(rate);
            let error = build(
                &model(),
                &request("speak", SpeechOptions::AudioTts(options)),
                &config(),
            )
            .unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid);
            assert!(error.field.as_deref().unwrap().ends_with("sample_rate"));
        }
    }

    #[test]
    fn bit_rate_is_refused_for_every_non_opus_format() {
        for format in [
            Some(AudioFormat::Mp3),
            Some(AudioFormat::Wav),
            Some(AudioFormat::Pcm),
            None,
        ] {
            let mut options = AudioTtsOptions::new("Ethan");
            options.format = format;
            options.bit_rate = Some(128);
            let error = build(
                &model(),
                &request("speak", SpeechOptions::AudioTts(options)),
                &config(),
            )
            .unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid, "{format:?}");
            assert!(
                error.field.as_deref().unwrap().ends_with("bit_rate"),
                "{format:?}"
            );
        }
    }

    #[test]
    fn audio_tts_extension_collision_is_refused() {
        let mut options = AudioTtsOptions::new("Ethan");
        options
            .additional_parameters
            .insert("format".to_owned(), json!("mp3"));
        let error = build(
            &model(),
            &request("speak", SpeechOptions::AudioTts(options)),
            &config(),
        )
        .unwrap_err();
        assert_eq!(
            error.field.as_deref(),
            Some("options.dashscope/speech.additional_parameters.format")
        );
    }

    #[test]
    fn a_model_from_another_vendor_is_refused() {
        let wrong = ModelRef::new("openai/qwen-tts").unwrap();
        let error = build(
            &wrong,
            &request(
                "say this",
                SpeechOptions::QwenTts(QwenTtsOptions::new("Cherry")),
            ),
            &config(),
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("model"));
    }
}
