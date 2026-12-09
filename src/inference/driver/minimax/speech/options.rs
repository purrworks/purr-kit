//! The T2A speech settings, typed in the groups the vendor publishes.
//!
//! A voice is required and has no default: choosing one is the caller's decision, and a driver that
//! picked a voice would be speaking in a voice the application never chose. The remaining settings
//! are optional, and an absent one is omitted from the body rather than written as a zero.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::inference::ProviderOptions;

/// What to send with a T2A speech call.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechOptions {
    /// The voice and its prosody.
    pub voice_setting: VoiceSetting,
    /// The container, sample rate, bit rate and channel count.
    pub audio_setting: Option<AudioSetting>,
    /// Pronunciation rules applied before synthesis.
    pub pronunciation_dict: Option<PronunciationDict>,
    /// A language or dialect to boost.
    pub language_boost: Option<LanguageBoost>,
    /// Voice effects applied to the synthesized audio.
    pub voice_modify: Option<VoiceModify>,
    /// Whether the answer carries subtitles.
    pub subtitle_enable: Option<bool>,
    /// The subtitle granularity.
    pub subtitle_type: Option<SubtitleType>,
    /// Whether the audio travels as a URL or as hex.
    pub output_format: Option<SpeechOutputFormat>,
    /// Parameters this driver has no typed field for, sent verbatim beside the typed ones.
    pub additional_parameters: BTreeMap<String, serde_json::Value>,
}

impl SpeechOptions {
    /// A speech call with its required voice.
    #[must_use]
    pub fn new(voice_id: impl Into<String>) -> Self {
        Self {
            voice_setting: VoiceSetting::new(voice_id),
            audio_setting: None,
            pronunciation_dict: None,
            language_boost: None,
            voice_modify: None,
            subtitle_enable: None,
            subtitle_type: None,
            output_format: None,
            additional_parameters: BTreeMap::new(),
        }
    }
}

impl ProviderOptions for SpeechOptions {
    const ID: &'static str = "minimax/speech";
}

/// The voice and the prosody it is spoken with.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceSetting {
    /// The voice's id. Required, and not chosen by this driver.
    pub voice_id: String,
    /// Speaking speed, `0.5..=2.0`; `1.0` is the vendor's default.
    pub speed: Option<f32>,
    /// Volume, `(0, 10]`; `1.0` is the vendor's default.
    pub vol: Option<f32>,
    /// Pitch adjustment, `-12..=12`; `0` is the original pitch.
    pub pitch: Option<i32>,
    /// A requested emotion; the vendor defaults to the one the text suggests.
    pub emotion: Option<Emotion>,
}

impl VoiceSetting {
    /// One voice with the vendor's prosody defaults.
    #[must_use]
    pub fn new(voice_id: impl Into<String>) -> Self {
        Self {
            voice_id: voice_id.into(),
            speed: None,
            vol: None,
            pitch: None,
            emotion: None,
        }
    }
}

/// The container and resolution of the synthesized audio.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AudioSetting {
    /// Samples per second: 8000, 16000, 22050, 24000, 32000 or 44100.
    pub sample_rate: Option<u32>,
    /// Bits per second: 32000, 64000, 128000 or 256000, for MP3 only.
    pub bitrate: Option<u32>,
    /// The container.
    pub format: Option<AudioFormat>,
    /// `1` for mono or `2` for stereo.
    pub channel: Option<u8>,
}

/// The container a synthesized clip travels in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    /// MPEG audio.
    Mp3,
    /// Raw PCM.
    Pcm,
    /// FLAC.
    Flac,
    /// WAV.
    Wav,
    /// Headerless G.711 mu-law, 8 kHz.
    PcmuRaw,
    /// G.711 mu-law wrapped in a WAV container, 8 kHz.
    PcmuWav,
    /// Ogg/Opus.
    Opus,
}

impl AudioFormat {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mp3 => "mp3",
            Self::Pcm => "pcm",
            Self::Flac => "flac",
            Self::Wav => "wav",
            Self::PcmuRaw => "pcmu_raw",
            Self::PcmuWav => "pcmu_wav",
            Self::Opus => "opus",
        }
    }
}

/// A requested emotion.
///
/// Which models accept which emotion is the vendor's table; this driver passes the word through
/// rather than keeping a model list that goes stale between releases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Emotion {
    /// Happy.
    Happy,
    /// Sad.
    Sad,
    /// Angry.
    Angry,
    /// Fearful.
    Fearful,
    /// Disgusted.
    Disgusted,
    /// Surprised.
    Surprised,
    /// Calm.
    Calm,
    /// Fluent.
    Fluent,
    /// A whisper.
    Whisper,
}

impl Emotion {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Happy => "happy",
            Self::Sad => "sad",
            Self::Angry => "angry",
            Self::Fearful => "fearful",
            Self::Disgusted => "disgusted",
            Self::Surprised => "surprised",
            Self::Calm => "calm",
            Self::Fluent => "fluent",
            Self::Whisper => "whisper",
        }
    }
}

/// A pronunciation rule, in the vendor's `original/replacement` form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PronunciationDict {
    /// The rules, applied together.
    pub tone: Vec<String>,
}

impl PronunciationDict {
    /// A dictionary from the rules the caller wrote.
    #[must_use]
    pub fn new<I, S>(tone: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            tone: tone.into_iter().map(Into::into).collect(),
        }
    }
}

/// A language or dialect whose recognition the vendor should boost.
///
/// A newtype rather than a free string: the vendor publishes a closed list, and an unlisted value is
/// refused where the caller writes it rather than ignored by the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageBoost(String);

/// The languages and dialects the vendor documents.
const LANGUAGES: &[&str] = &[
    "Chinese",
    "Chinese,Yue",
    "English",
    "Arabic",
    "Russian",
    "Spanish",
    "French",
    "Portuguese",
    "German",
    "Turkish",
    "Dutch",
    "Ukrainian",
    "Vietnamese",
    "Indonesian",
    "Japanese",
    "Italian",
    "Korean",
    "Thai",
    "Polish",
    "Romanian",
    "Greek",
    "Czech",
    "Finnish",
    "Hindi",
    "Bulgarian",
    "Danish",
    "Hebrew",
    "Malay",
    "Persian",
    "Slovak",
    "Swedish",
    "Croatian",
    "Filipino",
    "Hungarian",
    "Norwegian",
    "Slovenian",
    "Catalan",
    "Nynorsk",
    "Tamil",
    "Afrikaans",
    "auto",
];

impl LanguageBoost {
    /// One documented language, or `auto`.
    ///
    /// # Errors
    ///
    /// The value is not one the vendor publishes.
    pub fn new(value: impl Into<String>) -> Result<Self> {
        let value = value.into();
        if !LANGUAGES.contains(&value.as_str()) {
            return Err(Error::invalid(format!(
                "{value:?} is not a language the vendor documents"
            ))
            .at(format!("options.{}.language_boost", SpeechOptions::ID)));
        }
        Ok(Self(value))
    }

    /// The vendor's automatic detection.
    #[must_use]
    pub fn auto() -> Self {
        Self("auto".to_owned())
    }

    /// The word the wire carries.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A sound effect applied to the synthesized voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoundEffect {
    /// A spacious echo.
    SpaciousEcho,
    /// An auditorium echo.
    AuditoriumEcho,
    /// A lo-fi telephone.
    LofiTelephone,
    /// A robotic voice.
    Robotic,
}

impl SoundEffect {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SpaciousEcho => "spacious_echo",
            Self::AuditoriumEcho => "auditorium_echo",
            Self::LofiTelephone => "lofi_telephone",
            Self::Robotic => "robotic",
        }
    }
}

/// Voice effects applied to the synthesized audio.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VoiceModify {
    /// Deepen or brighten, `-100..=100`.
    pub pitch: Option<i32>,
    /// Stronger or softer, `-100..=100`.
    pub intensity: Option<i32>,
    /// Fuller or crisper, `-100..=100`.
    pub timbre: Option<i32>,
    /// One sound effect.
    pub sound_effects: Option<SoundEffect>,
}

/// The granularity of the subtitles the answer carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitleType {
    /// One timestamped entry per sentence.
    Sentence,
    /// One timestamped entry per word.
    Word,
    /// Word timestamps delivered cumulatively while the audio streams.
    WordStreaming,
}

impl SubtitleType {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sentence => "sentence",
            Self::Word => "word",
            Self::WordStreaming => "word_streaming",
        }
    }
}

/// Which form the synthesized audio takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechOutputFormat {
    /// A URL the caller can fetch before it expires.
    Url,
    /// Hex-encoded bytes.
    Hex,
}

impl SpeechOutputFormat {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Url => "url",
            Self::Hex => "hex",
        }
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[test]
    fn the_speech_option_has_its_own_id_and_a_required_voice() {
        assert_eq!(SpeechOptions::ID, "minimax/speech");
        let options = SpeechOptions::new("English_Graceful_Lady");
        assert_eq!(options.voice_setting.voice_id, "English_Graceful_Lady");
        assert!(options.audio_setting.is_none());
        assert!(options.additional_parameters.is_empty());
    }

    #[test]
    fn the_wire_words_are_explicit() {
        for (format, word) in [
            (AudioFormat::Mp3, "mp3"),
            (AudioFormat::Pcm, "pcm"),
            (AudioFormat::Flac, "flac"),
            (AudioFormat::Wav, "wav"),
            (AudioFormat::PcmuRaw, "pcmu_raw"),
            (AudioFormat::PcmuWav, "pcmu_wav"),
            (AudioFormat::Opus, "opus"),
        ] {
            assert_eq!(format.as_str(), word);
        }
        assert_eq!(Emotion::Whisper.as_str(), "whisper");
        assert_eq!(SoundEffect::LofiTelephone.as_str(), "lofi_telephone");
        assert_eq!(SubtitleType::WordStreaming.as_str(), "word_streaming");
        assert_eq!(SpeechOutputFormat::Hex.as_str(), "hex");
    }

    #[test]
    fn a_language_must_be_one_the_vendor_documents() {
        assert_eq!(
            LanguageBoost::new("Chinese,Yue").unwrap().as_str(),
            "Chinese,Yue"
        );
        assert_eq!(LanguageBoost::auto().as_str(), "auto");
        let error = LanguageBoost::new("Klingon").unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(
            error.field.as_deref(),
            Some("options.minimax/speech.language_boost")
        );
    }

    #[test]
    fn a_dictionary_keeps_the_rules_in_order() {
        let dictionary = PronunciationDict::new(["omg/oh my god", "read/(riːd)"]);
        assert_eq!(dictionary.tone.len(), 2);
        assert_eq!(dictionary.tone[1], "read/(riːd)");
    }
}
