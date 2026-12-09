//! The two text-to-speech dialects, typed apart.
//!
//! Qwen-TTS and Qwen-Audio-TTS share a door but not a field set: one is a conversation model with a
//! voice, the other is a speech synthesiser with format, prosody and SSML controls. Mixing their
//! fields would send a knob one host silently ignores.

use std::collections::BTreeMap;

use crate::inference::ProviderOptions;

/// What to send with the native text-to-speech operation.
#[derive(Debug, Clone, PartialEq)]
pub enum SpeechOptions {
    /// Qwen-TTS, over the conversation resource.
    QwenTts(QwenTtsOptions),
    /// Qwen-Audio-TTS, over the SpeechSynthesizer resource.
    AudioTts(AudioTtsOptions),
}

impl SpeechOptions {
    /// Qwen-TTS with a required voice.
    #[must_use]
    pub fn qwen_tts(voice: impl Into<String>) -> Self {
        Self::QwenTts(QwenTtsOptions::new(voice))
    }

    /// Qwen-Audio-TTS with a required voice.
    #[must_use]
    pub fn audio_tts(voice: impl Into<String>) -> Self {
        Self::AudioTts(AudioTtsOptions::new(voice))
    }

    /// The voice, which no constructor may leave to the host.
    pub(crate) fn voice(&self) -> &str {
        match self {
            Self::QwenTts(options) => &options.voice,
            Self::AudioTts(options) => &options.voice,
        }
    }
}

impl ProviderOptions for SpeechOptions {
    const ID: &'static str = "dashscope/speech";
}

/// The Qwen-TTS dialect.
#[derive(Debug, Clone, PartialEq)]
pub struct QwenTtsOptions {
    /// The voice to speak with.
    pub voice: String,
    /// The language type, when the host should be told one.
    pub language_type: Option<String>,
}

impl QwenTtsOptions {
    /// A Qwen-TTS configuration with its required voice.
    #[must_use]
    pub fn new(voice: impl Into<String>) -> Self {
        Self {
            voice: voice.into(),
            language_type: None,
        }
    }
}

/// The Qwen-Audio-TTS dialect.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioTtsOptions {
    /// The voice to speak with.
    pub voice: String,
    /// The container the clip travels in.
    pub format: Option<AudioFormat>,
    /// Samples per second: 8000, 12000, 16000, 22050, 24000, 44100 or 48000.
    ///
    /// Opus supports 8000, 12000, 16000, 24000 and 48000; it does not support 22050 or 44100.
    pub sample_rate: Option<u32>,
    /// Bit rate in kilobits per second, `6..=510`, for [`AudioFormat::Opus`] only.
    pub bit_rate: Option<u32>,
    /// Output volume, `0..=100`.
    pub volume: Option<u32>,
    /// Speaking rate, `0.5..=2.0`.
    pub rate: Option<f32>,
    /// Pitch adjustment, `0.5..=2.0`.
    pub pitch: Option<f32>,
    /// Whether the text is SSML markup.
    pub enable_ssml: Option<bool>,
    /// An instruction telling the voice how to read the text.
    pub instruction: Option<String>,
    /// Languages the text may contain.
    pub language_hints: Vec<String>,
    /// Pronunciation and replacement hot fixes.
    pub hot_fix: Option<HotFix>,
    /// Whether markdown is filtered before synthesis.
    pub enable_markdown_filter: Option<bool>,
    /// Whether the answer reports word timestamps.
    pub word_timestamp_enabled: Option<bool>,
    /// A seed for reproducible synthesis, where the host honours one.
    pub seed: Option<u64>,
    /// Parameters this driver has no typed field for, sent verbatim in `input`.
    pub additional_parameters: BTreeMap<String, serde_json::Value>,
}

impl AudioTtsOptions {
    /// A Qwen-Audio-TTS configuration with its required voice.
    #[must_use]
    pub fn new(voice: impl Into<String>) -> Self {
        Self {
            voice: voice.into(),
            format: None,
            sample_rate: None,
            bit_rate: None,
            volume: None,
            rate: None,
            pitch: None,
            enable_ssml: None,
            instruction: None,
            language_hints: Vec::new(),
            hot_fix: None,
            enable_markdown_filter: None,
            word_timestamp_enabled: None,
            seed: None,
            additional_parameters: BTreeMap::new(),
        }
    }
}

/// Pronunciation and replacement hot fixes.
///
/// The wire spells each map as an array of single-entry objects; the typed form keeps the mappings
/// as maps because a duplicate source would be one instruction written twice.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HotFix {
    /// How a written form is pronounced.
    pub pronunciation: BTreeMap<String, String>,
    /// A direct text replacement.
    pub replace: BTreeMap<String, String>,
}

/// The container a synthesized clip travels in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    /// MPEG audio.
    Mp3,
    /// WAV.
    Wav,
    /// Raw PCM.
    Pcm,
    /// Ogg Opus.
    Opus,
}

impl AudioFormat {
    /// The word the wire carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mp3 => "mp3",
            Self::Wav => "wav",
            Self::Pcm => "pcm",
            Self::Opus => "opus",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::ProviderOptions;

    #[test]
    fn the_speech_option_has_one_id_and_two_dialects() {
        assert_eq!(SpeechOptions::ID, "dashscope/speech");
        assert_eq!(SpeechOptions::qwen_tts("Cherry").voice(), "Cherry");
        assert_eq!(SpeechOptions::audio_tts("Ethan").voice(), "Ethan");
        assert!(matches!(
            SpeechOptions::qwen_tts("Cherry"),
            SpeechOptions::QwenTts(_)
        ));
        assert!(matches!(
            SpeechOptions::audio_tts("Ethan"),
            SpeechOptions::AudioTts(_)
        ));
    }

    #[test]
    fn the_audio_format_words_are_explicit() {
        assert_eq!(AudioFormat::Mp3.as_str(), "mp3");
        assert_eq!(AudioFormat::Wav.as_str(), "wav");
        assert_eq!(AudioFormat::Pcm.as_str(), "pcm");
        assert_eq!(AudioFormat::Opus.as_str(), "opus");
    }
}
