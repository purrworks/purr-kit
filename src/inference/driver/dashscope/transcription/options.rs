//! The short-audio transcription knobs, typed.

use std::collections::BTreeMap;

use crate::inference::ProviderOptions;

/// What to send with the synchronous short-audio transcription operation.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TranscriptionOptions {
    /// The spoken language, when the host should not detect it.
    pub language: Option<String>,
    /// Whether inverse text normalisation is applied.
    pub enable_itn: Option<bool>,
    /// Parameters this driver has no typed field for, sent inside `asr_options`.
    pub additional_parameters: BTreeMap<String, serde_json::Value>,
}

impl ProviderOptions for TranscriptionOptions {
    const ID: &'static str = "dashscope/transcription";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_transcription_option_has_its_own_id() {
        assert_eq!(TranscriptionOptions::ID, "dashscope/transcription");
        let options = TranscriptionOptions::default();
        assert!(options.language.is_none());
        assert_eq!(options.enable_itn, None);
    }
}
