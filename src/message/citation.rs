use serde::{Deserialize, Serialize};

/// A 0-based, half-open character range.
///
/// OpenAI Responses counts `url_citation` offsets in Unicode code points; indices from other
/// providers stay raw `u64` with no encoding conversion or slicing assumption.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TextRange {
    /// The inclusive start offset, 0-based.
    pub start: u64,
    /// The exclusive end offset.
    pub end: u64,
}

/// One source citation attached to a text part.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Citation {
    /// The range inside the answer text; `None` when the provider does not report one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span: Option<TextRange>,
    /// The quoted source text; `None` when the provider does not report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cited_text: Option<String>,
    /// The location inside the source, separate from the answer-side `span`.
    pub location: CitationLocation,
    /// The vendor tag for replay; `None` is vendor-neutral.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// Where a citation points inside its source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "at", rename_all = "snake_case")]
pub enum CitationLocation {
    /// A web URL source: OpenAI `url_citation` or Anthropic `web_search_result_location`.
    Url {
        /// The non-empty source URL.
        url: String,
        /// The optional title.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        /// Anthropic's opaque replay handle; `None` for OpenAI.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        encrypted_index: Option<String>,
    },
    /// A character range inside a document: Anthropic `char_location`.
    DocumentChars {
        /// The 0-based index of the document among all document blocks in the request.
        document_index: u64,
        /// The optional document title.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        document_title: Option<String>,
        /// The optional Files API file ID.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        file_id: Option<String>,
        /// The inclusive start offset, 0-based; kept raw with no encoding assumption.
        start_char_index: u64,
        /// The exclusive end offset; kept raw with no encoding assumption.
        end_char_index: u64,
    },
    /// A page range inside a document: Anthropic `page_location`.
    DocumentPages {
        /// The 0-based index of the document among all document blocks in the request.
        document_index: u64,
        /// The optional document title.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        document_title: Option<String>,
        /// The optional Files API file ID.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        file_id: Option<String>,
        /// The inclusive start page, 1-based.
        start_page_number: u64,
        /// The exclusive end page.
        end_page_number: u64,
    },
    /// An unrecognized provider citation object, or one whose `type` is missing or not a string,
    /// preserved whole.
    Unknown {
        /// The wire `type` string when present and a string, `None` otherwise.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        wire_type: Option<String>,
        /// The whole original citation object.
        raw: serde_json::Value,
    },
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[test]
    fn a_text_range_round_trips_and_keeps_an_empty_range() {
        let empty = TextRange { start: 0, end: 0 };
        let json = serde_json::to_string(&empty).unwrap();
        assert_eq!(json, r#"{"start":0,"end":0}"#);
        assert_eq!(serde_json::from_str::<TextRange>(&json).unwrap(), empty);

        let range = TextRange { start: 3, end: 11 };
        let json = serde_json::to_string(&range).unwrap();
        assert_eq!(serde_json::from_str::<TextRange>(&json).unwrap(), range);
    }

    #[test]
    fn a_text_range_requires_both_bounds() {
        assert!(serde_json::from_str::<TextRange>(r#"{"start":1}"#).is_err());
        assert!(serde_json::from_str::<TextRange>(r#"{"end":1}"#).is_err());
    }

    #[test]
    fn every_citation_location_variant_round_trips() {
        let locations = [
            CitationLocation::Url {
                url: "https://example.com/a".to_owned(),
                title: None,
                encrypted_index: None,
            },
            CitationLocation::Url {
                url: "https://example.com/a".to_owned(),
                title: Some("A".to_owned()),
                encrypted_index: Some("opaque".to_owned()),
            },
            CitationLocation::DocumentChars {
                document_index: 0,
                document_title: None,
                file_id: None,
                start_char_index: 0,
                end_char_index: 0,
            },
            CitationLocation::DocumentChars {
                document_index: 2,
                document_title: Some("Doc".to_owned()),
                file_id: Some("file-1".to_owned()),
                start_char_index: 4,
                end_char_index: 9,
            },
            CitationLocation::DocumentPages {
                document_index: 1,
                document_title: None,
                file_id: None,
                start_page_number: 1,
                end_page_number: 2,
            },
            CitationLocation::DocumentPages {
                document_index: 3,
                document_title: Some("Doc".to_owned()),
                file_id: Some("file-2".to_owned()),
                start_page_number: 2,
                end_page_number: 5,
            },
            CitationLocation::Unknown {
                wire_type: Some("content_block_location".to_owned()),
                raw: serde_json::json!({"type": "content_block_location", "extra": [1, 2]}),
            },
            CitationLocation::Unknown {
                wire_type: None,
                raw: serde_json::json!({"no_type": true}),
            },
        ];
        for location in locations {
            let json = serde_json::to_string(&location).unwrap();
            let back: CitationLocation = serde_json::from_str(&json).unwrap();
            assert_eq!(back, location);
        }
    }

    #[test]
    fn citation_locations_use_the_at_tag_and_skip_absent_options() {
        let citation = Citation {
            span: Some(TextRange { start: 0, end: 2 }),
            cited_text: Some("hi".to_owned()),
            location: CitationLocation::Url {
                url: "https://example.com".to_owned(),
                title: None,
                encrypted_index: None,
            },
            source: None,
        };
        let json = serde_json::to_value(&citation).unwrap();
        assert_eq!(
            json,
            serde_json::json!({
                "span": {"start": 0, "end": 2},
                "cited_text": "hi",
                "location": {"at": "url", "url": "https://example.com"},
            })
        );
        assert_eq!(serde_json::from_value::<Citation>(json).unwrap(), citation);
    }

    #[test]
    fn unknown_locations_keep_wire_type_and_raw_object() {
        let typed: CitationLocation = serde_json::from_value(serde_json::json!({
            "at": "unknown",
            "wire_type": "file_citation",
            "raw": {"type": "file_citation", "file_id": "f1"}
        }))
        .unwrap();
        assert_eq!(
            typed,
            CitationLocation::Unknown {
                wire_type: Some("file_citation".to_owned()),
                raw: serde_json::json!({"type": "file_citation", "file_id": "f1"}),
            }
        );

        let untyped: CitationLocation = serde_json::from_value(serde_json::json!({
            "at": "unknown",
            "raw": {"mystery": 1}
        }))
        .unwrap();
        assert_eq!(
            untyped,
            CitationLocation::Unknown {
                wire_type: None,
                raw: serde_json::json!({"mystery": 1}),
            }
        );
        let json = serde_json::to_value(&untyped).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"at": "unknown", "raw": {"mystery": 1}})
        );
    }

    #[test]
    fn an_unknown_at_tag_is_not_a_serde_catch_all() {
        assert!(serde_json::from_str::<CitationLocation>(r#"{"at":"future"}"#).is_err());
    }
}
