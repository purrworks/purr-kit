//! What the embedding route promises, asserted at the boundaries a caller can see.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use serde_json::{Value, json};

use super::*;
use crate::error::ErrorKind;
use crate::inference::driver::Auth;
use crate::inference::driver::openai::Config;
use crate::inference::{EmbedRequest, ModelRef, ProviderOptions};
use crate::message::{Content, MediaSource, Part};

fn config() -> Config {
    Config::new(Auth::Bearer("k".to_owned()), Default::default())
}

fn model() -> ModelRef {
    ModelRef::new("openai/text-embedding-3-small").unwrap()
}

fn request(documents: &[&str]) -> EmbedRequest {
    EmbedRequest {
        input: documents.iter().map(|text| Content::text(*text)).collect(),
        ..EmbedRequest::default()
    }
}

fn body() -> Value {
    json!({
        "object": "list",
        "model": "text-embedding-3-small",
        "data": [
            {"object": "embedding", "index": 0, "embedding": [0.5, 0.25]},
            {"object": "embedding", "index": 1, "embedding": [-0.75, 1.5]},
        ],
        "usage": {"prompt_tokens": 12, "total_tokens": 12},
    })
}

#[test]
fn the_id_names_the_endpoint() {
    assert_eq!(EmbeddingsOptions::ID, "openai/embeddings");
}

#[test]
fn the_body_is_the_model_the_documents_and_the_encoding_this_driver_reads() {
    let prepared = build(
        &model(),
        &request(&["a", "b"]),
        &config(),
        &EmbeddingsOptions::default(),
    )
    .unwrap();
    assert_eq!(
        prepared.body,
        json!({
            "model": "text-embedding-3-small",
            "input": ["a", "b"],
            "encoding_format": "float",
        }),
        "no dimensions, no user, and nothing the caller did not set"
    );
    assert_eq!(prepared.model, model());
}

#[test]
fn dimensions_and_the_user_ride_along_only_when_they_were_named() {
    let request = EmbedRequest {
        dimensions: Some(512),
        ..request(&["a document"])
    };
    let prepared = build(
        &model(),
        &request,
        &config(),
        &EmbeddingsOptions {
            user: Some("u-1".to_owned()),
        },
    )
    .unwrap();
    assert_eq!(prepared.body["dimensions"], 512);
    assert_eq!(prepared.body["user"], "u-1");
}

#[test]
fn a_document_that_is_not_text_is_refused_at_its_coordinate() {
    let mut request = request(&["a document", "another"]);
    request.input[1] = Content::new([Part::Image {
        source: MediaSource::Inline {
            media_type: "image/png".to_owned(),
            bytes: vec![1, 2, 3],
        },
    }]);
    let error = build(&model(), &request, &config(), &EmbeddingsOptions::default()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("input[1]"));
}

#[test]
fn an_empty_batch_is_refused_before_it_reaches_the_wire() {
    // The door compares vectors with documents, and zero of each agrees, so this is the driver's
    // check to make.
    let error = build(
        &model(),
        &EmbedRequest {
            ..EmbedRequest::default()
        },
        &config(),
        &EmbeddingsOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("input"));
}

#[test]
fn vectors_come_back_in_input_order_even_when_the_wire_shuffles_them() {
    let shuffled = json!({
        "model": "text-embedding-3-small",
        "data": [
            {"index": 2, "embedding": [0.5, 0.25]},
            {"index": 0, "embedding": [-0.75, 1.5]},
            {"index": 1, "embedding": [2.0, -0.5]},
        ],
    });
    let parsed = parse(&shuffled, "openai", &model(), None).unwrap();
    assert_eq!(
        parsed.vectors,
        vec![vec![-0.75, 1.5], vec![2.0, -0.5], vec![0.5, 0.25]],
        "the index decides the place, not the position in the array"
    );
}

#[test]
fn an_embedding_without_an_index_is_refused_rather_than_placed_by_position() {
    let unindexed = json!({"data": [{"embedding": [0.5, 0.25]}]});
    let error = parse(&unindexed, "openai", &model(), None).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("data[0].index"));
}

#[test]
fn a_repeated_index_is_refused_because_a_count_that_agrees_is_not_a_permutation() {
    let repeated = json!({
        "data": [
            {"index": 0, "embedding": [0.5, 0.25]},
            {"index": 0, "embedding": [-0.75, 1.5]},
        ],
    });
    let error = parse(&repeated, "openai", &model(), None).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("data"));
    assert!(error.message.contains("indexed 0"), "{error:?}");
}

#[test]
fn an_index_past_the_last_document_is_refused_by_the_index_it_names() {
    let past_the_end = json!({"data": [{"index": 5, "embedding": [0.5]}]});
    let error = parse(&past_the_end, "openai", &model(), None).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("data"));
    assert!(error.message.contains("indexed 5"), "{error:?}");
}

#[test]
fn a_coordinate_beyond_what_f32_holds_is_refused_rather_than_becoming_an_infinity() {
    for value in [3.5e38_f64, -3.5e38_f64] {
        let body = json!({"data": [{"index": 0, "embedding": [value]}]});
        let error = parse(&body, "openai", &model(), None).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{value}");
        assert_eq!(
            error.field.as_deref(),
            Some("data[0].embedding[0]"),
            "{value}"
        );
    }
}

#[test]
fn a_response_with_fewer_vectors_than_documents_is_left_to_the_door() {
    let short = json!({
        "model": "text-embedding-3-small",
        "data": [{"index": 0, "embedding": [0.5, 0.25]}],
    });
    let parsed = parse(&short, "openai", &model(), None).unwrap();
    assert_eq!(
        parsed.vectors,
        vec![vec![0.5, 0.25]],
        "the driver does not invent a vector the provider did not send"
    );
    // `Provider::embed` runs exactly this check, against the documents it was given.
    let error = parsed.validate(2).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unusable);
    assert_eq!(error.field.as_deref(), Some("vectors"));
}

#[test]
fn usage_is_the_prompt_tokens_and_nothing_this_endpoint_did_not_report() {
    let parsed = parse(&body(), "openai", &model(), None).unwrap();
    assert_eq!(parsed.outcome.usage.input_tokens, 12);
    assert_eq!(
        parsed.outcome.usage.output_tokens, 0,
        "an embedding has no completion"
    );
    assert_eq!(parsed.outcome.usage.billing, None, "no price was reported");
}

#[test]
fn the_receipt_carries_the_request_id_the_header_named() {
    let parsed = parse(&body(), "openai", &model(), Some("req-1".to_owned())).unwrap();
    assert_eq!(parsed.outcome.receipt.request_id.as_deref(), Some("req-1"));
    assert_eq!(parsed.outcome.receipt.response_id, None);
}

#[test]
fn the_answering_model_is_the_one_the_body_named_under_this_vendors_label() {
    // The body names a different model from the one the call asked for, so a parser that ignored it
    // would fail here rather than agreeing by coincidence.
    let answered = json!({
        "model": "text-embedding-3-large",
        "data": [{"index": 0, "embedding": [0.5]}],
    });
    let parsed = parse(&answered, "openai", &model(), None).unwrap();
    assert_eq!(parsed.model.as_str(), "openai/text-embedding-3-large");
    assert_eq!(parsed.model.vendor(), "openai");
}

#[test]
fn a_body_that_names_no_model_falls_back_to_the_one_the_call_named() {
    let unchanged = json!({"data": [{"index": 0, "embedding": [0.5]}]});
    let parsed = parse(&unchanged, "openai", &model(), None).unwrap();
    assert_eq!(parsed.model, model());
}

#[test]
fn a_model_from_another_vendor_is_refused_at_the_model() {
    let wrong = ModelRef::new("azure/text-embedding-3-small").unwrap();
    let error = build(
        &wrong,
        &request(&["a document"]),
        &config(),
        &EmbeddingsOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("model"));
}

#[test]
fn the_model_the_call_names_is_the_one_built_into_the_body() {
    let prepared = build(
        &model(),
        &request(&["a document"]),
        &config(),
        &EmbeddingsOptions::default(),
    )
    .unwrap();
    assert_eq!(prepared.body["model"], "text-embedding-3-small");
    assert_eq!(prepared.model, model());
}

#[test]
fn an_empty_model_name_falls_back_to_the_requested_one() {
    let empty = json!({
        "model": "",
        "data": [{"index": 0, "embedding": [0.5]}],
    });
    let parsed = parse(&empty, "openai", &model(), None).unwrap();
    assert_eq!(parsed.model, model());

    let non_string = json!({
        "model": 7,
        "data": [{"index": 0, "embedding": [0.5]}],
    });
    assert_eq!(
        parse(&non_string, "openai", &model(), None).unwrap().model,
        model()
    );
}
