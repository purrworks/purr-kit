//! Run with `DASHSCOPE_API_KEY=... cargo run --example dashscope --features dashscope`.
//!
//! Each call is reported on its own: a text turn, the tool round trip, a streamed turn, native choices,
//! a multimodal turn, embeddings, a generated image, TTS, and — when an audio URL is supplied — a
//! transcript. One model that the account has not opened prints its own error and the calls after it
//! still run.
//!
//! A gateway or a region other than Beijing is environment rather than a code change:
//!
//! ```text
//! DASHSCOPE_API_KEY=<key>
//! DASHSCOPE_REGION=singapore|beijing|us-east-1|hongkong|frankfurt|tokyo
//! DASHSCOPE_WORKSPACE=<workspace>
//! DASHSCOPE_ENDPOINT=https://gateway.example/api/v1
//! DASHSCOPE_MODEL=qwen3-vl-plus
//! DASHSCOPE_MULTIMODAL_MODEL=qwen3-vl-plus
//! DASHSCOPE_EMBEDDING_MODEL=text-embedding-v4
//! DASHSCOPE_IMAGE_MODEL=qwen-image-plus
//! DASHSCOPE_TTS_MODEL=qwen3-tts-flash
//! DASHSCOPE_TTS_VOICE=Cherry
//! DASHSCOPE_ASR_MODEL=qwen3-asr-flash
//! DASHSCOPE_ASR_AUDIO_URL=https://example.com/a.wav
//! ```
//!
//! `DASHSCOPE_ENDPOINT` wins over the region and workspace when it is set: it is a complete native
//! `/api/v1` prefix, which is what a gateway in front of the vendor publishes.
//!
//! Every conversation call uses the native multimodal-generation resource, including text-only
//! turns. `DASHSCOPE_MODEL` therefore defaults to `qwen3-vl-plus`, a documented multimodal-generation
//! model. Model IDs that only serve the separate text-generation resource are outside this driver's
//! scope; point the environment at a multimodal-generation model instead.

use std::sync::Arc;

use base64::Engine;

use purr_kit::inference::driver::dashscope::{
    Auth, Config, DashScope, EmbeddingOutput, Endpoint, Extra, GenerationOptions, ImageSize,
    ImagesOptions, Region, SpeechOptions, TextEmbeddingOptions, TranscriptionOptions, WorkspaceId,
};
use purr_kit::inference::{EmbedRequest, ModelRef, ModelRequest, Provider, StreamEvent};
use purr_kit::message::{
    Content, MediaSource, Message, Part, PartKind, ToolDefinition, ToolName, ToolResult,
};
use serde_json::json;

/// One pixel, as a PNG. Inline bytes prove the data-URI path without a second network call.
const ONE_PIXEL_PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lK3Q6wAAAABJRU5ErkJggg==";

type ExampleResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let key = match std::env::var("DASHSCOPE_API_KEY") {
        Ok(key) if !key.is_empty() => key,
        _ => {
            eprintln!(
                "Set DASHSCOPE_API_KEY, then run: cargo run --example dashscope --features dashscope"
            );
            return;
        }
    };
    let config = match configuration(key) {
        Ok(config) => config,
        Err(error) => {
            eprintln!("Could not build a DashScope configuration: {error}");
            return;
        }
    };
    let driver = match DashScope::new(config) {
        Ok(driver) => driver,
        Err(error) => {
            eprintln!("Could not build the DashScope driver: {error}");
            return;
        }
    };
    let provider = driver.provider();
    let model = model_name("DASHSCOPE_MODEL", "qwen3-vl-plus");
    let multimodal = model_name("DASHSCOPE_MULTIMODAL_MODEL", "qwen3-vl-plus");
    let embedding = model_name("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v4");
    let image = model_name("DASHSCOPE_IMAGE_MODEL", "qwen-image-plus");
    let tts = model_name("DASHSCOPE_TTS_MODEL", "qwen3-tts-flash");
    let asr = model_name("DASHSCOPE_ASR_MODEL", "qwen3-asr-flash");
    println!(
        "model={model} multimodal={multimodal} embedding={embedding} image={image}          tts={tts} asr={asr} endpoint={:?}",
        driver.config().endpoint
    );

    attempt("text", text_turn(&provider, &model)).await;
    attempt("tool", tool_round_trip(&provider, &model)).await;
    attempt("stream", streamed_turn(&provider, &model)).await;
    attempt("native", native_choices(&driver, &model)).await;
    attempt("multimodal", multimodal_turn(&provider, &multimodal)).await;
    attempt("embedding", embedding_turn(&provider, &embedding)).await;
    attempt("image", image_turn(&provider, &image)).await;
    attempt("tts", tts_turn(&provider, &tts)).await;
    attempt("asr", asr_turn(&provider, &asr)).await;
}

/// The endpoint the environment names, or the shared Beijing host.
fn configuration(key: String) -> ExampleResult<Config> {
    let endpoint = match std::env::var("DASHSCOPE_ENDPOINT") {
        Ok(base_url) if !base_url.is_empty() => Endpoint::Custom { base_url },
        _ => {
            let region = region()?;
            match std::env::var("DASHSCOPE_WORKSPACE") {
                Ok(workspace) if !workspace.is_empty() => Endpoint::Workspace {
                    region,
                    workspace: WorkspaceId::new(workspace)?,
                },
                _ => Endpoint::Shared {
                    region,
                    workspace: None,
                },
            }
        }
    };
    Ok(Config {
        endpoint,
        ..Config::new(Auth::Bearer(key), Extra::default())
    })
}

/// The region named by `DASHSCOPE_REGION`.
fn region() -> ExampleResult<Region> {
    let named = std::env::var("DASHSCOPE_REGION").unwrap_or_else(|_| "beijing".to_owned());
    match named.to_ascii_lowercase().as_str() {
        "beijing" | "cn-beijing" => Ok(Region::Beijing),
        "singapore" | "ap-southeast-1" => Ok(Region::Singapore),
        "us-east-1" | "virginia" => Ok(Region::UsEast1),
        "hongkong" | "cn-hongkong" => Ok(Region::HongKong),
        "frankfurt" | "eu-central-1" => Ok(Region::Frankfurt),
        "tokyo" | "ap-northeast-1" => Ok(Region::Tokyo),
        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("DASHSCOPE_REGION={other:?} names no region this example knows"),
        )
        .into()),
    }
}

/// One model name, with the vendor half added when the environment wrote a bare name.
fn model_name(variable: &str, default: &str) -> String {
    let named = std::env::var(variable).unwrap_or_else(|_| default.to_owned());
    if named.contains('/') {
        named
    } else {
        format!("dashscope/{named}")
    }
}

/// Report one call's failure without hiding the calls after it.
async fn attempt(label: &str, call: impl std::future::Future<Output = ExampleResult>) {
    if let Err(error) = call.await {
        eprintln!("{label}: failed: {error}");
    }
}

/// What one answer carries beyond its prose.
fn account(response: &purr_kit::inference::GenerateResponse) {
    println!(
        "  model={} request_id={:?} input={} output={} reasoning={:?}",
        response.model,
        response.outcome.receipt.request_id,
        response.outcome.usage.input_tokens,
        response.outcome.usage.output_tokens,
        response.outcome.usage.details.output.reasoning_tokens,
    );
}

async fn text_turn(provider: &Provider, model: &str) -> ExampleResult {
    let model_ref = ModelRef::new(model)?;
    let mut request = ModelRequest {
        messages: vec![Message::user(
            "In one sentence, what can an application build with purr-kit?",
        )]
        .into(),
        ..ModelRequest::default()
    };
    request.options.insert(GenerationOptions {
        temperature: Some(0.2),
        ..GenerationOptions::default()
    });
    let response = provider.generate(&model_ref, request).await?;
    println!(
        "text: text={:?} finish={:?}",
        response.message.content.as_text(),
        response.finish
    );
    account(&response);
    Ok(())
}

async fn tool_round_trip(provider: &Provider, model: &str) -> ExampleResult {
    let tools: Arc<[ToolDefinition]> = Arc::from(vec![ToolDefinition {
        name: ToolName::new("get_weather")?,
        description: "Read the current weather for one city.".to_owned(),
        input_schema: json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }),
    }]);
    let prompt = Message::user("What is the weather in Hangzhou? Use the tool.");
    let response = provider
        .generate(
            &ModelRef::new(model)?,
            ModelRequest {
                messages: vec![prompt.clone()].into(),
                tools: Arc::clone(&tools),
                ..ModelRequest::default()
            },
        )
        .await?;
    let calls = response.message.content.tool_calls();
    if calls.is_empty() {
        println!(
            "tool: the model answered without a call: {:?}",
            response.message.content.as_text()
        );
        account(&response);
        return Ok(());
    }
    for call in &calls {
        println!(
            "tool: call id={} name={} arguments={}",
            call.id,
            call.name,
            call.arguments.raw()
        );
    }
    let results: Vec<Part> = calls
        .iter()
        .map(|call| Part::ToolResult {
            result: ToolResult::ok(call.id.clone(), Content::text("sunny, 22 C")),
        })
        .collect();
    let follow_up = provider
        .generate(
            &ModelRef::new(model)?,
            ModelRequest {
                messages: vec![
                    prompt,
                    response.message,
                    Message {
                        role: purr_kit::Role::Tool,
                        content: Content::new(results),
                        metadata: None,
                    },
                ]
                .into(),
                tools,
                ..ModelRequest::default()
            },
        )
        .await?;
    println!(
        "tool: final={:?} finish={:?}",
        follow_up.message.content.as_text(),
        follow_up.finish
    );
    account(&follow_up);
    Ok(())
}

async fn streamed_turn(provider: &Provider, model: &str) -> ExampleResult {
    let model_ref = ModelRef::new(model)?;
    let request = ModelRequest {
        messages: vec![Message::user(
            "Count from one to five, one number per line.",
        )]
        .into(),
        ..ModelRequest::default()
    };
    let mut stream = provider.generate_stream(&model_ref, request).await?;
    let mut text = String::new();
    let mut reasoning = String::new();
    while let Some(event) = stream.next().await {
        match event? {
            StreamEvent::Text { text: fragment, .. } => {
                print!("{fragment}");
                text.push_str(&fragment);
            }
            StreamEvent::Reasoning { text: fragment, .. } => reasoning.push_str(&fragment),
            StreamEvent::ToolCall { name, args, .. } => {
                println!("stream: tool call name={name:?} args={args:?}");
            }
            StreamEvent::Part { part, .. } => println!("stream: part={part:?}"),
            StreamEvent::PartEnd { index } => println!("\nstream: part={index} ended"),
            StreamEvent::Chunk { bytes, .. } => println!("stream: {} audio bytes", bytes.len()),
            StreamEvent::Start { request_id, .. } => {
                println!("stream: request_id={request_id:?}")
            }
            StreamEvent::Usage { usage } => {
                println!(
                    "\nstream: usage input={} output={}",
                    usage.input_tokens, usage.output_tokens
                )
            }
            StreamEvent::End { finish } => {
                println!("\nstream: finish={finish:?}");
            }
        }
    }
    if !reasoning.is_empty() {
        println!("stream: reasoning={reasoning:?}");
    }
    let response = stream.result()?;
    println!("stream: assembled={:?}", response.message.content.as_text());
    account(&response);
    Ok(())
}

async fn native_choices(driver: &DashScope, model: &str) -> ExampleResult {
    let model_ref = ModelRef::new(model)?;
    let mut request = ModelRequest {
        messages: vec![Message::user(
            "Give this turn two different one-line answers.",
        )]
        .into(),
        ..ModelRequest::default()
    };
    request.options.insert(GenerationOptions {
        n: Some(2),
        ..GenerationOptions::default()
    });
    let response = driver.generate_native(&model_ref, request).await?;
    println!(
        "native: model={} choices={} input={} output={}",
        response.model,
        response.choices.len(),
        response.outcome.usage.input_tokens,
        response.outcome.usage.output_tokens
    );
    for choice in &response.choices {
        println!(
            "  choice={} finish={:?} text={:?}",
            choice.index,
            choice.finish,
            choice.message.content.as_text()
        );
    }
    Ok(())
}

async fn multimodal_turn(provider: &Provider, model: &str) -> ExampleResult {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(ONE_PIXEL_PNG)
        .map_err(Box::<dyn std::error::Error>::from)?;
    let model_ref = ModelRef::new(model)?;
    let mut request = ModelRequest {
        messages: vec![Message {
            role: purr_kit::Role::User,
            content: Content::new([
                Part::Image {
                    source: MediaSource::Inline {
                        media_type: "image/png".to_owned(),
                        bytes,
                    },
                },
                Part::Text {
                    text: "What is in this image? It is one pixel.".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
            ]),
            metadata: None,
        }]
        .into(),
        ..ModelRequest::default()
    };
    request.options.insert(GenerationOptions::default());
    let response = provider.generate(&model_ref, request).await?;
    println!(
        "multimodal: text={:?} finish={:?}",
        response.message.content.as_text(),
        response.finish
    );
    account(&response);
    Ok(())
}

async fn embedding_turn(provider: &Provider, model: &str) -> ExampleResult {
    let mut options = TextEmbeddingOptions {
        output_type: Some(EmbeddingOutput::Dense),
        ..TextEmbeddingOptions::default()
    };
    options.text_type = Some(purr_kit::inference::driver::dashscope::TextType::Document);
    let request = EmbedRequest {
        input: vec![
            Content::text("a cat sits on a mat"),
            Content::text("a dog runs in a park"),
        ],
        dimensions: Some(64),
        options: {
            let mut set = purr_kit::inference::Options::new();
            set.insert(options);
            set
        },
        measurement: Default::default(),
    };
    let answer = provider.embed(&ModelRef::new(model)?, request).await?;
    println!(
        "embedding: model={} vectors={} dims={:?} input_tokens={}",
        answer.model,
        answer.vectors.len(),
        answer.vectors.first().map(Vec::len),
        answer.outcome.usage.input_tokens
    );
    Ok(())
}

async fn image_turn(provider: &Provider, model: &str) -> ExampleResult {
    let model_ref = ModelRef::new(model)?;
    let mut request = ModelRequest {
        messages: vec![Message::user(
            "A small silver robot cat sitting on a windowsill, soft morning light.",
        )]
        .into(),
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    request.options.insert(ImagesOptions {
        n: Some(1),
        size: Some(ImageSize {
            width: 1024,
            height: 1024,
        }),
        ..ImagesOptions::default()
    });
    let answer = provider.generate(&model_ref, request).await?;
    let images = answer
        .message
        .content
        .0
        .iter()
        .filter(|part| matches!(part, Part::Image { .. }))
        .count();
    println!(
        "image: model={} images={} warnings={:?}",
        answer.model,
        images,
        answer
            .warnings
            .iter()
            .map(|warning| warning.code.as_str())
            .collect::<Vec<_>>()
    );
    Ok(())
}

async fn tts_turn(provider: &Provider, model: &str) -> ExampleResult {
    let voice = std::env::var("DASHSCOPE_TTS_VOICE").unwrap_or_else(|_| "Cherry".to_owned());
    let model_ref = ModelRef::new(model)?;
    let mut request = ModelRequest {
        messages: vec![Message::user(
            "Purr-kit speaks through the application, not for it.",
        )]
        .into(),
        output: Some(PartKind::Audio),
        ..ModelRequest::default()
    };
    request.options.insert(SpeechOptions::qwen_tts(voice));
    let answer = provider.generate(&model_ref, request).await?;
    let bytes = answer
        .message
        .content
        .0
        .iter()
        .map(|part| match part {
            Part::Audio {
                source: MediaSource::Inline { bytes, .. },
                ..
            } => bytes.len(),
            _ => 0,
        })
        .sum::<usize>();
    println!(
        "tts: model={} audio_bytes={} characters={:?}",
        answer.model,
        bytes,
        answer
            .outcome
            .usage
            .work
            .get(&purr_kit::WorkKind::InputCharacters)
    );
    Ok(())
}

async fn asr_turn(provider: &Provider, model: &str) -> ExampleResult {
    let url = match std::env::var("DASHSCOPE_ASR_AUDIO_URL") {
        Ok(url) if !url.is_empty() => url,
        _ => {
            println!("asr: skipped; set DASHSCOPE_ASR_AUDIO_URL to a short audio URL");
            return Ok(());
        }
    };
    let model_ref = ModelRef::new(model)?;
    let mut request = ModelRequest {
        messages: vec![Message {
            role: purr_kit::Role::User,
            content: Content::new([Part::Audio {
                source: MediaSource::Url {
                    media_type: "audio/wav".to_owned(),
                    url,
                },
                format: None,
                duration_millis: None,
                subtitles: None,
            }]),
            metadata: None,
        }]
        .into(),
        ..ModelRequest::default()
    };
    request.options.insert(TranscriptionOptions {
        language: Some("en".to_owned()),
        enable_itn: Some(true),
        ..TranscriptionOptions::default()
    });
    let answer = provider.generate(&model_ref, request).await?;
    println!(
        "asr: model={} transcript={:?}",
        answer.model,
        answer.message.content.as_text()
    );
    Ok(())
}
