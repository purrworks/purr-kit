//! Run with `OPENAI_API_KEY=... cargo run --example openai --features openai`.
//!
//! Every route is attempted even when an earlier one fails, because a deployment may not offer
//! every model named below. Change those names to the models or deployments your account serves.

use std::io::Write as _;

use purr_kit::inference::driver::openai::{
    AudioResponseFormat, AudioSpeechOptions, AudioTranscriptionOptions, Auth, Config, Driver,
    Extra, ImageOutputFormat, ImagesOptions, ReasoningEffort, ReasoningSummary, ResponsesOptions,
    ToolChoice, Voice,
};
use purr_kit::inference::{
    DecisionRequest, EmbedRequest, ModelRef, ModelRequest, Provider, Question, QuestionKind,
    StreamEvent, Verdict, WorkKind,
};
use purr_kit::{
    Content, Error, ErrorKind, MediaSource, Message, Part, PartKind, Role, ToolDefinition,
    ToolName, ToolResult,
};
use serde_json::json;

mod receipt;

const TEXT_MODEL: &str = "openai/gpt-5-mini";
const IMAGE_MODEL: &str = "openai/gpt-image-1-mini";
const SPEECH_MODEL: &str = "openai/gpt-4o-mini-tts";
const TRANSCRIPTION_MODEL: &str = "openai/whisper-1";
const EMBEDDING_MODEL: &str = "openai/text-embedding-3-small";
const DECISION_MODEL: &str = "openai/gpt-6-luna";

type ExampleResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let key = match std::env::var("OPENAI_API_KEY") {
        Ok(key) if !key.is_empty() => key,
        _ => {
            eprintln!("Set OPENAI_API_KEY, then run: cargo run --example openai --features openai");
            return;
        }
    };
    let driver = match Driver::new(Config::new(Auth::Bearer(key), Extra::default())) {
        Ok(driver) => driver,
        Err(error) => {
            eprintln!("Could not build the OpenAI driver: {error}");
            return;
        }
    };
    let provider = driver.provider();

    attempt("text", TEXT_MODEL, text_turn(&provider)).await;
    attempt("tool", TEXT_MODEL, tool_round_trip(&provider)).await;
    attempt("stream", TEXT_MODEL, streamed_turn(&provider)).await;
    attempt("image", IMAGE_MODEL, image(&provider)).await;
    attempt("speech", SPEECH_MODEL, speech(&provider)).await;
    attempt(
        "transcription",
        TRANSCRIPTION_MODEL,
        transcription(&provider),
    )
    .await;
    attempt("embeddings", EMBEDDING_MODEL, embeddings(&provider)).await;
    attempt("decision", DECISION_MODEL, decision(&provider)).await;

    // The same driver, read for what an answer carries rather than for what it can do.
    attempt("receipt", TEXT_MODEL, receipt::run(&provider)).await;
}

/// What one answer's identifiers and account look like, one line per route.
fn meter(value: Option<u64>) -> String {
    value.map_or_else(|| "unreported".to_owned(), |value| value.to_string())
}

fn receipt(response: &purr_kit::inference::GenerateResponse) {
    ids(
        &response.outcome.receipt,
        &response.outcome.usage,
        &response.model,
    );
}

/// What one answer's identifiers and account look like, one line per route.
fn ids(
    receipt: &purr_kit::inference::Receipt,
    usage: &purr_kit::inference::Usage,
    model: &ModelRef,
) {
    println!(
        "  {model} request_id={:?} response_id={:?} input={} output={} cache_read={:?} cache_write={:?} uncached={:?} work={:?} reasoning={:?}/{:?}",
        receipt.request_id,
        receipt.response_id,
        usage.input_tokens,
        usage.output_tokens,
        usage.input.cache_read_tokens,
        usage.input.cache_write_tokens,
        usage.input.uncached_tokens,
        usage.work,
        usage.details.output.reasoning_tokens,
        usage.details.output.reasoning_accounting,
    );
}

/// Report a route's failure without hiding the routes that this deployment does serve.
async fn attempt(label: &str, model: &str, call: impl std::future::Future<Output = ExampleResult>) {
    if let Err(error) = call.await {
        eprintln!("{label}: model={model} failed: {error}");
    }
}

async fn text_turn(provider: &Provider) -> ExampleResult {
    let response = provider
        .generate(
            &ModelRef::new(TEXT_MODEL)?,
            ModelRequest {
                messages: vec![Message::user(
                    "In one sentence, what can an application build with purr-kit?",
                )]
                .into(),
                ..ModelRequest::default()
            },
        )
        .await?;
    println!(
        "text: model={} text={:?} input_tokens={} output_tokens={}",
        response.model,
        response.message.content.as_text(),
        response.outcome.usage.input_tokens,
        response.outcome.usage.output_tokens
    );
    receipt(&response);
    Ok(())
}

async fn tool_round_trip(provider: &Provider) -> ExampleResult {
    let read_file = ToolDefinition {
        name: ToolName::new("read_file")?,
        description: "Read a UTF-8 text file at the given path.".to_owned(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "The file path to read" }
            },
            "required": ["path"],
            "additionalProperties": false
        }),
    };
    let mut conversation = vec![Message::user(
        "Call read_file exactly once for hello.txt, then wait for its contents. Do not answer from memory.",
    )];
    let first = provider
        .generate(
            &ModelRef::new(TEXT_MODEL)?,
            ModelRequest {
                messages: conversation.clone().into(),
                tools: vec![read_file.clone()].into(),
                ..ModelRequest::default()
            },
        )
        .await?;
    let call = first
        .message
        .content
        .tool_calls()
        .into_iter()
        .next()
        .cloned()
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "the model answered without calling read_file",
            )
        })?;
    println!(
        "tool-call: model={} name={} arguments={}",
        first.model,
        call.name,
        call.arguments.raw()
    );

    // The application owns tool execution. Keep the whole assistant turn so provider-specific
    // reasoning items are replayed alongside the call, then answer that call by id.
    conversation.push(first.message);
    let result = ToolResult::ok(
        call.id,
        Content::text("Hello from a file read by the application.\n"),
    );
    conversation.push(Message {
        role: Role::Tool,
        content: Content::new([Part::ToolResult { result }]),
        metadata: None,
    });
    let final_answer = provider
        .generate(
            &ModelRef::new(TEXT_MODEL)?,
            ModelRequest {
                messages: conversation.into(),
                tools: vec![read_file].into(),
                ..ModelRequest::default()
            },
        )
        .await?;
    println!(
        "tool-result: model={} final_text={:?}",
        final_answer.model,
        final_answer.message.content.as_text()
    );
    Ok(())
}

async fn streamed_turn(provider: &Provider) -> ExampleResult {
    let mut stream = provider
        .generate_stream(
            &ModelRef::new(TEXT_MODEL)?,
            ModelRequest {
                messages: vec![Message::user(
                    "Count from one to five, with one word per number.",
                )]
                .into(),
                ..ModelRequest::default()
            },
        )
        .await?;
    print!("stream-fragments: model={TEXT_MODEL} text=");
    std::io::stdout().flush()?;
    while let Some(event) = stream.next().await {
        match event {
            Ok(StreamEvent::Text { text, .. }) => {
                print!("{text}");
                std::io::stdout().flush()?;
            }
            Ok(_) => {}
            Err(error) => {
                println!();
                stream.close().await;
                return Err(error.into());
            }
        }
    }
    println!();

    // The terminal event, not the fragments printed above, is the assembled answer's source.
    let response = stream.result()?;
    println!(
        "stream: model={} final_text={:?} input_tokens={} output_tokens={}",
        response.model,
        response.message.content.as_text(),
        response.outcome.usage.input_tokens,
        response.outcome.usage.output_tokens
    );
    receipt(&response);
    Ok(())
}

async fn image(provider: &Provider) -> ExampleResult {
    let model = ModelRef::new(IMAGE_MODEL)?;
    let mut request = ModelRequest {
        messages: vec![Message::user(
            "A small orange cat sitting beside a mechanical keyboard, flat illustration.",
        )]
        .into(),
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    request.options.insert(ImagesOptions {
        size: Some("1024x1024".to_owned()),
        output_format: Some(ImageOutputFormat::Png),
        ..ImagesOptions::default()
    });
    let response = provider.generate(&model, request).await?;
    let image_parts = response
        .message
        .content
        .0
        .iter()
        .filter(|part| matches!(part, Part::Image { .. }))
        .count();
    let first_inline_bytes = response
        .message
        .content
        .0
        .iter()
        .find_map(|part| match part {
            Part::Image {
                source: MediaSource::Inline { bytes, .. },
            } => Some(bytes.len()),
            _ => None,
        });
    let first_inline_bytes = first_inline_bytes
        .map_or_else(|| "no inline image".to_owned(), |length| length.to_string());
    println!(
        "image: model={} image_parts={} first_inline_bytes={} images_generated={}",
        response.model,
        image_parts,
        first_inline_bytes,
        meter(response.outcome.usage.work_value(WorkKind::ImagesGenerated))
    );
    receipt(&response);
    Ok(())
}

async fn speech(provider: &Provider) -> ExampleResult {
    let mut options = AudioSpeechOptions::new(Voice::Alloy);
    options.response_format = Some(AudioResponseFormat::Mp3);
    let model = ModelRef::new(SPEECH_MODEL)?;
    let mut request = ModelRequest {
        messages: vec![Message::user(
            "A small toolkit can still give an agent very sharp claws.",
        )]
        .into(),
        output: Some(PartKind::Audio),
        ..ModelRequest::default()
    };
    request.options.insert(options);
    let response = provider.generate(&model, request).await?;
    let source = response
        .message
        .content
        .0
        .iter()
        .find_map(|part| match part {
            Part::Audio { source, .. } => Some(source),
            _ => None,
        })
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Unusable,
                "the speech answer carried no audio part",
            )
        })?;
    let bytes = match source {
        MediaSource::Inline { bytes, .. } => bytes.len().to_string(),
        MediaSource::Url { .. } => "not inline".to_owned(),
    };
    println!(
        "speech: model={} media_type={} bytes={} input_characters={}",
        response.model,
        source.media_type(),
        bytes,
        meter(response.outcome.usage.work_value(WorkKind::InputCharacters))
    );
    receipt(&response);
    Ok(())
}

async fn transcription(provider: &Provider) -> ExampleResult {
    let recording = Message {
        role: Role::User,
        content: Content::new([Part::Audio {
            source: MediaSource::Inline {
                media_type: "audio/wav".to_owned(),
                bytes: sine_wav(),
            },
            format: Some("wav".to_owned()),
            // The caller knows this one: 0.3s of sine, generated below. The provider bills a whole
            // second, so `AudioDurationMillis` will not agree with it — and should not.
            duration_millis: Some(300),
            subtitles: None,
        }]),
        metadata: None,
    };
    let model = ModelRef::new(TRANSCRIPTION_MODEL)?;
    let mut request = ModelRequest {
        messages: vec![recording].into(),
        ..ModelRequest::default()
    };
    request.options.insert(AudioTranscriptionOptions::default());
    let response = provider.generate(&model, request).await?;
    println!(
        "transcription: model={} transcript={:?}",
        response.model,
        response.message.content.as_text()
    );
    receipt(&response);
    Ok(())
}

/// A canonical 44-byte PCM WAV header followed by 0.3 seconds of a 440 Hz sine wave.
fn sine_wav() -> Vec<u8> {
    const SAMPLE_RATE: u32 = 8_000;
    const SAMPLES: u32 = 2_400;
    const CHANNELS: u16 = 1;
    const BITS_PER_SAMPLE: u16 = 16;
    const BYTES_PER_SAMPLE: u16 = BITS_PER_SAMPLE / 8;
    let data_bytes = SAMPLES * u32::from(CHANNELS) * u32::from(BYTES_PER_SAMPLE);
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&CHANNELS.to_le_bytes());
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    let byte_rate = SAMPLE_RATE * u32::from(CHANNELS) * u32::from(BYTES_PER_SAMPLE);
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&(CHANNELS * BYTES_PER_SAMPLE).to_le_bytes());
    wav.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in 0..SAMPLES {
        let phase = std::f64::consts::TAU * 440.0 * f64::from(sample) / f64::from(SAMPLE_RATE);
        let value = (phase.sin() * 8_000.0).round() as i16;
        wav.extend_from_slice(&value.to_le_bytes());
    }
    wav
}

async fn embeddings(provider: &Provider) -> ExampleResult {
    let response = provider
        .embed(
            &ModelRef::new(EMBEDDING_MODEL)?,
            EmbedRequest {
                input: vec![
                    Content::text("A catalogue of reusable agent instructions."),
                    Content::text("A sandbox confines what a tool may touch."),
                ],
                dimensions: Some(64),
                ..EmbedRequest::default()
            },
        )
        .await?;
    let widths = response
        .vectors
        .iter()
        .map(|vector| vector.len().to_string())
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "embeddings: model={} vector_count={} widths=[{}]",
        response.model,
        response.vectors.len(),
        widths
    );
    ids(
        &response.outcome.receipt,
        &response.outcome.usage,
        &response.model,
    );
    Ok(())
}

async fn decision(provider: &Provider) -> ExampleResult {
    let response = provider
        .decide(
            &ModelRef::new(DECISION_MODEL)?,
            DecisionRequest {
                input: Content::text("The battery lasted all day, and the screen is excellent."),
                questions: vec![Question {
                    name: "sentiment".to_owned(),
                    kind: QuestionKind::Choice,
                    text: "Which sentiment does this review express?".to_owned(),
                    choices: vec!["positive".to_owned(), "negative".to_owned()],
                    levels: Vec::new(),
                }],
                ..DecisionRequest::default()
            },
        )
        .await?;
    let verdict = response.verdicts.first().ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "the decision answer carried no verdict",
        )
    })?;
    match verdict {
        Verdict::Choice {
            choice,
            confidence,
            candidates,
        } => {
            let confidence = confidence.map_or_else(
                || "unreported".to_owned(),
                |probability| probability.parts().to_string(),
            );
            println!(
                "decision: model={} choice={} confidence_ppm={} candidates_populated={}",
                response.model,
                choice,
                confidence,
                !candidates.is_empty()
            );
        }
        Verdict::Refused { reason } => {
            println!("decision: model={} refused={reason:?}", response.model);
        }
        _ => {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a choice question received a different verdict shape",
            )
            .into());
        }
    }
    ids(
        &response.outcome.receipt,
        &response.outcome.usage,
        &response.model,
    );
    Ok(())
}
