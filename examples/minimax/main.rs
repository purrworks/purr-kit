//! Run with `MINIMAX_API_KEY=... cargo run --example minimax --features minimax`.
//!
//! Four calls, reported on their own: a whole image, a streamed image, a whole speech clip with
//! subtitles, and a streamed speech clip whose subtitles arrive with the audio. One call that fails
//! does not hide the next one.
//!
//! A gateway or the other region is environment rather than a code change:
//!
//! ```text
//! MINIMAX_API_KEY=<key>
//! MINIMAX_ENDPOINT=https://gateway.example/minimax
//! MINIMAX_REGION=international|china
//! MINIMAX_IMAGE_MODEL=MiniMax-H3-Image
//! MINIMAX_SPEECH_MODEL=speech-2.8-hd
//! MINIMAX_VOICE=English_Graceful_Lady
//! ```
//!
//! `MINIMAX_ENDPOINT` is the base URL before `/v1` and wins over the region. The H3 endpoints wait up to
//! 600 seconds, so the example asks for that deadline rather than retrying a call that may already
//! have been charged.

use purr_kit::inference::driver::minimax::{
    AudioFormat, AudioSetting, Auth, Config, Endpoint, Extra, ImageSize, ImagesOptions, MiniMax,
    SpeechOptions, SpeechOutputFormat, SubtitleType,
};
use purr_kit::inference::{ModelRef, ModelRequest, Provider, StreamEvent};
use purr_kit::message::{Part, PartKind};
use purr_kit::{MediaSource, WorkKind};

type ExampleResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let key = match std::env::var("MINIMAX_API_KEY") {
        Ok(key) if !key.is_empty() => key,
        _ => {
            eprintln!(
                "Set MINIMAX_API_KEY, then run: cargo run --example minimax --features minimax"
            );
            return;
        }
    };
    let config = match configuration(key) {
        Ok(config) => config,
        Err(error) => {
            eprintln!("Could not build a MiniMax configuration: {error}");
            return;
        }
    };
    let driver = match MiniMax::new(config) {
        Ok(driver) => driver,
        Err(error) => {
            eprintln!("Could not build the MiniMax driver: {error}");
            return;
        }
    };
    let provider = driver.provider();
    let image = model_name("MINIMAX_IMAGE_MODEL", "MiniMax-H3-Image");
    let speech = model_name("MINIMAX_SPEECH_MODEL", "speech-2.8-hd");
    let voice =
        std::env::var("MINIMAX_VOICE").unwrap_or_else(|_| "English_Graceful_Lady".to_owned());
    println!(
        "image={image} speech={speech} voice={voice} endpoint={:?}",
        driver.config().endpoint
    );

    attempt("image", image_whole(&provider, &image)).await;
    attempt("image-stream", image_stream(&provider, &image)).await;
    attempt("speech", speech_whole(&provider, &speech, &voice)).await;
    attempt("speech-stream", speech_stream(&provider, &speech, &voice)).await;
}

/// The endpoint the environment names, or the international host.
fn configuration(key: String) -> ExampleResult<Config> {
    let endpoint = match std::env::var("MINIMAX_ENDPOINT") {
        Ok(base_url) if !base_url.is_empty() => Endpoint::Custom { base_url },
        _ => match std::env::var("MINIMAX_REGION")
            .unwrap_or_else(|_| "international".to_owned())
            .to_ascii_lowercase()
            .as_str()
        {
            "international" | "global" => Endpoint::International,
            "china" | "cn" => Endpoint::China,
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("MINIMAX_REGION={other:?} names no region this example knows"),
                )
                .into());
            }
        },
    };
    Ok(Config {
        endpoint,
        timeout: std::time::Duration::from_secs(600),
        stream_idle_timeout: std::time::Duration::from_secs(600),
        ..Config::new(Auth::Bearer(key), Extra::default())
    })
}

/// One model name, with the vendor half added when the environment wrote a bare name.
fn model_name(variable: &str, default: &str) -> String {
    let named = std::env::var(variable).unwrap_or_else(|_| default.to_owned());
    if named.contains('/') {
        named
    } else {
        format!("minimax/{named}")
    }
}

/// Report one call's failure without hiding the calls after it.
async fn attempt(label: &str, call: impl std::future::Future<Output = ExampleResult>) {
    if let Err(error) = call.await {
        eprintln!("{label}: failed: {error}");
    }
}

async fn image_whole(provider: &Provider, model: &str) -> ExampleResult {
    let model_ref = ModelRef::new(model)?;
    let mut request = ModelRequest {
        messages: vec![purr_kit::Message::user(
            "A small silver robot cat sitting on a windowsill, soft morning light.",
        )]
        .into(),
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    request.options.insert(ImagesOptions {
        n: Some(1),
        size: Some(ImageSize::Dimensions {
            width: 1024,
            height: 1024,
        }),
        output_format: Some(purr_kit::inference::driver::minimax::ImageOutputFormat::Jpeg),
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
    for part in &answer.message.content.0 {
        if let Part::Image {
            source: MediaSource::Url { url, .. },
        } = part
        {
            println!("image: {url}");
        }
    }
    println!(
        "image: model={} images={} generated={} warnings={:?} request_id={:?}",
        answer.model,
        images,
        answer
            .outcome
            .usage
            .work
            .get(&WorkKind::ImagesGenerated)
            .copied()
            .unwrap_or_default(),
        answer
            .warnings
            .iter()
            .map(|warning| warning.code.as_str())
            .collect::<Vec<_>>(),
        answer.outcome.receipt.request_id
    );
    Ok(())
}

async fn image_stream(provider: &Provider, model: &str) -> ExampleResult {
    let model_ref = ModelRef::new(model)?;
    let mut request = ModelRequest {
        messages: vec![purr_kit::Message::user(
            "Two small brass gears on a dark workbench, macro photograph.",
        )]
        .into(),
        output: Some(PartKind::Image),
        ..ModelRequest::default()
    };
    request.options.insert(ImagesOptions {
        n: Some(2),
        aspect_ratio: Some(purr_kit::inference::driver::minimax::AspectRatio::Ratio { x: 1, y: 1 }),
        ..ImagesOptions::default()
    });
    let mut stream = provider.generate_stream(&model_ref, request).await?;
    while let Some(event) = stream.next().await {
        match event? {
            StreamEvent::Part {
                index,
                part:
                    Part::Image {
                        source: MediaSource::Url { url, .. },
                    },
            } => println!("image-stream: index={index} url={url}"),
            StreamEvent::Part { index, .. } => {
                println!("image-stream: index={index} non-image part");
            }
            StreamEvent::End { finish } => println!("image-stream: finish={finish:?}"),
            _ => {}
        }
    }
    let answer = stream.result()?;
    println!(
        "image-stream: model={} parts={} warnings={:?}",
        answer.model,
        answer.message.content.0.len(),
        answer
            .warnings
            .iter()
            .map(|warning| warning.code.as_str())
            .collect::<Vec<_>>()
    );
    Ok(())
}

async fn speech_whole(provider: &Provider, model: &str, voice: &str) -> ExampleResult {
    let mut options = SpeechOptions::new(voice);
    options.audio_setting = Some(AudioSetting {
        format: Some(AudioFormat::Mp3),
        sample_rate: Some(32_000),
        bitrate: Some(128_000),
        channel: Some(1),
    });
    options.output_format = Some(SpeechOutputFormat::Hex);
    options.subtitle_enable = Some(true);
    options.subtitle_type = Some(SubtitleType::Sentence);
    let model_ref = ModelRef::new(model)?;
    let mut request = ModelRequest {
        messages: vec![purr_kit::Message::user(
            "Purr-kit speaks through the application, not for it.",
        )]
        .into(),
        output: Some(PartKind::Audio),
        ..ModelRequest::default()
    };
    request.options.insert(options);
    let answer = provider.generate(&model_ref, request).await?;
    report_speech("speech", &answer);
    Ok(())
}

async fn speech_stream(provider: &Provider, model: &str, voice: &str) -> ExampleResult {
    let mut options = SpeechOptions::new(voice);
    options.audio_setting = Some(AudioSetting {
        format: Some(AudioFormat::Mp3),
        sample_rate: Some(32_000),
        bitrate: Some(128_000),
        channel: Some(1),
    });
    options.subtitle_enable = Some(true);
    options.subtitle_type = Some(SubtitleType::WordStreaming);
    let model_ref = ModelRef::new(model)?;
    let mut request = ModelRequest {
        messages: vec![purr_kit::Message::user(
            "The first sentence. The second sentence.",
        )]
        .into(),
        output: Some(PartKind::Audio),
        ..ModelRequest::default()
    };
    request.options.insert(options);
    let mut stream = provider.generate_stream(&model_ref, request).await?;
    let mut chunks = 0usize;
    let mut bytes = 0usize;
    while let Some(event) = stream.next().await {
        match event? {
            StreamEvent::Chunk { bytes: chunk, .. } => {
                chunks += 1;
                bytes += chunk.len();
            }
            StreamEvent::End { finish } => println!("speech-stream: finish={finish:?}"),
            _ => {}
        }
    }
    let answer = stream.result()?;
    println!("speech-stream: chunks={chunks} chunk_bytes={bytes}");
    report_speech("speech-stream", &answer);
    Ok(())
}

fn report_speech(label: &str, answer: &purr_kit::inference::GenerateResponse) {
    let mut audio_bytes = 0usize;
    let mut subtitles = 0usize;
    let mut duration = None;
    for part in &answer.message.content.0 {
        match part {
            Part::Audio {
                source: MediaSource::Inline { bytes, media_type },
                duration_millis,
                ..
            } => {
                audio_bytes += bytes.len();
                duration = *duration_millis;
                println!("{label}: audio media_type={media_type}");
            }
            Part::Data { value, .. }
                if value
                    .get("subtitles")
                    .and_then(|items| items.as_array())
                    .is_some() =>
            {
                subtitles += value["subtitles"]
                    .as_array()
                    .map(Vec::len)
                    .unwrap_or_default();
            }
            _ => {}
        }
    }
    println!(
        "{label}: model={} audio_bytes={audio_bytes} duration_ms={duration:?} \
         characters={:?} subtitles={subtitles} warnings={:?}",
        answer.model,
        answer.outcome.usage.work.get(&WorkKind::InputCharacters),
        answer
            .warnings
            .iter()
            .map(|warning| warning.code.as_str())
            .collect::<Vec<_>>()
    );
}
