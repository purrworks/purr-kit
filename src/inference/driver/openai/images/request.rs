//! A prompt, and the two bodies that carry it.

use serde_json::{Map, Value, json};

use super::options::{
    ImageBackground, ImageEditOptions, ImageModeration, ImageQuality, ImagesOptions, InputFidelity,
};
use crate::error::{Error, Result};
use crate::inference::driver::openai::config::Config;
use crate::inference::{ModelRef, ModelRequest, ProviderOptions};
use crate::message::{MediaSource, Message, Part, Role};

/// A request body, ready to send, and what the caller should be told about it.
pub(crate) struct PreparedImages {
    /// The JSON body, for `generations`.
    pub body: Option<Value>,
    /// The multipart body, for `edits`.
    pub form: Option<reqwest::multipart::Form>,
    /// The model reference the call resolved to.
    pub model: ModelRef,
}

/// The one sentence an image endpoint takes, out of the caller's messages.
///
/// Exactly one user message, and only prose in it: this wire has no field for a conversation, so the
/// alternative to refusing is inventing a flattening rule that the caller cannot see.
fn prompt_of(messages: &[Message]) -> Result<String> {
    let [message] = messages else {
        return Err(Error::invalid(
            "an image call synthesizes one string, and this one carries several messages",
        )
        .at("messages"));
    };
    if message.role != Role::User {
        return Err(Error::invalid("an image call takes one user message").at("messages[0]"));
    }
    let mut prompt = String::new();
    for (index, part) in message.content.0.iter().enumerate() {
        match part {
            Part::Text { text, .. } => prompt.push_str(text),
            other => {
                return Err(Error::unsupported(format!(
                    "image generation takes a prompt, not a {:?} part",
                    other.kind()
                ))
                .at(format!("messages[0].content[{index}]")));
            }
        }
    }
    if prompt.is_empty() {
        return Err(Error::invalid("an image call needs a prompt").at("messages[0]"));
    }
    Ok(prompt)
}

/// The images an edit takes, their content coordinates, and the sentence beside them.
fn edit_inputs(messages: &[Message]) -> Result<(Vec<(usize, MediaSource)>, String)> {
    let [message] = messages else {
        return Err(Error::invalid(
            "an edit takes one user message carrying its images and a prompt",
        )
        .at("messages"));
    };
    if message.role != Role::User {
        return Err(Error::invalid("an edit takes one user message").at("messages[0]"));
    }
    let mut images = Vec::new();
    let mut prompt: Option<String> = None;
    for (index, part) in message.content.0.iter().enumerate() {
        match part {
            Part::Image { source } => images.push((index, source.clone())),
            Part::Text { text, .. } => match prompt.as_mut() {
                Some(existing) => existing.push_str(text),
                None => prompt = Some(text.clone()),
            },
            other => {
                return Err(Error::unsupported(format!(
                    "an edit takes images and one prompt, not a {:?} part",
                    other.kind()
                ))
                .at(format!("messages[0].content[{index}]")));
            }
        }
    }
    let prompt = prompt.unwrap_or_default();
    if images.is_empty() {
        return Err(Error::invalid("an edit needs at least one image").at("messages[0]"));
    }
    if prompt.is_empty() {
        return Err(Error::invalid("an edit needs a prompt").at("messages[0]"));
    }
    Ok((images, prompt))
}

/// Refuse image option values the wire would reject before a request is spent.
fn validate_options(
    request_path: &str,
    n: Option<u32>,
    output_compression: Option<u32>,
    partial_images: Option<u32>,
) -> Result<()> {
    if let Some(count) = n
        && !(1..=10).contains(&count)
    {
        return Err(Error::invalid("an image count is an integer in 1..=10")
            .at(format!("{request_path}.n")));
    }
    if let Some(compression) = output_compression
        && compression > 100
    {
        return Err(
            Error::invalid("output_compression is an integer in 0..=100")
                .at(format!("{request_path}.output_compression")),
        );
    }
    if let Some(partial) = partial_images
        && partial > 3
    {
        return Err(Error::invalid("partial_images is an integer in 0..=3")
            .at(format!("{request_path}.partial_images")));
    }
    Ok(())
}

/// Build the body for a generation.
pub(crate) fn generations(
    model: &ModelRef,
    request: &ModelRequest,
    config: &Config,
    options: &ImagesOptions,
) -> Result<PreparedImages> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    validate_options(
        &format!("options.{}", ImagesOptions::ID),
        options.n,
        options.output_compression,
        options.partial_images,
    )?;
    let prompt = prompt_of(&request.messages)?;
    let mut body = Map::new();
    body.insert("model".to_owned(), json!(model.name()));
    body.insert("prompt".to_owned(), json!(prompt));
    if let Some(count) = options.n {
        body.insert("n".to_owned(), json!(count));
    }
    if let Some(size) = &options.size {
        body.insert("size".to_owned(), json!(size));
    }
    if let Some(quality) = options.quality {
        body.insert("quality".to_owned(), json!(quality_word(quality)));
    }
    if let Some(background) = options.background {
        body.insert("background".to_owned(), json!(background_word(background)));
    }
    if let Some(format) = options.output_format {
        body.insert("output_format".to_owned(), json!(format.wire()));
    }
    if let Some(compression) = options.output_compression {
        body.insert("output_compression".to_owned(), json!(compression));
    }
    if let Some(moderation) = options.moderation {
        body.insert(
            "moderation".to_owned(),
            json!(match moderation {
                ImageModeration::Low => "low",
                ImageModeration::Auto => "auto",
            }),
        );
    }
    if let Some(partial) = options.partial_images {
        body.insert("partial_images".to_owned(), json!(partial));
    }
    if let Some(identifier) = &options.safety_identifier {
        body.insert("safety_identifier".to_owned(), json!(identifier));
    }
    Ok(PreparedImages {
        body: Some(Value::Object(body)),
        form: None,
        model: model.clone(),
    })
}

/// The edit form a bench builds, so the payload cost is measurable.
#[doc(hidden)]
pub fn images_form_for_bench(
    model: &ModelRef,
    request: &ModelRequest,
) -> Option<reqwest::multipart::Form> {
    let config = crate::inference::driver::openai::config::Config::new(
        crate::inference::driver::Auth::Bearer("bench".to_owned()),
        Default::default(),
    );
    let options = request
        .options
        .get::<crate::inference::driver::openai::ImageEditOptions>()
        .cloned()
        .unwrap_or_default();
    edits(model, request, &config, &options).ok()?.form
}

/// Build the multipart body for an edit.
pub(crate) fn edits(
    model: &ModelRef,
    request: &ModelRequest,
    config: &Config,
    options: &ImageEditOptions,
) -> Result<PreparedImages> {
    crate::inference::driver::model::check_model(model, config.vendor())?;
    validate_options(
        &format!("options.{}", ImageEditOptions::ID),
        options.n,
        options.output_compression,
        options.partial_images,
    )?;
    let (images, prompt) = edit_inputs(&request.messages)?;
    let mut uploads = Vec::with_capacity(images.len());
    for (part_index, source) in &images {
        uploads.push(inline(
            source,
            format!("messages[0].content[{part_index}]"),
        )?);
    }
    let mask = match &options.mask {
        Some(mask) => Some(inline(mask, "options.mask".to_owned())?),
        None => None,
    };
    let mut form = reqwest::multipart::Form::new()
        .text("model", model.name().to_owned())
        .text("prompt", prompt);
    for (index, upload) in uploads.iter().enumerate() {
        form = form.part(
            "image[]",
            reqwest::multipart::Part::bytes(upload.bytes.to_owned())
                .file_name(file_name(index, upload.extension))
                .mime_str(upload.media_type)
                .map_err(|_| {
                    Error::invalid(format!("{:?} is not a media type", upload.media_type))
                        .at(upload.at.clone())
                })?,
        );
    }
    if let Some(upload) = mask {
        form = form.part(
            "mask",
            reqwest::multipart::Part::bytes(upload.bytes.to_owned())
                .file_name(format!("mask.{}", upload.extension))
                .mime_str(upload.media_type)
                .map_err(|_| {
                    Error::invalid(format!("{:?} is not a media type", upload.media_type))
                        .at(upload.at)
                })?,
        );
    }
    if let Some(count) = options.n {
        form = form.text("n", count.to_string());
    }
    if let Some(size) = &options.size {
        form = form.text("size", size.clone());
    }
    if let Some(quality) = options.quality {
        form = form.text("quality", quality_word(quality).to_owned());
    }
    if let Some(background) = options.background {
        form = form.text("background", background_word(background).to_owned());
    }
    if let Some(format) = options.output_format {
        form = form.text("output_format", format.wire().to_owned());
    }
    if let Some(compression) = options.output_compression {
        form = form.text("output_compression", compression.to_string());
    }
    if let Some(partial) = options.partial_images {
        form = form.text("partial_images", partial.to_string());
    }
    if let Some(fidelity) = options.input_fidelity {
        form = form.text(
            "input_fidelity",
            match fidelity {
                InputFidelity::High => "high",
                InputFidelity::Low => "low",
            }
            .to_owned(),
        );
    }
    if let Some(identifier) = &options.safety_identifier {
        form = form.text("safety_identifier", identifier.clone());
    }
    Ok(PreparedImages {
        body: None,
        form: Some(form),
        model: model.clone(),
    })
}

/// One validated inline upload, before it becomes a multipart part.
struct Upload<'a> {
    /// The content coordinate that names this upload in a refusal.
    at: String,
    /// The bytes the caller supplied; borrowed so a real image is copied only into `reqwest`.
    bytes: &'a [u8],
    /// The media type exactly as the caller wrote it, for the part's `Content-Type`.
    media_type: &'a str,
    /// The extension its essence names, for the part's file name.
    extension: &'static str,
}

/// One inline source, by reference: the payload stays where the caller put it.
///
/// Borrowed because an `Arc<[Message]>` keeps the conversation alive, so the caller's buffer is not
/// cloned per route — a real image is megabytes. `reqwest` needs a `'static` body and takes an
/// owned copy where the form is built, at the one place that cost is unavoidable.
fn inline<'a>(source: &'a MediaSource, at: String) -> Result<Upload<'a>> {
    match source {
        MediaSource::Inline { media_type, bytes } => {
            if bytes.is_empty() {
                return Err(Error::invalid("an uploaded image carries no bytes").at(at));
            }
            let extension = extension(media_type, &at)?;
            Ok(Upload {
                at,
                bytes: bytes.as_slice(),
                media_type: media_type.as_str(),
                extension,
            })
        }
        MediaSource::Url { .. } => Err(Error::unsupported(
            "an upload takes bytes; fetching a URL would be a second network door this crate does not open",
        )
        .at(at)),
    }
}

/// A file name the wire will accept, derived from the extension its media type names.
fn file_name(index: usize, extension: &str) -> String {
    format!("image{index}.{extension}")
}

/// The extension a media type's essence names, for the file name a multipart part must carry.
///
/// The essence is the part before the first `;`, trimmed and ASCII-lowercased: media types are
/// case-insensitive and parameters do not change the container. The wire takes png, jpeg, webp, gif
/// and svg+xml; a made-up extension would send a container the provider refuses, so anything else is
/// refused where the media type was written down.
fn extension(media_type: &str, at: &str) -> Result<&'static str> {
    let essence = media_type
        .split(';')
        .next()
        .unwrap_or(media_type)
        .trim()
        .to_ascii_lowercase();
    let Some((kind, subtype)) = essence.split_once('/') else {
        return Err(
            Error::invalid(format!("{media_type:?} is not a media type")).at(at.to_owned()),
        );
    };
    if kind != "image"
        || subtype.is_empty()
        || subtype.contains('*')
        || !subtype.bytes().all(is_mime_token)
    {
        return Err(Error::invalid(format!(
            "an uploaded image must carry a concrete image media type, not {media_type:?}"
        ))
        .at(at.to_owned()));
    }
    match essence.as_str() {
        "image/png" => Ok("png"),
        "image/jpeg" => Ok("jpg"),
        "image/webp" => Ok("webp"),
        "image/gif" => Ok("gif"),
        "image/svg+xml" => Ok("svg"),
        _ => Err(Error::unsupported(format!(
            "this wire edits png, jpeg, webp, gif or svg+xml images, and {media_type:?} is none of them"
        ))
        .at(at.to_owned())),
    }
}

/// Whether a byte may appear in a MIME token.
fn is_mime_token(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// How much effort, in wire words.
const fn quality_word(quality: ImageQuality) -> &'static str {
    match quality {
        ImageQuality::Auto => "auto",
        ImageQuality::Standard => "standard",
        ImageQuality::Low => "low",
        ImageQuality::Medium => "medium",
        ImageQuality::High => "high",
        ImageQuality::Xhigh => "xhigh",
        ImageQuality::Max => "max",
        ImageQuality::Hd => "hd",
    }
}

/// What sits behind the subject, in wire words.
const fn background_word(background: ImageBackground) -> &'static str {
    match background {
        ImageBackground::Transparent => "transparent",
        ImageBackground::Opaque => "opaque",
        ImageBackground::Auto => "auto",
    }
}
