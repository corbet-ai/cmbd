// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! cmbd: embeddings with interchangeable backends.
//!
//! The crate defines the backend-neutral [`Embedder`] trait and the
//! [`Vector`] type, which always carries its [`Provenance`]. Callers compare
//! vectors through [`Vector::cosine`], which refuses vectors that are not
//! [`Provenance::comparable`]; a vector's width is never the criterion.
//!
//! Backends live in sibling crates (`cmbd-cloudflare`, `cmbd-local`) and the
//! browser package `packages/cmbd-web`.

mod chars;
mod chunk;
mod error;
mod file;
mod meter;
mod model;
mod prompt;
mod vector;

pub use chars::{
    CHAR_BOUNDS_VERSION, CHARS_PER_TOKEN, CharCounter, DEFAULT_CHARS_PER_TOKEN, MAX_TEXT_CHARS,
    cap_text,
};
pub use chunk::{CHUNKER_VERSION, Chunk, ChunkConfig, TokenCounter, chunk};
pub use error::{Error, Result};
pub use file::{VectorSet, read_set, write_set};
pub use meter::{Cost, Meter, NoMeter};
pub use model::{EMBEDDING_GEMMA_2, FLEET_MODEL, ModelPreset};
pub use prompt::{Prompt, PromptScheme};
pub use vector::{Format, Provenance, Vector};

/// Options for one `embed` call.
#[derive(Clone, Debug)]
pub struct EmbedOptions {
    /// Task prefix applied to every text of the call. Default: [`Prompt::None`].
    pub prompt: Prompt,
    /// Matryoshka truncation applied after embedding (and renormalised).
    /// `None` keeps the model's native width.
    pub dims: Option<u32>,
    /// Numeric format of the returned vectors.
    pub format: Format,
    /// Input truncation in tokens; `None` = the model's context window.
    /// Recorded in provenance; vectors with different limits do not compare.
    pub max_tokens: Option<u32>,
}

impl Default for EmbedOptions {
    fn default() -> Self {
        Self {
            prompt: Prompt::None,
            dims: None,
            format: Format::F32,
            max_tokens: None,
        }
    }
}

/// The result of one `embed` call.
#[derive(Clone, Debug)]
pub struct Embedded {
    /// One vector per input text, in input order.
    pub vectors: Vec<Vector>,
    /// Metered cost of the call, when the backend meters (Workers AI does).
    pub cost: Option<Cost>,
}

/// A backend that turns texts into vectors.
///
/// Implementations return vectors of the backend model's native width that
/// are L2-normalised; [`EmbedOptions::dims`] and [`EmbedOptions::format`] are
/// applied by [`finish`], which every backend calls on its raw output.
pub trait Embedder {
    /// The model this embedder serves.
    fn preset(&self) -> &ModelPreset;
    /// Backend identifier recorded in provenance, e.g. `cloudflare`, `onnx-q4`.
    fn backend(&self) -> &str;
    /// Embed a batch of texts. An empty batch returns an empty result.
    fn embed(&self, texts: &[&str], options: &EmbedOptions) -> Result<Embedded>;
}

/// Shared post-processing for backends: wrap a raw, native-width f32 vector
/// in provenance, truncate (with renormalisation) and convert the format.
pub fn finish(
    preset: &ModelPreset,
    backend: &str,
    backend_model: Option<&str>,
    options: &EmbedOptions,
    raw: Vec<f32>,
) -> Result<Vector> {
    let native = preset.dims;
    if raw.len() != native as usize {
        return Err(Error::Backend(format!(
            "backend returned {} dimensions, model {} has {}",
            raw.len(),
            preset.id,
            native
        )));
    }
    let mut v = Vector::new_f32(
        Provenance {
            model: preset.id.to_string(),
            backend: backend.to_string(),
            backend_model: backend_model.map(str::to_string),
            prompt: options.prompt.id().to_string(),
            truncation: options.max_tokens.unwrap_or(preset.max_tokens),
            dims: native,
            format: Format::F32,
        },
        raw,
    );
    if let Some(d) = options.dims {
        preset.check_dims(d)?;
        if d != native {
            v = v.truncate(d)?;
        }
    }
    v = v.renormalised();
    match options.format {
        Format::F32 => Ok(v),
        f => v.convert(f),
    }
}
