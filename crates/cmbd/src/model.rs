// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

use crate::{Error, Result};

/// Static description of an embedding model.
#[derive(Clone, Debug)]
pub struct ModelPreset {
    /// Canonical model id, the same on every backend (Hugging Face style).
    pub id: &'static str,
    /// Native output width.
    pub dims: u32,
    /// Widths reachable by Matryoshka truncation (includes the native width).
    pub matryoshka: &'static [u32],
    /// Context window in tokens.
    pub max_tokens: u32,
    /// Id of this model on Cloudflare Workers AI, when offered.
    pub cloudflare_id: Option<&'static str>,
}

/// EmbeddingGemma 2 (Google DeepMind, Apache-2.0): 768 dimensions,
/// Matryoshka 512/256/128, 8,192-token context. Our default uses no task
/// prefix; the prescribed prefixes are available as [`crate::Prompt`].
pub const EMBEDDING_GEMMA_2: ModelPreset = ModelPreset {
    id: "google/embeddinggemma-2",
    dims: 768,
    matryoshka: &[768, 512, 256, 128],
    max_tokens: 8192,
    cloudflare_id: Some("@cf/google/embeddinggemma-2"),
};

/// The one model every cmbd backend serves and every fleet vector is made
/// with. Backends take no model argument: there is no other default and no
/// fallback. Other presets may be added, only ever as explicit choices.
pub const FLEET_MODEL: &ModelPreset = &EMBEDDING_GEMMA_2;

impl ModelPreset {
    /// Look a preset up by canonical id.
    pub fn by_id(id: &str) -> Option<&'static ModelPreset> {
        [&EMBEDDING_GEMMA_2].into_iter().find(|p| p.id == id)
    }

    pub fn check_dims(&self, dims: u32) -> Result<()> {
        if self.matryoshka.contains(&dims) {
            Ok(())
        } else {
            Err(Error::Unsupported(format!(
                "{} offers widths {:?}, not {dims}",
                self.id, self.matryoshka
            )))
        }
    }
}
