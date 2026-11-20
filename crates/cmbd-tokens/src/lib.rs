// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The model's own tokenizer as a [`cmbd::TokenCounter`], without the ONNX runtime.
//!
//! A caller that only has to know how long a text is for the model (to chunk it, to cap it, to
//! meter it) loads `tokenizer.json` of EmbeddingGemma 2 (the Hugging Face file, 32 MB) here. A count
//! includes the two special tokens the model adds, exactly as `cmbd-local` counts, so a budget
//! checked with this counter holds on every backend.

mod compact;
pub use compact::CompactTokens;

use std::path::Path;

use cmbd::{Error, Result, TokenCounter};
use tokenizers::Tokenizer;

pub struct Tokens {
    inner: Tokenizer,
}

impl Tokens {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let inner = Tokenizer::from_file(path.as_ref())
            .map_err(|e| Error::Backend(format!("tokenizer {}: {e}", path.as_ref().display())))?;
        Ok(Self { inner })
    }

    /// Token ids of `text` (with the special tokens), for callers that need more than a count.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.inner
            .encode(text, true)
            .map(|e| e.get_ids().to_vec())
            .unwrap_or_default()
    }
}

impl TokenCounter for Tokens {
    fn count(&self, text: &str) -> usize {
        self.inner
            .encode(text, true)
            .map(|e| e.get_ids().len())
            .unwrap_or_else(|_| text.len())
    }
}
