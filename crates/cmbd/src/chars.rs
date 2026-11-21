// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Length without a tokenizer: characters over a per-language bound.
//!
//! A process that cannot afford the tokenizer (it holds 19 MiB even in its compact form) still has to
//! cut long texts. [`CharCounter`] estimates a text's tokens as `ceil(chars / chars_per_token) + 2`
//! (the two special tokens), with one bound per language. The bounds are the median characters per
//! token that EmbeddingGemma 2's tokenizer measured on 8,000 rendered job-ad texts (cards and chunks;
//! the 1st percentile bound was tried and wastes about twice the vectors by under-filling every text).
//! A median bound is not a ceiling: a text can hold more tokens than estimated, so the budget is a
//! quality target, never the model's limit. The limit (8,192 tokens) is guaranteed separately by
//! [`MAX_TEXT_CHARS`]: no text longer than that is ever sent, and no text has fewer than one character
//! per token.
//!
//! Evaluated against the real tokenizer on a 1,998-ad corpus, the chunker with this counter retrieved
//! as well as the token chunker (title queries +0.000 MRR, title and place +0.004, tail sentences
//! -0.005, all inside the noise) at +1.1 % tokens.

use crate::TokenCounter;

/// Version of the table below. Callers store it next to their own card version: changing a bound is
/// changing the texts, and the vectors made under the old table are re-made, not mixed.
pub const CHAR_BOUNDS_VERSION: &str = "chars@1";

/// The longest text ever sent for embedding, in characters. One token covers at least one character,
/// so this keeps every text far under the model's 8,192-token limit whatever the language.
pub const MAX_TEXT_CHARS: usize = 7000;

/// Characters per token by language (primary subtag), median of the measured ratio.
pub const CHARS_PER_TOKEN: [(&str, f64); 4] = [("en", 4.7), ("de", 3.95), ("fr", 4.0), ("it", 4.0)];

/// The bound for a language that is not in the table, or not known: the lowest one, so the text is
/// never over-filled for want of knowing the language.
pub const DEFAULT_CHARS_PER_TOKEN: f64 = 3.95;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharCounter {
    chars_per_token: f64,
}

impl CharCounter {
    /// A counter with an explicit bound (at least 1 character per token).
    pub fn new(chars_per_token: f64) -> Self {
        Self {
            chars_per_token: chars_per_token.max(1.0),
        }
    }

    /// The counter for a BCP 47 language code (`de`, `de-CH`, `EN`); `None` or unknown: the default.
    pub fn for_language(lang: Option<&str>) -> Self {
        let primary = lang
            .and_then(|l| l.split(['-', '_']).next())
            .map(str::to_ascii_lowercase);
        let bound = primary
            .as_deref()
            .and_then(|p| CHARS_PER_TOKEN.iter().find(|(l, _)| *l == p))
            .map_or(DEFAULT_CHARS_PER_TOKEN, |(_, b)| *b);
        Self::new(bound)
    }

    pub fn chars_per_token(&self) -> f64 {
        self.chars_per_token
    }
}

impl TokenCounter for CharCounter {
    fn count(&self, text: &str) -> usize {
        (text.chars().count() as f64 / self.chars_per_token).ceil() as usize + 2
    }
}

/// `text` cut to at most [`MAX_TEXT_CHARS`] characters, at a character boundary.
pub fn cap_text(text: &str) -> &str {
    match text.char_indices().nth(MAX_TEXT_CHARS) {
        Some((i, _)) => &text[..i],
        None => text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_estimate_is_ceil_chars_over_bound_plus_the_two_special_tokens() {
        let c = CharCounter::new(4.0);
        assert_eq!(c.count(""), 2);
        assert_eq!(c.count("abcd"), 3);
        assert_eq!(c.count("abcde"), 4);
        assert_eq!(c.count(&"x".repeat(400)), 102);
    }

    #[test]
    fn characters_not_bytes_are_counted() {
        let c = CharCounter::new(4.0);
        assert_eq!(c.count("üüüü"), c.count("uuuu"));
    }

    #[test]
    fn the_table_is_the_published_one() {
        assert_eq!(CHAR_BOUNDS_VERSION, "chars@1");
        assert_eq!(CharCounter::for_language(Some("en")).chars_per_token(), 4.7);
        assert_eq!(
            CharCounter::for_language(Some("de")).chars_per_token(),
            3.95
        );
        assert_eq!(CharCounter::for_language(Some("fr")).chars_per_token(), 4.0);
        assert_eq!(CharCounter::for_language(Some("it")).chars_per_token(), 4.0);
    }

    #[test]
    fn languages_match_on_the_primary_subtag_and_unknown_ones_get_the_lowest_bound() {
        assert_eq!(
            CharCounter::for_language(Some("de-CH")),
            CharCounter::for_language(Some("de"))
        );
        assert_eq!(
            CharCounter::for_language(Some("EN_gb")),
            CharCounter::for_language(Some("en"))
        );
        for l in [None, Some("und"), Some("ja"), Some("")] {
            assert_eq!(
                CharCounter::for_language(l).chars_per_token(),
                DEFAULT_CHARS_PER_TOKEN
            );
        }
        let lowest = CHARS_PER_TOKEN
            .iter()
            .map(|(_, b)| *b)
            .fold(f64::MAX, f64::min);
        assert_eq!(DEFAULT_CHARS_PER_TOKEN, lowest);
    }

    #[test]
    fn a_bound_below_one_character_per_token_is_raised_to_one() {
        assert_eq!(CharCounter::new(0.1).chars_per_token(), 1.0);
    }

    #[test]
    fn cap_text_cuts_at_a_character_boundary_and_leaves_short_text_alone() {
        let short = "kurz";
        assert_eq!(cap_text(short), short);
        let long = "ä".repeat(MAX_TEXT_CHARS + 50);
        let cut = cap_text(&long);
        assert_eq!(cut.chars().count(), MAX_TEXT_CHARS);
        assert!(long.starts_with(cut));
        let exact = "x".repeat(MAX_TEXT_CHARS);
        assert_eq!(cap_text(&exact).len(), MAX_TEXT_CHARS);
    }

    #[test]
    fn the_chunker_runs_on_the_counter() {
        use crate::{ChunkConfig, chunk};
        let text = (0..40)
            .map(|i| format!("Absatz {i}: {}", "Wort ".repeat(30)))
            .collect::<Vec<_>>()
            .join("\n\n");
        let c = CharCounter::for_language(Some("de"));
        let cfg = ChunkConfig {
            max_tokens: 100,
            overlap_tokens: 16,
            min_tokens: 30,
        };
        let out = chunk(&text, &c, &cfg);
        assert!(out.len() > 5);
        assert!(
            out.iter().all(|k| k.tokens <= 100),
            "{:?}",
            out.iter().map(|k| k.tokens).collect::<Vec<_>>()
        );
    }
}
