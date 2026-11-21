// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The character bounds of `cmbd::CharCounter` against the real tokenizer. A bound that drifts (a
//! wrong table, a language the table does not cover) shows up here as a red test. Set
//! `CMBD_VOCAB_JSON` to the EmbeddingGemma 2 `tokenizer.json`; without it the tests return.

use cmbd::{CharCounter, ChunkConfig, MAX_TEXT_CHARS, TokenCounter, chunk};
use cmbd_tokens::CompactTokens;

fn tokens() -> Option<CompactTokens> {
    let path = std::env::var("CMBD_VOCAB_JSON").ok()?;
    Some(CompactTokens::from_file(path).unwrap())
}

fn fixtures() -> Vec<(String, String)> {
    let texts: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../../../fixtures/texts.json")).unwrap();
    texts
        .iter()
        .map(|t| {
            (
                t["lang"].as_str().unwrap().to_owned(),
                t["text"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

#[test]
fn the_estimate_is_close_to_the_real_count_for_every_table_language() {
    let Some(tok) = tokens() else { return };
    for lang in ["de", "en", "fr", "it"] {
        let (mut est, mut real) = (0usize, 0usize);
        for (l, t) in fixtures().iter().filter(|(l, _)| l == lang) {
            est += CharCounter::for_language(Some(l)).count(t);
            real += tok.count(t);
        }
        assert!(real > 0, "no fixtures for {lang}");
        let ratio = est as f64 / real as f64;
        // The bound is a median of long texts; short fixtures carry the two special tokens too.
        assert!(
            (0.6..=1.5).contains(&ratio),
            "{lang}: estimate {est} vs real {real} (ratio {ratio:.2})"
        );
    }
}

#[test]
fn chunks_cut_by_the_character_bound_stay_near_their_budget_in_real_tokens() {
    let Some(tok) = tokens() else { return };
    let fx = fixtures();
    for lang in ["de", "en", "fr", "it"] {
        let doc = fx
            .iter()
            .filter(|(l, _)| l == lang)
            .map(|(_, t)| t.as_str())
            .collect::<Vec<_>>()
            .repeat(6)
            .join("\n\n");
        let cc = CharCounter::for_language(Some(lang));
        let cfg = ChunkConfig {
            max_tokens: 100,
            overlap_tokens: 16,
            min_tokens: 30,
        };
        let out = chunk(&doc, &cc, &cfg);
        assert!(out.len() >= 3, "{lang}");
        for c in &out {
            let real = tok.count(c.text(&doc));
            assert!(
                real <= 2 * cfg.max_tokens,
                "{lang}: chunk {} has {real} real tokens",
                c.no
            );
            assert!(real <= 8192);
        }
        let mean =
            out.iter().map(|c| tok.count(c.text(&doc))).sum::<usize>() as f64 / out.len() as f64;
        assert!(
            (40.0..=140.0).contains(&mean),
            "{lang}: mean {mean:.0} real tokens per chunk"
        );
    }
}

#[test]
fn the_hard_cap_keeps_the_worst_text_under_the_model_limit() {
    let Some(tok) = tokens() else { return };
    // Worst cases for characters per token: CJK, emoji, long digit runs.
    for unit in ["日本語のテキスト", "🙂👩‍💻", "0123456789", "x"] {
        let text = unit.repeat(3 * MAX_TEXT_CHARS);
        let capped = cmbd::cap_text(&text);
        assert!(tok.count(capped) <= 8192, "{unit:?}: {}", tok.count(capped));
    }
}
