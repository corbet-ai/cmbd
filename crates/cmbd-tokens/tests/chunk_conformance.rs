// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The chunker against the model's real tokenizer. Set `CMBD_VOCAB_JSON` to the path of the
//! EmbeddingGemma 2 `tokenizer.json`; without it the tests return at once (the file is 32 MB and
//! is not in the repository).

use cmbd::{ChunkConfig, TokenCounter, chunk};
use cmbd_tokens::Tokens;

fn tokens() -> Option<Tokens> {
    let path = std::env::var("CMBD_VOCAB_JSON").ok()?;
    Some(Tokens::from_file(path).expect("tokenizer.json"))
}

/// Long documents from the fixture texts: sections made of the 50 short job texts (German, French,
/// Italian, English), a heading per group of ten.
fn documents() -> Vec<String> {
    let texts: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../../../fixtures/texts.json")).unwrap();
    let paras: Vec<String> = texts
        .iter()
        .map(|t| t["text"].as_str().unwrap().to_owned())
        .collect();
    let mut docs = Vec::new();
    for shift in [0usize, 7, 19] {
        let mut d = String::new();
        for (g, group) in paras
            .iter()
            .cycle()
            .skip(shift)
            .take(50)
            .collect::<Vec<_>>()
            .chunks(10)
            .enumerate()
        {
            d.push_str(&format!("# Abschnitt {g}\n\n"));
            for p in group {
                d.push_str(p);
                d.push_str("\n\n");
            }
        }
        docs.push(d);
    }
    // One flat paragraph, no structure at all: the sentence and word fallbacks.
    docs.push(paras.join(" "));
    docs
}

#[test]
fn every_chunk_fits_its_budget_by_the_real_tokenizer_and_nothing_is_lost() {
    let Some(tok) = tokens() else { return };
    for (max, overlap, min) in [
        (64usize, 16usize, 24usize),
        (128, 24, 48),
        (256, 32, 64),
        (384, 48, 96),
    ] {
        let cfg = ChunkConfig {
            max_tokens: max,
            overlap_tokens: overlap,
            min_tokens: min,
        };
        for doc in documents() {
            let out = chunk(&doc, &tok, &cfg);
            assert!(!out.is_empty());
            let mut covered = 0usize;
            for c in &out {
                let body = c.text(&doc);
                assert_eq!(tok.count(body), c.tokens);
                assert!(
                    c.tokens <= max,
                    "budget {max}: chunk {} has {} tokens",
                    c.no,
                    c.tokens
                );
                assert!(
                    doc[covered..c.new_from].trim().is_empty(),
                    "content skipped before chunk {}",
                    c.no
                );
                covered = c.span.end;
                if c.new_from > c.span.start {
                    assert!(tok.count(&doc[c.span.start..c.new_from]) <= overlap);
                }
            }
            assert!(doc[covered..].trim().is_empty(), "the tail is lost");
        }
    }
}

#[test]
fn a_text_that_fits_the_budget_is_one_chunk_by_the_real_tokenizer() {
    let Some(tok) = tokens() else { return };
    let t = "Für unsere medizinische Abteilung suchen wir eine diplomierte Pflegefachperson.";
    let n = tok.count(t);
    let one = chunk(
        t,
        &tok,
        &ChunkConfig {
            max_tokens: n,
            overlap_tokens: 8,
            min_tokens: 4,
        },
    );
    assert_eq!(one.len(), 1);
    // One token less than it needs: it must be cut.
    let two = chunk(
        t,
        &tok,
        &ChunkConfig {
            max_tokens: n - 1,
            overlap_tokens: 0,
            min_tokens: 1,
        },
    );
    assert!(two.len() >= 2);
}

#[test]
fn counts_include_the_two_special_tokens_like_the_local_backend() {
    let Some(tok) = tokens() else { return };
    assert_eq!(tok.count(""), 2);
    assert_eq!(tok.encode("Pflege").len(), tok.count("Pflege"));
}
