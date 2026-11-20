// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The compact tokenizer against the reference `tokenizers` crate: the same ids on every text.
//! Set `CMBD_VOCAB_JSON` to the EmbeddingGemma 2 `tokenizer.json`; without it the tests return.

use cmbd_tokens::{CompactTokens, Tokens};

fn both() -> Option<(CompactTokens, Tokens)> {
    let path = std::env::var("CMBD_VOCAB_JSON").ok()?;
    Some((
        CompactTokens::from_file(&path).unwrap(),
        Tokens::from_file(&path).unwrap(),
    ))
}

fn corpus() -> Vec<String> {
    let texts: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../../../fixtures/texts.json")).unwrap();
    let mut v: Vec<String> = texts
        .iter()
        .map(|t| t["text"].as_str().unwrap().to_owned())
        .collect();
    let stress = [
        "",
        " ",
        "  two  spaces   and\ttabs\nnewlines\r\nand\n\n\n\nblank lines",
        "title: none | text: Pflegefachfrau 80-100% | Spital Zürich ZH | full-time | de",
        "# Heading\n\n- item one\n- item two\n\nParagraph with “quotes”, em—dashes, and … ellipsis.",
        "emoji 🙂👩‍💻 and CJK 日本語のテキスト and Arabic العربية and Thai ภาษาไทย",
        "private use \u{e000} and combining e\u{301} and zero width\u{200b}joiner and NBSP\u{a0}here",
        "literal special tokens <mask> and <pad> and <bos> in the middle<eos>of text",
        "<unused0> <start_of_turn>user hi<end_of_turn>",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "ÄÖÜäöüß éèêàçùœ ñ ì ò — Müller-Lüdenscheid GmbH & Co. KG (CHF 120’000.–)",
        "https://example.com/jobs/12345?utm_source=x&ref=y#frag mailto:a@b.ch",
        "0123456789 3.14159 1'000'000 +41 44 123 45 67",
    ];
    v.extend(stress.iter().map(|s| (*s).to_owned()));
    // Long, repetitive and mixed-language: the fixtures joined, shifted, and with every line break kind.
    let joined = v.join(" ");
    v.push(joined.clone());
    v.push(joined.replace(' ', "\n"));
    v.push(joined.replace(". ", ".\n\n"));
    v
}

#[test]
fn ids_equal_the_reference_on_every_text() {
    let Some((compact, reference)) = both() else {
        return;
    };
    for t in corpus() {
        assert_eq!(compact.encode(&t), reference.encode(&t), "text: {t:?}");
    }
}

#[test]
fn counts_equal_the_reference() {
    let Some((compact, reference)) = both() else {
        return;
    };
    use cmbd::TokenCounter;
    for t in corpus() {
        assert_eq!(compact.count(&t), reference.count(&t));
    }
}

#[test]
fn the_compact_tokenizer_holds_little_memory() {
    let Some((_, _)) = both() else { return };
    // Resident set after loading only the compact one, in a fresh process-independent way: the
    // structure is a map of single characters plus a sorted merge array.
    let path = std::env::var("CMBD_VOCAB_JSON").unwrap();
    let before = rss_kib();
    let c = CompactTokens::from_file(path).unwrap();
    let after = rss_kib();
    // Other tests share the process; the bound is generous and still far below the reference.
    assert!(c.encode("x").len() == 3);
    assert!(
        after.saturating_sub(before) < 120 * 1024,
        "grew by {} KiB",
        after.saturating_sub(before)
    );
}

fn rss_kib() -> usize {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|n| n.parse().ok()))
        })
        .unwrap_or(0)
}
