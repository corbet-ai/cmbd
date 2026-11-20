// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

use super::*;

/// One token per whitespace-separated word: deterministic and tokenizer-free. The real-tokenizer
/// conformance test lives in `cmbd-tokens`.
pub struct Words;
impl TokenCounter for Words {
    fn count(&self, text: &str) -> usize {
        text.split_whitespace().count()
    }
}

fn words(n: usize, tag: &str) -> String {
    (0..n)
        .map(|i| format!("{tag}{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn cfg(max: usize, overlap: usize, min: usize) -> ChunkConfig {
    ChunkConfig {
        max_tokens: max,
        overlap_tokens: overlap,
        min_tokens: min,
    }
}

/// Checks the guarantees every conformance run checks.
pub fn check_invariants(text: &str, counter: &dyn TokenCounter, c: &ChunkConfig, out: &[Chunk]) {
    assert!(!out.is_empty());
    let mut covered_to = 0usize;
    for (k, ch) in out.iter().enumerate() {
        assert_eq!(ch.no, k);
        assert!(text.is_char_boundary(ch.span.start) && text.is_char_boundary(ch.span.end));
        assert!(ch.span.start <= ch.new_from && ch.new_from < ch.span.end);
        assert_eq!(ch.tokens, counter.count(ch.text(text)));
        assert!(!ch.over_budget(c) || single_word(ch, text));
        // The new parts tile the content: only whitespace lies between them.
        assert!(
            text[covered_to..ch.new_from].trim().is_empty(),
            "chunk {k} skips content: {:?}",
            &text[covered_to..ch.new_from]
        );
        covered_to = ch.span.end;
        // The overlap is whole content, within budget.
        if ch.new_from > ch.span.start {
            assert!(counter.count(&text[ch.span.start..ch.new_from]) <= c.overlap_tokens);
            assert!(k > 0 && ch.span.start >= out[k - 1].new_from);
        }
    }
    assert!(text[covered_to..].trim().is_empty(), "the tail is lost");
}

fn single_word(ch: &Chunk, text: &str) -> bool {
    ch.text(text).split_whitespace().count() == 1
}

#[test]
fn a_text_within_budget_is_one_chunk() {
    let t = words(50, "a");
    let out = chunk(&t, &Words, &cfg(64, 8, 10));
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].text(&t), t);
    check_invariants(&t, &Words, &cfg(64, 8, 10), &out);
}

#[test]
fn empty_and_blank_text_have_no_chunks() {
    assert!(chunk("", &Words, &ChunkConfig::default()).is_empty());
    assert!(chunk("  \n\n ", &Words, &ChunkConfig::default()).is_empty());
}

#[test]
fn paragraphs_are_kept_whole_and_packed() {
    let t = format!(
        "{}\n\n{}\n\n{}",
        words(40, "a"),
        words(40, "b"),
        words(40, "c")
    );
    let c = cfg(100, 0, 10);
    let out = chunk(&t, &Words, &c);
    check_invariants(&t, &Words, &c, &out);
    assert_eq!(
        out.len(),
        2,
        "two paragraphs fit one chunk, the third starts the next"
    );
    assert!(out[0].text(&t).ends_with("b39"));
    assert!(out[1].text(&t).starts_with("c0"));
}

#[test]
fn a_long_paragraph_is_cut_at_sentences() {
    let sentence = |k: usize| format!("{} end.", words(19, &format!("s{k}w")));
    let t = (0..10).map(sentence).collect::<Vec<_>>().join(" ");
    let c = cfg(50, 0, 10);
    let out = chunk(&t, &Words, &c);
    check_invariants(&t, &Words, &c, &out);
    assert!(out.len() >= 4);
    for ch in &out {
        assert!(
            ch.text(&t).ends_with("end."),
            "cut inside a sentence: {:?}",
            ch.text(&t)
        );
    }
}

#[test]
fn a_sentence_longer_than_the_budget_is_cut_at_words() {
    let t = words(250, "w");
    let c = cfg(100, 0, 10);
    let out = chunk(&t, &Words, &c);
    check_invariants(&t, &Words, &c, &out);
    assert_eq!(out.len(), 3);
}

#[test]
fn sections_close_chunks_and_carry_their_heading() {
    let t = format!(
        "# Tasks\n\n{}\n\n# Profile\n\n{}\n\n# Offer\n\n{}",
        words(80, "t"),
        words(80, "p"),
        words(80, "o")
    );
    let c = cfg(120, 20, 40);
    let out = chunk(&t, &Words, &c);
    check_invariants(&t, &Words, &c, &out);
    let heads: Vec<_> = out.iter().map(|c| c.heading.clone().unwrap()).collect();
    assert_eq!(heads, ["Tasks", "Profile", "Offer"]);
    // No chunk straddles a section boundary: each holds one section's words only.
    for ch in &out {
        let b = ch.text(&t);
        let kinds = ["t0", "p0", "o0"].iter().filter(|k| b.contains(*k)).count();
        assert_eq!(kinds, 1, "{b}");
    }
}

#[test]
fn a_tiny_section_joins_the_next_one() {
    let t = format!("# Intro\n\nHello there.\n\n# Tasks\n\n{}", words(60, "t"));
    let c = cfg(120, 0, 30);
    let out = chunk(&t, &Words, &c);
    check_invariants(&t, &Words, &c, &out);
    assert_eq!(out.len(), 1);
}

#[test]
fn the_overlap_repeats_whole_units_within_budget() {
    let t = (0..8)
        .map(|k| words(30, &format!("p{k}w")))
        .collect::<Vec<_>>()
        .join("\n\n");
    let c = cfg(70, 30, 10);
    let out = chunk(&t, &Words, &c);
    check_invariants(&t, &Words, &c, &out);
    assert!(out.len() >= 4);
    for pair in out.windows(2) {
        assert!(pair[1].new_from > pair[1].span.start, "overlap expected");
        // The overlap is exactly the last paragraph of the previous chunk.
        assert_eq!(
            &t[pair[1].span.start..pair[1].new_from].trim(),
            &t[..pair[1].new_from].rsplit("\n\n").nth(1).unwrap()
        );
    }
}

#[test]
fn no_overlap_when_it_leaves_no_room() {
    let t = format!("{}\n\n{}", words(60, "a"), words(60, "b"));
    let c = cfg(60, 40, 10);
    let out = chunk(&t, &Words, &c);
    check_invariants(&t, &Words, &c, &out);
    assert_eq!(out.len(), 2);
    assert_eq!(out[1].span.start, out[1].new_from);
}

#[test]
fn multibyte_text_is_never_cut_inside_a_character() {
    let t = "Müller führt öffentliche Aufträge für Fachkräfte. ".repeat(60);
    let c = cfg(40, 8, 10);
    let out = chunk(&t, &Words, &c);
    check_invariants(&t, &Words, &c, &out);
}

#[test]
fn the_result_is_deterministic() {
    let t = format!("# A\n\n{}\n\n# B\n\n{}", words(300, "x"), words(300, "y"));
    let c = ChunkConfig::default();
    assert_eq!(chunk(&t, &Words, &c), chunk(&t, &Words, &c));
}
