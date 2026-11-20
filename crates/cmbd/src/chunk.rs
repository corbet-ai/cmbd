// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Token-aware, section-aware chunking of one long text.
//!
//! The model's tokenizer decides every length (a [`TokenCounter`]); characters are never used.
//! The text is split at the boundaries the author gave it, in this order of preference: sections
//! (a line starting with `#` is a heading), paragraphs (blank-line separated), sentences, words.
//! Units are packed greedily up to [`ChunkConfig::max_tokens`], so a text that fits is one chunk
//! and a long one is cut at paragraph and sentence boundaries, not in the middle of a thought.
//! A chunk starts with the last whole units of the previous one (a small overlap) unless a section
//! boundary lies between them. Each [`Chunk`] names the heading it sits under, so the caller can
//! prefix a contextual header (a card for the whole document plus the heading) to every chunk:
//! the header is the caller's, and its tokens come out of `max_tokens` through
//! [`ChunkConfig::max_tokens`] (pass the body budget).
//!
//! Guarantees, checked by the conformance tests with the real tokenizer:
//! * every chunk counts at most `max_tokens` tokens (a single word that alone exceeds it is the one
//!   exception and is reported by [`Chunk::over_budget`]);
//! * the `new` parts of the chunks ([`Chunk::new_from`]..`span.end`) tile the text's non-blank
//!   content exactly once, in order: nothing is lost, nothing is repeated except the overlap;
//! * a text within budget is a single chunk;
//! * deterministic: same text, counter and config give the same chunks.

use std::ops::Range;

/// Version of the chunking algorithm. Stored next to every chunk vector: a change of the algorithm
/// is a change of this string, and vectors of different versions are re-made, not mixed.
pub const CHUNKER_VERSION: &str = "cmbd-chunk@1";

/// Counts the tokens of a text with the tokenizer of the model that will embed it.
pub trait TokenCounter {
    fn count(&self, text: &str) -> usize;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkConfig {
    /// Token budget of one chunk body (the caller subtracts its header from the model's limit).
    pub max_tokens: usize,
    /// Tokens of the previous chunk repeated at the start of the next (whole units only; 0 = none).
    pub overlap_tokens: usize,
    /// A chunk shorter than this is not closed at a section boundary: the next section joins it.
    pub min_tokens: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            overlap_tokens: 32,
            min_tokens: 64,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Position in the text, from 0.
    pub no: usize,
    /// Byte range of the whole chunk body in the source: the overlap, then the new content.
    pub span: Range<usize>,
    /// Where the new content starts (`span.start` when there is no overlap).
    pub new_from: usize,
    /// The nearest heading above the first new content (without its `#` marks), if any.
    pub heading: Option<String>,
    /// Tokens of the body as the counter counted it.
    pub tokens: usize,
}

impl Chunk {
    pub fn text<'a>(&self, source: &'a str) -> &'a str {
        &source[self.span.clone()]
    }

    /// True for the one case the budget cannot hold: a single unbreakable word above it.
    pub fn over_budget(&self, cfg: &ChunkConfig) -> bool {
        self.tokens > cfg.max_tokens
    }
}

#[derive(Clone, Debug)]
struct Unit {
    range: Range<usize>,
    heading: bool,
    /// Heading in force at this unit (the heading text itself for a heading unit).
    under: Option<usize>,
}

/// Splits `text` into chunks. See the module documentation.
pub fn chunk(text: &str, counter: &dyn TokenCounter, cfg: &ChunkConfig) -> Vec<Chunk> {
    let max = cfg.max_tokens.max(1);
    if text.trim().is_empty() {
        return Vec::new();
    }
    let (units, headings) = units_of(text, counter, max);
    let mut out: Vec<Chunk> = Vec::new();
    let mut i = 0usize;
    let mut overlap_from: Option<usize> = None; // unit index the overlap starts at
    while i < units.len() {
        let first_new = i;
        let mut start_unit = overlap_from.take().unwrap_or(first_new);
        let mut end = first_new; // exclusive
        let mut tokens = 0usize;
        while end < units.len() {
            let u = &units[end];
            if u.heading && end > first_new && tokens >= cfg.min_tokens {
                break; // a section boundary closes a chunk that is long enough
            }
            let mut cand = counter.count(&text[units[start_unit].range.start..u.range.end]);
            if cand > max && end == first_new && start_unit < first_new {
                // The overlap leaves no room for the first new unit: drop the overlap.
                start_unit = first_new;
                cand = counter.count(&text[u.range.clone()]);
            }
            if cand > max && end > first_new {
                break;
            }
            tokens = cand;
            end += 1;
            if tokens >= max {
                break;
            }
        }
        // `end > first_new` always holds: the first new unit is taken even if it alone is too long
        // (units are pre-split to fit, so only an unbreakable word can exceed the budget).
        let span = units[start_unit].range.start..units[end - 1].range.end;
        let heading = units[first_new]
            .under
            .map(|h| headings[h].clone())
            .filter(|h: &String| !h.is_empty());
        out.push(Chunk {
            no: out.len(),
            new_from: units[first_new].range.start,
            span,
            heading,
            tokens,
        });
        // Overlap for the next chunk: the last whole units of this one, within the overlap budget,
        // never across a section boundary.
        overlap_from = None;
        if cfg.overlap_tokens > 0 && end < units.len() && !units[end].heading {
            let mut o = end;
            while o > start_unit {
                let cand = o - 1;
                if units[cand].heading {
                    break;
                }
                let t = counter.count(&text[units[cand].range.start..units[end - 1].range.end]);
                if t > cfg.overlap_tokens {
                    break;
                }
                o = cand;
            }
            if o < end {
                overlap_from = Some(o);
            }
        }
        i = end;
    }
    out
}

/// Units in document order: headings, paragraphs, and the sentences or words of a paragraph that
/// alone would not fit `max`.
fn units_of(text: &str, counter: &dyn TokenCounter, max: usize) -> (Vec<Unit>, Vec<String>) {
    let mut units = Vec::new();
    let mut headings: Vec<String> = Vec::new();
    let mut current: Option<usize> = None;
    for (range, is_heading) in blocks(text) {
        if is_heading {
            let h = text[range.clone()]
                .trim_start_matches('#')
                .trim()
                .to_owned();
            headings.push(h);
            current = Some(headings.len() - 1);
            units.push(Unit {
                range,
                heading: true,
                under: current,
            });
            continue;
        }
        if counter.count(&text[range.clone()]) <= max {
            units.push(Unit {
                range,
                heading: false,
                under: current,
            });
            continue;
        }
        for s in split_fitting(text, range, counter, max) {
            units.push(Unit {
                range: s,
                heading: false,
                under: current,
            });
        }
    }
    (units, headings)
}

/// Blank-line separated blocks with their byte ranges (trimmed); a `#` line is a block of its own.
fn blocks(text: &str) -> Vec<(Range<usize>, bool)> {
    let mut out = Vec::new();
    let mut para: Option<usize> = None; // start of the open paragraph
    let mut para_end = 0usize;
    let mut pos = 0usize;
    let flush = |out: &mut Vec<(Range<usize>, bool)>, para: &mut Option<usize>, end: usize| {
        if let Some(s) = para.take() {
            out.push((s..end, false));
        }
    };
    for line in text.split_inclusive('\n') {
        let start = pos;
        pos += line.len();
        let body = line.trim_end_matches(['\n', '\r']);
        let trimmed = body.trim();
        if trimmed.is_empty() {
            flush(&mut out, &mut para, para_end);
            continue;
        }
        let lead = body.len() - body.trim_start().len();
        let s = start + lead;
        let e = start + lead + trimmed.len();
        if trimmed.starts_with('#') {
            flush(&mut out, &mut para, para_end);
            out.push((s..e, true));
        } else {
            if para.is_none() {
                para = Some(s);
            }
            para_end = e;
        }
    }
    flush(&mut out, &mut para, para_end);
    out
}

/// Cuts a block that does not fit into the largest runs of whole sentences that do; a sentence that
/// does not fit is cut into runs of whole words.
fn split_fitting(
    text: &str,
    range: Range<usize>,
    counter: &dyn TokenCounter,
    max: usize,
) -> Vec<Range<usize>> {
    let sentences = sentence_ranges(text, range);
    let mut out = Vec::new();
    let mut run: Option<Range<usize>> = None;
    for s in sentences {
        if counter.count(&text[s.clone()]) > max {
            if let Some(r) = run.take() {
                out.push(r);
            }
            out.extend(split_words(text, s, counter, max));
            continue;
        }
        match &run {
            Some(r) if counter.count(&text[r.start..s.end]) > max => {
                out.push(run.take().unwrap());
                run = Some(s);
            }
            Some(r) => run = Some(r.start..s.end),
            None => run = Some(s),
        }
    }
    if let Some(r) = run {
        out.push(r);
    }
    out
}

/// Sentence ranges: a cut after `.`, `!`, `?` or a line break when whitespace follows.
fn sentence_ranges(text: &str, range: Range<usize>) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let slice = &text[range.clone()];
    let mut start: Option<usize> = None;
    let mut prev: Option<(usize, char)> = None;
    for (i, c) in slice.char_indices() {
        if let Some((pi, pc)) = prev
            && c.is_whitespace()
            && (matches!(pc, '.' | '!' | '?' | '…') || c == '\n')
            && let Some(s) = start.take()
        {
            let end = if c == '\n' { i } else { pi + pc.len_utf8() };
            if end > s {
                out.push(range.start + s..range.start + end);
            }
        }
        if !c.is_whitespace() && start.is_none() {
            start = Some(i);
        }
        prev = Some((i, c));
    }
    if let Some(s) = start {
        let end = slice.trim_end().len();
        if end > s {
            out.push(range.start + s..range.start + end);
        }
    }
    out
}

fn split_words(
    text: &str,
    range: Range<usize>,
    counter: &dyn TokenCounter,
    max: usize,
) -> Vec<Range<usize>> {
    let slice = &text[range.clone()];
    let mut words: Vec<Range<usize>> = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in slice.char_indices() {
        if c.is_whitespace() {
            if let Some(s) = start.take() {
                words.push(range.start + s..range.start + i);
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        words.push(range.start + s..range.start + slice.len());
    }
    let mut out = Vec::new();
    let mut run: Option<Range<usize>> = None;
    for w in words {
        match &run {
            Some(r) if counter.count(&text[r.start..w.end]) > max => {
                out.push(run.take().unwrap());
                run = Some(w);
            }
            Some(r) => run = Some(r.start..w.end),
            None => run = Some(w),
        }
    }
    if let Some(r) = run {
        out.push(r);
    }
    out
}

#[cfg(test)]
mod tests;
