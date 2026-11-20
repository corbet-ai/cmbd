// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! A compact, exact re-implementation of the EmbeddingGemma 2 tokenizer (SentencePiece-style BPE
//! with byte fallback), for processes that must count tokens in a few megabytes.
//!
//! The reference `tokenizers` crate keeps the whole vocabulary and merge table as strings and holds
//! about 280 MiB for this model. This one parses `tokenizer.json` once, keeps only what encoding
//! needs (the id of every single-character token, the byte-fallback ids and the merge table as a
//! sorted array of integers), drops the rest and holds a few MiB. It is checked token for token
//! against `tokenizers` in the conformance tests: same ids on every text, or it is a bug here.
//!
//! The pipeline it implements (from the file's `normalizer`, `pre_tokenizer` and `model`): added
//! tokens such as `<mask>` are cut out of the raw text first; spaces become `▁`; the rest of the
//! text is one BPE word (the file's split pattern is a space, which the normalizer has already
//! replaced); characters that have no token are written as their UTF-8 bytes `<0xNN>`, and as the
//! unknown token when even a byte is missing (consecutive unknowns fuse). `<bos>` and `<eos>` frame
//! the result.

use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::io::Read;
use std::path::Path;

use cmbd::{Error, Result, TokenCounter};
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};

#[derive(Debug)]
pub struct CompactTokens {
    /// Token id of every single-character token.
    chars: HashMap<char, u32>,
    /// Token ids of `<0x00>`..`<0xFF>` (byte fallback), where the vocabulary has them.
    bytes: [Option<u32>; 256],
    unk: Option<u32>,
    bos: u32,
    eos: u32,
    /// Added tokens (`<pad>`, `<mask>`, ...): literal text cut out of the input before anything else.
    added: Vec<(String, u32)>,
    /// `(left << 32 | right)` with `(rank, merged id)`, sorted by the key.
    merges: Vec<(u64, u32, u32)>,
}

struct Raw {
    chars: HashMap<char, u32>,
    bytes: [Option<u32>; 256],
    unk: Option<u32>,
    merges: Vec<(u64, u32, u32)>,
    vocab_len: usize,
}

struct ModelSeed;

impl<'de> Visitor<'de> for ModelSeed {
    type Value = Raw;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("the tokenizer model")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Raw, A::Error> {
        let mut vocab: Option<HashMap<String, u32>> = None;
        let mut raw = Raw {
            chars: HashMap::new(),
            bytes: [None; 256],
            unk: None,
            merges: Vec::new(),
            vocab_len: 0,
        };
        let mut unk_token: Option<String> = None;
        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "unk_token" => unk_token = map.next_value::<Option<String>>()?,
                "vocab" => vocab = Some(map.next_value::<HashMap<String, u32>>()?),
                "merges" => {
                    let v = vocab
                        .as_ref()
                        .ok_or_else(|| de::Error::custom("merges before vocab"))?;
                    raw.merges = map.next_value_seed(MergesSeed(v))?;
                }
                _ => {
                    map.next_value::<de::IgnoredAny>()?;
                }
            }
        }
        let v = vocab.ok_or_else(|| de::Error::missing_field("vocab"))?;
        raw.vocab_len = v.len();
        for (tok, id) in &v {
            let mut it = tok.chars();
            if let (Some(c), None) = (it.next(), it.next()) {
                raw.chars.insert(c, *id);
            }
            if let Some(h) = tok.strip_prefix("<0x").and_then(|r| r.strip_suffix('>'))
                && h.len() == 2
                && let Ok(b) = u8::from_str_radix(h, 16)
            {
                raw.bytes[b as usize] = Some(*id);
            }
        }
        raw.unk = unk_token.and_then(|t| v.get(&t).copied());
        raw.merges.sort_unstable_by_key(|m| m.0);
        Ok(raw)
    }
}

struct MergesSeed<'a>(&'a HashMap<String, u32>);

impl<'de> de::DeserializeSeed<'de> for MergesSeed<'_> {
    type Value = Vec<(u64, u32, u32)>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> std::result::Result<Self::Value, D::Error> {
        struct V<'a>(&'a HashMap<String, u32>);
        impl<'de> Visitor<'de> for V<'_> {
            type Value = Vec<(u64, u32, u32)>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("the merge list")
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).max(1 << 19));
                let mut rank = 0u32;
                // Each merge is `[left, right]` (the 0.20 format) or `"left right"`.
                while let Some(m) = seq.next_element::<Merge>()? {
                    let (a, b) = (m.0, m.1);
                    let (Some(&ia), Some(&ib), Some(&im)) = (
                        self.0.get(&a),
                        self.0.get(&b),
                        self.0.get(&format!("{a}{b}")),
                    ) else {
                        return Err(de::Error::custom(format!(
                            "merge {a:?} {b:?} is not in the vocabulary"
                        )));
                    };
                    out.push((u64::from(ia) << 32 | u64::from(ib), rank, im));
                    rank += 1;
                }
                Ok(out)
            }
        }
        d.deserialize_seq(V(self.0))
    }
}

struct Merge(String, String);

impl<'de> de::Deserialize<'de> for Merge {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Merge;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a merge")
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut s: A,
            ) -> std::result::Result<Merge, A::Error> {
                let a = s
                    .next_element::<String>()?
                    .ok_or_else(|| de::Error::custom("short merge"))?;
                let b = s
                    .next_element::<String>()?
                    .ok_or_else(|| de::Error::custom("short merge"))?;
                Ok(Merge(a, b))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Merge, E> {
                let (a, b) = v
                    .split_once(' ')
                    .ok_or_else(|| de::Error::custom("bad merge"))?;
                Ok(Merge(a.to_owned(), b.to_owned()))
            }
        }
        d.deserialize_any(V)
    }
}

struct FileSeed;

impl<'de> Visitor<'de> for FileSeed {
    type Value = (Raw, Vec<(String, u32)>, Option<(u32, u32)>);
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("tokenizer.json")
    }
    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        #[derive(serde::Deserialize)]
        struct Added {
            id: u32,
            content: String,
        }
        struct ModelDe(Raw);
        impl<'de> de::Deserialize<'de> for ModelDe {
            fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
                d.deserialize_map(ModelSeed).map(ModelDe)
            }
        }
        let mut raw = None;
        let mut added: Vec<Added> = Vec::new();
        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "added_tokens" => added = map.next_value()?,
                "model" => raw = Some(map.next_value::<ModelDe>()?.0),
                _ => {
                    map.next_value::<de::IgnoredAny>()?;
                }
            }
        }
        let raw = raw.ok_or_else(|| de::Error::missing_field("model"))?;
        let find = |c: &str| added.iter().find(|a| a.content == c).map(|a| a.id);
        let frame = find("<bos>").zip(find("<eos>"));
        let list = added.into_iter().map(|a| (a.content, a.id)).collect();
        Ok((raw, list, frame))
    }
}

impl CompactTokens {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let f = std::fs::File::open(path.as_ref())
            .map_err(|e| Error::Backend(format!("tokenizer {}: {e}", path.as_ref().display())))?;
        Self::from_reader(std::io::BufReader::new(f))
    }

    pub fn from_reader(r: impl Read) -> Result<Self> {
        let mut de = serde_json::Deserializer::from_reader(r);
        let (raw, added, frame) = de
            .deserialize_map(FileSeed)
            .map_err(|e| Error::Backend(format!("tokenizer.json: {e}")))?;
        let (bos, eos) =
            frame.ok_or_else(|| Error::Backend("tokenizer.json has no <bos>/<eos>".into()))?;
        if raw.vocab_len == 0 || raw.merges.is_empty() {
            return Err(Error::Backend("tokenizer.json has no vocabulary".into()));
        }
        let mut added: Vec<(String, u32)> = added;
        // Longest first: a longer added token wins where two start at the same place.
        added.sort_by_key(|(c, _)| std::cmp::Reverse(c.len()));
        Ok(Self {
            chars: raw.chars,
            bytes: raw.bytes,
            unk: raw.unk,
            bos,
            eos,
            added,
            merges: raw.merges,
        })
    }

    /// Token ids of `text` with `<bos>` and `<eos>`, as `tokenizers` encodes it with special tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![self.bos];
        let mut rest = text;
        loop {
            // The earliest added token in `rest` (ties: the longest, they are sorted that way).
            let hit = self
                .added
                .iter()
                .filter_map(|(c, id)| rest.find(c.as_str()).map(|i| (i, c.len(), *id)))
                .min_by_key(|(i, len, _)| (*i, std::cmp::Reverse(*len)));
            match hit {
                Some((i, len, id)) => {
                    self.bpe(&rest[..i], &mut out);
                    out.push(id);
                    rest = &rest[i + len..];
                }
                None => {
                    self.bpe(rest, &mut out);
                    break;
                }
            }
        }
        out.push(self.eos);
        out
    }

    fn merge_of(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let key = u64::from(a) << 32 | u64::from(b);
        self.merges
            .binary_search_by_key(&key, |m| m.0)
            .ok()
            .map(|i| (self.merges[i].1, self.merges[i].2))
    }

    /// One BPE word (the normalised segment between added tokens).
    fn bpe(&self, segment: &str, out: &mut Vec<u32>) {
        if segment.is_empty() {
            return;
        }
        // Symbols: token ids, with the byte length they cover not needed; links as indexes.
        let mut ids: Vec<u32> = Vec::with_capacity(segment.len());
        let mut buf = [0u8; 4];
        for c in segment.chars() {
            let c = if c == ' ' { '\u{2581}' } else { c };
            if let Some(&id) = self.chars.get(&c) {
                ids.push(id);
                continue;
            }
            let bytes = c.encode_utf8(&mut buf).as_bytes();
            let fallback: Option<Vec<u32>> =
                bytes.iter().map(|&b| self.bytes[b as usize]).collect();
            match fallback {
                Some(f) => ids.extend(f),
                None => {
                    if let Some(u) = self.unk {
                        // Consecutive unknowns fuse into one.
                        if ids.last() != Some(&u) {
                            ids.push(u);
                        }
                    }
                }
            }
        }
        let n = ids.len();
        let mut prev: Vec<i64> = (0..n as i64).map(|i| i - 1).collect();
        let mut next: Vec<i64> = (0..n as i64)
            .map(|i| if i + 1 < n as i64 { i + 1 } else { -1 })
            .collect();
        let mut live: Vec<bool> = vec![true; n];
        // Heap entries order by rank, then position: the lowest rank merges first, leftmost on a tie.
        #[derive(PartialEq, Eq)]
        struct M {
            rank: u32,
            pos: usize,
            new_id: u32,
            left: u32,
            right: u32,
        }
        impl Ord for M {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                o.rank.cmp(&self.rank).then_with(|| o.pos.cmp(&self.pos))
            }
        }
        impl PartialOrd for M {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        let mut heap: BinaryHeap<M> = BinaryHeap::new();
        for i in 0..n.saturating_sub(1) {
            if let Some((rank, new_id)) = self.merge_of(ids[i], ids[i + 1]) {
                heap.push(M {
                    rank,
                    pos: i,
                    new_id,
                    left: ids[i],
                    right: ids[i + 1],
                });
            }
        }
        while let Some(top) = heap.pop() {
            let p = top.pos;
            if !live[p] || next[p] < 0 {
                continue;
            }
            let q = next[p] as usize;
            // The entry is stale when either side changed since it was queued.
            if ids[p] != top.left || ids[q] != top.right || !live[q] {
                continue;
            }
            ids[p] = top.new_id;
            live[q] = false;
            next[p] = next[q];
            if next[q] >= 0 {
                prev[next[q] as usize] = p as i64;
            }
            if prev[p] >= 0 {
                let l = prev[p] as usize;
                if let Some((rank, new_id)) = self.merge_of(ids[l], ids[p]) {
                    heap.push(M {
                        rank,
                        pos: l,
                        new_id,
                        left: ids[l],
                        right: ids[p],
                    });
                }
            }
            if next[p] >= 0 {
                let r = next[p] as usize;
                if let Some((rank, new_id)) = self.merge_of(ids[p], ids[r]) {
                    heap.push(M {
                        rank,
                        pos: p,
                        new_id,
                        left: ids[p],
                        right: ids[r],
                    });
                }
            }
        }
        let mut i = 0i64;
        // The first symbol is always live (merges fold the right neighbour into the left).
        while i >= 0 {
            out.push(ids[i as usize]);
            i = next[i as usize];
        }
    }
}

impl TokenCounter for CompactTokens {
    fn count(&self, text: &str) -> usize {
        self.encode(text).len()
    }
}
