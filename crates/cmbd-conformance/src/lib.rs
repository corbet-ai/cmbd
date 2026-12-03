// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The conformance suite: one fixture set (`fixtures/texts.json`), embedded
//! once per backend and compared against a recorded reference with cosine
//! agreement and top-k neighbour overlap.

use cmbd::{Vector, VectorSet, read_set};
use cmbd_local::Variant;
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
pub struct Fixture {
    pub id: String,
    pub lang: String,
    pub text: String,
}

const TEXTS: &str = include_str!("../../../fixtures/texts.json");
#[derive(Deserialize, Clone, Debug)]
pub struct Query {
    pub id: String,
    pub role: String,
    pub lang: String,
    pub text: String,
}

const QUERIES: &str = include_str!("../../../fixtures/queries.json");

/// The 48 relevance queries (role x language). A query's relevant documents
/// are the fixture texts whose id starts with `role-`.
pub fn queries() -> Vec<Query> {
    serde_json::from_str(QUERIES).expect("fixtures/queries.json")
}

/// The bar a build of the model must clear against both references, on every
/// device: a little below what was measured (README, "Conformance"), so drift
/// is caught and noise is not. A device whose vectors fall below it is
/// refused, whatever its speed.
#[derive(Debug, Clone, Copy)]
pub struct Bar {
    pub cos_min: f64,
    pub cos_mean: f64,
    pub overlap_mean: f64,
    pub overlap_min: f64,
}

impl Bar {
    /// Whether `a` clears the bar; `Err` names the first measure that does not.
    pub fn check(&self, a: &Agreement) -> Result<(), String> {
        let rows = [
            ("cos_min", a.cos_min, self.cos_min),
            ("cos_mean", a.cos_mean, self.cos_mean),
            ("overlap_mean", a.overlap_mean, self.overlap_mean),
            ("overlap_min", a.overlap_min, self.overlap_min),
        ];
        for (name, got, want) in rows {
            if got < want {
                return Err(format!("{name} {got:.5} below the bar {want} ({a:?})"));
            }
        }
        Ok(())
    }
}

/// Which recorded vectors a build is compared with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reference {
    /// `fixtures/reference/embeddinggemma-2.fp32.cmbv`, the full-precision model on the CPU.
    Fp32,
    /// `fixtures/reference/cloudflare.cmbv`, recorded from Workers AI.
    WorkersAi,
}

/// The bar for `v` against `against`.
///
/// Against Workers AI the unquantised builds get a lower top-10 overlap bar than
/// against the fp32 reference: the recorded Workers AI vectors differ from the
/// fp32 ones by cosine 0.99999 (mean) and the top-10 overlap, which a single
/// near-tie at the tenth place flips, measures 0.996 (min 0.9), the same for fp32
/// and fp16 on every device. The quantised bars already sit far below that.
pub fn bar(v: Variant, against: Reference) -> Bar {
    let (cos_min, cos_mean, overlap_mean, overlap_min) = match (v, against) {
        (Variant::Fp32 | Variant::Fp16, Reference::Fp32) => (0.9999, 0.9999, 0.999, 0.99),
        (Variant::Fp32 | Variant::Fp16, Reference::WorkersAi) => (0.9999, 0.9999, 0.99, 0.8),
        (Variant::Q8, _) => (0.998, 0.999, 0.97, 0.8),
        (Variant::Q4 | Variant::Q4F16, _) => (0.97, 0.98, 0.88, 0.7),
    };
    Bar {
        cos_min,
        cos_mean,
        overlap_mean,
        overlap_min,
    }
}

/// Retrieval quality of query vectors against document vectors.
#[derive(Debug, Clone, Copy)]
pub struct Relevance {
    /// Top-1 document is the query's own-language document.
    pub own_hit1: f64,
    /// Top-1 document belongs to the query's role (any language).
    pub role_hit1: f64,
    /// Mean reciprocal rank of the first document of the role.
    pub mrr: f64,
    /// Fraction of the top-4 documents that belong to the role.
    pub p_at_4: f64,
}

pub fn relevance(q: &[Query], docs: &[Fixture], qv: &[Vector], dv: &[Vector]) -> Relevance {
    let (mut own, mut role, mut mrr, mut p4) = (0.0, 0.0, 0.0, 0.0);
    for (qi, query) in q.iter().enumerate() {
        let mut order: Vec<usize> = (0..dv.len()).collect();
        let s: Vec<f32> = dv
            .iter()
            .map(|d| qv[qi].cosine(d).expect("comparable"))
            .collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
        let in_role = |i: usize| docs[i].id.starts_with(&format!("{}-", query.role));
        if docs[order[0]].id == query.id {
            own += 1.0;
        }
        if in_role(order[0]) {
            role += 1.0;
        }
        mrr += 1.0 / (1 + order.iter().position(|&i| in_role(i)).unwrap()) as f64;
        p4 += order[..4].iter().filter(|&&i| in_role(i)).count() as f64 / 4.0;
    }
    let n = q.len() as f64;
    Relevance {
        own_hit1: own / n,
        role_hit1: role / n,
        mrr: mrr / n,
        p_at_4: p4 / n,
    }
}

const REFERENCE: &[u8] = include_bytes!("../../../fixtures/reference/embeddinggemma-2.fp32.cmbv");

/// The fifty fixture texts.
pub fn fixtures() -> Vec<Fixture> {
    serde_json::from_str(TEXTS).expect("fixtures/texts.json")
}

/// The fixed list of 30 texts behind `fixtures/baseline/`: the first 28 fixture
/// texts, a 12-token query, and one text of about 450 tokens (seven English
/// fixtures joined by a space). Recorded before cmbd-local moved onto chws, so
/// the port can be shown to give the same vectors.
pub fn baseline_texts() -> Vec<String> {
    let f = fixtures();
    let mut texts: Vec<String> = f.iter().take(28).map(|x| x.text.clone()).collect();
    texts.push("part time nurse job near Zurich with flexible weekend hours".into());
    let long: Vec<&str> = [
        "nurse-en",
        "electrician-en",
        "backend-en",
        "accountant-en",
        "bakery-en",
        "driver-en",
        "teacher-en",
    ]
    .iter()
    .map(|id| {
        f.iter()
            .find(|x| x.id == *id)
            .expect("fixture")
            .text
            .as_str()
    })
    .collect();
    texts.push(long.join(" "));
    texts
}

const CLOUD: &[u8] = include_bytes!("../../../fixtures/reference/cloudflare.cmbv");

/// Recorded Workers AI vectors (`@cf/google/embeddinggemma-2`, no prompt) for
/// the same fifty texts, recorded 2026-11-20 with `cmbd-bench cloudflare`.
pub fn cloud_reference() -> VectorSet {
    read_set(CLOUD).expect("fixtures/reference/cloudflare")
}

/// The recorded full-precision reference (`onnx-fp32`, no prompt, 768 f32).
pub fn reference() -> VectorSet {
    read_set(REFERENCE).expect("fixtures/reference")
}

/// Agreement of one vector set with another, text by text.
#[derive(Debug, Clone, Copy)]
pub struct Agreement {
    pub cos_mean: f64,
    pub cos_min: f64,
    pub overlap_mean: f64,
    pub overlap_min: f64,
}

/// Top-`k` neighbours (by cosine, excluding self) of every vector.
pub fn neighbours(v: &[Vector], k: usize) -> Vec<Vec<usize>> {
    (0..v.len())
        .map(|i| {
            let mut s: Vec<(usize, f32)> = (0..v.len())
                .filter(|&j| j != i)
                .map(|j| (j, v[i].cosine(&v[j]).expect("comparable")))
                .collect();
            s.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            s.into_iter().take(k).map(|(j, _)| j).collect()
        })
        .collect()
}

/// Mean/min cosine between `a[i]` and `b[i]`, and mean/min fraction of
/// `a`'s top-`k` neighbours that are also in `b`'s top-`k`.
pub fn agreement(a: &[Vector], b: &[Vector], k: usize) -> Agreement {
    assert_eq!(a.len(), b.len());
    let cos: Vec<f64> = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(x.cosine(y).expect("comparable")))
        .collect();
    let (na, nb) = (neighbours(a, k), neighbours(b, k));
    let ov: Vec<f64> = na
        .iter()
        .zip(&nb)
        .map(|(x, y)| x.iter().filter(|j| y.contains(j)).count() as f64 / k as f64)
        .collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let min = |v: &[f64]| v.iter().cloned().fold(f64::INFINITY, f64::min);
    Agreement {
        cos_mean: mean(&cos),
        cos_min: min(&cos),
        overlap_mean: mean(&ov),
        overlap_min: min(&ov),
    }
}
