// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The conformance suite: one fixture set (`fixtures/texts.json`), embedded
//! once per backend and compared against a recorded reference with cosine
//! agreement and top-k neighbour overlap.

use cmbd::{Vector, VectorSet, read_set};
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
