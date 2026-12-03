// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The canary: four texts whose full-precision vectors are known, embedded
//! once on every accelerator that opens. An accelerator whose vectors are
//! wrong (a broken driver, a half-precision overflow, an operator that
//! computes something else) is refused here and the next one is tried, so a
//! vector from a GPU is never silently different from one from the CPU.
//!
//! `canary/texts.json` holds three fixture texts (`nurse-fr`, `backend-en`,
//! `bakery-it`) and one long text of about 450 tokens made of seven English
//! fixture texts, so attention over a long sequence is exercised.
//! `canary/vectors.cmbv` holds their vectors: the first three are the
//! recorded full-precision reference (`fixtures/reference`), the long one is
//! the `fp16` model on the CPU (cosine 1.00000 to full precision on the fifty
//! fixtures). `cmbd-bench canary` regenerates both; a conformance test checks
//! them against the fixtures.

use crate::Variant;
use cmbd::read_set;
use std::sync::OnceLock;

const TEXTS: &str = include_str!("../canary/texts.json");
const VECTORS: &[u8] = include_bytes!("../canary/vectors.cmbv");

pub struct Canary {
    pub texts: Vec<String>,
    pub vectors: Vec<Vec<f32>>,
}

/// The canary texts and their known vectors.
pub fn canary() -> &'static Canary {
    static C: OnceLock<Canary> = OnceLock::new();
    C.get_or_init(|| {
        let texts: Vec<String> = serde_json::from_str(TEXTS).expect("canary/texts.json");
        let vectors: Vec<Vec<f32>> = read_set(VECTORS)
            .expect("canary/vectors.cmbv")
            .vectors
            .iter()
            .map(|v| v.to_f32())
            .collect();
        assert_eq!(
            texts.len(),
            vectors.len(),
            "canary texts and vectors differ"
        );
        Canary { texts, vectors }
    })
}

/// The least cosine to the known vector the canary accepts for a build.
///
/// Measured over the fifty conformance fixtures the worst text of each build
/// agrees with full precision to: fp32/fp16 1.0000, q8 0.9999, q4 and q4f16
/// 0.9795. The canary has four texts, so its bars sit well below those
/// measurements and far above what a broken device returns (below 0.9 or not
/// finite); the conformance bars in `cmbd-conformance` are the real test.
pub fn bar(v: Variant) -> f32 {
    match v {
        Variant::Fp32 | Variant::Fp16 => 0.999,
        Variant::Q8 => 0.99,
        Variant::Q4 | Variant::Q4F16 => 0.95,
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        dot += f64::from(*x) * f64::from(*y);
        na += f64::from(*x) * f64::from(*x);
        nb += f64::from(*y) * f64::from(*y);
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

/// Compare `got` (one raw vector per canary text) with the known vectors.
/// `Ok` carries a one-line summary, `Err` the reason for refusal.
pub fn check(c: &Canary, got: &[Vec<f32>], bar: f32) -> Result<String, String> {
    if got.len() != c.vectors.len() {
        return Err(format!(
            "returned {} vectors for {} texts",
            got.len(),
            c.vectors.len()
        ));
    }
    let mut min = f32::INFINITY;
    for (i, (g, want)) in got.iter().zip(&c.vectors).enumerate() {
        if g.len() != want.len() {
            return Err(format!(
                "text {i}: width {} instead of {}",
                g.len(),
                want.len()
            ));
        }
        if g.iter().any(|x| !x.is_finite()) {
            return Err(format!("text {i}: not finite"));
        }
        let cos = cosine(g, want);
        if !cos.is_finite() {
            return Err(format!("text {i}: zero vector"));
        }
        min = min.min(cos);
    }
    if min >= bar {
        Ok(format!("canary cosine {min:.5}, bar {bar}"))
    } else {
        Err(format!("canary cosine {min:.5} below bar {bar}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_canary_is_consistent() {
        let c = canary();
        assert_eq!(c.texts.len(), 4);
        assert!(c.texts.iter().all(|t| t.len() > 100));
        assert!(c.texts[3].len() > 1500, "the last text is the long one");
        for v in &c.vectors {
            assert_eq!(v.len(), 768);
            let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((n - 1.0).abs() < 1e-3, "known vectors are unit length: {n}");
        }
    }

    #[test]
    fn the_known_vectors_pass_their_own_check() {
        let c = canary();
        for v in Variant::ALL {
            check(c, &c.vectors, bar(v)).unwrap();
        }
    }

    #[test]
    fn wrong_vectors_are_refused() {
        let c = canary();
        let mut shifted = c.vectors.clone();
        shifted[2].rotate_left(1); // same numbers, wrong places
        assert!(check(c, &shifted, 0.95).is_err());

        let mut nan = c.vectors.clone();
        nan[0][5] = f32::NAN;
        assert!(check(c, &nan, 0.95).unwrap_err().contains("not finite"));

        let zero = vec![vec![0f32; 768]; 4];
        assert!(check(c, &zero, 0.95).is_err());

        assert!(
            check(c, &c.vectors[..3], 0.95)
                .unwrap_err()
                .contains("3 vectors")
        );

        let narrow: Vec<Vec<f32>> = c.vectors.iter().map(|v| v[..512].to_vec()).collect();
        assert!(check(c, &narrow, 0.95).unwrap_err().contains("width 512"));
    }

    #[test]
    fn small_noise_passes_and_the_bar_bites() {
        let c = canary();
        // Perturb every value by about 1.5 percent of its size: cosine ~0.9998.
        let noisy: Vec<Vec<f32>> = c
            .vectors
            .iter()
            .map(|v| {
                v.iter()
                    .enumerate()
                    .map(|(i, x)| x * (1.0 + 0.015 * if i % 2 == 0 { 1.0 } else { -1.0 }))
                    .collect()
            })
            .collect();
        assert!(check(c, &noisy, bar(Variant::Q4)).is_ok());
        // Mixing in a different text's vector at 50 percent drops the cosine
        // below the q4 bar.
        let mixed: Vec<Vec<f32>> = c
            .vectors
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let other = &c.vectors[(i + 1) % 4];
                v.iter().zip(other).map(|(a, b)| a + b).collect()
            })
            .collect();
        assert!(check(c, &mixed, bar(Variant::Q4)).is_err());
    }
}
