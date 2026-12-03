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
use crate::runner::{self, OUTPUT};
use chws::Tensor;
use chws::conformance::{Expect, Spec, Tolerance, compare};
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
    Tolerance::for_precision(v.precision()).min_cosine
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
    let tol = Tolerance {
        min_cosine: bar,
        max_abs: None,
    };
    let mut min = f32::INFINITY;
    for (i, (g, want)) in got.iter().zip(&c.vectors).enumerate() {
        if g.len() != want.len() {
            return Err(format!(
                "text {i}: width {} instead of {}",
                g.len(),
                want.len()
            ));
        }
        let t = |v: &[f32]| Tensor::f32(vec![v.len()], v.to_vec()).map_err(|e| e.to_string());
        let a = compare(&t(g)?, &t(want)?, tol).map_err(|e| format!("text {i}: {e}"))?;
        min = min.min(a.cosine);
    }
    Ok(format!("canary cosine {min:.5}, bar {bar}"))
}

/// The canary as one chws [`Spec`]: all four texts in one padded batch, so a
/// device compiles one shape. The batch as a whole is compared with the known
/// vectors by the kit; the relation holds every text to the bar on its own.
/// `ids` are the token ids of [`Canary::texts`].
pub(crate) fn spec(ids: &[Vec<i64>], pad_id: i64, bar: f32) -> Result<Spec, String> {
    let c = canary();
    let batch: Vec<&[i64]> = ids.iter().map(Vec::as_slice).collect();
    let width = c.vectors.first().map_or(0, Vec::len);
    let known = Tensor::f32(
        vec![c.vectors.len(), width],
        c.vectors.iter().flatten().copied().collect(),
    )
    .map_err(|e| e.to_string())?;
    Ok(Spec::new("canary", runner::inputs(&batch, pad_id)?)
        .expect(OUTPUT, Expect::Recorded(known))
        .relation("every text on its own", move |out| {
            let t = out.require(OUTPUT)?;
            let flat = t.as_f32().ok_or("not f32")?;
            let w = *t.shape.last().ok_or("scalar output")?;
            let rows: Vec<Vec<f32>> = flat.chunks_exact(w.max(1)).map(<[f32]>::to_vec).collect();
            check(canary(), &rows, bar).map(|_| ())
        }))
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
