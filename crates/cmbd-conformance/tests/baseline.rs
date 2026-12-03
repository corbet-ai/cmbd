// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The vectors of 30 fixed texts, recorded in `fixtures/baseline/` before
//! cmbd-local moved onto chws (`cmbd-baseline record`), must come out again on
//! the same device: cosine 1.00000 to the recording, per variant.
//!
//! The model is in `CMBD_MODEL_CACHE` (default `$HOME/.cache/cmbd`); a variant
//! that is not there is fetched, as in the other model tests. `CMBD_VARIANTS`
//! picks builds (default `q4`). The CPU always runs; WebGPU runs where it
//! opens. `CMBD_REQUIRE=webgpu` turns a missing WebGPU into a failure.

use cmbd::{EmbedOptions, Embedder, read_set};
use cmbd_conformance::baseline_texts;
use cmbd_local::{Accelerator, DeviceRequest, LocalEmbedder, Options, Variant};
use std::path::PathBuf;

fn cache() -> PathBuf {
    std::env::var_os("CMBD_MODEL_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".cache/cmbd")
        })
}

fn variants() -> Vec<Variant> {
    std::env::var("CMBD_VARIANTS")
        .unwrap_or_else(|_| "q4".into())
        .split(',')
        .map(|s| Variant::from_name(s.trim()).expect("variant name"))
        .collect()
}

fn baseline(v: Variant, acc: Accelerator) -> Vec<cmbd::Vector> {
    let file = format!(
        "{}/../../fixtures/baseline/{}.{acc}.cmbv",
        env!("CARGO_MANIFEST_DIR"),
        v.backend().trim_start_matches("onnx-")
    );
    read_set(&std::fs::read(&file).unwrap_or_else(|e| panic!("{file}: {e}")))
        .unwrap()
        .vectors
}

#[test]
fn the_vectors_equal_the_recording_on_the_same_device() {
    let texts = baseline_texts();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let required = std::env::var("CMBD_REQUIRE").unwrap_or_default();
    for v in variants() {
        for acc in [Accelerator::Cpu, Accelerator::WebGpu] {
            let opened = LocalEmbedder::download_with(
                cache(),
                v,
                &Options::default()
                    .device(DeviceRequest::Only(acc))
                    .threads(4),
            );
            let e = match opened {
                Ok(e) => e,
                Err(err) => {
                    assert!(
                        acc != Accelerator::Cpu && !required.contains(acc.name()),
                        "{acc} {v:?}: {err}"
                    );
                    println!("{acc} {v:?}: not on this machine, skipped");
                    continue;
                }
            };
            assert_eq!(e.device(), acc);
            let got = e.embed(&refs, &EmbedOptions::default()).unwrap().vectors;
            let want = baseline(v, acc);
            assert_eq!(got.len(), want.len());
            let min = got
                .iter()
                .zip(&want)
                .map(|(g, w)| g.cosine(w).unwrap())
                .fold(f32::INFINITY, f32::min);
            println!("{acc} {v:?}: least cosine to the recording {min:.6}");
            assert!(min >= 0.99999, "{acc} {v:?}: cosine {min}");
        }
    }
}
