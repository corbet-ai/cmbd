// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Conformance of the local ONNX backend against the recorded full-precision
//! reference. The model is downloaded once into `CMBD_MODEL_CACHE` (default
//! `$HOME/.cache/cmbd`). `CMBD_VARIANTS` picks builds (default `q4`, the
//! smallest download); thresholds are measured, see README "Conformance".

use cmbd::{EmbedOptions, Embedder, Format, Prompt};
use cmbd_conformance::{agreement, cloud_reference, fixtures, neighbours, reference};
use cmbd_local::{LocalEmbedder, Variant};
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

/// (min cosine, mean cosine, min mean-overlap, min single-text overlap), each
/// a little below the measured value.
fn thresholds(v: Variant) -> (f64, f64, f64, f64) {
    match v {
        Variant::Fp32 | Variant::Fp16 => (0.9999, 0.9999, 0.999, 0.99),
        Variant::Q8 => (0.998, 0.999, 0.97, 0.8),
        Variant::Q4 | Variant::Q4F16 => (0.97, 0.98, 0.88, 0.7),
    }
}

fn texts(f: &[cmbd_conformance::Fixture]) -> Vec<&str> {
    f.iter().map(|x| x.text.as_str()).collect()
}

#[test]
fn agrees_with_the_reference() {
    let f = fixtures();
    let r = reference();
    for v in variants() {
        let e = LocalEmbedder::download(cache(), v, 4).expect("model");
        let out = e.embed(&texts(&f), &EmbedOptions::default()).unwrap();
        // Against the full-precision local reference and against recorded
        // Workers AI vectors (measured: Workers AI = fp32, cos 0.99999).
        for (what, refset) in [("fp32 reference", &r), ("Workers AI", &cloud_reference())] {
            let a = agreement(&out.vectors, &refset.vectors, 10);
            let (cmin, cmean, omean, omin) = thresholds(v);
            println!("{} vs {what}: {a:?}", v.backend());
            assert!(a.cos_min >= cmin, "{v:?} vs {what}: cos_min {a:?}");
            assert!(a.cos_mean >= cmean, "{v:?} vs {what}: cos_mean {a:?}");
            assert!(
                a.overlap_mean >= omean,
                "{v:?} vs {what}: overlap_mean {a:?}"
            );
            assert!(a.overlap_min >= omin, "{v:?} vs {what}: overlap_min {a:?}");
        }
        let p = out.vectors[0].provenance();
        assert_eq!(
            (p.model.as_str(), p.backend.as_str(), p.dims),
            ("google/embeddinggemma-2", v.backend(), 768)
        );
        assert!(out.cost.is_none());
    }
}

/// The same role in four languages must find each other: of the three other
/// language versions of a text, at least two are among its top-5 neighbours.
#[test]
fn translations_are_neighbours() {
    let f = fixtures();
    let e = LocalEmbedder::download(cache(), variants()[0], 4).expect("model");
    let out = e.embed(&texts(&f), &EmbedOptions::default()).unwrap();
    let nb = neighbours(&out.vectors, 5);
    let role = |i: usize| f[i].id.rsplit_once('-').unwrap().0.to_string();
    let mut hits = 0;
    let mut total = 0;
    for (i, n) in nb.iter().enumerate() {
        let same = n.iter().filter(|&&j| role(j) == role(i)).count();
        total += 1;
        if same >= 2 {
            hits += 1;
        }
    }
    println!("translation recall: {hits}/{total}");
    assert!(hits as f64 / total as f64 >= 0.9, "{hits}/{total}");
}

/// Batching and padding must not change a vector.
#[test]
fn batch_equals_single() {
    let f = fixtures();
    let e = LocalEmbedder::download(cache(), variants()[0], 4).expect("model");
    let subset: Vec<&str> = f.iter().step_by(7).map(|x| x.text.as_str()).collect();
    let batch = e.embed(&subset, &EmbedOptions::default()).unwrap().vectors;
    for (t, b) in subset.iter().zip(&batch) {
        let s = e
            .embed(&[t], &EmbedOptions::default())
            .unwrap()
            .vectors
            .remove(0);
        assert!(s.cosine(b).unwrap() > 0.9999);
    }
}

/// Options flow into provenance: Matryoshka width, int8, prompt.
#[test]
fn options_are_recorded() {
    let e = LocalEmbedder::download(cache(), variants()[0], 4).expect("model");
    let o = EmbedOptions {
        prompt: Prompt::SearchQuery,
        dims: Some(256),
        format: Format::Int8,
        max_tokens: Some(512),
    };
    let v = e
        .embed(&["nurse job in Zurich"], &o)
        .unwrap()
        .vectors
        .remove(0);
    let p = v.provenance();
    assert_eq!(
        (p.dims, p.format, p.prompt.as_str()),
        (256, Format::Int8, "search_query")
    );
    let plain = e
        .embed(&["nurse job in Zurich"], &EmbedOptions::default())
        .unwrap()
        .vectors
        .remove(0);
    assert!(
        v.cosine(&plain).is_err(),
        "a prompted vector must not compare with an unprompted one"
    );
}

/// Both prompt schemes retrieve the right role; the card scheme must not be
/// worse than no prefix at finding the own-language document (measured 0.958
/// against 0.667 in fp32 and q4 alike).
#[test]
fn prompt_schemes_retrieve() {
    use cmbd::PromptScheme;
    use cmbd_conformance::{queries, relevance};
    let (docs, qs) = (fixtures(), queries());
    let e = LocalEmbedder::download(cache(), variants()[0], 4).expect("model");
    let dt: Vec<&str> = docs.iter().map(|x| x.text.as_str()).collect();
    let qt: Vec<&str> = qs.iter().map(|x| x.text.as_str()).collect();
    let mut own = vec![];
    for sch in [PromptScheme::NONE, PromptScheme::CARD] {
        let d = e
            .embed(
                &dt,
                &EmbedOptions {
                    prompt: sch.document,
                    ..Default::default()
                },
            )
            .unwrap()
            .vectors;
        let q = e
            .embed(
                &qt,
                &EmbedOptions {
                    prompt: sch.query,
                    ..Default::default()
                },
            )
            .unwrap()
            .vectors;
        let r = relevance(&qs, &docs, &q, &d);
        println!("{}: {r:?}", sch.name);
        assert!(r.role_hit1 >= 0.95 && r.mrr >= 0.95, "{}: {r:?}", sch.name);
        own.push(r.own_hit1);
    }
    assert!(own[1] >= own[0]);
}
