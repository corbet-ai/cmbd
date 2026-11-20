// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

use cmbd::*;

fn prov(model: &str, prompt: &str) -> Provenance {
    Provenance {
        model: model.into(),
        backend: "test".into(),
        backend_model: None,
        prompt: prompt.into(),
        truncation: 8192,
        dims: 0,
        format: Format::F32,
    }
}

fn ramp(n: usize, seed: f32) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n).map(|i| ((i as f32 + seed) * 0.37).sin()).collect();
    let l = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter_mut().for_each(|x| *x /= l);
    v
}

#[test]
fn truncate_renormalises() {
    let v = Vector::new_f32(prov("google/embeddinggemma-2", "none"), ramp(768, 1.0));
    for d in [512u32, 256, 128] {
        let t = v.truncate(d).unwrap();
        assert_eq!(t.dims(), d);
        let n: f32 = t.to_f32().iter().map(|x| x * x).sum();
        assert!((n - 1.0).abs() < 1e-5);
    }
    assert!(v.truncate(100).is_err(), "not a Matryoshka width");
    assert!(
        v.truncate(768)
            .unwrap()
            .truncate(512)
            .unwrap()
            .truncate(1024)
            .is_err()
    );
}

#[test]
fn int8_layout_and_error() {
    let v = Vector::new_f32(prov("google/embeddinggemma-2", "none"), ramp(256, 3.0));
    let q = v.convert(Format::Int8).unwrap();
    let bytes = q.to_payload();
    assert_eq!(bytes.len(), 4 + 256);
    let scale = f32::from_le_bytes(bytes[..4].try_into().unwrap());
    let max = v.to_f32().iter().fold(0f32, |m, x| m.max(x.abs()));
    assert!((scale - max / 127.0).abs() < 1e-9);
    assert!(bytes[4..].iter().all(|&b| b as i8 != -128));
    assert!(v.cosine(&q).unwrap() > 0.9999);
    let back = Vector::from_payload(q.provenance().clone(), &bytes).unwrap();
    assert_eq!(back, q);
}

#[test]
fn f16_roundtrip() {
    let v = Vector::new_f32(prov("google/embeddinggemma-2", "none"), ramp(768, 2.0));
    let h = v.convert(Format::F16).unwrap();
    assert_eq!(h.to_payload().len(), 768 * 2);
    assert!(v.cosine(&h).unwrap() > 0.99999);
}

#[test]
fn refuses_by_provenance_not_width() {
    let a = Vector::new_f32(prov("google/embeddinggemma-2", "none"), ramp(256, 1.0));
    // Same width, other model: refused.
    let b = Vector::new_f32(prov("other/model", "none"), ramp(256, 1.0));
    assert!(a.cosine(&b).is_err());
    // Same model, other preprocessing: refused.
    let c = Vector::new_f32(
        prov("google/embeddinggemma-2", "clustering"),
        ramp(256, 1.0),
    );
    assert!(a.cosine(&c).is_err());
    // Query against document: allowed.
    let q = Vector::new_f32(
        prov("google/embeddinggemma-2", "search_query"),
        ramp(256, 1.0),
    );
    let d = Vector::new_f32(prov("google/embeddinggemma-2", "document"), ramp(256, 2.0));
    assert!(q.cosine(&d).is_ok());
    // Same model, 768 f32 vs 256 int8: defined conversion.
    let wide = Vector::new_f32(prov("google/embeddinggemma-2", "none"), ramp(768, 1.0));
    let narrow = wide.truncate(256).unwrap().convert(Format::Int8).unwrap();
    assert!(wide.cosine(&narrow).unwrap() > 0.99);
    // A width that is not a Matryoshka width: refused.
    let odd = Vector::new_f32(prov("google/embeddinggemma-2", "none"), ramp(300, 1.0));
    assert!(wide.cosine(&odd).is_err());
}

#[test]
fn set_file_roundtrip() {
    let vs: Vec<Vector> = (0..5)
        .map(|i| Vector::new_f32(prov("google/embeddinggemma-2", "none"), ramp(256, i as f32)))
        .map(|v| v.convert(Format::Int8).unwrap())
        .collect();
    let bytes = write_set(&vs).unwrap();
    let back = read_set(&bytes).unwrap();
    assert_eq!(back.vectors, vs);
    assert!(read_set(&bytes[..bytes.len() - 1]).is_err());
}

#[test]
fn prompts_are_the_model_card_prefixes() {
    assert_eq!(Prompt::None.apply("x"), "x");
    assert_eq!(
        Prompt::SearchQuery.apply("x"),
        "task: search result | query: x"
    );
    assert_eq!(Prompt::Document.apply("x"), "title: none | text: x");
    assert_eq!(Prompt::titled_document("T", "x"), "title: T | text: x");
    for p in Prompt::ALL {
        assert_eq!(Prompt::from_id(p.id()).unwrap(), p);
    }
}

#[test]
fn different_input_truncation_is_refused() {
    let a = Vector::new_f32(prov("google/embeddinggemma-2", "none"), ramp(256, 1.0));
    let mut p = a.provenance().clone();
    p.truncation = 512;
    let b = Vector::new_f32(p, ramp(256, 1.0));
    assert!(a.cosine(&b).unwrap_err().to_string().contains("truncation"));
}

#[test]
fn fleet_model_is_embeddinggemma_2() {
    assert_eq!(FLEET_MODEL.id, "google/embeddinggemma-2");
    assert_eq!(
        ModelPreset::by_id("google/embeddinggemma-2").unwrap().dims,
        768
    );
    assert_eq!(PromptScheme::NONE.query, Prompt::None);
    assert_eq!(PromptScheme::CARD.document, Prompt::Document);
}
