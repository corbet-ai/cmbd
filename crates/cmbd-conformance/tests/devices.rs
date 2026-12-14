// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The chws conformance kit against the real model: every accelerator that
//! opens here gives the CPU's vectors for the same token ids, and the kit's own
//! interface checks (named inputs and outputs, errors instead of panics, the
//! same answer twice, one session shared by four threads) hold for cnnx on
//! this model.
//!
//! Which accelerators are exercised depends on the machine. One that is not
//! built in, has no hardware, or has hardware that this process cannot drive
//! (a render node without a Vulkan driver stack, as in a CI sandbox: WebGPU
//! then finds no adapter) is reported and does not fail the run, because
//! that is a fact about the environment. `CMBD_REQUIRE` (for example
//! `webgpu,openvino`) names accelerators that must open and agree; set it on
//! a machine whose GPU is meant to work. An accelerator that opens and gives
//! other numbers than the CPU always fails.
//!
//! The model is fetched into `CMBD_MODEL_CACHE` (default `$HOME/.cache/cmbd`)
//! on first use; `CMBD_VARIANTS` picks builds (default `q4`).

use chws::conformance::{Case, DeviceVerdict, Tolerance, agree_across_devices, run_suite};
use chws::format::Format;
use chws::{Accelerator, Backend, OpenOptions, Platform, Presence, Session, Tensor};
use cmbd_conformance::baseline_texts;
use cmbd_local::{LocalEmbedder, Variant};
use cnnx::Cnnx;
use tokenizers::Tokenizer;

/// The accelerators `CMBD_REQUIRE` names: they must open and agree.
fn required() -> String {
    std::env::var("CMBD_REQUIRE").unwrap_or_default()
}

/// cnnx narrowed to the CPU and the required accelerators, so that the kit's
/// own device leg answers for exactly those. Every other accelerator is judged
/// by `every_device_that_opens_gives_the_cpu_vectors`, which reports one that
/// does not open instead of failing on it.
struct Narrowed {
    inner: Cnnx,
    accelerators: &'static [Accelerator],
}

impl Narrowed {
    fn to_the_required(inner: Cnnx) -> Narrowed {
        let required = required();
        let keep: Vec<Accelerator> = inner
            .accelerators()
            .iter()
            .copied()
            .filter(|a| *a == Accelerator::Cpu || required.contains(a.name()))
            .collect();
        Narrowed {
            inner,
            // `Backend::accelerators` hands out a `'static` slice; a test
            // process lives once, so the leak is one small slice.
            accelerators: Box::leak(keep.into_boxed_slice()),
        }
    }
}

impl Backend for Narrowed {
    fn id(&self) -> &'static str {
        self.inner.id()
    }
    fn format(&self) -> Format {
        self.inner.format()
    }
    fn accelerators(&self) -> &'static [Accelerator] {
        self.accelerators
    }
    fn available(&self, a: Accelerator) -> Result<(), String> {
        self.inner.available(a)
    }
    fn presence(&self, a: Accelerator, platform: Platform) -> Presence {
        self.inner.presence(a, platform)
    }
    fn open(
        &self,
        model: &std::path::Path,
        a: Accelerator,
        opts: &OpenOptions,
    ) -> Result<Box<dyn Session>, String> {
        self.inner.open(model, a, opts)
    }
}

fn variants() -> Vec<Variant> {
    std::env::var("CMBD_VARIANTS")
        .unwrap_or_else(|_| "q4".into())
        .split(',')
        .map(|s| Variant::from_name(s.trim()).expect("variant name"))
        .collect()
}

/// One case per text: the ids of one sequence, no recorded output (the CPU is
/// the reference).
fn cases(dir: &std::path::Path) -> Vec<Case> {
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
    baseline_texts()
        .iter()
        .enumerate()
        // A spread of lengths: the query, short fixtures and the long text.
        .filter(|(i, _)| i % 6 == 0 || *i >= 28)
        .map(|(i, text)| {
            let ids: Vec<i64> = tok
                .encode(text.as_str(), true)
                .unwrap()
                .get_ids()
                .iter()
                .take(2048)
                .map(|&x| i64::from(x))
                .collect();
            let n = ids.len();
            let empty = || Tensor::f32(vec![0, 512], vec![]).unwrap();
            Case {
                name: format!("text {i}"),
                inputs: vec![
                    ("input_ids".into(), Tensor::i64(vec![1, n], ids).unwrap()),
                    (
                        "attention_mask".into(),
                        Tensor::i64(vec![1, n], vec![1; n]).unwrap(),
                    ),
                    ("image_features".into(), empty()),
                    ("video_features".into(), empty()),
                    ("audio_features".into(), empty()),
                ],
                outputs: vec!["sentence_embedding".into()],
                expected: vec![],
            }
        })
        .collect()
}

fn model(v: Variant) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = cmbd_local::default_cache_dir();
    // The explicit download of cmbd-local: files that are there are kept.
    LocalEmbedder::download(&dir, v, 4).expect("model files");
    let graph = dir.join(v.pack().files[1].name);
    (dir, graph)
}

#[test]
fn every_device_that_opens_gives_the_cpu_vectors() {
    let required = required();
    for v in variants() {
        let (dir, file) = model(v);
        let cases = cases(&dir);
        let opts = OpenOptions {
            threads: 4,
            profile: None,
        };
        let reports = agree_across_devices(
            &Cnnx::new(),
            Platform::current(),
            &file,
            &opts,
            &cases,
            Tolerance::SAME_WEIGHTS,
        )
        .expect("the cpu opens and runs");
        let mut agreeing = 0;
        for r in &reports {
            println!("{v:?} {}: {:?}", r.accelerator, r.verdict);
            match &r.verdict {
                DeviceVerdict::Agrees(_) => agreeing += 1,
                DeviceVerdict::Skipped(_) | DeviceVerdict::OpenFailed(_) => {
                    assert!(
                        !required.contains(r.accelerator.name()),
                        "{} is required here but is not usable: {:?}",
                        r.accelerator,
                        r.verdict
                    );
                }
                other => panic!("{v:?} {}: {other:?}", r.accelerator),
            }
        }
        println!("{v:?}: {agreeing} accelerators agree with the cpu");
    }
}

#[test]
fn the_cnnx_interface_holds_for_this_model() {
    let v = variants()[0];
    let (dir, file) = model(v);
    let cases = cases(&dir);
    let report = run_suite(
        &Narrowed::to_the_required(Cnnx::new()),
        Platform::current(),
        &file,
        &OpenOptions {
            threads: 4,
            profile: None,
        },
        &cases[..3],
        Tolerance::SAME_WEIGHTS,
    );
    println!("{report}");
    report.assert_ok();
}
