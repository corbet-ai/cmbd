// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Device selection against the real model: every accelerator that opens on
//! this machine must clear the conformance bar against both references, `auto`
//! never fails, a forced device is never replaced, and the canary data is
//! exactly the recorded reference.
//!
//! The model is in `CMBD_MODEL_CACHE` (default `$HOME/.cache/cmbd`, fetched on
//! first use); `CMBD_VARIANTS` picks builds (default `q4`). An accelerator that
//! cannot start here is reported and skipped, because most machines lack most
//! hardware; `CMBD_REQUIRE=webgpu,cuda` turns the named ones into failures, for
//! machines known to have them.

use cmbd::{EmbedOptions, Embedder, Provenance};
use cmbd_conformance::{Reference, agreement, bar, cloud_reference, fixtures, reference};
use cmbd_local::{Accelerator, DeviceRequest, LocalEmbedder, Options, Variant, canary};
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

fn required() -> Vec<String> {
    std::env::var("CMBD_REQUIRE")
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn open(v: Variant, device: DeviceRequest) -> cmbd::Result<LocalEmbedder> {
    LocalEmbedder::download_with(cache(), v, &Options::default().device(device).threads(4))
}

fn texts(f: &[cmbd_conformance::Fixture]) -> Vec<&str> {
    f.iter().map(|x| x.text.as_str()).collect()
}

/// The measured heart of the task: every device that starts must give the
/// vectors the repository calls conformant. The tolerance printed here is the
/// one quoted in docs/accelerators.md.
#[test]
fn every_device_that_opens_clears_the_bar() {
    let f = fixtures();
    let (r, cloud) = (reference(), cloud_reference());
    let mut cpu_ran = false;
    for v in variants() {
        for acc in Accelerator::ALL {
            let e = match open(v, DeviceRequest::Only(acc)) {
                Ok(e) => e,
                Err(err) => {
                    assert!(
                        !required().iter().any(|n| n == acc.name()),
                        "{acc} is required here but did not open: {err}"
                    );
                    println!("{acc:13} {v:?}: not on this machine: {}", first_line(&err));
                    continue;
                }
            };
            cpu_ran |= acc == Accelerator::Cpu;
            assert_eq!(e.device(), acc);
            let out = e.embed(&texts(&f), &EmbedOptions::default()).unwrap();
            for (what, against, set) in [
                ("fp32 reference", Reference::Fp32, &r),
                ("Workers AI", Reference::WorkersAi, &cloud),
            ] {
                let a = agreement(&out.vectors, &set.vectors, 10);
                println!(
                    "{acc:13} {v:?} vs {what}: cos mean {:.5} min {:.5}, overlap mean {:.3} min {:.1}",
                    a.cos_mean, a.cos_min, a.overlap_mean, a.overlap_min
                );
                bar(v, against)
                    .check(&a)
                    .unwrap_or_else(|why| panic!("{acc} {v:?} vs {what}: {why}"));
            }
        }
    }
    assert!(cpu_ran, "the CPU always opens");
}

fn first_line(e: &cmbd::Error) -> String {
    e.to_string().lines().next().unwrap_or("").to_string()
}

/// `auto` always yields an embedder, says why, and its vectors are the right
/// ones, whatever it chose.
#[test]
fn auto_never_fails_and_explains() {
    let f = fixtures();
    let r = reference();
    for v in variants() {
        let e = open(v, DeviceRequest::Auto).expect("auto always opens");
        let s = e.selection();
        assert_eq!(s.chosen, Some(e.device()));
        assert!(s.why().contains(&format!("running on {}", e.device())));
        println!("{}", s.why());
        let out = e.embed(&texts(&f), &EmbedOptions::default()).unwrap();
        let a = agreement(&out.vectors, &r.vectors, 10);
        bar(v, Reference::Fp32).check(&a).unwrap();
        let p: &Provenance = out.vectors[0].provenance();
        assert_eq!(
            (p.model.as_str(), p.backend.as_str(), p.dims),
            ("google/embeddinggemma-2", v.backend(), 768),
            "provenance does not depend on the device"
        );
    }
}

/// The class requests never fail either, and a request the machine cannot
/// serve ends on the CPU with the reasons recorded.
#[test]
fn class_requests_fall_back_to_the_cpu() {
    let v = variants()[0];
    for req in [DeviceRequest::Gpu, DeviceRequest::Npu] {
        let e = open(v, req).expect("class requests fall back");
        println!("{}", e.selection().why());
        let s = e.selection();
        if s.chosen == Some(Accelerator::Cpu) {
            assert!(s.fell_back() || s.attempts.len() == 1);
        }
    }
}

/// Forcing a device means that device: `cpu` is the CPU, and a device that is
/// not here is an error naming it, not a quiet CPU run.
#[test]
fn a_forced_device_is_never_replaced() {
    let v = variants()[0];
    let e = open(v, DeviceRequest::Only(Accelerator::Cpu)).unwrap();
    assert_eq!(e.device(), Accelerator::Cpu);
    assert!(!e.selection().fell_back());
    assert_eq!(e.selection().attempts.len(), 1);

    // No build of this workspace has the Qualcomm provider and no test machine
    // has the hardware; a build with `--features qnn` on such a machine would
    // succeed, which is the point of forcing.
    if !cfg!(feature = "qnn") {
        let err = open(v, DeviceRequest::Only(Accelerator::Qnn))
            .err()
            .expect("qnn is not in this build");
        let msg = err.to_string();
        assert!(msg.contains("qnn"), "{msg}");
        assert!(msg.contains("not available in this build"), "{msg}");
    }
}

/// `from_dir` and `download` are the CPU, exactly as before device selection.
#[test]
fn the_old_entry_points_still_run_on_the_cpu() {
    let v = variants()[0];
    LocalEmbedder::download(cache(), v, 2).unwrap(); // fetch if missing
    let e = LocalEmbedder::from_dir(cache(), v, 2).unwrap();
    assert_eq!(e.device(), Accelerator::Cpu);
    let out = e
        .embed(&["nurse job in Zurich"], &EmbedOptions::default())
        .unwrap();
    assert_eq!(out.vectors[0].provenance().backend, v.backend());
}

/// The canary data is what its documentation says: the first three vectors are
/// the recorded full-precision reference of the same fixture texts.
#[test]
fn the_canary_is_the_recorded_reference() {
    let c = canary::canary();
    let f = fixtures();
    let r = reference();
    for (i, id) in ["nurse-fr", "backend-en", "bakery-it"].iter().enumerate() {
        let k = f.iter().position(|x| x.id == *id).unwrap();
        assert_eq!(c.texts[i], f[k].text, "canary text {i} is fixture {id}");
        let want = r.vectors[k].to_f32();
        let dot: f32 = c.vectors[i].iter().zip(&want).map(|(a, b)| a * b).sum();
        assert!(
            dot > 0.99999,
            "canary vector {i} is the reference of {id}: {dot}"
        );
    }
    // The long text is seven English fixtures joined by a space.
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
    .map(|id| f.iter().find(|x| x.id == *id).unwrap().text.as_str())
    .collect();
    assert_eq!(c.texts[3], long.join(" "));
}

/// The canary accepts every build's real vectors on the CPU: the bar sits
/// below what each build measures.
#[test]
fn the_canary_accepts_the_cpu() {
    for v in variants() {
        // `open` with the canary on runs the check; a refusal would be an error.
        let e = open(v, DeviceRequest::Only(Accelerator::Cpu)).expect("canary passes on the CPU");
        let detail = match &e.selection().attempts[0].outcome {
            cmbd_local::Outcome::Chosen(d) => d.clone(),
            other => panic!("{other:?}"),
        };
        assert!(detail.starts_with("canary cosine"), "{detail}");
        println!("{v:?}: {detail}");
    }
}

/// An embedder opened on one thread serves several others at once (an
/// application opens it at start and calls it from workers); on a GPU the
/// context is process-wide, so this is the case worth proving.
#[test]
fn one_embedder_serves_many_threads() {
    let f = fixtures();
    let r = reference();
    let v = variants()[0];
    let e = open(v, DeviceRequest::Auto).unwrap();
    let t = texts(&f);
    std::thread::scope(|s| {
        let jobs: Vec<_> = (0..4)
            .map(|k| {
                let (e, t) = (&e, &t);
                s.spawn(move || {
                    // Each thread embeds a different quarter of the fixtures.
                    let part: Vec<&str> = t.iter().copied().skip(k).step_by(4).collect();
                    (k, e.embed(&part, &EmbedOptions::default()).unwrap().vectors)
                })
            })
            .collect();
        for j in jobs {
            let (k, vecs) = j.join().unwrap();
            for (n, vec) in vecs.iter().enumerate() {
                let want = &r.vectors[k + 4 * n];
                let cos = vec.cosine(want).unwrap();
                assert!(cos > 0.97, "thread {k} text {n}: {cos}");
            }
        }
    });
}
