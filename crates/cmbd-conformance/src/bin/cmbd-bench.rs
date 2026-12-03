// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Measurement tool.
//!
//! ```text
//! cmbd-bench conform  MODEL_DIR VARIANT [OUT.cmbv]   agreement with the reference
//! cmbd-bench speed    MODEL_DIR VARIANT              load time, per-text latency
//! cmbd-bench select   MODEL_DIR VARIANT [DEVICE]     what `auto` (or DEVICE) chooses, and why
//! cmbd-bench devices  MODEL_DIR VARIANT              every accelerator forced in turn: agreement and timing
//! cmbd-bench placement MODEL_DIR VARIANT DEVICE      which provider ran how many nodes (ONNX Runtime profile)
//!
//! `conform` and `speed` run on the device named by CMBD_DEVICE (default `cpu`).
//! cmbd-bench prompts  MODEL_DIR REF_VARIANT [VARIANT...]   prompt schemes: retrieval, stability, agreement
//! cmbd-bench shrink                                  top-10 overlap after shrinking
//! cmbd-bench compare  A.cmbv [B.cmbv]                agreement of A with B (default: reference)
//! cmbd-bench cloudflare                              manual: needs CF_ACCOUNT_ID, CF_API_TOKEN
//! cmbd-bench canary   MODEL_DIR                      rewrite crates/cmbd-local/canary/ (needs fp16)
//! ```

use cmbd::{EmbedOptions, Embedder, Format, PromptScheme, VectorSet, read_set, write_set};
use cmbd_conformance::{
    agreement, cloud_reference, fixtures, neighbours, queries, reference, relevance,
};
use cmbd_local::{DeviceRequest, LocalEmbedder, Options, Variant};
use std::time::Instant;

fn variant(s: &str) -> Variant {
    Variant::from_name(s).unwrap_or_else(|| panic!("variant: fp32 fp16 q8 q4 q4f16, got {s}"))
}

fn device() -> DeviceRequest {
    std::env::var("CMBD_DEVICE")
        .unwrap_or_else(|_| "cpu".into())
        .parse()
        .unwrap_or_else(|e| panic!("CMBD_DEVICE: {e}"))
}

/// Open `dir` on `device` (the canary is skipped: `conform` is the full check).
fn open(dir: &str, v: Variant, device: DeviceRequest, threads: usize) -> LocalEmbedder {
    LocalEmbedder::open(
        dir,
        v,
        &Options::default()
            .device(device)
            .threads(threads)
            .verify(false),
    )
    .unwrap_or_else(|e| panic!("open on {device}: {e}"))
}

fn proc_kib(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|n| n.parse().ok()))
        })
        .unwrap_or(0)
}

/// VRAM in use on the first amdgpu card, in MiB (0 when the file is absent).
fn vram_mib() -> u64 {
    std::fs::read_dir("/sys/class/drm")
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            n.starts_with("card") && !n.contains('-')
        })
        .filter_map(|e| {
            std::fs::read_to_string(e.path().join("device/mem_info_vram_used"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
        })
        .next()
        .map(|b| b / 1024 / 1024)
        .unwrap_or(0)
}

fn embed_fixtures(e: &dyn Embedder) -> Vec<cmbd::Vector> {
    let f = fixtures();
    let texts: Vec<&str> = f.iter().map(|x| x.text.as_str()).collect();
    e.embed(&texts, &EmbedOptions::default())
        .expect("embed")
        .vectors
}

fn print_agreement(label: &str, a: &cmbd_conformance::Agreement) {
    println!(
        "{label}: cos mean {:.5} min {:.5} | top-10 overlap mean {:.3} min {:.1}",
        a.cos_mean, a.cos_min, a.overlap_mean, a.overlap_min
    );
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("conform") => {
            let e = open(&args[1], variant(&args[2]), device(), 4);
            let v = embed_fixtures(&e);
            print_agreement(
                &format!("{} on {}", e.backend(), e.device()),
                &agreement(&v, &reference().vectors, 10),
            );
            print_agreement(
                &format!("{} vs Workers AI", e.backend()),
                &agreement(&v, &cloud_reference().vectors, 10),
            );
            if let Some(out) = args.get(3) {
                std::fs::write(out, write_set(&v).unwrap()).unwrap();
            }
        }
        Some("speed") => {
            let dir = &args[1];
            let v = variant(&args[2]);
            let dev = device();
            let short = "part time nurse job near Zurich with flexible weekend hours";
            let fx = fixtures();
            let (rss0, vram0) = (proc_kib("VmRSS:"), vram_mib());
            let t0 = Instant::now();
            let probe = open(dir, v, dev, 4);
            let load = t0.elapsed().as_secs_f64();
            // Build a text of at least 400 tokens from the fixtures.
            let mut long = String::new();
            for f in fx.iter().filter(|f| f.lang == "en").cycle() {
                long.push_str(&f.text);
                long.push(' ');
                if probe.count_tokens(&long) >= 400 {
                    break;
                }
            }
            let (ntok_s, ntok_l) = (probe.count_tokens(short), probe.count_tokens(&long));
            drop(probe);
            println!(
                "variant {} device {dev} load {:.2}s short={ntok_s} tok long={ntok_l} tok",
                v.backend(),
                load
            );
            let thread_list: Vec<usize> =
                if dev == DeviceRequest::Only(cmbd_local::Accelerator::Cpu) {
                    std::env::var("CMBD_THREADS")
                        .unwrap_or_else(|_| "1,4".into())
                        .split(',')
                        .map(|t| t.trim().parse().unwrap())
                        .collect()
                } else {
                    vec![4]
                };
            let texts: Vec<&str> = fx.iter().map(|x| x.text.as_str()).collect();
            for threads in thread_list {
                let t0 = Instant::now();
                let e = open(dir, v, dev, threads);
                let open_s = t0.elapsed().as_secs_f64();
                let t0 = Instant::now();
                e.embed(&[short], &EmbedOptions::default()).unwrap();
                let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let t0 = Instant::now();
                e.embed(&[long.as_str()], &EmbedOptions::default()).unwrap();
                let first_long_ms = t0.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "  threads {threads}: open {open_s:.2} s, first short {first_ms:.0} ms, first long {first_long_ms:.0} ms (cold: shader/kernels compiled on first use of a shape)"
                );
                for (name, text, runs) in [("short", short, 25usize), ("long", long.as_str(), 9)] {
                    for _ in 0..3 {
                        e.embed(&[text], &EmbedOptions::default()).unwrap();
                    }
                    let t: Vec<f64> = (0..runs)
                        .map(|_| {
                            let t0 = Instant::now();
                            e.embed(&[text], &EmbedOptions::default()).unwrap();
                            t0.elapsed().as_secs_f64() * 1000.0
                        })
                        .collect();
                    println!(
                        "  threads {threads} {name}: median {:.1} ms (min {:.1})",
                        median(t.clone()),
                        t.iter().cloned().fold(f64::INFINITY, f64::min)
                    );
                }
                // 50 fixture passages (about 80 tokens each) in batches of 8.
                e.embed(&texts, &EmbedOptions::default()).unwrap();
                let t: Vec<f64> = (0..5)
                    .map(|_| {
                        let t0 = Instant::now();
                        e.embed(&texts, &EmbedOptions::default()).unwrap();
                        t0.elapsed().as_secs_f64() * 1000.0
                    })
                    .collect();
                let m = median(t);
                println!(
                    "  threads {threads} 50 passages: median {m:.0} ms = {:.1} ms per passage",
                    m / 50.0
                );
                println!(
                    "  memory: RSS {} MiB (+{} MiB over start), peak {} MiB, VRAM +{} MiB (amdgpu only)",
                    proc_kib("VmRSS:") / 1024,
                    (proc_kib("VmRSS:").saturating_sub(rss0)) / 1024,
                    proc_kib("VmHWM:") / 1024,
                    vram_mib().saturating_sub(vram0)
                );
            }
            println!("  VRAM after dropping the last embedder is read by the caller of this tool");
        }
        Some("select") => {
            let dev: DeviceRequest = args
                .get(3)
                .map(|d| d.parse().unwrap())
                .unwrap_or(DeviceRequest::Auto);
            let t0 = Instant::now();
            let r = LocalEmbedder::open(
                &args[1],
                variant(&args[2]),
                &Options::default().device(dev).threads(4),
            );
            let secs = t0.elapsed().as_secs_f64();
            match r {
                Ok(e) => {
                    println!("{}", e.selection().why());
                    println!("opened in {secs:.2} s (all attempts, canary included)");
                    for a in &e.selection().attempts {
                        println!(
                            "  {:14} {:?} in {:.2} s",
                            a.accelerator,
                            a.outcome,
                            a.elapsed.as_secs_f64()
                        );
                    }
                }
                Err(e) => {
                    println!("FAILED: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("devices") => {
            // Every accelerator forced in turn: does it open, how well does it agree, how fast is it.
            let v = variant(&args[2]);
            let fx = fixtures();
            let texts: Vec<&str> = fx.iter().map(|x| x.text.as_str()).collect();
            let short = "part time nurse job near Zurich with flexible weekend hours";
            for acc in cmbd_local::Accelerator::ALL {
                let t0 = Instant::now();
                let r = LocalEmbedder::open(
                    &args[1],
                    v,
                    &Options::default()
                        .device(DeviceRequest::Only(acc))
                        .threads(4),
                );
                let open_s = t0.elapsed().as_secs_f64();
                match r {
                    Err(e) => println!("{acc:13} FAILED  {}", e.to_string().replace('\n', " | ")),
                    Ok(e) => {
                        let vecs = embed_fixtures(&e);
                        let a = agreement(&vecs, &reference().vectors, 10);
                        let w = agreement(&vecs, &cloud_reference().vectors, 10);
                        let t0 = Instant::now();
                        for _ in 0..3 {
                            e.embed(&texts, &EmbedOptions::default()).unwrap();
                        }
                        let per = t0.elapsed().as_secs_f64() * 1000.0 / 150.0;
                        let t0 = Instant::now();
                        for _ in 0..10 {
                            e.embed(&[short], &EmbedOptions::default()).unwrap();
                        }
                        let q = t0.elapsed().as_secs_f64() * 100.0;
                        println!(
                            "{acc:13} ok  open {open_s:.2}s  cos mean {:.5} min {:.5}  overlap {:.3}/{:.1}  vs WorkersAI cos {:.5}/{:.5}  {per:.1} ms/passage  {q:.1} ms/query",
                            a.cos_mean,
                            a.cos_min,
                            a.overlap_mean,
                            a.overlap_min,
                            w.cos_mean,
                            w.cos_min
                        );
                    }
                }
            }
        }
        Some("placement") => {
            // Which execution provider ran how many node executions, from the ONNX Runtime profile.
            let v = variant(&args[2]);
            let dev: DeviceRequest = args[3].parse().unwrap();
            let prefix = std::env::temp_dir().join(format!("cmbd-profile-{}", std::process::id()));
            let e = LocalEmbedder::open(
                &args[1],
                v,
                &Options::default()
                    .device(dev)
                    .threads(4)
                    .verify(false)
                    .profile(&prefix),
            )
            .unwrap_or_else(|e| panic!("open on {dev}: {e}"));
            let fx = fixtures();
            let texts: Vec<&str> = fx.iter().take(8).map(|x| x.text.as_str()).collect();
            for _ in 0..3 {
                e.embed(&texts, &EmbedOptions::default()).unwrap();
            }
            let file = e.end_profile().expect("profile file name");
            let json = std::fs::read_to_string(&file).expect("profile file");
            let rows: Vec<serde_json::Value> = serde_json::from_str(&json).expect("profile json");
            let mut by: std::collections::BTreeMap<String, (u64, f64)> = Default::default();
            for r in &rows {
                if r["cat"] == "Node"
                    && let Some(p) = r["args"]["provider"].as_str()
                {
                    let us = r["dur"].as_f64().unwrap_or(0.0);
                    let e = by.entry(p.to_string()).or_default();
                    e.0 += 1;
                    e.1 += us;
                }
            }
            println!(
                "{dev} {}: node executions by provider (3 runs of 8 passages)",
                v.backend()
            );
            for (p, (n, us)) in &by {
                println!("  {p:32} {n:6} node runs, {:.1} ms in kernels", us / 1000.0);
            }
            let _ = std::fs::remove_file(&file);
        }
        Some("shrink") => {
            let r = reference();
            for (label, dims, fmt) in [
                ("768 f32 vs 768 f32", 768, Format::F32),
                ("768 f32 vs 512 f32", 512, Format::F32),
                ("768 f32 vs 256 f32", 256, Format::F32),
                ("768 f32 vs 256 int8", 256, Format::Int8),
                ("768 f32 vs 128 f32", 128, Format::F32),
                ("768 f32 vs 128 int8", 128, Format::Int8),
            ] {
                let s: Vec<_> = r
                    .vectors
                    .iter()
                    .map(|v| v.truncate(dims).unwrap().convert(fmt).unwrap())
                    .collect();
                print_agreement(label, &agreement(&r.vectors, &s, 10));
            }
        }
        Some("prompts") => {
            // prompts MODEL_DIR VARIANT [VARIANT...]: the first variant is the reference (use fp32).
            let docs = fixtures();
            let qs = queries();
            let dt: Vec<&str> = docs.iter().map(|x| x.text.as_str()).collect();
            let qt: Vec<&str> = qs.iter().map(|x| x.text.as_str()).collect();
            let mut results: Vec<(String, &str, Vec<cmbd::Vector>, Vec<cmbd::Vector>)> = vec![];
            for v in &args[2..] {
                let e = LocalEmbedder::from_dir(&args[1], variant(v), 4).unwrap();
                for s in [PromptScheme::NONE, PromptScheme::CARD] {
                    let d = e
                        .embed(
                            &dt,
                            &EmbedOptions {
                                prompt: s.document,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .vectors;
                    let q = e
                        .embed(
                            &qt,
                            &EmbedOptions {
                                prompt: s.query,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .vectors;
                    results.push((e.backend().to_string(), s.name, d, q));
                }
            }
            println!("retrieval (48 queries over 50 documents):");
            for (b, s, d, q) in &results {
                let r = relevance(&qs, &docs, q, d);
                println!(
                    "  {b:11} {s:5}: own-language hit@1 {:.3} | role hit@1 {:.3} | MRR {:.3} | P@4 {:.3}",
                    r.own_hit1, r.role_hit1, r.mrr, r.p_at_4
                );
            }
            let find = |b: &str, s: &str| results.iter().find(|r| r.0 == b && r.1 == s).unwrap();
            let base = results[0].0.clone();
            println!(
                "document-document top-10 neighbour stability, {base} none vs {base} card (same texts, other scheme):"
            );
            let (_, _, dn, _) = find(&base, "none");
            let (_, _, dc, _) = find(&base, "card");
            // Different prompts do not pair for comparison, so compare neighbour sets directly.
            let (nn, nc) = (neighbours(dn, 10), neighbours(dc, 10));
            let ov: Vec<f64> = nn
                .iter()
                .zip(&nc)
                .map(|(a, b)| a.iter().filter(|j| b.contains(j)).count() as f64 / 10.0)
                .collect();
            println!(
                "  overlap mean {:.3} min {:.1}",
                ov.iter().sum::<f64>() / ov.len() as f64,
                ov.iter().cloned().fold(1.0, f64::min)
            );
            println!("cross-backend agreement against {base}, per scheme (documents; queries):");
            for (b, s, d, q) in results.iter().filter(|r| r.0 != base) {
                let (_, _, rd, rq) = find(&base, s);
                let ad = agreement(d, rd, 10);
                let aq = agreement(q, rq, 10);
                println!(
                    "  {b:11} {s:5}: docs cos mean {:.5} min {:.5} overlap {:.3} | queries cos mean {:.5} min {:.5}",
                    ad.cos_mean, ad.cos_min, ad.overlap_mean, aq.cos_mean, aq.cos_min
                );
            }
        }
        Some("canary") => {
            // The canary of cmbd-local: three fixture texts with their recorded full-precision
            // vectors and one long text whose vector is the fp16 model on the CPU.
            let fx = fixtures();
            let r = reference();
            let pick = |id: &str| fx.iter().position(|f| f.id == id).expect(id);
            let ids = ["nurse-fr", "backend-en", "bakery-it"];
            let long_ids = [
                "nurse-en",
                "electrician-en",
                "backend-en",
                "accountant-en",
                "bakery-en",
                "driver-en",
                "teacher-en",
            ];
            let long = long_ids
                .iter()
                .map(|id| fx[pick(id)].text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let mut texts: Vec<String> = ids.iter().map(|id| fx[pick(id)].text.clone()).collect();
            texts.push(long.clone());
            let e = LocalEmbedder::from_dir(&args[1], Variant::Fp16, 4).unwrap();
            println!("long text: {} tokens", e.count_tokens(&long));
            let long_vec = e
                .embed(&[long.as_str()], &EmbedOptions::default())
                .unwrap()
                .vectors
                .remove(0);
            let mut prov = r.provenance.clone();
            prov.backend = "canary".into();
            let mut vectors: Vec<cmbd::Vector> = ids
                .iter()
                .map(|id| cmbd::Vector::new_f32(prov.clone(), r.vectors[pick(id)].to_f32()))
                .collect();
            vectors.push(cmbd::Vector::new_f32(prov.clone(), long_vec.to_f32()));
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cmbd-local/canary");
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                dir.join("texts.json"),
                serde_json::to_string_pretty(&texts).unwrap(),
            )
            .unwrap();
            std::fs::write(dir.join("vectors.cmbv"), write_set(&vectors).unwrap()).unwrap();
            println!("wrote {}", dir.display());
        }
        Some("cfprompt") => {
            // cfprompt MODEL_DIR: does Workers AI apply a prompt of its own? Cosine of the
            // recorded Workers AI vectors with fp32 vectors made under each prefix.
            let cloud = cloud_reference().vectors;
            let e = LocalEmbedder::from_dir(&args[1], Variant::Fp32, 4).unwrap();
            let f = fixtures();
            let t: Vec<&str> = f.iter().map(|x| x.text.as_str()).collect();
            for p in cmbd::Prompt::ALL {
                let v = e
                    .embed(
                        &t,
                        &EmbedOptions {
                            prompt: p,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                    .vectors;
                let c: Vec<f64> = v
                    .iter()
                    .zip(&cloud)
                    .map(|(a, b)| {
                        a.to_f32()
                            .iter()
                            .zip(b.to_f32())
                            .map(|(x, y)| f64::from(*x) * f64::from(y))
                            .sum()
                    })
                    .collect();
                println!(
                    "  fp32 {:19} vs Workers AI: cos mean {:.5} min {:.5}",
                    p.id(),
                    c.iter().sum::<f64>() / 50.0,
                    c.iter().cloned().fold(1.0, f64::min)
                );
            }
        }
        Some("compare") => {
            let load = |p: &str| -> VectorSet { read_set(&std::fs::read(p).unwrap()).unwrap() };
            let a = load(&args[1]);
            let b = args.get(2).map(|p| load(p)).unwrap_or_else(reference);
            print_agreement(
                &a.provenance.backend,
                &agreement(&a.vectors, &b.vectors, 10),
            );
        }
        Some("cloudflare") => {
            let acct = std::env::var("CF_ACCOUNT_ID").expect("CF_ACCOUNT_ID");
            let tok = std::env::var("CF_API_TOKEN").expect("CF_API_TOKEN");
            let e = cmbd_cloudflare::CloudflareEmbedder::new(acct, tok);
            let f = fixtures();
            let texts: Vec<&str> = f.iter().map(|x| x.text.as_str()).collect();
            let out = e.embed(&texts, &EmbedOptions::default()).expect("embed");
            println!("metered cost: {:?}", out.cost);
            print_agreement(
                "cloudflare",
                &agreement(&out.vectors, &reference().vectors, 10),
            );
            if let Some(p) = args.get(1) {
                std::fs::write(p, write_set(&out.vectors).unwrap()).unwrap();
            }
        }
        _ => eprintln!(
            "{}",
            include_str!("cmbd-bench.rs")
                .lines()
                .skip(5)
                .take(7)
                .collect::<Vec<_>>()
                .join("\n")
        ),
    }
}
