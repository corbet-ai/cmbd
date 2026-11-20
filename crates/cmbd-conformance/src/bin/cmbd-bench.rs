// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Measurement tool.
//!
//! ```text
//! cmbd-bench conform  MODEL_DIR VARIANT [OUT.cmbv]   agreement with the reference
//! cmbd-bench speed    MODEL_DIR VARIANT              load time, per-text latency
//! cmbd-bench prompts  MODEL_DIR REF_VARIANT [VARIANT...]   prompt schemes: retrieval, stability, agreement
//! cmbd-bench shrink                                  top-10 overlap after shrinking
//! cmbd-bench compare  A.cmbv [B.cmbv]                agreement of A with B (default: reference)
//! cmbd-bench cloudflare                              manual: needs CF_ACCOUNT_ID, CF_API_TOKEN
//! ```

use cmbd::{EmbedOptions, Embedder, Format, PromptScheme, VectorSet, read_set, write_set};
use cmbd_conformance::{
    agreement, cloud_reference, fixtures, neighbours, queries, reference, relevance,
};
use cmbd_local::{LocalEmbedder, Variant};
use std::time::Instant;

fn variant(s: &str) -> Variant {
    Variant::from_name(s).unwrap_or_else(|| panic!("variant: fp32 fp16 q8 q4 q4f16, got {s}"))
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
            let e = LocalEmbedder::from_dir(&args[1], variant(&args[2]), 4).unwrap();
            let v = embed_fixtures(&e);
            print_agreement(e.backend(), &agreement(&v, &reference().vectors, 10));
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
            let short = "part time nurse job near Zurich with flexible weekend hours";
            let fx = fixtures();
            let t0 = Instant::now();
            let probe = LocalEmbedder::from_dir(dir, v, 4).unwrap();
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
                "variant {} load {:.2}s short={ntok_s} tok long={ntok_l} tok",
                v.backend(),
                load
            );
            for threads in [1usize, 4] {
                let e = LocalEmbedder::from_dir(dir, v, threads).unwrap();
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
            }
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
