// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Open the model on the best device and say what was chosen.
//!
//! ```text
//! cargo run --release -p cmbd-local --example auto -- CACHE_DIR [q4|q4f16|q8|fp16|fp32] [DEVICE]
//! ```
//! `CACHE_DIR` is where the model files are (fetched on first use). `DEVICE` is
//! `auto` (default), `gpu`, `npu`, `cpu` or one accelerator name.

use cmbd::{EmbedOptions, Embedder};
use cmbd_local::{LocalEmbedder, Options, Variant};

fn main() {
    let mut args = std::env::args().skip(1);
    let cache = args.next().expect("CACHE_DIR");
    let variant = args
        .next()
        .map(|v| Variant::from_name(&v).expect("variant"))
        .unwrap_or(Variant::Q4);
    let device = args
        .next()
        .unwrap_or_else(|| "auto".into())
        .parse()
        .expect("device");
    let e = LocalEmbedder::download_with(cache, variant, &Options::default().device(device))
        .expect("open");
    println!("{}", e.selection().why());
    let out = e
        .embed(
            &["part time nurse job near Zurich"],
            &EmbedOptions::default(),
        )
        .expect("embed");
    println!(
        "{} dims on {}",
        out.vectors[0].provenance().dims,
        e.device()
    );
}
