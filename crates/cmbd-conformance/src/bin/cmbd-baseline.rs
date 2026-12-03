// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Records and checks the vectors of the 30 baseline texts.
//!
//! ```text
//! cmbd-baseline fetch  MODEL_DIR _ VARIANT         explicit model download into MODEL_DIR
//! cmbd-baseline record MODEL_DIR OUT_DIR VARIANT   write OUT_DIR/VARIANT.DEVICE.cmbv
//! cmbd-baseline check  MODEL_DIR BASE_DIR VARIANT  compare with BASE_DIR/VARIANT.DEVICE.cmbv
//! ```
//!
//! The device is `CMBD_DEVICE` (default `cpu`). It uses only the public
//! interface of `cmbd-local`, so the same tool ran before and after the port
//! onto chws.

use cmbd::{EmbedOptions, Embedder, read_set, write_set};
use cmbd_conformance::baseline_texts;
use cmbd_local::{DeviceRequest, LocalEmbedder, Options, Variant};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [cmd, model, dir, variant] = a.as_slice() else {
        panic!("usage: cmbd-baseline record|check MODEL_DIR DIR VARIANT");
    };
    let v = Variant::from_name(variant).expect("variant");
    let dev: DeviceRequest = std::env::var("CMBD_DEVICE")
        .unwrap_or_else(|_| "cpu".into())
        .parse()
        .expect("CMBD_DEVICE");
    if cmd == "fetch" {
        LocalEmbedder::download(model, v, 4).expect("download");
        println!("{variant}: in {model}");
        return;
    }
    let e = LocalEmbedder::open(model, v, &Options::default().device(dev).threads(4))
        .unwrap_or_else(|e| panic!("open on {dev}: {e}"));
    let texts = baseline_texts();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let got = e
        .embed(&refs, &EmbedOptions::default())
        .expect("embed")
        .vectors;
    let file = format!("{dir}/{variant}.{}.cmbv", e.device());
    match cmd.as_str() {
        "record" => {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(&file, write_set(&got).unwrap()).unwrap();
            println!("{file}: {} vectors on {}", got.len(), e.device());
        }
        "check" => {
            let want = read_set(&std::fs::read(&file).expect("baseline file")).unwrap();
            let cos: Vec<f32> = got
                .iter()
                .zip(&want.vectors)
                .map(|(g, w)| g.cosine(w).unwrap())
                .collect();
            let min = cos.iter().cloned().fold(f32::INFINITY, f32::min);
            let mean = cos.iter().sum::<f32>() / cos.len() as f32;
            println!(
                "{variant} on {}: cosine to baseline min {min:.6} mean {mean:.6} over {}",
                e.device(),
                cos.len()
            );
        }
        other => panic!("unknown command {other}"),
    }
}
