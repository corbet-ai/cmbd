// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Byte-exact golden files: the reference shrunk and quantised. The JS package
//! asserts the same bytes, so both implementations ship identical vectors.
//! Regenerate with `CMBD_BLESS=1 cargo test -p cmbd-conformance --test golden`.

use cmbd::{Format, write_set};
use cmbd_conformance::reference;
use std::path::Path;

const CASES: [(&str, u32, Format); 3] = [
    ("ref.256.int8.cmbv", 256, Format::Int8),
    ("ref.128.f16.cmbv", 128, Format::F16),
    ("ref.512.f32.cmbv", 512, Format::F32),
];

#[test]
fn golden_files_are_stable() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden");
    for (name, dims, fmt) in CASES {
        let v: Vec<_> = reference()
            .vectors
            .iter()
            .map(|v| v.truncate(dims).unwrap().convert(fmt).unwrap())
            .collect();
        let bytes = write_set(&v).unwrap();
        let path = dir.join(name);
        if std::env::var_os("CMBD_BLESS").is_some() {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(&path, &bytes).unwrap();
        }
        assert_eq!(std::fs::read(&path).unwrap(), bytes, "{name}");
    }
}
