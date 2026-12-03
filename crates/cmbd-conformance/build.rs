// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The WebGPU build of ONNX Runtime links Dawn as a shared library
//! (`libwebgpu_dawn.so`, `.dylib`) that `ort` places beside the binaries and
//! tests of this workspace. Let those binaries find it next to themselves, and
//! one directory up for tests, which run from `deps/`. An application does the
//! same for its own binary (see docs/accelerators.md).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let origin = match os.as_str() {
        "linux" => "$ORIGIN",
        "macos" => "@loader_path",
        _ => return,
    };
    for dir in [origin.to_string(), format!("{origin}/..")] {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
