#!/usr/bin/env bash
set -euo pipefail
exec 2>&1
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
export CARGO_TERM_COLOR="${CARGO_TERM_COLOR:-always}"
# The quantised model (174 MB) is downloaded once per runner and reused.
export CMBD_MODEL_CACHE="${CMBD_MODEL_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/cmbd}"

# Retain the exact committed graph used by all locked checks.
cp Cargo.lock "${ARTIFACT_ROOT:?}/Cargo.lock"

python3 .github/check-first-party.py
rustc --version
cargo fmt --all --check
cargo metadata --locked --format-version 1 > dependency-metadata.json
cargo clippy --locked --all-targets -- -D warnings
# Unit tests, the Cloudflare mock, the golden files and the conformance
# suite on the local backend (q4) in one run.
cargo test --locked
# The browser package's vector arithmetic must match the Rust bytes.
(cd packages/cmbd-web && node --test test/vector.test.js)
