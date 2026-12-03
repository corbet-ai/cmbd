// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The model files of each [`Variant`](crate::Variant) as chws [`Pack`]s.
//!
//! They come from the `onnx-community/embeddinggemma-2-ONNX` repository
//! (Apache-2.0, converted from the official checkpoint) at a pinned revision,
//! each file with its size and SHA-256. The pack directory is the cache
//! directory itself (`id` is `.`), so the files lie where they always did:
//! `<cache>/tokenizer.json` and `<cache>/onnx/<stem>.onnx[_data]`. A cache
//! written by an earlier version is found as it is.

use chws::{FileSpec, Pack};

const BASE: &str = "https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/resolve/daa72c51243991dfcaf9f9137d2c573d8f7790c0";
const LICENCE: &str = "Apache-2.0";

const fn file(name: &'static str, sha256: &'static str, size: u64) -> FileSpec {
    FileSpec {
        name,
        url_path: name,
        sha256,
        size,
    }
}

const TOKENIZER: FileSpec = file(
    "tokenizer.json",
    "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
    32_170_510,
);

const fn pack(files: &'static [FileSpec]) -> Pack {
    Pack {
        id: ".",
        base_url: BASE,
        files,
        licence: LICENCE,
    }
}

pub(crate) static FP32: Pack = pack(&[
    TOKENIZER,
    file(
        "onnx/model.onnx",
        "bc47de15f81208a5c99e5ab10f746d5e33b51ea228b7dc0bef9c133a94f1c1c3",
        421_421,
    ),
    file(
        "onnx/model.onnx_data",
        "9fd452bfc6916e5a92f080f8dada35598ca4512b21c65897d4c5974d5f9630a2",
        1_084_170_240,
    ),
]);

pub(crate) static FP16: Pack = pack(&[
    TOKENIZER,
    file(
        "onnx/model_fp16.onnx",
        "a49e227d7e0e5f4ee606d79879d084264366367bc6318f344ab179e35d4fd6a4",
        425_780,
    ),
    file(
        "onnx/model_fp16.onnx_data",
        "b9dbe09415d77c8686ba6e216a244086f4ada1608238c13f2bfaa587ba627207",
        542_085_120,
    ),
]);

pub(crate) static Q8: Pack = pack(&[
    TOKENIZER,
    file(
        "onnx/model_quantized.onnx",
        "d06edd601f851c633a2519304cbeb8dc6170d7ceb61b436625c17fb9b6e74953",
        495_165,
    ),
    file(
        "onnx/model_quantized.onnx_data",
        "278a7ff1248c3618e4bd11a607fc54f7bdc7778854230f3956d3f86bd9db4f3b",
        313_724_928,
    ),
]);

pub(crate) static Q4: Pack = pack(&[
    TOKENIZER,
    file(
        "onnx/model_q4.onnx",
        "f9eeba97acddf139b8ee2ddf04bc30dceafa88de93fadf74d7644e0d61a477a9",
        490_742,
    ),
    file(
        "onnx/model_q4.onnx_data",
        "c3975f2d1ab7a1878ae31a7d7a9b7804a827aff3800b60dfceafce21cac3df49",
        174_028_800,
    ),
]);

pub(crate) static Q4F16: Pack = pack(&[
    TOKENIZER,
    file(
        "onnx/model_q4f16.onnx",
        "53feeced79582d661e30adeaa9829cea90d92b1c78347e26fd123773580f71d0",
        495_298,
    ),
    file(
        "onnx/model_q4f16.onnx_data",
        "c39fbaa1fb4221f04beb82786a06b81999c514fd39e84fcd58ef79413c87fa56",
        156_862_464,
    ),
]);
