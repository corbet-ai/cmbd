// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! cmbd backend: EmbeddingGemma 2 on ONNX Runtime, on the best hardware the
//! device has.
//!
//! Model files come from the `onnx-community/embeddinggemma-2-ONNX`
//! repository (Apache-2.0, converted from the official checkpoint). Pick a
//! [`Variant`]; [`LocalEmbedder::download`] fetches the files on first use
//! into a cache directory, [`LocalEmbedder::from_dir`] opens a directory that
//! already holds them (`tokenizer.json` and `onnx/model*.onnx[_data]`). Both
//! run on the CPU, as they always did.
//!
//! The device-aware calls are [`LocalEmbedder::open`] and
//! [`LocalEmbedder::download_with`] with [`Options`]: the default request is
//! `auto`, which probes the machine, takes the best accelerator that opens and
//! passes the [canary] (its vectors agree with full precision), and
//! falls back step by step to the CPU. [`LocalEmbedder::selection`] says what
//! was chosen and why every earlier candidate was not. The choosing, the order
//! of accelerators, the hardware look and the model files are the common
//! library `chws` (its [`select`](mod@select), [`device`], [`probe`] and model store); the
//! ONNX Runtime providers are its back end `cnnx`. This crate holds what is
//! specific to EmbeddingGemma: the model's inputs and outputs, the tokenizer
//! and the [canary] texts.
//!
//! ```ignore
//! // Compiled as `examples/auto.rs`; not a doctest because the process needs
//! // the model files and, with the WebGPU build, `libwebgpu_dawn` on its path.
//! use cmbd::{Embedder, EmbedOptions};
//! use cmbd_local::{LocalEmbedder, Options, Variant};
//!
//! let e = LocalEmbedder::download_with(
//!     "/var/cache/cmbd",
//!     Variant::Q4,
//!     &Options::default().device("auto".parse().unwrap()),
//! )?;
//! println!("{}", e.selection().why()); // e.g. "webgpu: chosen (1 cases, cosine 0.98...)"
//! let v = e.embed(&["hello"], &EmbedOptions::default())?;
//! # Ok::<(), cmbd::Error>(())
//! ```

pub mod canary;
mod packs;
mod runner;

pub use chws::{
    Accelerator, Attempt, DeviceRequest, Kind, Outcome, Platform, Presence, Selection, device,
    probe,
};
pub use select::select;

/// The choosing, as it was reachable before the code moved to chws (the module
/// path is kept; the function now also takes the model file and its options).
pub mod select {
    pub use chws::Presence;
    pub use chws::select::{
        Attempt, ModelSet, Outcome, SelectOptions, Selection, select, select_set, select_with,
    };
}

use chws::conformance::{Tolerance, spec_verifier};
use chws::{OpenOptions, Pack, Precision, Session, Store};
use cmbd::{
    EMBEDDING_GEMMA_2, EmbedOptions, Embedded, Embedder, Error, ModelPreset, Result, finish,
};
use cnnx::Cnnx;
use std::path::{Path, PathBuf};
#[cfg(feature = "download")]
use std::sync::Mutex;
use tokenizers::Tokenizer;

/// Which build of the model to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// Full precision, the conformance reference (1.08 GB).
    Fp32,
    Fp16,
    /// int8 weights (`model_quantized`).
    Q8,
    /// 4-bit weights, f32 activations. Smallest f32-activation build.
    Q4,
    /// 4-bit weights, f16 activations.
    Q4F16,
}

impl Variant {
    pub const ALL: [Variant; 5] = [
        Variant::Fp32,
        Variant::Fp16,
        Variant::Q8,
        Variant::Q4,
        Variant::Q4F16,
    ];

    /// Backend id recorded in provenance.
    pub fn backend(self) -> &'static str {
        match self {
            Variant::Fp32 => "onnx-fp32",
            Variant::Fp16 => "onnx-fp16",
            Variant::Q8 => "onnx-q8",
            Variant::Q4 => "onnx-q4",
            Variant::Q4F16 => "onnx-q4f16",
        }
    }

    pub fn from_name(name: &str) -> Option<Variant> {
        Variant::ALL
            .into_iter()
            .find(|v| v.backend().trim_start_matches("onnx-") == name)
    }

    pub(crate) fn stem(self) -> &'static str {
        match self {
            Variant::Fp32 => "model",
            Variant::Fp16 => "model_fp16",
            Variant::Q8 => "model_quantized",
            Variant::Q4 => "model_q4",
            Variant::Q4F16 => "model_q4f16",
        }
    }

    /// How precise the weights are, in the classes chws tells apart.
    pub fn precision(self) -> Precision {
        match self {
            Variant::Fp32 => Precision::Fp32,
            Variant::Fp16 => Precision::Fp16,
            Variant::Q8 => Precision::Q8,
            Variant::Q4 => Precision::Q4,
            Variant::Q4F16 => Precision::Q4F16,
        }
    }

    /// The model files of this build: names, sizes, checksums and the
    /// official place they come from.
    pub fn pack(self) -> &'static Pack {
        match self {
            Variant::Fp32 => &packs::FP32,
            Variant::Fp16 => &packs::FP16,
            Variant::Q8 => &packs::Q8,
            Variant::Q4 => &packs::Q4,
            Variant::Q4F16 => &packs::Q4F16,
        }
    }

    /// Files to fetch, with their exact sizes in bytes.
    pub fn files(self) -> Vec<(String, u64)> {
        self.pack()
            .files
            .iter()
            .map(|f| (f.name.to_string(), f.size))
            .collect()
    }
}

/// The directory the tests and tools keep the model files in: `CMBD_MODEL_CACHE`
/// when set, else `$XDG_CACHE_HOME/cmbd`, else `~/.cache/cmbd`. An application
/// passes its own directory to [`LocalEmbedder::download`]; this is only a
/// convenient default.
pub fn default_cache_dir() -> PathBuf {
    Store::for_app("cmbd", &["CMBD_MODEL_CACHE"])
        .root()
        .to_path_buf()
}

/// The canary as `chws::select` takes it.
type Verify = dyn Fn(&dyn Session) -> std::result::Result<String, String>;

fn be(e: impl std::fmt::Display) -> Error {
    Error::Backend(e.to_string())
}

/// How to open the model: on which device, with how many threads.
#[derive(Clone, Debug)]
pub struct Options {
    /// What to run on. Default [`DeviceRequest::Auto`].
    pub device: DeviceRequest,
    /// Intra-op threads of the CPU provider (0 lets the runtime decide).
    pub threads: usize,
    /// Run the canary on every accelerator before choosing it (default). Turn
    /// off only to measure the cost of the check.
    pub verify: bool,
    /// Write an ONNX Runtime profile with this file name prefix; read it with
    /// [`LocalEmbedder::end_profile`].
    pub profile: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            device: DeviceRequest::Auto,
            threads: 0,
            verify: true,
            profile: None,
        }
    }
}

impl Options {
    pub fn device(mut self, device: DeviceRequest) -> Self {
        self.device = device;
        self
    }
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }
    pub fn verify(mut self, verify: bool) -> Self {
        self.verify = verify;
        self
    }
    pub fn profile(mut self, prefix: impl Into<PathBuf>) -> Self {
        self.profile = Some(prefix.into());
        self
    }
}

pub struct LocalEmbedder {
    variant: Variant,
    preset: ModelPreset,
    tokenizer: Tokenizer,
    session: Box<dyn Session>,
    pad_id: i64,
    selection: Selection,
    max_batch: usize,
}

/// Token ids of `text` for `tokenizer`, cut at `limit` (and the model's window).
fn tokenize(
    tokenizer: &Tokenizer,
    preset: &ModelPreset,
    text: &str,
    limit: Option<u32>,
) -> Result<Vec<i64>> {
    let enc = tokenizer.encode(text, true).map_err(be)?;
    let max = limit.unwrap_or(preset.max_tokens).min(preset.max_tokens) as usize;
    Ok(enc.get_ids().iter().take(max).map(|&i| i as i64).collect())
}

impl LocalEmbedder {
    /// Open a model directory laid out like the Hugging Face repository, on
    /// the CPU. `threads` is the intra-op thread count (0 lets the runtime
    /// decide). Unchanged since before device selection existed; use
    /// [`LocalEmbedder::open`] for a GPU or an NPU.
    pub fn from_dir(dir: impl AsRef<Path>, variant: Variant, threads: usize) -> Result<Self> {
        Self::open(
            dir,
            variant,
            &Options {
                device: DeviceRequest::Only(Accelerator::Cpu),
                threads,
                verify: false,
                profile: None,
            },
        )
    }

    /// Open a model directory on the device `options` ask for. See the crate
    /// documentation. Fails only for a strict request ([`DeviceRequest::Only`])
    /// that cannot be served, or when not even the CPU can run the model; the
    /// error then holds the reason for every attempt.
    pub fn open(dir: impl AsRef<Path>, variant: Variant, options: &Options) -> Result<Self> {
        let dir = dir.as_ref();
        let preset = EMBEDDING_GEMMA_2;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(be)?;
        let pad_id = tokenizer.token_to_id("<pad>").unwrap_or(0) as i64;
        let model = dir.join("onnx").join(format!("{}.onnx", variant.stem()));
        let open = OpenOptions {
            threads: options.threads,
            profile: options.profile.clone(),
        };
        let tol = Tolerance::for_precision(variant.precision());
        let verify: Box<Verify> = if options.verify {
            let ids: Vec<Vec<i64>> = canary::canary()
                .texts
                .iter()
                .map(|t| tokenize(&tokenizer, &preset, t, None).map_err(|e| e.to_string()))
                .collect::<std::result::Result<_, _>>()
                .map_err(Error::Backend)?;
            let spec = canary::spec(&ids, pad_id, tol.min_cosine).map_err(Error::Backend)?;
            Box::new(spec_verifier(vec![spec], tol))
        } else {
            Box::new(|_| Ok("not verified".into()))
        };
        match chws::select(
            options.device,
            Platform::current(),
            &Cnnx::new(),
            &model,
            &open,
            &*verify,
        ) {
            Ok((session, selection)) => Ok(Self {
                variant,
                preset,
                tokenizer,
                session,
                pad_id,
                selection,
                max_batch: 8,
            }),
            Err(selection) => Err(Error::Backend(selection.why())),
        }
    }

    /// Fetch missing model files into `cache` (a directory), then open it on
    /// the CPU. Files are checked by size; a partial download is never left in
    /// place.
    #[cfg(feature = "download")]
    pub fn download(cache: impl AsRef<Path>, variant: Variant, threads: usize) -> Result<Self> {
        fetch(cache.as_ref(), variant)?;
        Self::from_dir(cache, variant, threads)
    }

    /// Like [`LocalEmbedder::download`], then [`LocalEmbedder::open`] with `options`.
    #[cfg(feature = "download")]
    pub fn download_with(
        cache: impl AsRef<Path>,
        variant: Variant,
        options: &Options,
    ) -> Result<Self> {
        fetch(cache.as_ref(), variant)?;
        Self::open(cache, variant, options)
    }

    /// Texts per forward pass (default 8). Texts are sorted by length first.
    pub fn max_batch(mut self, n: usize) -> Self {
        self.max_batch = n.max(1);
        self
    }

    pub fn variant(&self) -> Variant {
        self.variant
    }

    /// What was chosen and why: every accelerator tried, in order, with the
    /// reason each earlier one was not used.
    pub fn selection(&self) -> &Selection {
        &self.selection
    }

    /// The accelerator running the model.
    pub fn device(&self) -> Accelerator {
        self.selection
            .chosen
            .expect("an opened embedder has a chosen accelerator")
    }

    /// The ONNX Runtime profile (JSON) of all runs so far, when
    /// [`Options::profile`] was set.
    pub fn end_profile(&self) -> Option<String> {
        self.session.end_profile()
    }

    /// Number of tokens `text` has for this model (before any task prefix).
    pub fn count_tokens(&self, text: &str) -> usize {
        self.tokenize(text, None).map(|t| t.len()).unwrap_or(0)
    }

    fn tokenize(&self, text: &str, limit: Option<u32>) -> Result<Vec<i64>> {
        tokenize(&self.tokenizer, &self.preset, text, limit)
    }
}

/// Download the files of `variant` into `dir` (size and SHA-256 checked, moved
/// into place only when complete).
#[cfg(feature = "download")]
fn fetch(dir: &Path, variant: Variant) -> Result<()> {
    static DOWNLOADING: Mutex<()> = Mutex::new(());
    let _guard = DOWNLOADING.lock().unwrap_or_else(|p| p.into_inner());
    // chws creates `<root>/<id>` with `create_dir_all`, which fails for the id
    // `.` when the root itself does not exist yet (docs/CHWS-GAPS.md, 1).
    std::fs::create_dir_all(dir).map_err(be)?;
    Store::at(dir).fetch(variant.pack()).map(|_| ()).map_err(be)
}

impl Embedder for LocalEmbedder {
    fn preset(&self) -> &ModelPreset {
        &self.preset
    }

    fn backend(&self) -> &str {
        self.variant.backend()
    }

    fn embed(&self, texts: &[&str], options: &EmbedOptions) -> Result<Embedded> {
        let tokens: Vec<Vec<i64>> = texts
            .iter()
            .map(|t| self.tokenize(&options.prompt.apply(t), options.max_tokens))
            .collect::<Result<_>>()?;
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_by_key(|&i| tokens[i].len());
        let mut raw: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        for group in order.chunks(self.max_batch) {
            let batch: Vec<&[i64]> = group.iter().map(|&i| tokens[i].as_slice()).collect();
            for (&i, v) in group
                .iter()
                .zip(runner::run(self.session.as_ref(), self.pad_id, &batch).map_err(be)?)
            {
                raw[i] = Some(v);
            }
        }
        let vectors = raw
            .into_iter()
            .map(|r| finish(&self.preset, self.backend(), None, options, r.unwrap()))
            .collect::<Result<_>>()?;
        Ok(Embedded {
            vectors,
            cost: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pack_is_sound_and_keeps_the_layout() {
        for v in Variant::ALL {
            let p = v.pack();
            p.check_declaration().unwrap();
            let names: Vec<&str> = p.files.iter().map(|f| f.name).collect();
            // The layout of every earlier version of this crate.
            assert_eq!(
                names,
                [
                    "tokenizer.json".to_string(),
                    format!("onnx/{}.onnx", v.stem()),
                    format!("onnx/{}.onnx_data", v.stem())
                ]
            );
            assert_eq!(Store::at("/cache").dir(p), Path::new("/cache/."));
            assert_eq!(
                Store::at("/cache").path(p, names[2]),
                Path::new("/cache/onnx").join(format!("{}.onnx_data", v.stem()))
            );
            assert_eq!(v.files().len(), 3);
        }
    }

    #[test]
    fn the_sizes_are_the_ones_the_old_code_checked() {
        let sizes: Vec<u64> = Variant::ALL.iter().map(|v| v.files()[2].1).collect();
        assert_eq!(
            sizes,
            [
                1_084_170_240,
                542_085_120,
                313_724_928,
                174_028_800,
                156_862_464
            ]
        );
        assert!(Variant::ALL.iter().all(|v| v.files()[0].1 == 32_170_510));
    }
}
