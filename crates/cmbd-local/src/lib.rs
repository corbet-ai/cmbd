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
//! passes the [canary](canary) (its vectors agree with full precision), and
//! falls back step by step to the CPU. [`LocalEmbedder::selection`] says what
//! was chosen and why every earlier candidate was not. All of the choosing is
//! in [`select`]; the order is in [`device`].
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
//! println!("{}", e.selection().why()); // e.g. "webgpu: chosen (canary cosine 0.98...)"
//! let v = e.embed(&["hello"], &EmbedOptions::default())?;
//! # Ok::<(), cmbd::Error>(())
//! ```

pub mod canary;
pub mod device;
mod ort_backend;
pub mod probe;
pub mod select;

pub use device::{Accelerator, DeviceRequest, Kind, Platform};
pub use select::{Attempt, Backend, Outcome, Presence, Runner, Selection, select};

use cmbd::{
    EMBEDDING_GEMMA_2, EmbedOptions, Embedded, Embedder, Error, ModelPreset, Result, finish,
};
use ort_backend::OrtBackend;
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

    /// Files to fetch, with their exact sizes in bytes.
    pub fn files(self) -> Vec<(String, u64)> {
        let (graph, data) = match self {
            Variant::Fp32 => (421_421, 1_084_170_240),
            Variant::Fp16 => (425_780, 542_085_120),
            Variant::Q8 => (495_165, 313_724_928),
            Variant::Q4 => (490_742, 174_028_800),
            Variant::Q4F16 => (495_298, 156_862_464),
        };
        let s = self.stem();
        vec![
            ("tokenizer.json".into(), 32_170_510),
            (format!("onnx/{s}.onnx"), graph),
            (format!("onnx/{s}.onnx_data"), data),
        ]
    }
}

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
    runner: Box<dyn Runner>,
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
        let backend = OrtBackend {
            dir: dir.to_path_buf(),
            variant,
            threads: options.threads,
            pad_id,
            platform: Platform::current(),
            profile: options.profile.clone(),
        };
        let bar = canary::bar(variant);
        let verify = options.verify;
        let check = |r: &dyn Runner| -> std::result::Result<String, String> {
            if !verify {
                return Ok("not verified".into());
            }
            let canary = canary::canary();
            let ids: Vec<Vec<i64>> = canary
                .texts
                .iter()
                .map(|t| tokenize(&tokenizer, &preset, t, None).map_err(|e| e.to_string()))
                .collect::<std::result::Result<_, _>>()?;
            let batch: Vec<&[i64]> = ids.iter().map(Vec::as_slice).collect();
            let got = r.run(&batch)?;
            canary::check(canary, &got, bar)
        };
        match select(options.device, backend.platform, &backend, &check) {
            Ok((runner, selection)) => Ok(Self {
                variant,
                preset,
                tokenizer,
                runner,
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
        self.runner.end_profile()
    }

    /// Number of tokens `text` has for this model (before any task prefix).
    pub fn count_tokens(&self, text: &str) -> usize {
        self.tokenize(text, None).map(|t| t.len()).unwrap_or(0)
    }

    fn tokenize(&self, text: &str, limit: Option<u32>) -> Result<Vec<i64>> {
        tokenize(&self.tokenizer, &self.preset, text, limit)
    }
}

/// Download the files of `variant` into `dir` (size-checked, atomic rename).
#[cfg(feature = "download")]
fn fetch(dir: &Path, variant: Variant) -> Result<()> {
    static DOWNLOADING: Mutex<()> = Mutex::new(());
    let _guard = DOWNLOADING.lock().unwrap_or_else(|p| p.into_inner());
    for (rel, size) in variant.files() {
        let target: PathBuf = dir.join(&rel);
        if std::fs::metadata(&target)
            .map(|m| m.len() == size)
            .unwrap_or(false)
        {
            continue;
        }
        std::fs::create_dir_all(target.parent().unwrap()).map_err(be)?;
        let url = format!(
            "https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/resolve/main/{rel}"
        );
        let resp = ureq::get(&url).call().map_err(be)?;
        let part = target.with_extension(format!("part{}", std::process::id()));
        let mut out = std::fs::File::create(&part).map_err(be)?;
        let n = std::io::copy(&mut resp.into_body().into_reader(), &mut out).map_err(be)?;
        if n != size {
            let _ = std::fs::remove_file(&part);
            return Err(Error::Backend(format!(
                "{rel}: got {n} bytes, expected {size}"
            )));
        }
        std::fs::rename(&part, &target).map_err(be)?;
    }
    Ok(())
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
            for (&i, v) in group.iter().zip(self.runner.run(&batch).map_err(be)?) {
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
