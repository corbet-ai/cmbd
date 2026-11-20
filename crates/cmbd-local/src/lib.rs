// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! cmbd backend: EmbeddingGemma 2 on ONNX Runtime (CPU).
//!
//! Model files come from the `onnx-community/embeddinggemma-2-ONNX`
//! repository (Apache-2.0, converted from the official checkpoint). Pick a
//! [`Variant`]; [`LocalEmbedder::download`] fetches the files on first use
//! into a cache directory, [`LocalEmbedder::from_dir`] opens a directory that
//! already holds them (`tokenizer.json` and `onnx/model*.onnx[_data]`).

use cmbd::{
    EMBEDDING_GEMMA_2, EmbedOptions, Embedded, Embedder, Error, ModelPreset, Result, finish,
};
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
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

    fn stem(self) -> &'static str {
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

static ENV: OnceLock<std::result::Result<ort::environment::Environment, String>> = OnceLock::new();

/// ONNX Runtime allows one environment per process; cmbd creates it on first
/// use. An application that creates its own `ort` environment first must do
/// so before opening a `LocalEmbedder` and gets an error here.
fn env() -> Result<&'static ort::environment::Environment> {
    ENV.get_or_init(|| {
        ort::environment::init()
            .with_name("cmbd")
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|e| Error::Backend(e.clone()))
}

fn be(e: impl std::fmt::Display) -> Error {
    Error::Backend(e.to_string())
}

pub struct LocalEmbedder {
    variant: Variant,
    preset: ModelPreset,
    tokenizer: Tokenizer,
    session: Mutex<Session>,
    pad_id: i64,
    max_batch: usize,
}

impl LocalEmbedder {
    /// Open a model directory laid out like the Hugging Face repository.
    /// `threads` is the intra-op thread count (0 lets the runtime decide).
    pub fn from_dir(dir: impl AsRef<Path>, variant: Variant, threads: usize) -> Result<Self> {
        let dir = dir.as_ref();
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(be)?;
        let pad_id = tokenizer.token_to_id("<pad>").unwrap_or(0) as i64;
        let mut builder = Session::builder(env()?).map_err(be)?;
        builder = builder
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(be)?;
        if threads > 0 {
            builder = builder.with_intra_threads(threads).map_err(be)?;
        }
        builder = builder.with_inter_threads(1).map_err(be)?;
        let session = builder
            .commit_from_file(dir.join("onnx").join(format!("{}.onnx", variant.stem())))
            .map_err(be)?;
        Ok(Self {
            variant,
            preset: EMBEDDING_GEMMA_2,
            tokenizer,
            session: Mutex::new(session),
            pad_id,
            max_batch: 8,
        })
    }

    /// Fetch missing model files into `cache` (a directory), then open it.
    /// Files are checked by size; a partial download is never left in place.
    #[cfg(feature = "download")]
    pub fn download(cache: impl AsRef<Path>, variant: Variant, threads: usize) -> Result<Self> {
        static DOWNLOADING: Mutex<()> = Mutex::new(());
        let _guard = DOWNLOADING.lock().unwrap_or_else(|p| p.into_inner());
        let dir = cache.as_ref();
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
        Self::from_dir(dir, variant, threads)
    }

    /// Texts per forward pass (default 8). Texts are sorted by length first.
    pub fn max_batch(mut self, n: usize) -> Self {
        self.max_batch = n.max(1);
        self
    }

    pub fn variant(&self) -> Variant {
        self.variant
    }

    /// Number of tokens `text` has for this model (before any task prefix).
    pub fn count_tokens(&self, text: &str) -> usize {
        self.tokenize(text, None).map(|t| t.len()).unwrap_or(0)
    }

    fn tokenize(&self, text: &str, limit: Option<u32>) -> Result<Vec<i64>> {
        let enc = self.tokenizer.encode(text, true).map_err(be)?;
        let max = limit
            .unwrap_or(self.preset.max_tokens)
            .min(self.preset.max_tokens) as usize;
        Ok(enc.get_ids().iter().take(max).map(|&i| i as i64).collect())
    }

    fn run(&self, batch: &[&Vec<i64>]) -> Result<Vec<Vec<f32>>> {
        let b = batch.len();
        let l = batch.iter().map(|t| t.len()).max().unwrap_or(0);
        let mut ids = vec![self.pad_id; b * l];
        let mut mask = vec![0i64; b * l];
        for (i, t) in batch.iter().enumerate() {
            ids[i * l..i * l + t.len()].copy_from_slice(t);
            mask[i * l..i * l + t.len()].fill(1);
        }
        let empty = || Tensor::from_array(([0usize, 512], Vec::<f32>::new())).map_err(be);
        let mut session = self
            .session
            .lock()
            .map_err(|_| be("session lock poisoned"))?;
        let outputs = session
            .run(ort::inputs![
                "input_ids" => Tensor::from_array(([b, l], ids)).map_err(be)?,
                "attention_mask" => Tensor::from_array(([b, l], mask)).map_err(be)?,
                "image_features" => empty()?,
                "video_features" => empty()?,
                "audio_features" => empty()?,
            ])
            .map_err(be)?;
        let (shape, data) = outputs["sentence_embedding"]
            .try_extract_tensor::<f32>()
            .map_err(be)?;
        let w = *shape.last().ok_or_else(|| be("scalar output"))? as usize;
        if data.len() != b * w {
            return Err(be(format!(
                "output has {} values for {b} texts",
                data.len()
            )));
        }
        Ok(data.chunks_exact(w).map(<[f32]>::to_vec).collect())
    }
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
            let batch: Vec<&Vec<i64>> = group.iter().map(|&i| &tokens[i]).collect();
            for (&i, v) in group.iter().zip(self.run(&batch)?) {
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
