// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

use crate::{Error, ModelPreset, Prompt, Result};
use half::f16;
use serde::{Deserialize, Serialize};

/// Numeric format of a stored vector.
///
/// Payload layouts (all little-endian), `n` = dimensions:
///
/// * `f32`: `n * 4` bytes, IEEE 754 binary32.
/// * `f16`: `n * 2` bytes, IEEE 754 binary16.
/// * `int8`: 4 bytes `scale` (binary32) then `n` signed bytes `q`;
///   value = `q * scale`. Quantisation is symmetric per vector:
///   `scale = max|x| / 127`, `q = round(x / scale)` clamped to `[-127, 127]`
///   (round half away from zero; -128 is never produced). An all-zero vector
///   has `scale = 0`. Total `4 + n` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    F32,
    F16,
    Int8,
}

impl Format {
    /// Payload size in bytes of a vector of `dims` dimensions.
    pub fn payload_len(self, dims: u32) -> usize {
        let n = dims as usize;
        match self {
            Format::F32 => n * 4,
            Format::F16 => n * 2,
            Format::Int8 => 4 + n,
        }
    }
}

/// Where a vector came from. Callers compare provenance, never widths.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    /// Canonical model id, e.g. `google/embeddinggemma-2`.
    pub model: String,
    /// Backend that produced it, e.g. `cloudflare`, `onnx-q4`, `transformers.js-q4`.
    pub backend: String,
    /// The backend's own model id where it differs, e.g. `@cf/google/embeddinggemma-2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_model: Option<String>,
    /// Preprocessing: [`Prompt::id`] of the task prefix applied.
    pub prompt: String,
    /// Input truncation: the token limit applied to every text (texts longer
    /// than this were cut). Vectors made with different limits differ for
    /// long texts and are not comparable.
    #[serde(default = "default_truncation")]
    pub truncation: u32,
    /// Dimensions (after any Matryoshka truncation).
    pub dims: u32,
    pub format: Format,
}

fn default_truncation() -> u32 {
    8192
}

impl Provenance {
    /// Whether vectors with this provenance and `other` may be compared.
    ///
    /// Rules: same canonical model; same input truncation; prompts equal or an asymmetric
    /// query/document pair; both widths are Matryoshka widths of the model
    /// (for a model unknown to cmbd the widths must be equal). Backend,
    /// backend model id and format do not matter: the wider vector is
    /// truncated to the narrower width and renormalised, int8 and f16 are
    /// dequantised to f32. Both conversions are lossy only in the sense the
    /// format already is.
    pub fn comparable(&self, other: &Provenance) -> Result<()> {
        if self.model != other.model {
            return Err(Error::Incompatible(format!(
                "different models: {} vs {}",
                self.model, other.model
            )));
        }
        let (a, b) = (
            Prompt::from_id(&self.prompt)?,
            Prompt::from_id(&other.prompt)?,
        );
        if !a.pairs_with(b) {
            return Err(Error::Incompatible(format!(
                "preprocessing {} does not pair with {}",
                self.prompt, other.prompt
            )));
        }
        if self.truncation != other.truncation {
            return Err(Error::Incompatible(format!(
                "different input truncation: {} vs {} tokens",
                self.truncation, other.truncation
            )));
        }
        match ModelPreset::by_id(&self.model) {
            Some(p) => {
                for d in [self.dims, other.dims] {
                    p.check_dims(d)
                        .map_err(|e| Error::Incompatible(e.to_string()))?;
                }
            }
            None if self.dims != other.dims => {
                return Err(Error::Incompatible(format!(
                    "unknown model {} with widths {} vs {}",
                    self.model, self.dims, other.dims
                )));
            }
            None => {}
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Data {
    F32(Vec<f32>),
    F16(Vec<f16>),
    Int8 { scale: f32, q: Vec<i8> },
}

/// An embedding together with its [`Provenance`].
#[derive(Clone, Debug, PartialEq)]
pub struct Vector {
    provenance: Provenance,
    data: Data,
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn normalise(v: &mut [f32]) {
    let n = norm(v);
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

impl Vector {
    /// An f32 vector; `provenance.dims`/`format` are corrected to match.
    pub fn new_f32(mut provenance: Provenance, values: Vec<f32>) -> Vector {
        provenance.dims = values.len() as u32;
        provenance.format = Format::F32;
        Vector {
            provenance,
            data: Data::F32(values),
        }
    }

    pub fn provenance(&self) -> &Provenance {
        &self.provenance
    }

    pub fn dims(&self) -> u32 {
        self.provenance.dims
    }

    pub fn format(&self) -> Format {
        self.provenance.format
    }

    /// The values as f32 (dequantised for f16 and int8).
    pub fn to_f32(&self) -> Vec<f32> {
        match &self.data {
            Data::F32(v) => v.clone(),
            Data::F16(v) => v.iter().map(|x| x.to_f32()).collect(),
            Data::Int8 { scale, q } => q.iter().map(|&x| f32::from(x) * scale).collect(),
        }
    }

    /// Same vector with unit length (f32 vectors only change if needed).
    pub fn renormalised(self) -> Vector {
        let fmt = self.format();
        let mut v = self.to_f32();
        normalise(&mut v);
        let p = self.provenance;
        Vector::new_f32(p, v)
            .convert(fmt)
            .expect("format of an existing vector")
    }

    /// Matryoshka truncation: keep the leading `dims` values and renormalise.
    /// `dims` must be one of the model's Matryoshka widths (any width for a
    /// model unknown to cmbd, up to the current width).
    pub fn truncate(&self, dims: u32) -> Result<Vector> {
        if dims > self.dims() {
            return Err(Error::Unsupported(format!(
                "cannot widen {} to {dims} dimensions",
                self.dims()
            )));
        }
        if let Some(p) = ModelPreset::by_id(&self.provenance.model) {
            p.check_dims(dims)?;
        }
        let mut v = self.to_f32();
        v.truncate(dims as usize);
        normalise(&mut v);
        let out = Vector::new_f32(self.provenance.clone(), v);
        out.convert(self.format())
    }

    /// Convert to another numeric format. f32 to int8 uses the symmetric
    /// per-vector scale documented on [`Format`].
    pub fn convert(&self, format: Format) -> Result<Vector> {
        if format == self.format() {
            return Ok(self.clone());
        }
        let f = self.to_f32();
        let data = match format {
            Format::F32 => Data::F32(f),
            Format::F16 => Data::F16(f.iter().map(|&x| f16::from_f32(x)).collect()),
            Format::Int8 => {
                let max = f.iter().fold(0f32, |m, x| m.max(x.abs()));
                let scale = max / 127.0;
                let q = if scale == 0.0 {
                    vec![0; f.len()]
                } else {
                    f.iter()
                        .map(|x| (x / scale).round().clamp(-127.0, 127.0) as i8)
                        .collect()
                };
                Data::Int8 { scale, q }
            }
        };
        let mut provenance = self.provenance.clone();
        provenance.format = format;
        Ok(Vector { provenance, data })
    }

    /// Payload bytes in the layout documented on [`Format`].
    pub fn to_payload(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.format().payload_len(self.dims()));
        match &self.data {
            Data::F32(v) => v
                .iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
            Data::F16(v) => v
                .iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
            Data::Int8 { scale, q } => {
                out.extend_from_slice(&scale.to_le_bytes());
                out.extend(q.iter().map(|&x| x as u8));
            }
        }
        out
    }

    /// Parse a payload; the length must match `provenance.format`/`dims`.
    pub fn from_payload(provenance: Provenance, bytes: &[u8]) -> Result<Vector> {
        let n = provenance.dims as usize;
        let want = provenance.format.payload_len(provenance.dims);
        if bytes.len() != want {
            return Err(Error::Format(format!(
                "payload is {} bytes, expected {want}",
                bytes.len()
            )));
        }
        let data = match provenance.format {
            Format::F32 => Data::F32(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            ),
            Format::F16 => Data::F16(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_le_bytes(*c))
                    .collect(),
            ),
            Format::Int8 => Data::Int8 {
                scale: f32::from_le_bytes(bytes[..4].try_into().unwrap()),
                q: bytes[4..4 + n].iter().map(|&b| b as i8).collect(),
            },
        };
        Ok(Vector { provenance, data })
    }

    /// Cosine similarity, refusing foreign vectors by provenance.
    ///
    /// Vectors of different widths are compared at the narrower width (the
    /// wider one is truncated and renormalised); formats are compared as f32.
    pub fn cosine(&self, other: &Vector) -> Result<f32> {
        self.provenance.comparable(&other.provenance)?;
        let (a, b) = (self.to_f32(), other.to_f32());
        let n = a.len().min(b.len());
        let (a, b) = (&a[..n], &b[..n]);
        let (na, nb) = (norm(a), norm(b));
        if na == 0.0 || nb == 0.0 {
            return Ok(0.0);
        }
        Ok(a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() / (na * nb))
    }
}
