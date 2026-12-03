// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The one place that knows the model's inputs and outputs: token ids in,
//! one sentence embedding per sequence out, as chws tensors for a [`Session`].

use chws::{Session, Tensor};

/// The name of the output that holds the sentence embeddings.
pub(crate) const OUTPUT: &str = "sentence_embedding";

fn shape_err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The inputs for `batch`, padded to the longest sequence with `pad_id`: the
/// ids, the attention mask and the three empty feature inputs the multimodal
/// graph also takes.
pub(crate) fn inputs(batch: &[&[i64]], pad_id: i64) -> Result<Vec<(String, Tensor)>, String> {
    let b = batch.len();
    let l = batch.iter().map(|t| t.len()).max().unwrap_or(0);
    let mut ids = vec![pad_id; b * l];
    let mut mask = vec![0i64; b * l];
    for (i, t) in batch.iter().enumerate() {
        ids[i * l..i * l + t.len()].copy_from_slice(t);
        mask[i * l..i * l + t.len()].fill(1);
    }
    let empty = || Tensor::f32(vec![0, 512], Vec::new()).map_err(shape_err);
    Ok(vec![
        (
            "input_ids".into(),
            Tensor::i64(vec![b, l], ids).map_err(shape_err)?,
        ),
        (
            "attention_mask".into(),
            Tensor::i64(vec![b, l], mask).map_err(shape_err)?,
        ),
        ("image_features".into(), empty()?),
        ("video_features".into(), empty()?),
        ("audio_features".into(), empty()?),
    ])
}

/// Run the model on `batch`: one raw (native-width) vector per sequence.
pub(crate) fn run(
    session: &dyn Session,
    pad_id: i64,
    batch: &[&[i64]],
) -> Result<Vec<Vec<f32>>, String> {
    let out = session.run_owned(inputs(batch, pad_id)?, &[OUTPUT])?;
    let t = &out
        .iter()
        .find(|(n, _)| n == OUTPUT)
        .ok_or("no sentence_embedding output")?
        .1;
    let data = t.as_f32().ok_or("sentence_embedding is not f32")?;
    let w = *t.shape.last().ok_or("scalar output")?;
    if w == 0 || data.len() != batch.len() * w {
        return Err(format!(
            "output has {} values for {} texts",
            data.len(),
            batch.len()
        ));
    }
    Ok(data.chunks_exact(w).map(<[f32]>::to_vec).collect())
}
