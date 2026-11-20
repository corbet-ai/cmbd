// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! `.cmbv` vector files: many vectors that share one provenance.
//!
//! ```text
//! offset  size  field
//! 0       4     magic "CMBV"
//! 4       1     version = 1
//! 5       3     zero
//! 8       4     u32 LE  H = length of the header JSON
//! 12      H     UTF-8 JSON {"provenance": {...}, "count": N}
//! 12+H    N*S   payloads back to back; S = Format::payload_len(dims)
//! ```
//! `provenance` is the shared provenance (JSON as serde writes
//! [`Provenance`]); a set holds vectors of one provenance only.

use crate::{Error, Provenance, Result, Vector};
use serde::{Deserialize, Serialize};

const MAGIC: &[u8; 4] = b"CMBV";

#[derive(Serialize, Deserialize)]
struct Header {
    provenance: Provenance,
    count: u64,
}

/// A decoded vector file.
#[derive(Clone, Debug)]
pub struct VectorSet {
    pub provenance: Provenance,
    pub vectors: Vec<Vector>,
}

/// Encode vectors that all share `provenance` (checked).
pub fn write_set(vectors: &[Vector]) -> Result<Vec<u8>> {
    let first = vectors
        .first()
        .ok_or_else(|| Error::Format("empty set".into()))?;
    let provenance = first.provenance().clone();
    if vectors.iter().any(|v| v.provenance() != &provenance) {
        return Err(Error::Format(
            "vectors of a set must share one provenance".into(),
        ));
    }
    let header = serde_json::to_vec(&Header {
        provenance,
        count: vectors.len() as u64,
    })
    .map_err(|e| Error::Format(e.to_string()))?;
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[1, 0, 0, 0]);
    out.extend_from_slice(&(header.len() as u32).to_le_bytes());
    out.extend_from_slice(&header);
    vectors.iter().for_each(|v| out.extend(v.to_payload()));
    Ok(out)
}

pub fn read_set(bytes: &[u8]) -> Result<VectorSet> {
    let bad = |m: &str| Error::Format(m.to_string());
    if bytes.len() < 12 || &bytes[..4] != MAGIC || bytes[4] != 1 {
        return Err(bad("not a version 1 cmbv file"));
    }
    let hlen = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let body = bytes
        .get(12 + hlen..)
        .ok_or_else(|| bad("truncated header"))?;
    let h: Header =
        serde_json::from_slice(&bytes[12..12 + hlen]).map_err(|e| Error::Format(e.to_string()))?;
    let s = h.provenance.format.payload_len(h.provenance.dims);
    if body.len() as u64 != s as u64 * h.count {
        return Err(bad("payload length does not match count"));
    }
    let vectors = body
        .chunks_exact(s)
        .map(|c| Vector::from_payload(h.provenance.clone(), c))
        .collect::<Result<_>>()?;
    Ok(VectorSet {
        provenance: h.provenance,
        vectors,
    })
}
