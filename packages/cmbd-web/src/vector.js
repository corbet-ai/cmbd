// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

// Vector, provenance, truncation, quantisation and the .cmbv file: the same
// definitions, byte layouts and arithmetic as the Rust crate `cmbd`.
// Arithmetic that decides stored bytes is done in binary32 (Math.fround) so a
// vector converted here is byte-identical to one converted by Rust.

const f = Math.fround;

export const EMBEDDING_GEMMA_2 = Object.freeze({
  id: "google/embeddinggemma-2",
  dims: 768,
  matryoshka: Object.freeze([768, 512, 256, 128]),
  maxTokens: 8192,
  cloudflareId: "@cf/google/embeddinggemma-2",
});
const PRESETS = [EMBEDDING_GEMMA_2];
/** The one model every cmbd backend serves; there is no other default and no fallback. */
export const FLEET_MODEL = EMBEDDING_GEMMA_2;

/** Task prefixes prescribed by the EmbeddingGemma 2 model card. Default: "none". */
export const PROMPTS = Object.freeze({
  none: "",
  search_query: "task: search result | query: ",
  question_answering: "task: question answering | query: ",
  fact_checking: "task: fact checking | query: ",
  code_retrieval: "task: code retrieval | query: ",
  classification: "task: classification | query: ",
  clustering: "task: clustering | query: ",
  sentence_similarity: "task: sentence similarity | query: ",
  document: "title: none | text: ",
});
const QUERY_SIDE = ["search_query", "question_answering", "fact_checking", "code_retrieval"];

export function applyPrompt(id, text) {
  if (!(id in PROMPTS)) throw new Error(`unsupported: unknown prompt id ${JSON.stringify(id)}`);
  return PROMPTS[id] + text;
}
export const titledDocument = (title, text) => `title: ${title} | text: ${text}`;
function promptsPair(a, b) {
  return a === b || (QUERY_SIDE.includes(a) && b === "document") || (a === "document" && QUERY_SIDE.includes(b));
}

export function payloadLen(format, dims) {
  return format === "f32" ? dims * 4 : format === "f16" ? dims * 2 : 4 + dims;
}

// binary16 <-> binary32 (round to nearest even), no dependency on Float16Array.
const _b = new DataView(new ArrayBuffer(4));
export function f32ToF16Bits(x) {
  _b.setFloat32(0, x);
  const u = _b.getUint32(0);
  const sign = (u >>> 16) & 0x8000;
  let exp = (u >>> 23) & 0xff;
  let man = u & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (man ? 0x200 : 0);
  exp = exp - 127 + 15;
  if (exp >= 0x1f) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    man |= 0x800000;
    const shift = 14 - exp;
    let h = man >>> shift;
    const rem = man & ((1 << shift) - 1);
    const half = 1 << (shift - 1);
    if (rem > half || (rem === half && (h & 1))) h++;
    return sign | h;
  }
  let h = (exp << 10) | (man >>> 13);
  const rem = man & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
  return sign | h;
}
export function f16BitsToF32(h) {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const man = h & 0x3ff;
  if (exp === 0) return sign * man * 2 ** -24;
  if (exp === 0x1f) return man ? NaN : sign * Infinity;
  return sign * (1 + man / 1024) * 2 ** (exp - 15);
}

function norm(v) {
  let s = f(0);
  for (let i = 0; i < v.length; i++) s = f(s + f(v[i] * v[i]));
  return f(Math.sqrt(s));
}
function normalise(v) {
  const n = norm(v);
  if (n > 0) for (let i = 0; i < v.length; i++) v[i] = f(v[i] / n);
  return v;
}

export class Vector {
  /** @param provenance {model, backend, backendModel?, prompt, dims, format}
   *  @param data Float32Array | Uint16Array (f16 bits) | Int8Array
   *  @param scale int8 scale */
  constructor(provenance, data, scale = 0) {
    this.provenance = provenance;
    this.data = data;
    this.scale = scale;
  }

  static fromF32(provenance, values) {
    const data = Float32Array.from(values);
    return new Vector({ truncation: 8192, ...provenance, dims: data.length, format: "f32" }, data);
  }

  get dims() { return this.provenance.dims; }
  get format() { return this.provenance.format; }

  toF32() {
    switch (this.format) {
      case "f32": return Float32Array.from(this.data);
      case "f16": return Float32Array.from(this.data, f16BitsToF32);
      default: return Float32Array.from(this.data, (q) => f(q * this.scale));
    }
  }

  renormalised() {
    const v = normalise(this.toF32());
    return Vector.fromF32(this.provenance, v).convert(this.format);
  }

  /** Matryoshka truncation with renormalisation. */
  truncate(dims) {
    if (dims > this.dims) throw new Error(`unsupported: cannot widen ${this.dims} to ${dims} dimensions`);
    const preset = PRESETS.find((p) => p.id === this.provenance.model);
    if (preset && !preset.matryoshka.includes(dims)) {
      throw new Error(`unsupported: ${preset.id} offers widths ${preset.matryoshka}, not ${dims}`);
    }
    const v = normalise(this.toF32().slice(0, dims));
    return Vector.fromF32(this.provenance, v).convert(this.format);
  }

  convert(format) {
    if (format === this.format) return this;
    const x = this.toF32();
    const provenance = { ...this.provenance, format };
    if (format === "f32") return new Vector(provenance, x);
    if (format === "f16") return new Vector(provenance, Uint16Array.from(x, f32ToF16Bits));
    let max = f(0);
    for (const e of x) max = Math.max(max, Math.abs(e));
    const scale = f(max / 127);
    const q = new Int8Array(x.length);
    if (scale !== 0) {
      for (let i = 0; i < x.length; i++) {
        const r = f(x[i] / scale);
        const away = Math.sign(r) * Math.floor(Math.abs(r) + 0.5); // half away from zero
        q[i] = Math.max(-127, Math.min(127, away));
      }
    }
    return new Vector(provenance, q, scale);
  }

  toPayload() {
    const out = new Uint8Array(payloadLen(this.format, this.dims));
    const dv = new DataView(out.buffer);
    if (this.format === "f32") this.data.forEach((x, i) => dv.setFloat32(i * 4, x, true));
    else if (this.format === "f16") this.data.forEach((x, i) => dv.setUint16(i * 2, x, true));
    else {
      dv.setFloat32(0, this.scale, true);
      out.set(new Uint8Array(this.data.buffer, this.data.byteOffset, this.data.length), 4);
    }
    return out;
  }

  static fromPayload(provenance, bytes) {
    const want = payloadLen(provenance.format, provenance.dims);
    if (bytes.length !== want) throw new Error(`format: payload is ${bytes.length} bytes, expected ${want}`);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
    const n = provenance.dims;
    if (provenance.format === "f32") return new Vector(provenance, Float32Array.from({ length: n }, (_, i) => dv.getFloat32(i * 4, true)));
    if (provenance.format === "f16") return new Vector(provenance, Uint16Array.from({ length: n }, (_, i) => dv.getUint16(i * 2, true)));
    return new Vector(provenance, Int8Array.from({ length: n }, (_, i) => dv.getInt8(4 + i)), dv.getFloat32(0, true));
  }

  /** Cosine similarity; throws for foreign vectors (provenance, never width). */
  cosine(other) {
    comparable(this.provenance, other.provenance);
    const a = this.toF32(), b = other.toF32();
    const n = Math.min(a.length, b.length);
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return na === 0 || nb === 0 ? 0 : dot / Math.sqrt(na * nb);
  }
}

/** Throws unless vectors with these provenances may be compared (see Provenance::comparable in Rust). */
export function comparable(a, b) {
  if (a.model !== b.model) throw new Error(`incompatible vectors: different models: ${a.model} vs ${b.model}`);
  if ((a.truncation ?? 8192) !== (b.truncation ?? 8192)) throw new Error(`incompatible vectors: different input truncation: ${a.truncation} vs ${b.truncation} tokens`);
  if (!promptsPair(a.prompt, b.prompt)) throw new Error(`incompatible vectors: preprocessing ${a.prompt} does not pair with ${b.prompt}`);
  const preset = PRESETS.find((p) => p.id === a.model);
  if (preset) {
    for (const d of [a.dims, b.dims]) {
      if (!preset.matryoshka.includes(d)) throw new Error(`incompatible vectors: ${preset.id} offers widths ${preset.matryoshka}, not ${d}`);
    }
  } else if (a.dims !== b.dims) {
    throw new Error(`incompatible vectors: unknown model ${a.model} with widths ${a.dims} vs ${b.dims}`);
  }
}

const MAGIC = [0x43, 0x4d, 0x42, 0x56]; // "CMBV"

/** Encode vectors that share one provenance as a .cmbv file (Uint8Array). */
export function writeSet(vectors) {
  if (!vectors.length) throw new Error("format: empty set");
  const p = vectors[0].provenance;
  const key = JSON.stringify(p, Object.keys(p).sort());
  if (vectors.some((v) => JSON.stringify(v.provenance, Object.keys(v.provenance).sort()) !== key)) {
    throw new Error("format: vectors of a set must share one provenance");
  }
  // Key order as the Rust crate writes it, so the bytes are identical.
  const wire = { model: p.model, backend: p.backend, ...(p.backendModel ? { backend_model: p.backendModel } : {}), prompt: p.prompt, truncation: p.truncation ?? 8192, dims: p.dims, format: p.format };
  const header = new TextEncoder().encode(JSON.stringify({ provenance: wire, count: vectors.length }));
  const payloads = vectors.map((v) => v.toPayload());
  const out = new Uint8Array(12 + header.length + payloads.reduce((n, x) => n + x.length, 0));
  out.set(MAGIC, 0);
  out[4] = 1;
  new DataView(out.buffer).setUint32(8, header.length, true);
  out.set(header, 12);
  let o = 12 + header.length;
  for (const x of payloads) { out.set(x, o); o += x.length; }
  return out;
}

export function readSet(bytes) {
  if (bytes.length < 12 || MAGIC.some((m, i) => bytes[i] !== m) || bytes[4] !== 1) throw new Error("format: not a version 1 cmbv file");
  const hlen = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
  const h = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + hlen)));
  const { backend_model, ...rest } = h.provenance;
  const provenance = { ...(backend_model ? { ...rest, backendModel: backend_model } : rest), truncation: rest.truncation ?? 8192 };
  const s = payloadLen(provenance.format, provenance.dims);
  const body = bytes.subarray(12 + hlen);
  if (body.length !== s * h.count) throw new Error("format: payload length does not match count");
  const vectors = Array.from({ length: h.count }, (_, i) => Vector.fromPayload(provenance, body.slice(i * s, (i + 1) * s)));
  return { provenance, vectors };
}
