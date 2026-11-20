// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

// Conformance of the transformers.js backend against the recorded reference.
// Opt-in because it needs the model: set CMBD_WEB_MODELS to a directory that
// holds `onnx-community-embeddinggemma-2/` (tokenizer.json, config.json,
// onnx/model_q4*), or set CMBD_WEB_REMOTE=1 to download from Hugging Face.
// CMBD_WEB_DTYPE picks the build (default q4), CMBD_WEB_DEVICE the device
// (default cpu = native onnxruntime in Node; wasm is also valid).

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { setupWebBuild } from "./harness.js";
const { transformers, server } = await setupWebBuild();
import { createEmbedder, readSet, writeSet } from "../src/index.js";

const models = process.env.CMBD_WEB_MODELS;
const remote = process.env.CMBD_WEB_REMOTE === "1";
const skip = !models && !remote && "set CMBD_WEB_MODELS or CMBD_WEB_REMOTE=1";
const root = new URL("../../../fixtures/", import.meta.url);
const texts = JSON.parse(readFileSync(new URL("texts.json", root))).map((t) => t.text);
const reference = readSet(new Uint8Array(readFileSync(new URL("reference/embeddinggemma-2.fp32.cmbv", root)))).vectors;

function top10(vs) {
  return vs.map((v, i) =>
    vs.map((w, j) => [j, v.cosine(w)]).filter(([j]) => j !== i).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, 10).map(([j]) => j));
}

test("agrees with the reference", { skip, timeout: 600000 }, async () => {
  const dtype = process.env.CMBD_WEB_DTYPE ?? "q4";
  const e = await createEmbedder({
    ...(transformers ? { model: "onnx-community-embeddinggemma-2" } : {}),
    dtype,
    transformers,
    device: process.env.CMBD_WEB_DEVICE ?? "cpu",
    ...(models && !transformers ? { model: "onnx-community-embeddinggemma-2", localModelPath: models.endsWith("/") ? models : models + "/" } : {}),
  });
  const out = await e.embed(texts);
  assert.equal(out.length, 50);
  assert.equal(out[0].provenance.model, "google/embeddinggemma-2");
  assert.equal(out[0].provenance.backend, `transformers.js-${dtype}`);
  if (process.env.CMBD_WEB_OUT) writeFileSync(process.env.CMBD_WEB_OUT, writeSet(out));
  const cos = out.map((v, i) => v.cosine(reference[i]));
  const a = top10(out), b = top10(reference);
  const ov = a.map((x, i) => x.filter((j) => b[i].includes(j)).length / 10);
  const mean = (x) => x.reduce((s, y) => s + y, 0) / x.length;
  console.log(`transformers.js-${dtype}: cos mean ${mean(cos).toFixed(5)} min ${Math.min(...cos).toFixed(5)} | overlap mean ${mean(ov).toFixed(3)} min ${Math.min(...ov)}`);
  const t = { fp32: [0.9999, 0.9999, 0.999, 0.99], fp16: [0.9999, 0.9999, 0.999, 0.99], q8: [0.998, 0.999, 0.97, 0.8] }[dtype] ?? [0.97, 0.98, 0.88, 0.7];
  assert.ok(Math.min(...cos) >= t[0]);
  assert.ok(mean(cos) >= t[1]);
  assert.ok(mean(ov) >= t[2]);
  assert.ok(Math.min(...ov) >= t[3]);

  const [q] = await e.embed(["nurse job in Zurich"], { prompt: "search_query", dims: 256, format: "int8" });
  assert.deepEqual([q.dims, q.format, q.provenance.prompt], [256, "int8", "search_query"]);
  await e.dispose();
  server?.close();
});
