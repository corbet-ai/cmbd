// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

// Load time and per-text latency of the transformers.js backend in Node.
//   CMBD_WEB_MODELS=<dir> [CMBD_WEB_BUILD=web CMBD_WEB_DEVICE=wasm] node bench/bench.mjs [dtype]
// The default Node build runs native onnxruntime ("cpu"); with CMBD_WEB_BUILD=web
// the browser build runs onnxruntime-web (WASM), CMBD_WEB_THREADS sets its threads.

import { readFileSync } from "node:fs";
import { setupWebBuild } from "../test/harness.js";
import { createEmbedder } from "../src/index.js";

const { transformers, server } = await setupWebBuild();
const dtype = process.argv[2] ?? "q4";
const device = process.env.CMBD_WEB_DEVICE ?? "cpu";
const models = process.env.CMBD_WEB_MODELS;
const texts = JSON.parse(readFileSync(new URL("../../../fixtures/texts.json", import.meta.url))).map((t) => t);
const short = "part time nurse job near Zurich with flexible weekend hours";
let long = "";
for (const t of texts.filter((t) => t.lang === "en")) { if (long.split(/\s+/).length < 290) long += t.text + " "; }

const t0 = performance.now();
const e = await createEmbedder({ dtype, device, transformers, ...(transformers ? { model: "onnx-community-embeddinggemma-2" } : { model: "onnx-community-embeddinggemma-2", localModelPath: models + "/" }) });
const load = performance.now() - t0;
const median = (a) => a.sort((x, y) => x - y)[a.length >> 1];
console.log(`transformers.js ${dtype} ${device}${transformers ? " (web build, onnxruntime-web)" : ""} load ${(load / 1000).toFixed(2)}s`);
for (const [name, text, runs] of [["short", short, 15], ["long", long, 5]]) {
  for (let i = 0; i < 2; i++) await e.embed([text]);
  const t = [];
  for (let i = 0; i < runs; i++) { const s = performance.now(); await e.embed([text]); t.push(performance.now() - s); }
  console.log(`  ${name}: median ${median(t).toFixed(1)} ms (min ${Math.min(...t).toFixed(1)})`);
}
await e.dispose();
server?.close();
