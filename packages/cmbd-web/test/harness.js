// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

// Test and benchmark harness. With CMBD_WEB_BUILD=web it runs the browser
// build of transformers.js (WASM) inside Node: model files are served over
// local HTTP and the ONNX Runtime WASM files are read from node_modules,
// which is what a self-hosting web app does. Otherwise it returns nothing and
// createEmbedder uses the Node build (native onnxruntime, device "cpu").

export async function setupWebBuild() {
  if (process.env.CMBD_WEB_BUILD !== "web") return {};
  const http = await import("node:http");
  const fs = await import("node:fs");
  const path = await import("node:path");
  const { pathToFileURL } = await import("node:url");
  const base = path.resolve(process.env.CMBD_WEB_MODELS ?? ".");
  const server = http.createServer((req, res) => {
    const f = path.join(base, decodeURIComponent(req.url.split("?")[0]));
    if (!f.startsWith(base) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { res.writeHead(404).end(); return; }
    res.writeHead(200, { "content-length": fs.statSync(f).size });
    fs.createReadStream(f).pipe(res);
  }).listen(0, "127.0.0.1");
  await new Promise((r) => server.once("listening", r));
  // The web build checks `process.release.name` to detect Node and then expects
  // native onnxruntime. Hide that for the import so it selects onnxruntime-web
  // (WASM), the runtime a browser uses.
  const rel = Object.getOwnPropertyDescriptor(process.release, "name");
  Object.defineProperty(process.release, "name", { value: "browser-sim", configurable: true });
  let transformers;
  try {
    transformers = await import("../node_modules/@huggingface/transformers/dist/transformers.web.js");
  } finally {
    Object.defineProperty(process.release, "name", rel);
  }
  const ort = await import("onnxruntime-web/webgpu");
  const env = transformers.env;
  env.allowLocalModels = false;
  env.allowRemoteModels = true;
  env.remoteHost = `http://127.0.0.1:${server.address().port}/`;
  env.remotePathTemplate = "{model}/";
  env.useBrowserCache = false;
  const dist = pathToFileURL(path.resolve("node_modules/onnxruntime-web/dist")).href + "/";
  ort.env.wasm.wasmPaths = { mjs: dist + "ort-wasm-simd-threaded.asyncify.mjs", wasm: dist + "ort-wasm-simd-threaded.asyncify.wasm" };
  if (process.env.CMBD_WEB_THREADS) ort.env.wasm.numThreads = Number(process.env.CMBD_WEB_THREADS);
  return { transformers, server, model: "onnx-community-embeddinggemma-2" };
}
