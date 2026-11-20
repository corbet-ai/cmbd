// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

// cmbd in the browser (and Node): EmbeddingGemma 2 on transformers.js.
//
//   const embedder = await createEmbedder();            // WebGPU if present, else WASM
//   const [v] = await embedder.embed(["a text"]);        // Vector with provenance
//   const q = v.truncate(256).convert("int8");           // Matryoshka + int8

import { EMBEDDING_GEMMA_2, Vector, applyPrompt } from "./vector.js";

export * from "./vector.js";

export const DEFAULT_MODEL_REPO = "onnx-community/embeddinggemma-2-ONNX";

/**
 * @param {object} [o]
 * @param {"q4"|"q4f16"|"q8"|"fp16"|"fp32"} [o.dtype] model build; default q4f16 on WebGPU, q4 on WASM/CPU
 * @param {"webgpu"|"wasm"|"cpu"|"auto"|"default"} [o.device] "default" leaves the choice to the runtime default "auto": webgpu when navigator.gpu exists, else wasm in a
 *        browser and cpu (native onnxruntime) in Node
 * @param {string} [o.model] Hugging Face repo id (or a directory name below `localModelPath`)
 * @param {string} [o.localModelPath] load from disk, never from the network
 * @param {object} [o.transformers] an already imported transformers.js module (e.g. from a CDN); default: the
 *        installed `@huggingface/transformers`
 */
export async function createEmbedder(o = {}) {
  const { AutoConfig, AutoTokenizer, EmbeddingGemma2Model, env } = o.transformers ?? (await import("@huggingface/transformers"));
  const inBrowser = typeof window !== "undefined" || typeof self !== "undefined" && typeof process === "undefined";
  let device = o.device ?? "auto";
  if (device === "auto") {
    device = typeof navigator !== "undefined" && navigator.gpu ? "webgpu" : inBrowser ? "wasm" : "cpu";
  }
  const dtype = o.dtype ?? (device === "webgpu" ? "q4f16" : "q4");
  const model = o.model ?? DEFAULT_MODEL_REPO;
  if (o.localModelPath) {
    env.localModelPath = o.localModelPath;
    env.allowRemoteModels = false;
  }
  const tokenizer = await AutoTokenizer.from_pretrained(model);
  // The checkpoint also holds image and audio encoders (470M parameters we do
  // not use); without these two lines transformers.js would fetch them too.
  const config = await AutoConfig.from_pretrained(model);
  config.vision_config = null;
  config.audio_config = null;
  const net = await EmbeddingGemma2Model.from_pretrained(model, { config, dtype, ...(device === "default" ? {} : { device }) });
  const preset = EMBEDDING_GEMMA_2;
  const backend = `transformers.js-${dtype}`;

  return {
    preset,
    backend,
    device,
    /**
     * @param {string[]} texts
     * @param {{prompt?: string, dims?: number, format?: "f32"|"f16"|"int8", batchSize?: number, maxTokens?: number}} [opt]
     * @returns {Promise<Vector[]>} one Vector per text, in order
     */
    async embed(texts, opt = {}) {
      const { prompt = "none", dims, format = "f32", batchSize = 8, maxTokens = preset.maxTokens } = opt;
      if (dims !== undefined && !preset.matryoshka.includes(dims)) {
        throw new Error(`unsupported: ${preset.id} offers widths ${preset.matryoshka}, not ${dims}`);
      }
      const rendered = texts.map((t) => applyPrompt(prompt, t));
      const order = rendered.map((_, i) => i).sort((a, b) => rendered[a].length - rendered[b].length);
      const raw = new Array(texts.length);
      for (let s = 0; s < order.length; s += batchSize) {
        const idx = order.slice(s, s + batchSize);
        const inputs = tokenizer(idx.map((i) => rendered[i]), { padding: true, truncation: true, max_length: Math.min(maxTokens, preset.maxTokens) });
        const out = await net(inputs);
        const emb = out.sentence_embedding;
        const w = emb.dims[1];
        const data = emb.data;
        idx.forEach((i, k) => { raw[i] = Float32Array.from(data.subarray(k * w, (k + 1) * w)); });
      }
      return raw.map((r) => {
        let v = Vector.fromF32({ model: preset.id, backend, prompt, truncation: maxTokens }, r);
        if (dims !== undefined && dims !== preset.dims) v = v.truncate(dims);
        v = v.renormalised();
        return format === "f32" ? v : v.convert(format);
      });
    },
    async dispose() {
      await net.dispose?.();
    },
  };
}
