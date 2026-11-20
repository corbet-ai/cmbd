// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

export type Format = "f32" | "f16" | "int8";
export type PromptId =
  | "none" | "search_query" | "question_answering" | "fact_checking" | "code_retrieval"
  | "classification" | "clustering" | "sentence_similarity" | "document";

export interface Provenance {
  /** Canonical model id, e.g. "google/embeddinggemma-2". */
  model: string;
  /** Backend, e.g. "transformers.js-q4", "onnx-q4", "cloudflare". */
  backend: string;
  /** The backend's own model id where it differs, e.g. "@cf/google/embeddinggemma-2". */
  backendModel?: string;
  /** Preprocessing: the task prefix applied. */
  prompt: PromptId;
  /** Input truncation in tokens applied to every text. */
  truncation: number;
  dims: number;
  format: Format;
}

export interface ModelPreset {
  id: string; dims: number; matryoshka: readonly number[]; maxTokens: number; cloudflareId?: string;
}
export const EMBEDDING_GEMMA_2: ModelPreset;
export const PROMPTS: Readonly<Record<PromptId, string>>;
export function applyPrompt(id: PromptId, text: string): string;
export function titledDocument(title: string, text: string): string;
export function payloadLen(format: Format, dims: number): number;
export function comparable(a: Provenance, b: Provenance): void;

export class Vector {
  provenance: Provenance;
  readonly dims: number;
  readonly format: Format;
  static fromF32(provenance: Omit<Provenance, "dims" | "format">, values: ArrayLike<number>): Vector;
  static fromPayload(provenance: Provenance, bytes: Uint8Array): Vector;
  toF32(): Float32Array;
  renormalised(): Vector;
  truncate(dims: number): Vector;
  convert(format: Format): Vector;
  toPayload(): Uint8Array;
  cosine(other: Vector): number;
}
export const FLEET_MODEL: ModelPreset;
export function writeSet(vectors: Vector[]): Uint8Array;
export function readSet(bytes: Uint8Array): { provenance: Provenance; vectors: Vector[] };

export interface EmbedderOptions {
  dtype?: "q4" | "q4f16" | "q8" | "fp16" | "fp32";
  device?: "auto" | "webgpu" | "wasm" | "cpu" | "default";
  model?: string;
  localModelPath?: string;
}
export interface EmbedOptions { prompt?: PromptId; dims?: number; format?: Format; batchSize?: number; maxTokens?: number }
export interface Embedder {
  preset: ModelPreset;
  backend: string;
  device: string;
  embed(texts: string[], options?: EmbedOptions): Promise<Vector[]>;
  dispose(): Promise<void>;
}
export const DEFAULT_MODEL_REPO: string;
export function createEmbedder(options?: EmbedderOptions): Promise<Embedder>;
