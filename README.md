# cmbd

Embeddings with interchangeable backends. One `Embedder` trait, one `Vector`
that always carries its provenance, one conformance suite that every backend
must pass. The default model is **EmbeddingGemma 2** (Google DeepMind,
Apache-2.0): 768 dimensions, Matryoshka 512/256/128, 8,192-token context.

License: LGPL-3.0-only WITH LGPL-3.0-linking-exception (see `LICENSE.md`).

| Part | What |
| --- | --- |
| `crates/cmbd` | Core (includes `chunk`: token-aware, section-aware chunking of long texts, `CHUNKER_VERSION`): `Embedder`, `Vector`, `Provenance`, compatibility rules, Matryoshka truncation, int8/f16 conversion, `.cmbv` vector files, model preset, prompts, cost `Meter` hook |
| `crates/cmbd-cloudflare` | Backend: Cloudflare Workers AI over REST, metered cost on every result |
| `crates/cmbd-tokens` | The EmbeddingGemma 2 tokenizer as a `TokenCounter` (no ONNX runtime); length is always counted in tokens |
| `crates/cmbd-local` | Backend: EmbeddingGemma 2 on ONNX Runtime on the best hardware the device has (GPU, NPU or CPU, chosen and checked at run time, see `docs/accelerators.md`); first-run model download. Device selection, the model store and the ONNX Runtime providers are the common libraries `chws` and `cnnx` |
| `packages/cmbd-web` | Backend: browser and Node, transformers.js (WebGPU, WASM fallback), same provenance |
| `crates/cmbd-conformance` | The suite: 50 fixture texts, 48 relevance queries, a recorded reference, agreement metrics, `cmbd-bench` |
| `fixtures/` | `texts.json`, `reference/` (full-precision vectors), `golden/` (byte-exact shrunk/quantised sets), `baseline/` (30 texts per variant on the CPU and WebGPU, and timings, recorded before the move onto chws) |

Nothing is published to crates.io or npm yet; the crates and the package are
`publish = false` / `private`.

## Quick start

Nothing is published to a registry, so depend on the Git repository:

```toml
[dependencies]
cmbd = { git = "https://git.corbet.ch/corbet-ai/cmbd.git" }
cmbd-local = { git = "https://git.corbet.ch/corbet-ai/cmbd.git" }
```

## Embedding a text

Rust service, local backend (first call downloads the 207 MB q4 build into the
cache directory):

```rust
use cmbd::{EmbedOptions, Embedder, Format, Prompt};
use cmbd_local::{LocalEmbedder, Variant};

let embedder = LocalEmbedder::download("/var/cache/cmbd", Variant::Q4, 4)?;
let out = embedder.embed(&["Pflegefachperson gesucht"], &EmbedOptions::default())?;
let v = &out.vectors[0];                     // 768 f32, provenance attached
let stored = v.truncate(256)?.convert(Format::Int8)?;   // 260 bytes
let query = embedder.embed(
    &["nurse job in Zurich"],
    &EmbedOptions { prompt: Prompt::None, dims: Some(256), format: Format::Int8 },
)?.vectors.remove(0);
let score = query.cosine(&stored)?;          // refuses foreign vectors by provenance
```

On a GPU or NPU where the machine has one, otherwise the CPU (build with the
`webgpu` feature; the vectors are the same on every device):

```rust
use cmbd_local::{LocalEmbedder, Options, Variant};

let e = LocalEmbedder::download_with(
    "/var/cache/cmbd",
    Variant::Q4,
    &Options::default().device("auto".parse()?),   // "auto" | "gpu" | "npu" | "cpu" | "webgpu" | ...
)?;
println!("{}", e.selection().why());               // what was chosen, and why not the others
```

Same call against Workers AI, with a budget hook (`cmbd-cloudflare`):

```rust
let embedder = CloudflareEmbedder::new(account_id, api_token).meter(my_ledger);
let out = embedder.embed(&texts, &EmbedOptions::default())?;
println!("{:?}", out.cost);                  // Some(Cost { neurons: 0.36 })
```

Browser app (`packages/cmbd-web`):

```js
import { createEmbedder } from "@corbet-libre/cmbd-web";

const embedder = await createEmbedder();             // WebGPU if present, else WASM
const [v] = await embedder.embed(["Pflegefachperson gesucht"]);
const stored = v.truncate(256).convert("int8");      // same bytes as the Rust crate
const score = v.cosine(stored);                      // throws for foreign vectors
```

## Vectors, provenance, compatibility

A `Vector` is `Provenance` plus data. Provenance:

| Field | Meaning |
| --- | --- |
| `model` | canonical model id, same on every backend: `google/embeddinggemma-2` |
| `backend` | `cloudflare`, `onnx-q4`, `transformers.js-q4`, ... |
| `backend_model` | the backend's own id where it differs: `@cf/google/embeddinggemma-2` |
| `prompt` | prompt scheme: id of the task prefix applied (`none`, `search_query`, `document`, ...) |
| `truncation` | input truncation: the token limit applied to every text (default 8192 = the context window) |
| `dims` | width after any truncation |
| `format` | `f32`, `f16`, `int8` |

**One fleet model.** `FLEET_MODEL` (= `EMBEDDING_GEMMA_2`) is the only model
any cmbd backend serves. Backends take no model argument, there is no other
default and no fallback; other presets may be added later, only as explicit
choices. Every vector in the fleet is therefore comparable with every other.

**Comparability is enforced, not conventional.** `Vector::cosine` (Rust) and
`Vector.cosine` (JS) return an error unless all of these hold:

* same canonical `model`;
* same `truncation` (a text cut at 512 tokens is not the vector of the same
  text cut at 8192);
* `prompt` equal, or an asymmetric query/document pair (a query-side prefix
  against `document`);
* both widths are Matryoshka widths of the model.

Backend, backend model id and format do not matter: the wider vector is cut to
the narrower width and renormalised, and f16/int8 are dequantised to f32. That
is the defined conversion; anything else is refused with an error naming the
reason. Callers check provenance, never the width: a 256-wide vector from
another model has the right width and is still refused. Cloudflare cannot
apply a client-side `max_tokens` (it truncates server-side) and refuses a
non-default value rather than record a limit it did not apply.

Matryoshka truncation keeps the leading `d` values and renormalises to unit
length; `d` must be one of the model's widths (768, 512, 256, 128).

### Byte layouts (little-endian)

Payload of one vector, `n` = dimensions:

| Format | Bytes | Layout |
| --- | --- | --- |
| `f32` | `4n` | IEEE 754 binary32 |
| `f16` | `2n` | IEEE 754 binary16 |
| `int8` | `4 + n` | `scale` (binary32), then `n` signed bytes `q`; value = `q * scale` |

int8 quantisation is symmetric per vector: `scale = max|x| / 127`,
`q = round(x / scale)` with halves rounded away from zero, clamped to
`[-127, 127]` (`-128` is never produced). An all-zero vector has `scale = 0`.
A 256-wide int8 vector is 260 bytes, a 768-wide f32 vector 3,072.

A `.cmbv` file holds many vectors of one provenance:

```
0   4  magic "CMBV"
4   1  version = 1
5   3  zero
8   4  u32  H = byte length of the header JSON
12  H  UTF-8 JSON {"provenance": {model, backend, backend_model?, prompt, dims, format}, "count": N}
12+H   N payloads back to back, each Format::payload_len(dims) bytes
```

The Rust and JS implementations produce identical bytes; `fixtures/golden/*.cmbv`
pin this and both test suites assert it.

## Model preset and prompts

`EMBEDDING_GEMMA_2`: id `google/embeddinggemma-2`, 768 dimensions, Matryoshka
`[768, 512, 256, 128]`, 8,192 tokens, Workers AI id `@cf/google/embeddinggemma-2`.

**Our default is no prefix** (`Prompt::None`). The model card prescribes task
prefixes and says omitting them "still works but reduces precision". They are
available as `Prompt` and are recorded in provenance, so prefixed and
unprefixed vectors cannot be mixed by accident:

| `Prompt` | Prefix |
| --- | --- |
| `SearchQuery` | `task: search result \| query: ` |
| `QuestionAnswering` | `task: question answering \| query: ` |
| `FactChecking` | `task: fact checking \| query: ` |
| `CodeRetrieval` | `task: code retrieval \| query: ` |
| `Classification` | `task: classification \| query: ` |
| `Clustering` | `task: clustering \| query: ` |
| `SentenceSimilarity` | `task: sentence similarity \| query: ` |
| `Document` | `title: none \| text: ` |

Asymmetric retrieval: queries with a query-side prefix, corpus items with
`Document` (for a titled document use `Prompt::titled_document(title, text)`
with `Prompt::None`). Symmetric tasks: the same prefix on every input.

## Prompt scheme: measurements

The model card prescribes task prompts.
cmbd implements both "no prefix" and the card's scheme and records the scheme in every vector (`PromptScheme::NONE`:
no prefix anywhere; `PromptScheme::CARD`: `search_query` prefix on queries,
`document` prefix on corpus items). **No default is chosen between them by this
section**; the library default today is `none`.

Setup: the 50 fixture texts are the corpus; `fixtures/queries.json` has 48 short
queries (12 roles x 4 languages, `tools/make_queries.py`); a query's relevant
documents are the four texts of its role (one per language). Full-precision
local model as reference, CPU. Tool: `cmbd-bench prompts <model-dir> fp32 q8 q4`.

Retrieval (identical for fp32, q8 and q4 to the digit shown):

| Scheme | own-language hit@1 | role hit@1 | MRR (role) | P@4 (role) |
| --- | --- | --- | --- | --- |
| none | 0.667 | 1.000 | 1.000 | 0.990 |
| card | 0.958 | 1.000 | 1.000 | 1.000 |

Reading: finding the right role is saturated under both schemes (this is a
small, easy corpus); what differs is that with the card scheme the top-1
document is the query's own-language text in 46 of 48 cases against 32 of 48
without prefixes, where the top-1 is often the same role's translation. That
is a language preference, not an error against a role-level relevance
judgement, and it is the only retrieval figure that separates the schemes.
Fifty documents cannot show differences in hard retrieval; treat this as
direction, not as a benchmark.

Neighbour stability between schemes (document-document top-10, same 50 texts
embedded with no prefix against with the `document` prefix, fp32): overlap
mean 0.858, min 0.6. The two schemes order the corpus noticeably differently.

Cross-backend agreement under each scheme (against the fp32 reference, same
scheme on both sides):

| Build | Scheme | doc cos mean / min | doc top-10 overlap | query cos mean / min |
| --- | --- | --- | --- | --- |
| q8 | none | 0.99994 / 0.99990 | 0.996 | 0.99997 / 0.99992 |
| q8 | card | 0.99994 / 0.99973 | 0.992 | 0.99996 / 0.99991 |
| q4 | none | 0.98514 / 0.97954 | 0.922 | 0.99160 / 0.98184 |
| q4 | card | 0.98438 / 0.97699 | 0.936 | 0.98971 / 0.97328 |

Quantisation error is the same size under both schemes. Workers AI under the card scheme was not measured (its recorded vectors are
unprefixed), but it embeds exactly the text it is given (see the Workers AI
section), so the prefix applied by cmbd on the client gives it the same
behaviour as the local backends.

## Backends

### Cloudflare Workers AI

`POST https://api.cloudflare.com/client/v4/accounts/<account>/ai/run/@cf/google/embeddinggemma-2`,
Bearer token, body `{"input": [texts...]}` (`{"text": ...}` is rejected with
code 5006), answer `result.data[i].embedding`. The `cf-ai-neurons` response
header is the exact cost of the call; it is returned as `Embedded::cost` (sum
over the requests of one call). 8 texts of about 1,500 characters cost about
0.36 Neurons. `@cf/google/embeddinggemma-300m` was deprecated on 2026-11-20.

Cost hook: implement `cmbd::Meter` (`reserve(estimate)`, `commit(estimate,
actual)`, `release(estimate)`) over your ledger. Per request the backend
reserves an estimate (0.03 Neurons per 1,000 characters, configurable), commits
the metered value, or releases on failure; `reserve` may refuse with
`Error::Denied` before any request is made. cmbd depends on no ledger.
Requests carry at most 32 texts (configurable). The crate is tested against a
local mock (`crates/cmbd-cloudflare/tests/mock.rs`); no test spends Neurons.

### Local ONNX (`cmbd-local`)

Runs `onnx-community/embeddinggemma-2-ONNX` (Apache-2.0 conversion of the
official checkpoint) on ONNX Runtime. `from_dir` and `download` run on the CPU;
`LocalEmbedder::open` and `download_with` take `Options::device` (`auto`, `gpu`,
`npu`, `cpu` or one accelerator) and pick the best accelerator that opens and
whose vectors pass a built-in canary, falling back step by step to the CPU; the
choice and the reason for every earlier candidate are in `selection()`.
`docs/accelerators.md` has the survey of methods, the conformance and speed per
device (q4 on an AMD RX 6800 through WebGPU: 4.9 ms per passage against 64.5 ms
on 4 CPU threads, vectors equal to the CPU's) and what a release must carry
beside its binary. Builds: `Fp32`, `Fp16`, `Q8`, `Q4`,
`Q4F16`. `LocalEmbedder::download(cache, variant, threads)` fetches the files
(a pinned revision, checked against size and SHA-256, moved into place only
when complete) on first use; `from_dir` opens an existing copy. ONNX Runtime
is built with `download-binaries` through `cnnx` (a static ONNX Runtime fetched
at build time, feature `static-runtime`); only one ONNX Runtime environment
exists per process. Accelerators are opt-in features (`webgpu`, `cuda`, `openvino`,
`directml`, `coreml`, ...); the default build is the CPU and needs nothing
beside the binary.

Why ONNX Runtime and not the alternatives:

* **candle** has no EmbeddingGemma 2 model (`candle-transformers` offers
  gemma/gemma2/gemma3/gemma4 but not this architecture, which adds modality
  front-ends and its own pooling), and no 4-bit path for it. Porting it would
  be a project of its own. Not benchmarked.
* **llama.cpp / GGUF** (`ggml-org/embeddinggemma-2-GGUF`, Q8_0 310 MB) and the
  **LiteRT-LM** build (`litert-community`, 165 MB) are C++/mobile runtimes
  without a maintained Rust binding that we want to depend on. Not benchmarked
  here.
* **ONNX Runtime** runs the published quantised builds as they are, is the
  same engine the browser package uses (so one set of weights, one
  fidelity story), and its q4 build matches the fp32 reference to cosine 0.985.

Default build: **q4** (207 MB download). It is as fast as fp32 on CPU here, 5x
smaller and still passes the suite. Take **q8** when fidelity matters more than
download size: cosine 0.9999 against full precision, top-10 overlap 0.996.

### Browser and Node (`packages/cmbd-web`)

transformers.js 4.3.2 (`EmbeddingGemma2Model`). `createEmbedder()` picks WebGPU
when `navigator.gpu` exists, otherwise WASM in a browser and native
onnxruntime in Node. The checkpoint also contains vision and audio encoders;
the package nulls their config so only the text model (the file you need) is
fetched.

What works where (measured, onnxruntime-web 1.31 as bundled by transformers.js 4.3.2):

| Build | Download | Node native (`cpu`) | WASM (onnxruntime-web) | WebGPU |
| --- | --- | --- | --- | --- |
| `q4` | 207 MB | passes the suite | **fails**: `GatherBlockQuantized` has no WASM kernel | **works**, cos mean 0.98514 (identical to Rust q4) |
| `q8` | 346 MB | passes | **fails**: same op | not run |
| `q4f16` | 190 MB | passes | **fails**: same op | **works** on a GPU with `shader-f16`, cos mean 0.98516 |
| `fp16` | 575 MB | passes | **works**, cos 1.0000 | not run |
| `fp32` | 1.12 GB | passes | not run (too large to be useful in a page) | not run |

So the WASM fallback today means the **fp16 build, a 575 MB download**; the
WebGPU path uses `q4f16` (the default there, 190 MB; `q4`, 207 MB, also works
on WebGPU). That is the cost of the fallback and the reason to prefer native or
server embedding where a page does not need to embed locally.

WebGPU, verified in headless Chromium on a real GPU (AMD RX 6800, RADV/Vulkan
through ANGLE, adapter `rdna-2`, `shader-f16` available; the GPU was shared
with other work, so figures are indicative). `CMBD_WEB_GPU=real node
test/browser.mjs "dtype=q4f16&device=webgpu&n=50"`:

| Build | Load (cached files) | 50 texts, batches of 8 | One 12-token query | One text of about 450 tokens | cos mean / min vs fp32 reference |
| --- | --- | --- | --- | --- | --- |
| q4f16 | 1.7 s | 548 ms | 24.5 ms | 42 ms | 0.98516 / 0.97982 |
| q4 | 1.7 s | 595 ms | 21.9 ms | 46 ms | 0.98514 / 0.97954 |

The agreement equals the Rust ONNX q4/q4f16 figures: same weights, same result
on another engine. Long texts are about 8x faster than one CPU core in Rust
(42 ms against 1,079 ms for 403 tokens). Without a GPU, headless Chromium falls
back to SwiftShader, which lacks `shader-f16`; `q4f16` then fails at that check.
The default `test/browser.mjs` flags use SwiftShader; set `CMBD_WEB_GPU=real`
for the machine GPU.

A Rust-to-wasm path (candle) is not competitive: candle lacks the model (see
above), so there is nothing to compile.

## Conformance

`fixtures/texts.json` holds 50 original job-ad-style texts: twelve roles, each
in German, French, Italian and English (so every text has three translations
as true neighbours), plus two further English texts. No real people or
companies.

`fixtures/reference/embeddinggemma-2.fp32.cmbv` is the reference: the
full-precision `model.onnx` run with onnxruntime on CPU (`tools/reference.py`),
no prompt, 768 f32. Every backend embeds the 50 texts once and is compared
text by text:

* cosine between the backend's vector and the reference vector (mean, min);
* top-10 neighbour overlap: the fraction of a text's ten nearest other texts
  (cosine) that are also among the reference's ten nearest.

Measured (this repo, 2026-11-20) and the thresholds the tests enforce:

| Build | cos mean | cos min | overlap mean | overlap min | enforced (cos min / cos mean / overlap mean / overlap min) |
| --- | --- | --- | --- | --- | --- |
| fp32 (Rust ort vs reference) | 1.00000 | 1.00000 | 1.000 | 1.0 | 0.9999 / 0.9999 / 0.999 / 0.99 |
| fp16 | 1.00000 | 1.00000 | 1.000 | 1.0 | same as fp32 |
| q8 | 0.99994 | 0.99990 | 0.996 | 0.9 | 0.998 / 0.999 / 0.97 / 0.8 |
| q4 | 0.98514 | 0.97954 | 0.922 | 0.8 | 0.97 / 0.98 / 0.88 / 0.7 |
| q4f16 | 0.98516 | 0.97975 | 0.918 | 0.8 | same as q4 |
| transformers.js q4, Node native | 0.98514 | 0.97954 | 0.922 | 0.8 | same as q4 |

Thresholds sit a little below the measurement so drift is caught but noise is
not. Fifty texts is a small sample: the overlap thresholds guard against gross
regressions, they are not a quality claim. Further checks: batching does not
change vectors (cos > 0.9999), translations find each other (48/50 texts have
at least two of their other-language versions among the top-5 neighbours), the
byte-exact golden files, and the Cloudflare request/cost/hook behaviour against
a mock.

Run it:

```sh
cargo test                               # unit, mock, golden, conformance on q4 (downloads 207 MB once)
CMBD_VARIANTS=q4,q8 cargo test -p cmbd-conformance --test local
cd packages/cmbd-web && npm ci && node --test test/vector.test.js   # JS arithmetic == Rust bytes
CMBD_WEB_MODELS=<dir> node --test test/embed.test.js                # JS backend vs reference
cargo run --release -p cmbd-conformance --bin cmbd-bench -- compare my.cmbv     # any backend's .cmbv vs reference
```

`CMBD_MODEL_CACHE` sets the model directory (default `$XDG_CACHE_HOME/cmbd`,
else `~/.cache/cmbd`; `cmbd_local::default_cache_dir()`).

### Recorded Workers AI reference, and how to re-record it

`fixtures/reference/cloudflare.cmbv` holds real Workers AI vectors
(`@cf/google/embeddinggemma-2`, no prompt) for the 50 texts, recorded
2026-11-20 with the step below. Metered cost of that run: **0.56 Neurons** for
all 50 texts. Against the fp32 reference: cosine mean 0.99999, min 0.99998,
top-10 overlap mean 0.996, min 0.9. So Workers AI serves the full-precision
model, and the local builds can be checked against real cloud vectors; the
conformance test asserts both references (`cmbd_conformance::bar(variant,
reference)`; against Workers AI the unquantised builds are held to a top-10
overlap of 0.99 / 0.8, which is what they measure, see `docs/accelerators.md`).
`tests/accel.rs` runs every accelerator that opens on the machine through the
same bars.

| Build | vs Workers AI: cos mean / min | top-10 overlap mean / min |
| --- | --- | --- |
| fp32 | 0.99999 / 0.99998 | 0.996 / 0.9 |
| q8 | 0.99993 / 0.99985 | 0.996 / 0.9 |
| q4 | 0.98513 / 0.97944 | 0.922 / 0.8 |
| q4f16 | 0.98516 / 0.97965 | 0.918 / 0.8 |

Does Workers AI apply a task prompt of its own? No: cosine of the recorded
vectors with fp32 vectors made under each prefix (`cmbd-bench cfprompt`):

| fp32 prefix | cos mean | cos min |
| --- | --- | --- |
| **none** | **0.99999** | **0.99998** |
| search_query | 0.889 | 0.842 |
| question_answering | 0.889 | 0.829 |
| fact_checking | 0.886 | 0.840 |
| code_retrieval | 0.895 | 0.854 |
| document | 0.867 | 0.813 |
| classification | 0.830 | 0.775 |
| clustering | 0.846 | 0.811 |
| sentence_similarity | 0.791 | 0.749 |

Workers AI embeds exactly the text it is given, so the prompt scheme is entirely
the caller's (cmbd applies it client-side on every backend).

To re-record (spends under 1 Neuron). Run the **built binary directly**: under a
credential-hiding wrapper such as `cargo run` the variables are not visible.

```sh
cargo build --release -p cmbd-conformance
CF_ACCOUNT_ID=... CF_API_TOKEN=... target/release/cmbd-bench cloudflare cf.cmbv
```

It prints the metered cost and the agreement against the fp32 reference and
writes `cf.cmbv`; replace `fixtures/reference/cloudflare.cmbv` only on purpose.

## Measurements

Host: shared 32-thread x86-64 server, load average about 20 during the runs,
so absolute numbers are pessimistic and noisy (median of 25 runs for a short
text, 9 for a long one; min is within a few percent of the median). Timings are
for one text per call, warm page cache. Short query: 12 tokens ("part time
nurse job near Zurich with flexible weekend hours"). Long text: 403 tokens
(concatenated fixtures). Tool: `cmbd-bench speed`.

### Size on disk (first-run download, text model + tokenizer)

| Build | Bytes | |
| --- | --- | --- |
| fp32 | 1,116,762,171 | 1.12 GB |
| fp16 | 574,681,410 | 575 MB |
| q8 (`model_quantized`) | 346,390,603 | 346 MB |
| q4 | 206,690,052 | 207 MB |
| q4f16 | 189,528,272 | 190 MB |

The tokenizer alone is 32 MB (262k-entry vocabulary). Vision and audio encoders
are not downloaded.

### Rust, ONNX Runtime, CPU

| Build | Load | Short, 1 thread | Short, 4 threads | 403 tokens, 1 thread | 403 tokens, 4 threads |
| --- | --- | --- | --- | --- | --- |
| q4 | 0.74 s | 50 ms | 19 ms | 1,079 ms | 386 ms |
| q4f16 | 0.94 s | 55 ms | 21 ms | 1,200 ms | 458 ms |
| q8 | 0.77 s | 332 ms | 118 ms | 1,425 ms | 500 ms |
| fp16 | 0.89 s | 83 ms | 43 ms | 1,219 ms | 493 ms |
| fp32 | 0.91 s | 38 ms | 21 ms | 1,093 ms | 387 ms |

On CPU the quantised builds buy download size, not speed: fp32 is as fast as q4.
q8 is slow on short inputs (a dynamic-quantisation path that dominates when
there is little work); it catches up on long texts. Load time is warm (files in
the page cache); a cold first load additionally reads the file once.

### JavaScript, Node

| Runtime | Build | Load | Short | 403 tokens |
| --- | --- | --- | --- | --- |
| native onnxruntime-node 1.30 (`cpu`), default threads | q4 | 1.97 s | 19 ms | 261 ms |
| native onnxruntime-node | q8 | 2.07 s | 72 ms | 393 ms |
| onnxruntime-web WASM, 1 thread | fp16 | 5.05 s | 135 ms | 4,632 ms |

WASM with several threads needs cross-origin isolation in a browser and did not
start under Node; only the single-thread figure exists. WASM is 4x slower than
native single-threaded on long texts (fp16 in WASM against q4 native at 1,079 ms).
A real browser engine (headless Chromium, WASM, fp16, 5 texts) reproduces the
reference at cosine 0.9999997; its timings under emulation are meaningless and
not reported.

### Shrinking cost

Top-10 neighbour overlap between the 768-wide f32 reference and a shrunk copy
of the same reference vectors (`cmbd-bench shrink`; truncation plus
renormalisation, then optional int8), same 50 texts:

| Stored form | Bytes per vector | Overlap mean | Overlap min | Cosine to original (int8 error) |
| --- | --- | --- | --- | --- |
| 768 f32 | 3,072 | 1.000 | 1.0 | 1 |
| 512 f32 | 2,048 | 0.942 | 0.8 | 1 |
| 256 f32 | 1,024 | 0.896 | 0.7 | 1 |
| 256 int8 | 260 | 0.894 | 0.6 | 0.99984 |
| 128 f32 | 512 | 0.818 | 0.4 | 1 |
| 128 int8 | 132 | 0.818 | 0.4 | 0.99989 |

int8 costs almost nothing on top of the truncation (overlap 0.894 against 0.896
at 256, identical at 128), and shrinks 4x. Truncation is the real price:
256 loses about a tenth of the top-10, 128 about a fifth. With a 50-text corpus
the neighbours are mostly the three translations plus related roles, so these
figures say how much of the ranking survives, not how retrieval quality changes
on your corpus; the model card's benchmark table says 256 is "close to
lossless" and 128 "degrades" on its tasks.

## CI

`.forgejo/workflows/*.yml` are generated by `ccid render` from `.ci/ccid.toml`,
like the sibling repositories. `.ci/verify.sh` runs the first-party check,
rustfmt, clippy `-D warnings`, `cargo test --locked` (which includes the Cloudflare
mock, the golden files and the conformance suite on the local backend with the
q4 model cached in `~/.cache/cmbd` on the runner) and the JS arithmetic test.
It runs on pushes to `main` and on pull requests. The model-backed JS conformance and the
browser test are manual (they need the model and a browser).

## Regenerating fixtures

`python3 tools/make_fixtures.py` rewrites `texts.json`. `tools/reference.py`
(onnxruntime, tokenizers, numpy) records the reference from the fp32 model;
`CMBD_BLESS=1 cargo test -p cmbd-conformance --test golden` rewrites the golden
files. Changing any of them is a deliberate, reviewed act: they define what
"conformant" means.
