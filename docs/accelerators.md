# Accelerators: EmbeddingGemma 2 on the best hardware the device has

One call opens the model on the best hardware, chosen automatically, and the
vectors are the same wherever it runs:

```rust
use cmbd::{EmbedOptions, Embedder};
use cmbd_local::{DeviceRequest, LocalEmbedder, Options, Variant};

let device: DeviceRequest = "auto".parse()?;       // "auto" | "gpu" | "npu" | "cpu" | "webgpu" | ...
let e = LocalEmbedder::download_with("/var/cache/cmbd", Variant::Q4,
                                     &Options::default().device(device))?;
println!("{}", e.selection().why());               // what was chosen and why
let v = e.embed(&["part time nurse job near Zurich"], &EmbedOptions::default())?;
```

Measured on the build machine (2026-12-03), q4, 50 passages of about 80 tokens:
**4.9 ms per passage on the AMD RX 6800 through WebGPU/Vulkan, against 64.5 ms
on 4 CPU threads (13x) and 36.9 ms on 16 threads (7.5x)**, with vectors equal to
the CPU's to cosine 1.00000.

* [Decision](#decision)
* [Using it](#using-it)
* [Survey of the methods](#survey-of-the-methods)
* [Same vectors everywhere: conformance per path](#same-vectors-everywhere)
* [Measurements](#measurements)
* [What never ran on real hardware](#what-never-ran-on-real-hardware)
* [Bundling: what a release carries beside its binary](#bundling)
* [Build features and defaults](#build-features-and-defaults)
* [Folding `cmbd-local` into `cmbd`](#folding-cmbd-local-into-cmbd)
* [Reproducing the numbers](#reproducing-the-numbers)

## Decision

ONNX Runtime stays the engine on every device (one set of weights, one fidelity
story, the same files the browser package runs). What changes is the *execution
provider*, chosen at run time:

| Hardware | Method | State |
| --- | --- | --- |
| AMD, Intel, NVIDIA GPUs on Linux | WebGPU provider (Dawn over Vulkan) | **measured** on the RX 6800 |
| AMD, Intel, NVIDIA GPUs on Windows | WebGPU provider (Dawn over Direct3D 12); DirectML as the alternative build | built and type-checked, never ran |
| Apple silicon GPU | WebGPU provider (Dawn over Metal) | built and type-checked, never ran |
| Apple Neural Engine | Core ML provider, named only (`coreml`) | type-checked, never ran; most of this graph's operators are not Core ML operators, so expect partial use |
| NVIDIA GPUs, best case | CUDA provider (`cuda` feature, alternate build) | loads and fails cleanly without CUDA 13; never ran |
| Intel NPU (Core Ultra) | OpenVINO provider (`openvino` feature, alternate build) | loads and fails cleanly without OpenVINO; never ran |
| Intel GPU, alternative | OpenVINO provider, GPU device | as above, never ran |
| Qualcomm NPU | QNN provider, named only (`qnn` feature) | type-checked, never ran |
| Windows NPUs | DirectML provider with the NPU filter (`directml-npu`) | type-checked, never ran |
| AMD GPU with ROCm | MIGraphX provider, named only (`migraphx`) | loads and fails cleanly without ROCm's MIGraphX; GPU already covered by WebGPU |
| any CPU | ONNX Runtime CPU provider, always compiled in | **measured** |

`auto` tries, best first: CUDA, DirectML (Windows), WebGPU, OpenVINO NPU,
OpenVINO GPU, CPU. Methods that compile a graph per input shape (TensorRT,
MIGraphX, QNN), or whose coverage of this graph is partial (Core ML), are
never in `auto`; they run when named. The whole order is one function,
`device::plan`, with its tests.

A prebuilt static ONNX Runtime carries a fixed set of providers (see the
survey), so a binary built with one set cannot use another: on Linux x86_64
`webgpu`, `openvino`, `migraphx` and `cuda` are **alternative builds**.
The default accelerated build is `webgpu`, because it is the only one that
covers GPUs of all three vendors on all three operating systems and needs only
one 12 MB library beside the binary. To carry several providers in one build use
`load-dynamic` with an ONNX Runtime library that has them (compile-checked for
every provider, never run: no such library was available here).

## Using it

`Options::device` takes a `DeviceRequest`; parse it from a label so an
application can pass a setting through:

| Label | Meaning |
| --- | --- |
| `auto` (or empty) | the best that works; falls back step by step to the CPU, never fails |
| `gpu` | a GPU if one works, otherwise the CPU |
| `npu` | an NPU if one works, otherwise the CPU |
| `cpu` | the CPU, nothing else |
| `webgpu`, `cuda`, `tensorrt`, `directml`, `directml-npu`, `coreml`, `openvino-npu`, `openvino-gpu`, `openvino-cpu`, `migraphx`, `qnn` | exactly that accelerator; **never replaced**: if it cannot be used, opening fails with the reason (`openvino` alone means `openvino-npu`) |

`LocalEmbedder::selection()` returns the record: the request, the accelerator
chosen, and every accelerator tried before it with the reason it was not used
(`not available in this build: ...`, `no such hardware found`, `failed to open: ...`,
`refused, wrong output: ...`). `LocalEmbedder::device()` is the accelerator
running the model. `fell_back()` says whether the first choice was not used.

The existing entry points are unchanged: `LocalEmbedder::from_dir` and
`download` run on the CPU exactly as before, `Options::default().device(...)`
is the new route. Provenance does not depend on the device (`backend` stays
`onnx-q4`), because the vectors do not either.

### The choosing, in one place

`select::select(request, platform, backend, model, options, verify)` is the only
code that decides. It lives in the common library
[chws](https://git.corbet.ch/corbet-ai/chws.git) together with the plan
(`device`), the hardware look (`probe`) and the model store; `cmbd-local`
re-exports them under their old paths (`cmbd_local::select`, `device`, `probe`).
The ONNX Runtime providers, one per accelerator behind the feature that builds
it, are chws's ONNX back end `cnnx`; the Cargo features of `cmbd-local` forward
to it. For each accelerator of the plan: not compiled in, skipped; no
hardware found by a cheap look (device nodes on Linux, nothing on Windows and
macOS, where the accelerator is simply tried), skipped; otherwise opened and
verified; a panic or an error is a recorded attempt. A forced accelerator is
tried even when the look finds no hardware, and is the only one tried. The
tests of that code (best wins and nothing after it is opened, step-by-step
fallback with every reason, missing hardware skipped, class requests, forcing,
a forced failure is an error and not a fallback, wrong output is refused, a
panicking driver is a fallback, the plan and labels, the hardware look against
a fake file tree) are chws's, driven there with fake back ends; the tests here
run the real model (`tests/accel.rs`, `tests/devices.rs`).

### The canary: no silent wrong vectors

Every accelerator that opens must pass the **canary** before it is chosen: four
texts (three fixture texts and one of 402 tokens) are embedded and compared with
their known full-precision vectors (`crates/cmbd-local/canary/`). The bar is the
smallest cosine over the four: fp32/fp16 0.999, q8 0.99, q4 and q4f16 0.95,
far below what each build measures (below) and far above what a broken device
returns (below 0.9, or not finite). An accelerator under the bar is *refused*
and the next one is tried. The four texts go in one padded batch, so a device
compiles one shape; chws's conformance kit compares the batch with the known
vectors (the detail in `selection()` reads `1 cases, cosine 0.98234, largest
difference 2.90e-2`, the cosine of the whole batch) and a relation holds every
text to the bar on its own. The check costs about 0.1 s once per open. The
conformance suite below is the full test, the canary the run-time guard.

Seen on this machine with the Vulkan driver hidden
(`VK_ICD_FILENAMES=/nonexistent`): `webgpu: failed to open ... No supported
adapters`, then `cpu: chosen`, `request auto: running on cpu`.

## Survey of the methods

What each candidate covers, what it needs beside the binary, and what was
established. "Pyke build" is the prebuilt static ONNX Runtime 1.31 that
`ort` 2.0.0-rc.15 downloads at build time (table in `ort-sys`'s `dist.tsv`).

| Method | Hardware | Prebuilt for | Beside the binary | Build | Agreement | Speed |
| --- | --- | --- | --- | --- | --- | --- |
| ORT **WebGPU** (Dawn) | any GPU: Vulkan (Linux), D3D12 (Windows), Metal (macOS) | Linux x64, Windows x64, macOS arm64 (with Core ML) | Linux `libwebgpu_dawn.so` 12.4 MB; Windows `webgpu_dawn.dll` 6.5 MB + `dxcompiler.dll` 16.8 MB; macOS `libwebgpu_dawn.dylib` 9.1 MB. The system Vulkan loader and driver on Linux | one feature, no toolchain beyond Rust | **measured**: q4/q8 equal to the CPU at cosine 1.00000, fp16 0.99997 | **measured**: 4.9 ms per passage |
| ORT **CUDA** | NVIDIA | Linux x64 and aarch64, Windows x64 (CUDA 13 only) | `libonnxruntime_providers_cuda.so` 121 MB (Windows dll 94 MB) + CUDA 13 runtime (`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`, `libcurand.so.10`) + driver | feature `cuda`; build script reads `CUDA_HOME` | not run | not run |
| ORT **TensorRT** | NVIDIA | with CUDA | provider 1 MB + `libnvinfer.so.10`, `libnvonnxparser.so.10`, `libcudnn.so.9` | feature `tensorrt` | not run | builds an engine per input shape (by design, per its documentation; not measured here): unsuited to variable-length text, named only |
| ORT **DirectML** | Windows GPUs and NPUs | Windows x64 and arm64 | `DirectML.dll` (18.5 MB; a Windows component from Windows 10 1903 on). Every Windows pyke build links it | feature `directml` | not run | not run |
| ORT **Core ML** | Apple Neural Engine, GPU | macOS arm64 | nothing (system framework) | feature `coreml` | not run | not run; the graph uses `com.microsoft` operators Core ML does not have |
| ORT **OpenVINO** | Intel CPU, GPU, NPU | Linux x64, Windows x64 | provider 1.9 MB (Windows 1.4 MB) + the OpenVINO runtime, which pyke does not ship (`libopenvino.so.2641`, `libopenvino_onnx_frontend.so.2641`, plus the device plugins and, for the NPU, Intel's NPU driver) | feature `openvino` | not run | not run |
| ORT **QNN** | Qualcomm NPU | none from pyke | the Qualcomm AI Engine Direct SDK libraries (`QnnHtp`) | feature `qnn`, link your own ONNX Runtime or use `load-dynamic` | not run | not run |
| ORT **MIGraphX** | AMD GPU with ROCm | Linux x64 | provider 0.55 MB + `libmigraphx_c.so.3`, `libamdhip64.so.7` from ROCm | feature `migraphx` | not run | compiles per input shape (by design, per its documentation; not measured here) |
| ORT CPU | any | everything | libc, libstdc++ only | default | **measured**: the reference | **measured** |
| Pure Rust over **wgpu** (`burn`, `candle`) | any GPU through Vulkan, D3D12, Metal, no native runtime | n/a | nothing | a port | n/a | n/a |
| **llama.cpp** / GGUF (Vulkan, CUDA, Metal, HIP, SYCL) | broadest | n/a | built from source into the binary | C++ toolchain via a binding crate, Vulkan needs the SDK at build time | other quantisation (Q8_0), not compared | not run |

Findings behind the table:

* **The pyke builds are fixed sets.** Linux x86_64 has `none` (CPU),
  `openvino`, `webgpu`, `nvrtx`, `migraphx` and `cuda13+tensorrt+nvrtx`, each a
  separate set; Windows x64 has `directml`, `webgpu`, `openvino`,
  `nvrtx+directml` and `cuda13+tensorrt+nvrtx+directml`; macOS arm64 has `coreml`
  and `coreml+webgpu`; aarch64 Linux has `none` and CUDA; Intel macOS has none.
  WebGPU and OpenVINO therefore never share a static build, and CUDA exists
  only for CUDA 13.
* **The model's graph is not plain ONNX.** The q4 file uses 146 `MatMulNBits`,
  one `GatherBlockQuantized`, 48 `RotaryEmbedding` and 48
  `SkipSimplifiedLayerNormalization` (all `com.microsoft` operators), plus
  `SimplifiedLayerNormalization`, `Gelu`, `CumSum` and `ReduceL2`. In the
  WebGPU build 3,096 of 3,207 node executions ran on the WebGPU provider and 111
  (shape arithmetic) on the CPU (`cmbd-bench placement`, ONNX Runtime profile).
  Providers that do not implement the `com.microsoft` operators (Core ML,
  probably OpenVINO) leave those nodes on the CPU: the model still runs, but the
  gain is unknown until measured on the hardware. This is why they are named
  only, or last.
* **A pure-Rust route would be a port, not a feature.** `burn-onnx` 0.22
  (`onnx-ir`) has no `MatMulNBits`, `GatherBlockQuantized`,
  `SimplifiedLayerNormalization` or `SkipSimplifiedLayerNormalization`, and lists
  `RotaryEmbedding` as unsupported; `candle-transformers` 0.11.1 has `gemma`,
  `gemma2`, `gemma3`, `gemma4` and `quantized_gemma3` but no EmbeddingGemma 2 and
  no 4-bit path for it. It would need a hand-written model over `wgpu` with its
  own 4-bit kernels, and its own conformance story, to gain what the WebGPU
  provider (which is Dawn over the same Vulkan, D3D12 and Metal) already gives.
  Not chosen; not measured.
* **llama.cpp** has the broadest hardware and a different quantisation
  (the published GGUF is Q8_0); the Rust way in is a binding crate that compiles
  C++ (and, for Vulkan, shaders) in every application build. Not chosen; not
  measured.
* **Licences of what is shipped**, as the projects publish them (not re-checked
  here): ONNX Runtime and the `ort` crate MIT (the crate also Apache-2.0), Dawn
  BSD-3-Clause, OpenVINO Apache-2.0, MIGraphX MIT; the CUDA runtime, cuDNN,
  TensorRT and the Qualcomm SDK come under their vendors' own terms, and DirectML
  is a Windows component.

## Same vectors everywhere

Every path is checked against the repository's bar (`cmbd_conformance::bar`)
on both recorded references: the full-precision local reference and the
recorded Workers AI vectors. `crates/cmbd-conformance/tests/accel.rs` runs every
accelerator that opens on the machine through that bar and refuses the build
if one falls below it (`CMBD_REQUIRE=webgpu,cuda` turns "does not open" into a
failure on machines known to have them).

Measured on 50 fixture texts (2026-12-03). Cosine to the fp32 reference (mean /
min), top-10 neighbour overlap (mean / min), and the **device-to-device
agreement of GPU against CPU on the same file**:

| Build | Device | vs fp32: cos mean / min | overlap | vs Workers AI: cos mean / min | GPU vs CPU: cos mean / min |
| --- | --- | --- | --- | --- | --- |
| q4 | CPU | 0.98514 / 0.97954 | 0.922 / 0.8 | 0.98513 / 0.97944 | |
| q4 | WebGPU (RX 6800) | 0.98514 / 0.97954 | 0.922 / 0.8 | 0.98513 / 0.97944 | **1.00000 / 1.00000** |
| q4f16 | CPU | 0.98516 / 0.97975 | 0.918 / 0.8 | 0.98516 / 0.97965 | |
| q4f16 | WebGPU | 0.98516 / 0.97981 | 0.920 / 0.8 | 0.98515 / 0.97972 | 0.99999 / 0.99994 |
| q8 | CPU | 0.99994 / 0.99990 | 0.996 / 0.9 | 0.99993 / 0.99985 | |
| q8 | WebGPU | 0.99994 / 0.99990 | 0.996 / 0.9 | 0.99993 / 0.99985 | **1.00000 / 1.00000** |
| fp16 | CPU | 1.00000 / 1.00000 | 1.000 / 1.0 | 0.99999 / 0.99998 | |
| fp16 | WebGPU | 0.99997 / 0.99995 | 1.000 / 1.0 | 0.99996 / 0.99992 | 0.99997 / 0.99995 |

The tolerance of a path is therefore its row: the quantised builds differ from
full precision by the quantisation (0.985 for q4, 0.9999 for q8), **not** by the
device; q4 and q8 on the GPU equal the CPU to the fifth decimal, fp16 on the GPU
differs from fp16 on the CPU by 3 in 100,000. The bars enforced are:

| Build | cos min | cos mean | overlap mean | overlap min |
| --- | --- | --- | --- | --- |
| fp32, fp16 vs fp32 reference | 0.9999 | 0.9999 | 0.999 | 0.99 |
| fp32, fp16 vs Workers AI | 0.9999 | 0.9999 | 0.99 | 0.8 |
| q8 | 0.998 | 0.999 | 0.97 | 0.8 |
| q4, q4f16 | 0.97 | 0.98 | 0.88 | 0.7 |

One correction to the bars the repository had: the unquantised builds were held
against Workers AI to the same top-10 overlap as against fp32 (0.999 / 0.99),
which the recorded vectors themselves do not meet (fp32 itself measures 0.996 /
0.9 against them: the vectors agree to cosine 0.99999 and one near-tie at the
tenth place flips the overlap). The default q4 run never exercised that row.
`bar(variant, Reference)` now has the measured 0.99 / 0.8 for it.

Choosing a build: **q4** is the default and on a GPU it is the fastest; **q8**
is the choice when fidelity matters more than download size (346 MB against
207 MB): on a GPU it costs 6.7 ms per passage against 4.9 and is equal to full
precision at cosine 0.9999, but on the CPU q8 is slow on short inputs (109 ms
for a query against 19 ms for q4). The variant is the application's decision and
must be the same on every device of one index; the device then does not matter.

## Measurements

Host: AMD Ryzen 9 5950X (16 cores, 32 threads) and AMD Radeon RX 6800
(RADV/Vulkan 1.4, Mesa 26.3), both shared with other workloads (load average
between 6 and 52 during the runs, so absolute numbers are noisy and pessimistic,
the GPU shared with a desktop session). Tool: `cmbd-bench speed`, warm page
cache. Short query: 12 tokens. Long: 403 tokens. 50 passages: the fixtures
(about 80 tokens each) in batches of 8, median of 5 after a warm-up.

| Build | Device | Short query | 403 tokens | Per passage (50 in batches) |
| --- | --- | --- | --- | --- |
| q4 | CPU, 1 thread | 49.9 ms | 1,110 ms | 186 ms |
| q4 | CPU, 4 threads | 19.3 ms | 377 ms | 64.5 ms |
| q4 | CPU, 16 threads | 18.0 ms | 726 ms (min 344) | 36.9 ms |
| q4 | **WebGPU** | **15.7 ms** | **32.9 ms** | **4.9 ms** |
| q4f16 | WebGPU | 14.6 ms | 27.4 ms | 4.4 ms |
| q8 | CPU, 4 threads | 109 ms | 500 ms | 79.7 ms |
| q8 | WebGPU | 15.2 ms | 41.5 ms | 6.7 ms |
| fp16 | CPU, 4 threads | 45.7 ms | 488 ms | 83.6 ms |
| fp16 | CPU, 16 threads | 38.5 ms | 619 ms (min 420) | 170 ms (machine at load 52) |
| fp16 | WebGPU | 15.7 ms | 24.2 ms | 3.5 ms |

* The GPU wins on passages (13x over 4 CPU threads, 7.5x over 16) and on long
  texts (11x); for a **single short query** it is only 1.2x: the 12-token query
  is latency-bound by about 1,000 small operators per run (1,032 node executions). An application that
  wants the lowest query latency and the fastest indexing can open two
  embedders (`gpu` for passages, `cpu` for queries); the vectors are the same.
* **Cold start**: opening the file takes 0.8 to 1.1 s on WebGPU (0.7 to 0.8 s on
  the CPU); the first short embed then costs 49 to 93 ms and the first 403-token
  embed 37 to 97 ms (the WebGPU provider compiles its shaders on first use), the
  same call later 15 and 25 to 40 ms. `auto` on this machine, canary included:
  the WebGPU attempt takes 0.4 s, the whole open 0.95 s (three runs, after the
  move onto chws; before it 0.5 to 1.3 s and 1.1 to 1.9 s on a busier machine).
* **Memory** (q4): CPU +546 MiB resident; WebGPU +402 MiB resident and +629 MiB
  of VRAM (q4f16 +408 MiB, q8 +762 MiB, fp16 +775 MiB). The VRAM returned to
  its starting value (210 MiB, the desktop's) when the process ended; the tool
  holds nothing after a run.
* Which provider ran the nodes (`cmbd-bench placement`): WebGPU build, q4, 3,096
  node executions on `WebGpuExecutionProvider` (120.5 ms in kernels), 111 on
  `CPUExecutionProvider` (0.7 ms); CPU build, 3,198 on the CPU (1,843 ms).

## What never ran on real hardware

Only the CPU and WebGPU on an AMD RX 6800 through Vulkan on Linux ran. Everything
else was built or type-checked, and where the runtime libraries are not here it
was started to prove that failing is clean:

* **Intel NPU (OpenVINO)**: built with `--features openvino` on Linux
  (`cmbd-bench devices` ran): the provider library loads and reports `Failed to
  load provider OpenVINO` because `libopenvino.so.2641` is not installed; `auto`
  and `npu` then fall to the next accelerator. Type-checked for Windows x64 and
  arm64. The NPU needs static input shapes, which this graph does not have: it
  may need the dynamic-shape handling of the provider or padding to fixed
  lengths, to be settled on the Intel laptop. The same holds for the Intel GPU
  through OpenVINO. The laptop has Vulkan too, so WebGPU is the path that can be
  tried first.
* **CUDA and TensorRT**: built with `--features cuda,tensorrt` (65 MB download);
  the provider libraries load and fail with `libcublasLt.so.13: cannot open
  shared object file`; `auto` skips CUDA with `no such hardware found` on this
  machine (no `/dev/nvidiactl`). Never ran on an NVIDIA GPU.
* **MIGraphX**: built; fails with `libmigraphx_c.so.3` missing (this machine has
  ROCm's core packages but not MIGraphX or HIP). The RX 6800 is served by
  WebGPU.
* **DirectML, Windows WebGPU, Core ML, macOS WebGPU, QNN, DirectML-NPU**:
  type-checked and linted with clippy (`-D warnings`) for
  `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc` and `aarch64-apple-darwin`
  with `load-dynamic`; not linked, not run. (A full static build for those
  targets needs a C cross toolchain that was not available.)
* **`load-dynamic`** with a multi-provider ONNX Runtime library: compiles for
  every provider on Linux, Windows and macOS; never run, no such library was
  available.
* Apple Neural Engine, Qualcomm NPU, Windows NPUs: no hardware, no run.

The paths that did not run are protected by the same mechanism that protects the
ones that did: they are tried last, and a failure or a wrong vector is a
recorded fallback, never a wrong embedding.

## Bundling

What a release of an application must carry beside its binary. "Static" means the
ONNX Runtime is linked into the binary at build time (the default).

**CPU only (default build)**: nothing. Linux: the binary needs only `libc`,
`libm`, `libstdc++` and `libgcc_s` (39 MB for `cmbd-bench`). The model files
are fetched on first use (207 MB for q4) or shipped.

**`webgpu` build** (the accelerated default for applications):

| Platform | Carry beside the binary | Source | Needs on the machine |
| --- | --- | --- | --- |
| Linux x86_64 | `libwebgpu_dawn.so` (12.4 MB) | the ONNX Runtime build `ort` downloads (`target/<profile>/libwebgpu_dawn.so` after a build, via `copy-dylibs`) | Vulkan loader (`libvulkan.so.1`) and a GPU driver; a machine without them falls back to the CPU |
| Windows x86_64 | `webgpu_dawn.dll` (6.5 MB), `dxcompiler.dll` (16.8 MB) | same | Direct3D 12 and `DirectML.dll` (every Windows pyke build links it; Windows 10 1903 and later have it) |
| macOS arm64 | `libwebgpu_dawn.dylib` (9.1 MB) | same | nothing (Metal) |

The binary **will not start** without the Dawn library next to it (it is a
load-time dependency); ship it, and give the binary a run path to it:
`cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN` on Linux (`@loader_path` or
`@executable_path/../Frameworks` on macOS; Windows looks next to the `.exe`).
This workspace's `build.rs` files do that for its own tests and tools.
Total on top of the CPU build: 12.4 MB (Linux), 23.3 MB (Windows), 9.1 MB
(macOS).

**`cuda` build**: `libonnxruntime_providers_cuda.so` (121 MB) and
`libonnxruntime_providers_shared.so` (15 KB) beside the binary (Windows:
`onnxruntime_providers_cuda.dll` 94 MB and `_shared.dll`, plus `DirectML.dll`
18.5 MB), plus the CUDA 13 runtime (`libcudart.so.13`, `libcublas.so.13`,
`libcublasLt.so.13`, `libcurand.so.10`) from NVIDIA, which is several hundred MB
and which the machine's driver must support; `libcuda.so.1` comes with the
driver. With `tensorrt`: also `libonnxruntime_providers_tensorrt.so` (1 MB),
`libnvinfer.so.10`, `libnvonnxparser.so.10`, `libcudnn.so.9`. The NVIDIA
libraries were not downloaded here, their sizes are not measured. An
application that wants NVIDIA acceleration without this weight uses the
`webgpu` build, which reaches NVIDIA GPUs through Vulkan or Direct3D 12.

**`openvino` build**: `libonnxruntime_providers_openvino.so` (1.9 MB) and
`libonnxruntime_providers_shared.so` beside the binary (Windows:
`onnxruntime_providers_openvino.dll` 1.4 MB and `_shared.dll`), plus the
OpenVINO runtime the provider was built against (the file names carry its
version, `libopenvino.so.2641` and `libopenvino_onnx_frontend.so.2641`) with the
plugins for the devices in use, and for the NPU Intel's NPU driver on the
machine. OpenVINO is not downloaded here; sizes not measured. Windows has the
same arrangement.

**`directml` build** (Windows): `DirectML.dll` (18.5 MB).

**`migraphx` build** (Linux): provider 0.55 MB beside the binary, and ROCm's
`libmigraphx_c.so.3` and `libamdhip64.so.7` on the machine.

**`coreml` build** (macOS): nothing; the Core ML framework is the system's. The
macOS `coreml,webgpu` build still needs `libwebgpu_dawn.dylib` (9.1 MB) beside
the binary if `webgpu` is enabled with it.

**`load-dynamic`**: nothing is linked; set `ORT_DYLIB_PATH` (or place
`libonnxruntime` where the loader looks) to an ONNX Runtime library that has the
providers wanted, and carry that library and its provider libraries.

## Build features and defaults

`cmbd-local` features (the same names are forwarded by `cmbd-conformance`):

| Feature | Default | What |
| --- | --- | --- |
| `download` | yes | first-run model download from Hugging Face |
| `static-runtime` | yes | fetch the prebuilt static ONNX Runtime at build time, copy its dynamic libraries next to the build output |
| `webgpu` | no | the WebGPU provider; x86_64 Linux, x86_64 Windows, aarch64 macOS only |
| `cuda`, `tensorrt` | no | NVIDIA, Linux and Windows x64, CUDA 13 |
| `directml` | no | Windows |
| `coreml` | no | macOS |
| `openvino` | no | Linux and Windows x64 |
| `migraphx` | no | Linux x64 |
| `qnn` | no | needs a QNN-capable ONNX Runtime |
| `load-dynamic` | no | load `libonnxruntime` at run time instead of linking |

The default stays the CPU so that existing users of `cmbd-local` (servers, the
pipeline) keep a binary that needs nothing beside it. An application opts in with
one line: `cmbd-local = { ..., features = ["webgpu"] }`. A static build takes one
set of providers from a pyke build (`webgpu` and `openvino` do not combine); the
build script picks the matching ONNX Runtime and fails with the list of
available sets otherwise.

## Folding `cmbd-local` into `cmbd`

The owner's direction is that `cmbd-local` should not exist and everything lives
in `cmbd`. Nothing was restructured here, and the new code was placed so the
move is mechanical:

* `cmbd-local` holds only what is specific to the model: `Variant` and its
  `packs.rs` (names, sizes, checksums), `runner.rs` (the model's inputs and
  outputs as chws tensors) and `canary.rs`. Device selection, the hardware look,
  the model store and every ONNX Runtime line are `chws` and `cnnx`, git
  dependencies pinned by revision; no source file of this crate names `ort`.
* The fold-in is: move `crates/cmbd-local/src/*`, `canary/`, `examples/` and
  `build.rs` to `crates/cmbd/src/local/` (as `cmbd::local`) behind a `local`
  feature; make `chws`, `cnnx`, `tokenizers` and `serde_json` optional
  dependencies of `cmbd`; forward the provider features (`webgpu`, `cuda`, ...)
  from `cmbd`; point `cmbd-conformance` at `cmbd` with those features; rename
  `cmbd_local::` to `cmbd::local::` in the tests and tools. No logic changes.
* Keep a one-file `cmbd-local` crate that re-exports `cmbd::local::*` for one
  release so the tools that name `cmbd-local` today (and pinned Git revisions)
  keep resolving.
* Optional, separate: `LocalEmbedder` tokenises with the `tokenizers` crate
  (loads the 32 MB vocabulary); `cmbd-tokens` already has the exact compact
  tokenizer without it. Using it would remove `tokenizers` from the dependency
  list of the fold-in.
* The `build.rs` rpath lines belong to binaries, not to the library: after the
  fold-in they stay in `cmbd-conformance` and in each application.

## Reproducing the numbers

```sh
export CMBD_MODEL_CACHE=<dir with tokenizer.json and onnx/model_*.onnx[_data]>
cargo build --release -p cmbd-conformance
M=$CMBD_MODEL_CACHE
target/release/cmbd-bench select $M q4              # what auto chooses here, and why
target/release/cmbd-bench devices $M q4             # every accelerator forced in turn: agreement, speed
CMBD_DEVICE=webgpu target/release/cmbd-bench speed $M q4
CMBD_DEVICE=cpu CMBD_THREADS=1,4,16 target/release/cmbd-bench speed $M q4
target/release/cmbd-bench placement $M q4 webgpu    # nodes per execution provider
CMBD_VARIANTS=q4,fp16 cargo test --release -p cmbd-conformance --test accel -- --nocapture
CMBD_REQUIRE=webgpu cargo test -p cmbd-conformance --test accel    # fail if WebGPU does not open

# the alternative builds, each its own target directory
CARGO_TARGET_DIR=target/ov   cargo build --release -p cmbd-conformance --no-default-features --features download,static-runtime,openvino
CARGO_TARGET_DIR=target/cuda cargo build --release -p cmbd-conformance --no-default-features --features download,static-runtime,cuda,tensorrt
CARGO_TARGET_DIR=target/chk  cargo check -p cmbd-local --target x86_64-pc-windows-msvc --no-default-features --features load-dynamic,webgpu,directml
```

The model files are fetched by `LocalEmbedder::download` from
`onnx-community/embeddinggemma-2-ONNX` at a pinned revision (files
`tokenizer.json` and `onnx/model*.onnx` with `_data`; `quantized` = q8), each
checked against its size and SHA-256 while it is written; they lie directly in
the cache directory, as they always did, so an older cache is found as it is.

Before `cmbd-local` moved onto chws the vectors of 30 fixed texts per variant
were recorded on the CPU and on WebGPU (`fixtures/baseline/`, with the timings
before and after: `speed.before.txt`, `speed.after.txt`, `select.*.txt`).
`cargo test --release -p cmbd-conformance --test baseline` checks that the same
device still gives the same vectors (cosine 1.00000), and `--test devices`
runs chws's conformance kit (every accelerator against the CPU, the interface
checks) against the real model. `cmbd-baseline record|check` writes and compares
the recording.
