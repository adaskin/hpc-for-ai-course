## Week 13: fast inference

Slides: `../13inference-optimisation.md` (Marp). The deck covers the syllabus topic "Inference Optimisation & Serving": why inference is different from training, the deployment path and ML compilers, `torch.compile` (TorchDynamo and TorchInductor, fusion, graph breaks, recompiles, modes), writing GPU kernels in Triton, the deployment roads (`torch.compile`, `torch.export` with AOTInductor or ExecuTorch, ONNX), exporting to ONNX and running it with ONNX Runtime, TensorRT (conceptual), and LLM serving (prefill and decode, the KV cache, continuous batching, vLLM and PagedAttention). It ends with one element-wise kernel written with every GPU tool of the course (eager PyTorch, `torch.compile`, CuPy, Numba CUDA, CUDA C++, Triton). It follows the official *Introduction to torch.compile* and *Export a PyTorch model to ONNX* tutorials, the `torch.compile` docstring, the TensorRT *Quick Start Guide*, the vLLM blog post, the vLLM docs, and Triton's *Introduction*, *Vector Addition* tutorial and debugging guide.

## Scripts

All scripts run on a CPU. Run them from this directory. Without a GPU, `05` and `06` only check correctness (Triton interpreter, Numba simulator); their timings need a GPU.

| File | Deck topic | What it shows |
|---|---|---|
| `01_compile_basics.py` | torch.compile | fusion of 5 element-wise ops (eager vs compiled, first-call time), the C++ kernel Inductor writes, a graph break found by `torch._dynamo.explain`, recompilation counted with Dynamo's counters |
| `02_benchmark.py` | lab | the same model in eager, `torch.compile` and ONNX Runtime at batch 1 and 64: first call, median latency, samples/s, and an `assert_close` check (`--model cnn` or `mlp`) |
| `03_kv_cache.py` | KV cache | a tiny decoder written from scratch, greedy generation with and without a KV cache (same tokens, time per token), and the KV cache size of real models |
| `04_batching_sim.py` | continuous batching | a simulation of static vs continuous batching (throughput, slot use, waiting time); no model |
| `05_triton_kernels.py` | Triton | which program writes which element (10 elements, block 4), the official vector-add kernel, and our running example as one Triton kernel, checked against PyTorch; on a GPU also timed against eager and `torch.compile` with `triton.testing.do_bench` |
| `06_compare_backends.py` | one kernel, every GPU tool | `y = gelu(2x + 1) * sigmoid(x)` in eager PyTorch, `torch.compile`, CuPy arrays, CuPy `ElementwiseKernel`, Numba CUDA, CUDA C++ (`cupy.RawKernel`) and Triton: max error vs eager, and on a GPU the median time, GB/s and speed-up |
| `07_export_targets.py` | deployment roads | `torch.export` once, then AOTInductor (`.pt2`, loaded back and checked against eager at a new batch size), ExecuTorch if installed (`.pte`), and ONNX (`dynamo=True`) run by ONNX Runtime; also shows that a branch on tensor values cannot be exported |
| `make_figures.py` | all | regenerates the ten self-drawn `../img/w13-*.svg` figures (the two `w13-nv-*.svg` figures are NVIDIA's; see `../img/CREDITS.md`) (`--png DIR` for previews; name figures to draw only those) |

## Lab

Run `02_benchmark.py` on Colab (T4) and on your laptop, for both `--model cnn` and `--model mlp`, then fill in the answer sheet on the slides. On a GPU install `onnxruntime-gpu`; the script then asks ONNX Runtime for the CUDA provider.

Then run `05_triton_kernels.py` and `06_compare_backends.py` on the Colab T4 (`pip install cupy-cuda12x numba-cuda` first) and fill in the "Your T4 (ms)" column of the bytes-to-milliseconds slide.

## Setup

```bash
pip install torch onnx onnxscript onnxruntime matplotlib     # matplotlib only for make_figures.py
python 02_benchmark.py
pip install triton numba-cuda                                 # 05, 06 (Linux CUDA builds of PyTorch already include triton)
pip install cupy-cuda12x                                      # 06 on a GPU only
```

`torch.compile` needs a C++ compiler on a CPU (Colab and most Linux machines have one). Checked with PyTorch 2.15, ONNX Runtime 1.29, onnx 1.23 and onnxscript 0.7 on a 4-core Intel Xeon. vLLM and TensorRT are not needed: their code is only read on the slides. `05` and `06` were checked with Triton 3.9 and numba-cuda (Numba 0.68).

## Preparation notes: what was checked, and what was not

| Claim in the deck | Status |
|---|---|
| `torch.compile` usage, "extra time to compile ... on the first few executions", "Speedup mainly comes from reducing Python overhead and GPU read/writes", graph-break quote, `set_logs(graph_breaks=True)`, "recompiling excessively" | read on the official *Introduction to torch.compile* tutorial |
| Modes (`default`, `reduce-overhead`, `max-autotune`), default backend `inductor` | the `torch.compile` docstring in PyTorch 2.15 |
| Inductor writes C++/OpenMP on CPU | seen in the generated code (`01`); Triton on GPU is from the docstring, **not run** here |
| ONNX export and ONNX Runtime code, "a flexible open standard format" | read on the official *Export a PyTorch model to ONNX* tutorial; the dynamic batch export ran in `02` |
| Execution provider names and the priority-order behaviour | ONNX Runtime documentation, from memory (only `CPUExecutionProvider` was available here) |
| `torch.export` and AOTInductor ("only the Tensor computation ... Ahead-of-Time", "shared libraries ... non-Python environments") | the `torch.export` docstring and the AOTInductor page for PyTorch 2.15; `07` ran on the CPU (`.pt2` 3.8 MiB, matches eager) |
| ExecuTorch flow (`torch.export` → `to_edge_transform_and_lower` → `.pte`) and backends (XNNPACK, Core ML, Qualcomm) | ExecuTorch README; **not run** (not installed) |
| NVIDIA Triton Inference Server loads `.pt2` (`platform: "torch_aoti"`, since release 26.03) as well as TorchScript | the Triton PyTorch backend README; **not run** |
| cuTile Python: block-level Python DSL, tiles loaded by index (`ct.load(..., index, shape)`, edge tiles padded), "no exposure to individual threads within the block", needs CUDA 13.1+ and compute capability 8.x+ | the cuTile Python README and docs (overview, quickstart, execution model, `cuda.tile.load`); **not run** (no GPU, and the T4 is not supported) |
| TorchServe is "no longer actively maintained" (so it is left out of the roads table) | the TorchServe README |
| TensorRT quotes and the two NVIDIA figures | read on the TensorRT *Quick Start Guide*; **not run** |
| vLLM quotes (24x / 3.5x, 60–80% waste, under 4%, 1.7 GB for LLaMA-13B, PagedAttention as paging) | read on the vLLM blog post (June 2023) |
| vLLM feature list and offline example | read on the vLLM docs front page and quickstart; **not run** (needs an NVIDIA GPU) |
| "The idle chatbot" arithmetic (1 GB read per token, 3 ms, 0.015 ms) | **our arithmetic** with T4 data-sheet numbers (320 GB/s, 65 TFLOP/s fp16) |
| KV cache sizes | layer / head numbers from the models' `config.json` files, from memory; sizes computed by `03` |
| Batching numbers | a simulation with an assumed step-time model (`04`), not a measured server |
| "Not only PyTorch" table | names only, not read in detail; check each project's docs |
| Benchmark timings | one run each on a shared 4-core CPU container; numbers move by 10–30% between runs: re-run and use your own |
| Triton: "Scalar Program, Blocked Threads" vs "Blocked Program, Scalar Threads", the list of automatic optimisations, vector-add code and quotes, interpreter quotes | read in Triton's *Introduction*, the *Vector Addition* tutorial and the debugging guide (their sources on GitHub) |
| Triton hardware: README "Compute Capability 8.0+"; PyTorch accepts 7.0+ | Triton README; the `GPUTooOldForTriton` message in PyTorch 2.15 |
| Triton kernels in `05` | ran in the interpreter on the CPU (outputs on the slides); compiled to a `sm_75` (T4) cubin with Triton 3.9; **not run** on a GPU |
| Numba kernel in `06` | ran in the Numba CUDA simulator; compiled for `sm_75` with `cuda.compile_ptx`: no fp64 instructions with `float32(...)` constants, 98 without them |
| CUDA C++ kernel and `ElementwiseKernel` body in `06` | compiled with NVRTC for `compute_75`; CuPy itself **not run** (it needs a GPU) |
| Bytes-to-milliseconds table (44 vs 8 bytes per element, 0.42 / 2.3 / 5.0 ms) | **our arithmetic** with the T4 data-sheet bandwidth (320 GB/s); not measured |
| Everything on GPUs | **not run**: no GPU was available while preparing this week |
