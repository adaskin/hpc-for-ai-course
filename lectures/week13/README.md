## Week 13: fast inference

Slides: `../13inference-optimisation.md` (Marp). The deck covers the syllabus topic "Inference Optimisation & Serving": why inference is different from training, `torch.compile` (TorchDynamo and TorchInductor, fusion, graph breaks, recompiles, modes), exporting to ONNX and running it with ONNX Runtime, TensorRT (conceptual), and LLM serving (prefill and decode, the KV cache, continuous batching, vLLM and PagedAttention). It follows the official *Introduction to torch.compile* and *Export a PyTorch model to ONNX* tutorials, the `torch.compile` docstring, the TensorRT *Quick Start Guide*, the vLLM blog post and the vLLM docs.

## Scripts

All scripts run on a CPU. Run them from this directory.

| File | Deck topic | What it shows |
|---|---|---|
| `01_compile_basics.py` | torch.compile | fusion of 5 element-wise ops (eager vs compiled, first-call time), the C++ kernel Inductor writes, a graph break found by `torch._dynamo.explain`, recompilation counted with Dynamo's counters |
| `02_benchmark.py` | lab | the same model in eager, `torch.compile` and ONNX Runtime at batch 1 and 64: first call, median latency, samples/s, and an `assert_close` check (`--model cnn` or `mlp`) |
| `03_kv_cache.py` | KV cache | a tiny decoder written from scratch, greedy generation with and without a KV cache (same tokens, time per token), and the KV cache size of real models |
| `04_batching_sim.py` | continuous batching | a simulation of static vs continuous batching (throughput, slot use, waiting time); no model |
| `make_figures.py` | all | regenerates the six `../img/w13-*.svg` figures (`--png DIR` for previews) |

## Lab

Run `02_benchmark.py` on Colab (T4) and on your laptop, for both `--model cnn` and `--model mlp`, then fill in the answer sheet on the slides. On a GPU install `onnxruntime-gpu`; the script then asks ONNX Runtime for the CUDA provider.

## Setup

```bash
pip install torch onnx onnxscript onnxruntime matplotlib     # matplotlib only for make_figures.py
python 02_benchmark.py
```

`torch.compile` needs a C++ compiler on a CPU (Colab and most Linux machines have one). Checked with PyTorch 2.15, ONNX Runtime 1.29, onnx 1.23 and onnxscript 0.7 on a 4-core Intel Xeon. vLLM and TensorRT are not needed: their code is only read on the slides.

## Preparation notes: what was checked, and what was not

| Claim in the deck | Status |
|---|---|
| `torch.compile` usage, "extra time to compile ... on the first few executions", "Speedup mainly comes from reducing Python overhead and GPU read/writes", graph-break quote, `set_logs(graph_breaks=True)`, "recompiling excessively" | read on the official *Introduction to torch.compile* tutorial |
| Modes (`default`, `reduce-overhead`, `max-autotune`), default backend `inductor` | the `torch.compile` docstring in PyTorch 2.15 |
| Inductor writes C++/OpenMP on CPU | seen in the generated code (`01`); Triton on GPU is from the docstring, **not run** here |
| ONNX export and ONNX Runtime code, "a flexible open standard format" | read on the official *Export a PyTorch model to ONNX* tutorial; the dynamic batch export ran in `02` |
| Execution provider names and the priority-order behaviour | ONNX Runtime documentation, from memory (only `CPUExecutionProvider` was available here) |
| TensorRT quotes | read on the TensorRT *Quick Start Guide*; **not run** |
| vLLM quotes (24x / 3.5x, 60–80% waste, under 4%, 1.7 GB for LLaMA-13B, PagedAttention as paging) | read on the vLLM blog post (June 2023) |
| vLLM feature list and offline example | read on the vLLM docs front page and quickstart; **not run** (needs an NVIDIA GPU) |
| "The idle chatbot" arithmetic (1 GB read per token, 3 ms, 0.015 ms) | **our arithmetic** with T4 data-sheet numbers (320 GB/s, 65 TFLOP/s fp16) |
| KV cache sizes | layer / head numbers from the models' `config.json` files, from memory; sizes computed by `03` |
| Batching numbers | a simulation with an assumed step-time model (`04`), not a measured server |
| "Not only PyTorch" table | names only, not read in detail; check each project's docs |
| Benchmark timings | one run each on a shared 4-core CPU container; numbers move by 10–30% between runs: re-run and use your own |
| Everything on GPUs | **not run**: no GPU was available while preparing this week |
