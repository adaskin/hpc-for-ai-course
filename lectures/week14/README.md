## Week 14: review lecture and running example

Slides: `../14review.md` (Marp). One review of the whole semester, Weeks 1 to 13: the two laws (Amdahl, roofline), one or two slides per week, a "Summary" slide at each topic change, the formula sheet, two decision flowcharts, the five mistakes, ten practice questions with answers, and a pointer to the Week 14–15 project presentations. Weeks are numbered as taught: 8 kernels, 9 memory hierarchy and profiling, 10 `DataLoader`, 11 DDP and FSDP, 12 model parallelism and mixed precision, 13 inference.

## The running example

`review_running_example.ipynb` (Colab-ready; *Runtime → Run all*, about 1 minute on a CPU). One section per week, all on **one toy workload**: the feed-forward block of a transformer, `GELU(X @ W1) @ W2`. It needs no GPU. CUDA cells run only when a GPU is present; otherwise they print a message (Numba CUDA uses its simulator on tiny arrays).

| Section | Week | What it shows |
|---|---|---|
| 1 | 1 | Python loop vs `np.dot`, `cProfile` of a pure-Python FFN, FLOP/s, Amdahl table |
| 2 | 2 | pairwise distances: loops, broadcasting, matmul trick; Numba `prange` GELU |
| 3 | 3 | lost updates without a lock; pickling 80 MB vs passing bounds (`fork`) |
| 4 | 4 | threads on pure Python, NumPy and `sleep` (the GIL) |
| 5 | 5 | Dask chunk size vs scheduler cost; Ray tasks and the object store (optional) |
| 6 | 6 | roofline for the FFN at several batch sizes; CuPy async launch and transfer (GPU only) |
| 7 | 7 | self-check asserts for Weeks 1–6 |
| 8 | 8 | Numba CUDA kernels `2x+1` and a fused chain; bytes 44 → 8; timing vs eager (GPU only) |
| 9 | 9 | naive vs tiled transpose (cache reuse); `torch.profiler` on the FFN |
| 10 | 10 | `DataLoader` with 0, 2, 4 workers |
| 11 | 11 | two "ranks" whose averaged gradients equal the full-batch gradient; ring all-reduce written by hand |
| 12 | 12 | ZeRO bill, pipeline bubble, tensor-parallel split, fp16 underflow and loss scaling, autocast, per-channel INT8 |
| 13 | 13 | `torch.compile`, KV cache, static vs continuous batching (simulation), ONNX Runtime |

## Setup

Colab already has `torch`, `numpy`, `numba` and `dask`. Optional parts: `pip install ray` (section 5), `pip install onnx onnxscript onnxruntime` (section 13), `pip install cupy-cuda12x` (section 6, GPU only). A missing optional package only skips its cell. Section 3 uses `fork` (Linux, Colab); on Windows or macOS that cell is skipped. Section 10 starts `DataLoader` worker processes inside the notebook, which also needs `fork`.

## Preparation notes: what was checked, and what was not

| Claim | Status |
|---|---|
| The whole notebook ran top to bottom on a 4-core CPU container (Python 3.13, PyTorch 2.15, Numba 0.68, Dask 2026.11, Ray 2.61, ONNX Runtime 1.29): no errors, about 40 s | **run** |
| All numbers on the slides that come from earlier weeks (ZeRO 16/7/5.5/4 GB, bubble 43% and 8.6%, 44 → 8 bytes, 14.2 vs 1.7 ms, 294 vs 608 tokens/s, 512 and 128 KiB per token, 48× INT8 error, 2.0× and 1.9× in the AMP lab) | checked against the Week 1–13 decks; the formulas were recomputed |
| The GPU cells (CuPy, Numba CUDA timing, `torch.profiler` with CUDA, fp16 autocast on CUDA) | **not run** (no GPU here); the CPU path and the CUDA simulator were run |
| Timings printed by the notebook | one run on a shared container; they move by 10–30% between runs (the first `torch.compile` call took 18 s here) |
| Ring all-reduce traffic printed by section 11 | equals the formula 2(N−1)/N × size, checked in the notebook |
| Batching in section 13 | a toy simulation (4 slots, 40 requests), not the Week 13 simulator (`../week13/04_batching_sim.py`) |
