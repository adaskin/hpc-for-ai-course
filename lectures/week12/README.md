## Week 12: big models, small numbers

Slides: `../12model-parallel-and-mixed-precision.md` (Marp). The deck opens with a review of Week 11 (DDP, FSDP) and then covers the syllabus topics "Distributed Training II" and "Hardware-Aware Training": the three ways to split a model (data, pipeline, tensor), DeepSpeed ZeRO stages 1/2/3 and a DeepSpeed config file, mixed precision (fp16, bf16, loss scaling, `torch.autocast` + `GradScaler`), FP8, and post-training INT8 quantisation. It follows the official DeepSpeed *Getting Started* and *ZeRO* pages, the PyTorch *Tensor Parallel* tutorial and *Automatic Mixed Precision* recipe, NVIDIA's *Transformer Engine FP8 primer*, the TensorFlow *Mixed precision* guide and torchao, plus the ZeRO, GPipe and Megatron-LM papers.

## Scripts

Everything runs on a CPU; the distributed scripts start their own processes with the gloo backend (`dist_utils.launch`), like Week 11. Run them from this directory.

| File | Deck topic | What it shows |
|---|---|---|
| `01_pipeline_schedule.py` | pipeline bubble | GPipe timeline as text and the bubble fraction (S-1)/(M+S-1) for S stages and several M (arithmetic only) |
| `02_pipeline_gloo.py` | pipeline parallelism | a real 2-stage `PipelineStage` + `ScheduleGPipe` on 2 CPU processes; gradients equal one-process training |
| `03_tensor_parallel.py` | tensor parallelism | the Megatron MLP by hand: column-split W1, row-split W2, one all-reduce; equals the full MLP |
| `04_zero_memory.py` | ZeRO | memory per GPU for DDP and ZeRO-1/2/3; reproduces the paper's 7.5B / 64 GPU example |
| `05_float_formats.py` | float formats, loss scaling | `torch.finfo` table, overflow / underflow / rounding examples, loss scaling on 100k gradient sizes |
| `06_amp_train.py` | AMP lab | a small CNN in fp32 vs bf16 / fp16 autocast (+ `GradScaler` for fp16): ms per step, activation memory, accuracy, loss curves (`--plot`) |
| `07_quantize_int8.py` | INT8 | the quantisation formula by hand (symmetric for weights; asymmetric with a zero point for ReLU and GELU outputs), per-tensor vs per-channel scales, then torchao `quantize_` on a trained MLP (size, accuracy, latency; `--compile`) |
| `08_read_ds_config.py` + `ds_config.json` | DeepSpeed config | explains each key, checks the batch-size rule, estimates memory per ZeRO stage (DeepSpeed not needed) |
| `09_zero3_trace.py` | ZeRO-3 trace | `fully_shard` (= ZeRO-3) on 2 processes under `torch.profiler`; writes `trace_rank*.json` for https://ui.perfetto.dev |
| `dist_utils.py` | all | `launch` and small helpers (copied from Week 11) |
| `make_figures.py` | all | regenerates the seven `../img/w12-*.svg` figures (`--png DIR` for previews) |

## Lab

The main lab is `06_amp_train.py`: on Colab (T4) run `python 06_amp_train.py --modes fp32 fp16 --plot loss.png`, on a laptop `--modes fp32 bf16`. Compare ms per step, memory and the loss curves, then fill in the answer sheet on the slides. The T4 has fp16 Tensor Cores but no fast bf16, so use fp16 with `GradScaler` there.

## Setup

```bash
pip install torch torchao matplotlib     # torchao for 07, matplotlib for --plot and make_figures.py
python 06_amp_train.py
```

Checked with PyTorch 2.15 and torchao 0.18 on a 4-core Intel Xeon with AMX (bf16 and int8). DeepSpeed and Transformer Engine are not needed: their code is only read on the slides. `09_zero3_trace.py` prints harmless profiler lines about missing GPUs on a CPU-only machine.

## Preparation notes: what was checked, and what was not

| Claim in the deck | Status |
|---|---|
| ZeRO stage descriptions, ZeRO-Offload / ZeRO-Infinity quotes, the 1.5B / 10B V100 examples | read on the official DeepSpeed ZeRO tutorial |
| `deepspeed.initialize`, `model_engine.backward` / `step`, launcher lines, "automatically initialize the distributed environment" | read on the official DeepSpeed Getting Started page |
| `ds_config.json` keys and meanings | keys from the Getting Started page, the ZeRO tutorial and the config reference; the file itself is **ours** and was not run with DeepSpeed (not installed) |
| ZeRO memory formulas and the 120 / 31.4 / 16.6 / 1.9 GB example; ZeRO-3 costs about 1.5x the communication | ZeRO paper; reproduced by `04_zero_memory.py` |
| ZeRO-3 and FSDP mapping table | **our summary** of the DeepSpeed docs and the `fully_shard` docstring |
| GPipe bubble formula, "negligible when M >= 4P" | GPipe paper; the bubble table is our arithmetic (`01`) |
| Pipelining API and schedule names | PyTorch 2.15 docstrings and `02_pipeline_gloo.py` (the web reference page did not load) |
| Megatron column/row split, `parallelize_module` code, "within each host", NVLink | read on the official PyTorch Tensor Parallel tutorial; checked by hand in `03` |
| 3D parallelism example and "start with" table | **our summary**, not from one page |
| AMP recipe code and quotes, multiples of 8, "2-3X" | read on the official AMP recipe |
| autocast op lists (which ops stay fp32) | typical entries of the CUDA lists in the AMP package docs, from memory: the reference page did not load and nothing was run on a GPU; the CPU behaviour (output bf16, loss fp32) was checked in `06` |
| `GradScaler` defaults (65536, x2 every 2000 steps, x0.5 on inf) | `torch.amp.GradScaler` signature in PyTorch 2.15 |
| FP8 formats, scaling, Transformer Engine code, MXFP8 | read in NVIDIA's Transformer Engine FP8 primer; **not run** (needs an H100-class GPU) |
| Keras mixed precision code and quotes | read in the official TensorFlow guide; **not run** |
| `torch.ao.quantization` deprecation | the warning printed by PyTorch 2.15 |
| AMP and INT8 timings | one run each on a shared 4-core CPU container: re-run and use your own numbers |
| Everything on GPUs (T4 fp16 speed-up, `max_memory_allocated`) | **not run**: no GPU was available while preparing this week |
