## Week 11: many GPUs, data parallelism (DDP) and FSDP

Slides: `../11distributed-data-parallel.md` (Marp). The deck follows the official PyTorch tutorials *Getting Started with Distributed Data Parallel*, *Writing Distributed Applications with PyTorch* and *Getting Started with FSDP2*: copy the model to every GPU, give each a different shard of the data, average the gradients with an all-reduce, and, when the model no longer fits, shard it with FSDP. It ends with a short look at the same idea in TensorFlow, Accelerate and JAX.

**Rendering the slides.** The deck is plain Markdown plus Marp directives; no HTML is needed.

## Scripts

All scripts run on **CPU processes with the gloo backend**, so no GPU is needed. They start their own processes (`dist_utils.launch`), which is what `torchrun` does for a real training script. Run them from this directory.

| File | Deck topic | What it shows |
|---|---|---|
| `01_collectives.py` | collectives | broadcast, reduce, all-reduce, all-gather, reduce-scatter on 4 ranks, with the per-rank results |
| `02_ring_allreduce.py` | ring all-reduce | a hand-written ring (send/recv) checked against `dist.all_reduce`; bytes sent per rank vs `2(N-1)/N * S` |
| `03_ddp_equivalence.py` | data parallelism, DDP | DDP, a manual all-reduce loop and one process give the same weights; training without communication drifts |
| `04_sampler_shards.py` | `DistributedSampler` | shards, padding, `drop_last`, `set_epoch` (no processes needed) |
| `05_ddp_scaling.py` | does it scale? | step time, compute-only time (`no_sync`), exposed communication and efficiency for N = 1, 2, 4 |
| `06_memory_model.py` | FSDP | the 16 bytes per parameter bill, DDP vs FSDP per GPU, and the communication volume (arithmetic only) |
| `07_fsdp_demo.py` | FSDP | `fully_shard` on CPU: global vs local parameter shapes, and equality with single-process training |
| `dist_utils.py` | all | `launch`, a small MLP, synthetic data |
| `make_figures.py` | all | regenerates the five `../img/w11-*.svg` figures (`python make_figures.py`; `--png DIR` for previews) |

## Lab

Run `01` to `07` in order, predicting each output first, then fill in the answer sheet on the slides (`05_ddp_scaling.py` with `--width 128` and `1024`, and the smallest N where FSDP fits a 15 GB GPU in `06`). A Colab T4 has one GPU, so the lab uses CPU processes; the code is the same on GPUs apart from the backend (`nccl`) and the device.

## Setup

```bash
pip install torch matplotlib        # matplotlib only for make_figures.py
python 03_ddp_equivalence.py
```

Needs a PyTorch with `torch.distributed.fsdp.fully_shard` for script `07` (checked with 2.15). Record `torch.__version__`, `os.cpu_count()` and the Python version with your results.

## Preparation notes: what was checked, and what was not

| Claim in the deck | Status |
|---|---|
| The minimal DDP script, checkpoint pattern (rank 0 saves, `barrier`, `map_location`), "DataParallel is usually slower", `find_unused_parameters`, collective definitions, backend descriptions | read from the official DDP tutorial and *Writing Distributed Applications* page |
| DDP internals: broadcast at construction, buckets in reverse order, hooks, asynchronous all-reduce overlapped with backward, mismatched all-reduce order can hang | read from the official DDP design notes |
| `torchrun` environment variables (`RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`) | read in the `torch.distributed.run` docstring of PyTorch 2.15 (the web page body could not be fetched) |
| `DistributedSampler` behaviour and the `set_epoch` warning | read in the class docstring of PyTorch 2.15; padding and `drop_last` also run in `04_sampler_shards.py` |
| FSDP2 workflow, `fully_shard` usage, sharding on dim 0, `MixedPrecisionPolicy`, `CPUOffloadPolicy`, implicit prefetching, "FSDP1 is deprecated", "increased communication volume" | read from the official FSDP2 and FSDP1 tutorials; the `torch.distributed.fsdp` reference page was not read |
| The 16 bytes per parameter bill, the DDP vs FSDP memory table, the "about 1.5x communication" for FSDP | **our arithmetic** (ring cost per collective), not quoted from the docs; activations are not counted |
| `tf.distribute.MirroredStrategy` snippet and the "efficient all-reduce" sentence; Accelerate `prepare` / `backward` snippet and quotes | read from the official TensorFlow and Accelerate pages (the TensorFlow page was truncated; the quoted parts were in the part read) |
| JAX row of the "other libraries" table | the JAX docs page was only partly readable and had no data-parallel recipe; the row only names `PartitionSpec` and points to the docs |
| Learning-rate retuning with a larger global batch | general rule of thumb, **not** read from the official pages |
| Scaling table (`05_ddp_scaling.py`) | one run on a 4-core CPU container; CPU processes share cores and memory, so numbers are illustrative: re-run and replace with your own |
| Everything on GPUs / NCCL | **not run**: no GPU was available while preparing this week; the code paths are the same apart from the backend and device, but run them once on a multi-GPU machine before teaching |
| `w11-*.svg` figures | our schematics; block widths are illustrative. The official FSDP figures (`fsdp_workflow.png`, `fsdp_sharding.png`) were not downloaded |
