---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section {
    font-family: 'Segoe UI', 'Helvetica Neue', sans-serif;
    font-size: 28px;
  }
  section.lead { text-align: center; }
  section.lead h1 { font-size: 52px; }
  table { font-size: 24px; }
  code { font-size: 22px; }
  pre { font-size: 19px; }
  img:not(.emoji) { display: block; margin: 0 auto; }   /* emoji images stay inline */
  footer { font-size: 16px; opacity: 0.1; }

---

<!-- _class: lead -->
<!-- _paginate: false -->

# YZM 513 – High-Performance Programming for AI

### Week 12: Big Models, Small Numbers 🐘🔢
### Pipeline and tensor parallelism · DeepSpeed ZeRO · mixed precision · INT8

**İstanbul Medeniyet Üniversitesi**
AI Engineering M.Sc. – Fall 2026

Ammar Daşkın


---

## 🗺️ Where we are

```text
Week 1–2    one core, made fast           vectorise, Numba, BLAS
Week 3–4    one machine, many cores       threads, processes, async, pools
Week 5      many machines                 Dask, Ray, cost of distribution
Week 6      one GPU, thousands of cores   architecture + CuPy
Week 7      midterm
Week 8–9    writing kernels, making them fast
Week 10     feeding the GPU               DataLoader pipelines
Week 11     many GPUs, data parallel      DDP, all-reduce, FSDP
Week 12     big models, small numbers     model parallelism, ZeRO, AMP, INT8   ← TODAY
Week 13     fast inference                torch.compile, ONNX Runtime, KV cache
Week 14–15  project presentations
```

> 🐘 Two ways to fit a big model: **split it** over GPUs, or **store it in fewer bits**.


---
## Learning goals

By the end of the lecture, you should be able to answer four questions:

1. **Where does training memory go?** Separate parameters, gradients, optimiser states, and activations.
2. **How can GPUs share the model?** Explain ZeRO, pipeline parallelism, and tensor parallelism in plain language.
3. **How can each number use fewer bits?** Explain FP16, BF16, FP8, and INT8 without treating them as interchangeable.
4. **How do we verify an optimisation?** Compare memory, time, communication, and model accuracy.

We will build each idea from the limitation of the previous one. The code is the final step, not the starting point.

---

<!-- _class: lead -->

# 🔁 Review: three ideas we need today


---

## 🧮 Review: compute-bound or memory-bound? (Weeks 6, 9)

![h:360](img/w09-roofline.svg)

- $\text{arithmetic intensity} = \frac{\text{FLOPs}}{\text{bytes moved}}$; T4 ridge ≈ **25 FLOP/byte** (fp32)
- Left of the ridge the GPU **waits for memory**: fewer bytes per number (fp16, int8) = faster. That is the second half of today


---

## 🏋️ Review: one training step, and what it keeps in memory

```python
model = Net().cuda()                            # parameters:              P numbers
opt = torch.optim.Adam(model.parameters())      # momentum + variance:    2P numbers
for x, y in loader:
    loss = loss_fn(model(x), y)                 # forward: activations saved for backward
    loss.backward()                             # gradients:               P numbers
    opt.step()                                  # update: uses all of the above
    opt.zero_grad()
```

- In fp32: 4 + 4 + 8 = **16 bytes per parameter**, before activations (Week 11)
- Parameters, gradients and Adam states are the **model states**: the first half of today shares them between GPUs


---

## 📡 Review: the collectives (Week 11)

![h:330](img/w12-collectives.svg)

```python
dist.all_reduce(t)                           # every rank: the sum
dist.reduce_scatter_tensor(piece, t)         # rank k: piece k of the sum
dist.all_gather_into_tensor(full, piece)     # every rank: all the pieces
```

> Numbers from `week11/01_collectives.py`. ZeRO, FSDP and tensor parallelism use all three.


---

## 🔁 Last week: data parallelism

```text
 DDP    every GPU holds the WHOLE model, sees DIFFERENT data

        GPU 0  [ model ]  batch 0 ──┐
        GPU 1  [ model ]  batch 1 ──┼──► all-reduce(gradients) ──► same update on all
        GPU 2  [ model ]  batch 2 ──┘

 FSDP   every GPU holds 1/N of params, grads and Adam states

        layer k:  all-gather its params ─► compute ─► free them ─► reduce-scatter its grads
```

- ➗ Mean of the shard gradients = gradient of the whole batch
- 💍 Ring all-reduce: each GPU sends about **2 × the gradient size**, almost independent of N
- 🧾 The bill: **16 bytes per parameter**; DDP keeps all of it on every GPU, FSDP keeps 1/N


---
## 🤔 A running example: will it fit?

A model with **P = 1 billion parameters**, trained with Adam on **N = 4 GPUs**. Week 11's bill, all in fp32:

```text
weights                    4 bytes per parameter
gradients                  4 bytes per parameter
Adam momentum + variance   8 bytes per parameter
------------------------------------------------
model states              16 bytes per parameter   ->  16 GB for P = 1 B
```

With DDP, **every** GPU stores the same 16 GB. Activations come on top, so fitting 16 GB does not yet mean that training fits.

**Question:** the four GPUs hold four identical copies. Must they? Keep this example in mind: the first part of the lecture answers it.

---
## First: what occupies GPU memory during training?

For a model with **P parameters**, keep four categories separate:

| Category | Plain-language meaning | Needed at inference? |
|---|---|---|
| **Parameters** | The learned weights and biases | Yes |
| **Gradients** | The update direction from backpropagation | No |
| **Optimiser states** | Adam's momentum and variance values | No |
| **Activations** | Intermediate layer outputs saved for backward | Only the current ones |

Workspace, CUDA context and communication buffers add more.

**Key distinction:** the first three are the persistent **model states**. Today's first technique shares them between GPUs; splitting the computation (later) also divides activations.

---

## 🤔 Last week's question: one layer is too big

```text
 FSDP before computing layer k:   all-gather ──► the FULL layer k on every GPU
                                                  ▲
                              does not fit? ──────┘   FSDP fails here too
```

- DDP: the whole model on each GPU ❌
- FSDP: shards **at rest**, but each GPU still needs **one whole layer** at a time ❌
- ✂️ Fix: split **inside** the layer (tensor parallelism), or give each GPU **different layers** (pipeline parallelism)

> 🧭 Today's plan: first remove redundant copies (ZeRO), then split layers (pipeline) or split a layer itself (tensor), and finally store each number in fewer bits.


---

<!-- _class: lead -->

# 🧩 Three ways to split the work


---
## The word “shard” simply means “one piece”

To **shard** a tensor is to split it into pieces and distribute those pieces.

```text
Original tensor:       [ a | b | c | d ]

Four shards:  GPU 0 [ a ]   GPU 1 [ b ]   GPU 2 [ c ]   GPU 3 [ d ]
```

- Each GPU stores only its piece **while the tensor is sharded**.
- An **all-gather** collects the pieces when the full tensor is needed.
- A **reduce-scatter** sums matching gradients and leaves each GPU with one reduced piece.

Sharding saves memory, but gathering and reducing require communication. This memory–communication trade-off runs through the whole lecture.

---

## 🖼️ What each GPU holds

![h:500](img/w12-split-three-ways.svg)


---

## 📡 What each split has to send

| Split | Each GPU holds | Sends | How often |
|---|---|---|---|
| **Data** (DDP, FSDP; ZeRO next) | all layers (or 1/N shards) | gradients (+ params if sharded) | during backward / layer computation |
| **Pipeline** | a few whole layers | activations to the **next** GPU | per micro-batch |
| **Tensor** | a slice of **every** layer | activations, **all-reduce** | **every layer**, forward and backward |


---

## 📡 Reading the table

- 🐢 Tensor parallelism talks the most: it usually needs a fast GPU-to-GPU link such as **NVLink** inside one machine
- **NVLink** connects GPUs directly; **PCIe** usually connects a GPU to the CPU and is slower
- These are typical design choices, not laws: actual performance depends on the model and hardware
- 🚚 Pipeline only talks to its neighbour: fine **across machines**
- 🧮 Data parallelism goes on top of both


---

<!-- _class: lead -->

# 💾 ZeRO: data parallel without the copies


---

## 🤔 Question: four GPUs, four identical copies

Back to the running example: 1 B parameters, 4 GPUs, plain data parallel (DDP).

```text
GPU 0   [ weights | gradients | Adam states ]   16 GB
GPU 1   [ weights | gradients | Adam states ]   16 GB    the SAME values
GPU 2   [ weights | gradients | Adam states ]   16 GB    on every GPU
GPU 3   [ weights | gradients | Adam states ]   16 GB
```

After the all-reduce, every GPU applies the **same** averaged gradient to the **same** weights with the **same** Adam states.

**Question:** what if each GPU kept only **one quarter** of the Adam states and updated only its quarter of the weights? What would that save, and what would the GPUs then need to send each other?


---
## ZeRO: the name and the purpose

**Answer:** that is **ZeRO**, the **Zero Redundancy Optimizer** (in DeepSpeed).

Ordinary data parallelism gives every GPU a complete copy of the parameters, gradients, and optimiser states. ZeRO removes that redundancy in three steps:

```text
Stage 1   share optimiser states
Stage 2   share optimiser states + gradients
Stage 3   share optimiser states + gradients + parameters
```

At each stage, every GPU still processes its own batch of data. ZeRO therefore remains a form of **data parallelism**: it changes where model states live, not which data each GPU sees.

When computation needs a complete parameter tensor, ZeRO-3 temporarily gathers it. Sharding is not the same as never reconstructing a layer.

---

## 🤔 Question: 4 + 4 + 8, or 2 + 2 + 12?

Week 11 counted **16 bytes per parameter**: fp32 weights (4) + fp32 gradients (4) + Adam momentum and variance (8).

The ZeRO paper and DeepSpeed's examples also count **16 bytes per parameter**, but as **2 + 2 + 12**.

**Question:** which bytes moved, and why would anyone keep **two** copies of every weight?


---

## 🧾 The bill, in mixed precision

**Answer:** same total, different split. **Mixed precision** (after the break) computes with a **16-bit copy** of each weight and updates an fp32 **master copy**.

| Part | Bytes per parameter |
|---|---:|
| fp16 parameters (used in forward and backward) | 2 |
| fp16 gradients | 2 |
| fp32 master weights + Adam momentum + variance | 4 + 4 + 4 = **12** |
| **total** | **16** |

- 🤯 The **optimizer states are 3/4 of the bill**: shard them first

> Model states only, no activations. The paper calls the 12 fp32 bytes $K$.


---

## 🖼️ ZeRO stages: what each GPU keeps (N = 4)

Let N = number of GPUs. Let P = number of parameters.

| Stage | What each GPU keeps **full** | What each GPU keeps **1/N of** | Memory per GPU |
|:---|---|---|---|
| **DDP** | weights, grads, Adam | — | 16P |
| **ZeRO-1** | weights, grads | Adam (m, v) | 4P + 12P/N |
| **ZeRO-2** | weights | grads, Adam | 2P + 14P/N |
| **ZeRO-3** | — | weights, grads, Adam | 16P/N |

---

![h:480](img/w12-zero-stages.svg)


---
## Read the ZeRO stages with N = 4

The running example (P = 1 B, N = 4), per GPU, before temporary gathers:

| Stage | Each GPU keeps 1/4 of | Bytes per parameter | GB for P = 1 B |
|---|---|---:|---:|
| DDP | nothing | 16 | 16 |
| 1 | Adam states | 4 + 12/4 = 7 | 7 |
| 2 | + gradients | 2 + 14/4 = 5.5 | 5.5 |
| 3 | + parameters | 16/4 = 4 | 4 |

In general (bytes): Stage 1 = `4P + 12P/N`, Stage 2 = `2P + 14P/N`, Stage 3 = `16P/N`.

**Answer to the running example:** ZeRO-3 needs 4 GB per GPU instead of 16. The gap between Stages 2 and 3 grows with N.

---

## 🔢 ZeRO stages with numbers

Example: **P = 7.5 billion** parameters on **N = 64** GPUs (the ZeRO paper's Figure 1 case, our `04_zero_memory.py`). The decimal GB values below are approximate:

| Stage | What is sharded | Bytes per GPU | GB per GPU |
|---|---|---|---:|
| DDP | nothing | $(2+2+12)P$ | 120 |
| **ZeRO-1** | optimizer states | $4P + 12P/N$ | 31.4 |
| **ZeRO-2** | + gradients | $2P + 14P/N$ | 16.6 |
| **ZeRO-3** | + parameters | $16P/N$ | 1.9 |

- DeepSpeed tutorial, stage 1: optimizer states "are partitioned across the processes, so that each process updates only its partition"
- Stage 3: "The 16-bit model parameters are partitioned across the processes"


---

## 📡 What ZeRO costs

| | Memory per GPU | Communication per step |
|---|---|---|
| DDP | 16 P | 1 all-reduce ≈ 2 × gradient size |
| ZeRO-1, ZeRO-2 | much less | **about the same volume as DDP** in the standard analysis |
| ZeRO-3 | 16 P / N | **about 1.5×** (parameters all-gathered in forward and backward) |

- 🔁 Same "all-reduce = reduce-scatter + all-gather" trick as Week 11
- 📐 Communication ratios from the ZeRO paper; real time still depends on overlap, bucket sizes, and the network


---

## 🟰 ZeRO-3 and FSDP: the same idea

| ZeRO (DeepSpeed) | PyTorch FSDP2 |
|---|---|
| ZeRO-3: shard params, grads, optimizer states | `fully_shard(layer)` (default) |
| ZeRO-2-like: keep full params from forward to backward | `fully_shard(layer, reshard_after_forward=False)` |
| `"offload_optimizer"`, `"offload_param"` | `offload_policy=CPUOffloadPolicy()` |
| `"fp16"` / `"bf16"` blocks | `MixedPrecisionPolicy(...)` |

- `reshard_after_forward=False` "avoids the all-gather in backward", at the cost of memory (`fully_shard` docstring)
> 🧭 Same memory math, different library. The mapping is our summary of the two docs.


---

## 🧊 Not enough GPU memory? Offload

- **ZeRO-Offload:** "a system for offloading optimizer and gradient states to CPU memory within ZeRO-2"
- **ZeRO-Infinity:** "offload the full model state to CPU or NVMe memory, allowing for even larger model sizes" (ZeRO-3)
- **CPU RAM** is larger but slower than GPU memory; **NVMe** is disk-based and slower still
- 🐢 The price: data crosses PCIe (Week 10 example: about 12 GB/s), so transfer time can dominate a step

> The ZeRO-Offload quote describes the original system. Our `ds_config.json` offloads with **stage 3**, which the config reference allows: "Valid for ZeRO stage 1, 2, 3".


---

## 🧊 What sharding and offload made possible

| Without ZeRO | With ZeRO (DeepSpeed tutorial) |
|---|---|
| 1.5 B GPT-2 on eight V100s runs out of memory | stage 1 trains it |
| | stage 2: 10 B parameters on 32 V100s |

> Quotes from the official DeepSpeed ZeRO tutorial and the DeepSpeed config reference.


---

<!-- _class: lead -->

# 🛠️ DeepSpeed in practice


---
## Why do we need DeepSpeed here?

The memory formulas describe an algorithm; they do not implement communication, sharding, or mixed precision.

**DeepSpeed** wraps a PyTorch model and handles those details:

- partition model states according to the chosen ZeRO stage;
- schedule collective communication and overlap it with computation;
- manage mixed precision and loss scaling;
- apply the optimiser and learning-rate schedule to the correct shards.

---

## 🔁 The training loop: PyTorch vs DeepSpeed

```python
# plain PyTorch
loss = model(batch)
loss.backward()
optimizer.step()
```

```python
# DeepSpeed (official Getting Started page)
model_engine, optimizer, _, _ = deepspeed.initialize(args=cmd_args,
                                                     model=model,
                                                     model_parameters=params)
for step, batch in enumerate(data_loader):
    loss = model_engine(batch)        # forward
    model_engine.backward(loss)       # loss scaling + gradient averaging
    model_engine.step()               # update (and LR schedule)
```

> "DeepSpeed will automatically initialize the distributed environment during its `initialize`."


---

## Batch vocabulary before the config

- A **micro-batch** is what one GPU processes in one forward and backward pass
- **Gradient accumulation** adds the gradients of several micro-batches before **one** optimizer step, so a GPU can train with a larger batch than fits in its memory at once
- The **global batch** is what one optimizer step sees, over all GPUs:

```text
global batch = micro-batch per GPU × accumulation steps × number of GPUs
          64 =                   8 ×                  2 × 4
```

The config on the next slide sets all three numbers.

---

## 📄 A DeepSpeed config: `week12/ds_config.json`

The JSON config is a contract: it tells DeepSpeed the batch geometry, numeric format, ZeRO stage, and optional CPU offload.


```json
{
  "train_batch_size": 64,
  "train_micro_batch_size_per_gpu": 8,
  "gradient_accumulation_steps": 2,
  "optimizer": { "type": "Adam",
                 "params": { "lr": 0.0001, "weight_decay": 0.01 } },
  "scheduler": { "type": "WarmupLR", "params": { ... } },
  "fp16": { "enabled": true, "loss_scale": 0, "initial_scale_power": 16 },
  "gradient_clipping": 1.0,
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "reduce_bucket_size": 50000000,
    "offload_optimizer": { "device": "cpu", "pin_memory": true }
  },
  "steps_per_print": 100
}
```


---

## 🔍 Key by key

| Key | Meaning |
|---|---|
| `train_batch_size` | global batch per optimizer step, all GPUs together |
| `train_micro_batch_size_per_gpu` | samples in one micro-batch forward/backward on one GPU |
| `gradient_accumulation_steps` | micro-batches accumulated before each optimizer update |
| `fp16` | mixed precision; `loss_scale: 0` = **dynamic** loss scaling from $2^{16}$ |
| `zero_optimization.stage` | 0 off · 1 optimizer states · 2 + gradients · 3 + parameters |
| `overlap_comm` | overlap communication with backward (like DDP buckets) |
| `reduce_bucket_size` | elements reduced at a time (like `bucket_cap_mb`) |
| `offload_optimizer` | ZeRO-Offload: optimizer states in CPU RAM |


---

## 🚀 Launching it

```bash
deepspeed --include localhost:0,1,2,3 train.py --deepspeed --deepspeed_config ds_config.json
deepspeed --hostfile=myhostfile   train.py --deepspeed --deepspeed_config ds_config.json
```

Batch rule: micro-batch × accumulation × data-parallel replicas = 8 × 2 × 4 = 64 = `train_batch_size`. The first command therefore uses **four GPUs**. On two GPUs, the same micro-batch and accumulation would give 32, so the config must change.

`localhost:0,1,2,3` selects local GPU IDs. A hostfile lists machines for a multi-node run. If the batch rule disagrees, DeepSpeed stops with an error.

> Launcher lines from the official Getting Started page.


---

## 📏 What does this config need per GPU?

`08_read_ds_config.py` (no DeepSpeed needed) explains each key, checks the batch rule, and estimates model-state memory for 1.3 B parameters on 4 GPUs:

```text
  ZeRO stage 0:   20.8 GB
  ZeRO stage 1:    9.1 GB
  ZeRO stage 2:    7.2 GB
  ZeRO stage 3:    5.2 GB  <- this config
  with offload_optimizer the 15.6 GB of fp32 optimizer states (all ranks together) move to CPU RAM
```

- Activations are not counted
- With the offload, 3.9 GB of each GPU's 5.2 GB (its Adam share) sits in CPU RAM, leaving about 1.3 GB per GPU


---

## 🔬 Inside a ZeRO-3 step: a profiler trace

`09_zero3_trace.py`: `fully_shard` (= ZeRO-3) on 2 CPU processes, 3 steps of `torch.profiler`:

```text
rank 0, 3 steps, width 512: selected events (CPU time, ms)
  gloo:all_gather                    x30      40.81
  c10d::_reduce_scatter_base_        x15      29.54
  Optimizer.step#Adam.step           x3       11.96
  aten::mm                           x27       5.05
  aten::addmm                        x15       4.31
```

- A **rank** is one process in the distributed job; **Gloo** is the CPU communication backend used here
- 5 blocks × 3 steps × **2 all-gathers** (forward and backward) = 30; × **1 reduce-scatter** = 15
- 🐢 Here communication costs far more than the matmuls: the model is tiny and the CPU link slow
- 🔎 Open `trace_rank0.json` at **ui.perfetto.dev**: all-gathers **before** each layer, reduce-scatters **after** its backward


---

## 📌 Summary: ZeRO and DeepSpeed

Running example: P = 1 B, Adam, mixed precision, N = 4 GPUs. **GB per GPU:**

```text
             16-bit weights   16-bit grads   fp32 master + Adam    total
DDP                2               2               12               16
ZeRO-1             2               2                3                7
ZeRO-2             2               0.5              3                5.5
ZeRO-3 (=FSDP)     0.5             0.5              3                4
ZeRO-3 + offload   0.5             0.5              0 (in CPU RAM)   1
```

```python
engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(),
                                       config="ds_config.json")    # the stage is in the config
loss = engine(batch); engine.backward(loss); engine.step()
```

- 📡 ZeRO-1/2 send about what DDP sends, ZeRO-3 about 1.5×; offload pays in PCIe time


---

<!-- _class: lead -->

# 🚰 Pipeline parallelism


---
## Why ZeRO alone cannot solve every size problem

ZeRO removes **duplicate model states across data-parallel GPUs**. Two problems can remain:

1. **One layer is too large.** Before computing it, a GPU may need the complete layer after an all-gather.
2. **The whole computation does not fit the desired schedule.** Sharding storage does not divide the layer's matrix multiplication among GPUs.

We therefore change the question from *“Who stores a copy?”* to *“Which GPU performs which part of the forward and backward computation?”*

- **Pipeline parallelism:** different GPUs own different layers.
- **Tensor parallelism:** different GPUs own different pieces of the same layer.

These approaches can be combined with ZeRO or DDP.

---
## Pipeline vocabulary before the schedule

A **stage** is one contiguous group of layers assigned to one GPU.

A **micro-batch** is a smaller piece of the original mini-batch. Instead of sending the whole mini-batch through stage 0, we send micro-batch 0, then micro-batch 1, and so on.

```text
mini-batch = micro-batch 0 + micro-batch 1 + ... + micro-batch M-1

stage 0 -> activations -> stage 1 -> activations -> ... -> stage S-1
```

The receiving GPU does **not** need the original input; it needs the previous stage's activations. During backward, gradients travel in the opposite direction.

We write **S** for the number of stages and **M** for the number of micro-batches.

---

## 🤔 Question: four GPUs, one after another

Give each of **S = 4** GPUs a quarter of the layers. Send **one** batch through: forward from GPU 0 to GPU 3, then backward from GPU 3 to GPU 0.

**Question:** what is each GPU doing most of the time? Sketch a timeline with one row per GPU before you look at the next slide.

---

## 🖼️ Split by layers, then fill the pipe

![h:430](img/w12-pipeline.svg)

> **Answer:** waiting. With one batch each GPU is idle 3/4 of the time. Cutting the batch into micro-batches fills the pipe; the idle time is the **pipeline bubble**.


---

## 🫧 The bubble

Assume **S equally fast stages** and **M equal micro-batches**, and ignore communication. Each GPU is idle for a fraction

$$\text{bubble} = \frac{S-1}{M+S-1}$$

For $S = 4$ (from `01_pipeline_schedule.py`):

| M (micro-batches) | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| idle fraction | 75% | 43% | 27% | 16% | 9% |

- ➕ More micro-batches, smaller bubble (GPipe paper: small when $M \ge 4S$)
- ➖ But each micro-batch is smaller (less efficient matmuls), and GPipe (next slide) keeps **all M** micro-batches' activations until their backward


---

## 🔀 Schedules: GPipe and 1F1B

```text
GPipe (S = 4, M = 4): all forwards, then all backwards
GPU 0:  F0 F1 F2 F3 .  .  .  .  .  .  B3 B2 B1 B0
GPU 3:  .  .  .  F0 F1 F2 F3 B3 B2 B1 B0 .  .  .

1F1B: after warm-up, each GPU alternates one forward, one backward
GPU 3:  .  .  .  F0 B0 F1 B1 F2 B2 F3 B3 .  .  .
```

- **1F1B** means *one forward, one backward*. Same ideal bubble, but each GPU keeps activations for at most **S** micro-batches (stage 0 keeps S, the last stage keeps 1) rather than all **M**
- PyTorch ships `ScheduleGPipe`, `Schedule1F1B`, `ScheduleInterleaved1F1B`, zero-bubble schedules and more in `torch.distributed.pipelining`

> Schedule names from `torch.distributed.pipelining` in PyTorch 2.15.


---

## 🛠️ A real 2-stage pipeline on CPU

```python
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe

# rank identifies this process: rank 0 is stage 0; rank 1 is stage 1
model = full_model()                                   # Linear-ReLU-Linear-ReLU-Linear
halves = [model[:2], model[2:]]                        # rank 0: first half, rank 1: second
stage = PipelineStage(halves[rank], stage_index=rank, num_stages=2,
                      device=torch.device("cpu"))
schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)

if rank == 0:
    schedule.step(x)                                   # first stage feeds the input
else:
    losses = []
    schedule.step(target=y, losses=losses)             # last stage computes the loss
```

```text
rank 1: 4 micro-batch losses: [0.531, 0.697, 0.65, 0.893]
rank 0: holds 1088 parameters; max |grad_pipeline - grad_single| = 3.7e-09
```

> Full file: `week12/02_pipeline_gloo.py` (gradients checked against one process).


---

## 📌 Summary: pipeline parallelism

```text
S = 4 stages (GPUs), M = 4 micro-batches, forward pass only
GPU 0   F0 F1 F2 F3 .  .  .
GPU 1   .  F0 F1 F2 F3 .  .
GPU 2   .  .  F0 F1 F2 F3 .
GPU 3   .  .  .  F0 F1 F2 F3          "." = idle = the bubble
```

- Each GPU stores **only its layers** and sends **activations** to the next GPU: works across machines
- Bubble $\frac{S-1}{M+S-1}$: S = 4, M = 4 → **43%**; M = 32 → **8.6%**
- 1F1B: same bubble, but at most **S** micro-batches of activations in memory

```python
schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)   # or Schedule1F1B
schedule.step(x)          # first stage feeds the input; the last one passes target=y
```


---

<!-- _class: lead -->

# ✂️ Tensor parallelism (Megatron-style)


---
## Tensor parallelism: divide one matrix operation

A neural-network layer often contains a matrix multiplication:

$$Y = XW$$

Instead of giving the whole matrix `W` to every GPU, tensor parallelism gives each GPU a slice. The scheme below comes from **Megatron-LM**, NVIDIA's library for training large transformers.

- A **column-parallel** layer splits the output features: each GPU computes some columns of `Y`.
- A **row-parallel** layer splits the input features: each GPU computes a partial contribution, then the contributions are added.


---

## 🤔 Question: where to cut the MLP?

The important constraint is the operation between two layers:

- An element-wise operation such as ReLU or GeLU can run independently on each column shard.
- A nonlinearity cannot be distributed across partial sums that have not yet been added.

**Question for the next slides:** an MLP has two matrices, $W_1$ then $W_2$, with GeLU between them. Which one should we cut by columns and which by rows, so that the GPUs talk **only once**?

---

## 🖼️ Split every layer

![h:470](img/w12-tensor-parallel.svg)


---
## Follow the tensor shapes

For two GPUs, let the input have shape `tokens × d`, and let the MLP hidden width be `h`.

```text
X:            tokens × d
W1:           d × h          split by columns -> each GPU gets d × h/2
GeLU output:  tokens × h/2   stays local
W2:           h × d          split by rows    -> each GPU gets h/2 × d
Y_partial:    tokens × d     full output shape, but only a partial sum
all-reduce:   Y = Y_partial(GPU 0) + Y_partial(GPU 1)
```

Each GPU stores half of `W1` and half of `W2`. Both GPUs return the full output after the all-reduce.

**Check:** Why is `Y_partial` not already the correct output? Because each GPU has seen only half of the hidden features.

---

## 🧮 Why columns first, then rows

MLP: $Y = \text{GeLU}(XW_1)\,W_2$. Split $W_1 = [\,A_1 \mid A_2\,]$ by **columns** and $W_2$ by **rows** into $B_1$ (top half) and $B_2$ (bottom half):

$$Y = \text{GeLU}(XA_1)\,B_1 \;+\; \text{GeLU}(XA_2)\,B_2$$

- GPU 0 computes the first term, GPU 1 the second: **no talking** in the middle
- GeLU works element by element, so each GPU applies it to **its own** columns
- One **all-reduce** adds the two terms
- ❌ Split $W_1$ by rows instead: you need the **sum before** the GeLU, because GeLU(a + b) is **not** GeLU(a) + GeLU(b): an extra all-reduce
- The code on the next slide uses ReLU instead: same reasoning

> PyTorch TP tutorial: shard w1 "in the colwise fashion" and w2 "in the rowwise fashion" "so that there is only one `allreduce` communication".


---

## 🛠️ By hand, on 2 CPU processes

```python
k = hidden // world_size
W1_mine = W1[:, rank * k:(rank + 1) * k]        # column shard
W2_mine = W2[rank * k:(rank + 1) * k, :]        # row shard

h_mine    = torch.relu(x @ W1_mine)             # tokens x k   (no communication)
y_partial = h_mine @ W2_mine                    # tokens x d   (a partial sum)
dist.all_reduce(y_partial)                      # the ONE all-reduce of the MLP
```

```text
2 ranks, d = 256, hidden = 1024, 8 tokens
weights per rank: 262,144 of 524,288 (1/2)
max |y_tensor_parallel - y_single| = 7.7e-07
```

> Full file: `week12/03_tensor_parallel.py`


---

## 🧰 The PyTorch API

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import (ColwiseParallel, RowwiseParallel,
                                               parallelize_module)

tp_mesh = init_device_mesh("cuda", (8,))                # 8 GPUs of one machine
parallelize_module(
    module=transformer_block,
    device_mesh=tp_mesh,
    parallelize_plan={"feed_forward.w1": ColwiseParallel(),
                      "feed_forward.w2": RowwiseParallel(),
                      "feed_forward.w3": ColwiseParallel()})
```

- "In practice, we usually apply Tensor Parallel within each host, and apply Fully Sharded Data Parallel across the hosts."
- It should run "within a fast communication channel, such as NVLink"

> Abridged from the official PyTorch *Tensor Parallel* tutorial.


---

## 📌 Summary: tensor parallelism

```text
         W1 split by COLUMNS          W2 split by ROWS
GPU 0    x ─► x·A1 ─► GELU ─────────► ·B1 ─┐
                                           ├─► all-reduce (sum) ─► y on both GPUs
GPU 1    x ─► x·A2 ─► GELU ─────────► ·B2 ─┘
         no communication until here       ONE all-reduce per MLP in the forward pass
```

- Each GPU stores **half of every weight matrix** and does half of its FLOPs
- One all-reduce per MLP in the forward pass, one more in the backward pass: needs **NVLink**, so keep it inside one machine

```python
parallelize_module(block, tp_mesh, {"feed_forward.w1": ColwiseParallel(),
                                    "feed_forward.w2": RowwiseParallel()})
```


---

## 🧱 Putting it together: 3D parallelism

Example: 64 GPUs = 8 machines × 8 GPUs

```text
 tensor parallel   8   inside a machine (NVLink)       splits every layer
 pipeline          2   across machines                 splits the layer stack
 data / ZeRO       4   across the rest                 splits the batch and the bill
                  8 × 2 × 4 = 64 GPUs
```

---

| Your situation | Start with |
|---|---|
| model fits on one GPU | DDP |
| model state does not fit | FSDP / ZeRO-3 |
| one layer's weights or computation do not fit | + tensor parallel inside a machine |
| still too big, many machines | + pipeline across machines |

> 🧭 Our summary of the guides, not a rule from one page.


---

<!-- _class: lead -->

# 🔢 Smaller numbers: mixed precision


---
## A different solution: reduce bytes instead of adding GPUs

So far, every technique changed **where data or computation lives**.

Mixed precision and quantisation change **how many bits represent each value**:

```text
FP32  32 bits  ->  FP16/BF16  16 bits  ->  FP8/INT8  8 bits
```

This can reduce memory traffic and memory use, and supported hardware can perform lower-precision arithmetic faster.

---

But a smaller format is not automatically better:

- too few exponent bits can cause overflow or underflow;
- too few mantissa bits can erase small updates;
- integer quantisation needs a mapping between floats and integers;
- speed improves only if the hardware and software provide an efficient kernel.

We will therefore study both the representation and the training or inference algorithm around it.

---

## 🧠 Primer: how a computer stores 6.02 × 10²³

```text
   6.02    ×  10^23
   ────       ──
 mantissa    exponent
 (digits =   (size =
 precision)   range)
```

A float stores **sign · mantissa · exponent** in binary.

- More **exponent** bits: bigger and smaller numbers (range)
- More **mantissa** bits: more digits (precision)
- 🎯 Training needs **both**: range for very small or large gradients, and precision for tiny weight updates
- Inference has no gradient updates and can often tolerate more rounding


---

## 🖼️ The formats

![h:420](img/w12-float-formats.svg)

> fp16 and bf16 both use 16 bits: fp16 spends them on **digits**, bf16 on **range** (same exponent as fp32).


---

## 📏 What each format can hold

From `torch.finfo` (`05_float_formats.py`):

| Format | Bits (sign · exp · mantissa) | Largest | Step at 1.0 |
|---|---|---:|---:|
| fp32 | 1 · 8 · 23 | 3.4e38 | 1.2e-7 |
| fp16 | 1 · 5 · 10 | **65 504** | 9.8e-4 |
| bf16 | 1 · 8 · 7 | 3.4e38 | **7.8e-3** |
| fp8 E4M3 | 1 · 4 · 3 | 448 | 0.125 |
| fp8 E5M2 | 1 · 5 · 2 | 57 344 | 0.25 |

- ⚠️ fp16: **small range** · bf16: **few digits**


---

## 💥 Three ways to go wrong (`05_float_formats.py`)

| Problem | Example | fp16 | bf16 |
|---|---|---|---|
| **overflow** (too big) | 70 000 | `inf` ❌ | 70 144 ✅ |
| **underflow** (too small) | 1e-8, a small gradient | `0` ❌ | 1.0e-8 ✅ |
| **rounding** (too few digits) | 1 + 0.0004 | 1 ❌ | 1 ❌ |
| | 257 | 257 ✅ | 256 ❌ |

- 🧊 Rounding is why **AMP** (PyTorch's Automatic Mixed Precision) keeps **fp32 master weights**: a tiny update `w + lr * g` rounds back to `w` in 16 bits. Underflow needs its own fix: next slide


---

## 🤔 Question: a gradient too small for fp16

A gradient is **1e-8**. The smallest positive fp16 number is about **6e-8**, so the cast gives **0**, and that weight stops learning.

**Question:** we want to stay in fp16 for speed. How can we keep this gradient without changing the format? Hint: every gradient is computed from the loss.


---

## 🖼️ Loss scaling: shift the gradients into range

![h:380](img/w12-loss-scaling.svg)

> **Answer:** multiply the loss by a **scale factor** (`scale`), so every gradient is `scale` times bigger; divide by `scale` before the update. Illustrative gradient sizes; orange = fp16 subnormals (few bits left).


---
## Loss scaling, step by step

Suppose a tiny gradient is `g = 1e-8`, and our FP16 representation would round it to zero.

1. Choose a scale, for example `scale = 1024`.
2. Compute the scaled loss: `scale × loss`.
3. Backpropagation produces `scale × g = 1.024e-5`, which is easier to represent.
4. Before the optimiser update, divide the gradient by `scale` to recover the correct size.
5. If gradients contain `inf` or `NaN`, skip the update and reduce `scale`.

The scale does **not** make the true gradient larger; it temporarily moves computation into a representable range.

`GradScaler` automates steps 2, 4, and 5. The optimiser still receives gradients in the original scale.

---

## 🧯 Loss scaling with numbers

100 000 gradient sizes spread from $10^{-10}$ to $10^{-1}$ (`05_float_formats.py`):

| | became 0 in fp16 | overflowed |
|---|---:|---:|
| cast directly | **27.4%** | 0% |
| scaled by $2^{16}$ = 65 536, then cast | **0.0%** | 0.0% |

`GradScaler` picks `scale` for you, **dynamically** (defaults in PyTorch 2.15):

- starts at `scale` = 65 536
- `inf`/`NaN` in the gradients: **skip** the step, halve `scale`
- 2000 good steps in a row: double `scale`

> AMP recipe: "Gradient scaling helps prevent gradients with small magnitudes from flushing to zero ("underflowing")".


---
## Two terms that are easy to confuse

**Data type (`dtype`)** describes how one tensor is stored: `torch.float32`, `torch.float16`, `torch.bfloat16`, and so on.

**Autocast** is a context manager that chooses lower-precision inputs for eligible operations while keeping numerically sensitive operations in higher precision.

```text
model parameters: usually remain FP32
       |
       v
autocast region: Linear may receive an FP16/BF16 cast copy
       |
       v
loss / sensitive reductions: often remain FP32
```

“Mixed precision” therefore  means using different precisions deliberately in different parts of the computation.


---

## 🎚️ `autocast`: a dtype per operation

"CUDA ops run in a `dtype` chosen by `autocast` to improve performance while maintaining accuracy" (AMP recipe)

| Runs in fp16 / bf16 | Stays in fp32 |
|---|---|
| matmul, `linear`, convolutions | `softmax`, `log_softmax`, `exp`, `log`, `sum` |
| (fast on Tensor Cores) | `layer_norm`, losses such as `mse_loss` |

- Parameters stay **fp32**; autocast casts copies on the fly
- "Backward ops run in the same `dtype` `autocast` chose for corresponding forward ops"
- Our CNN (`06_amp_train.py`): params **float32**, output **bfloat16**, loss **float32**

> Typical entries of the CUDA op lists in the *Automatic Mixed Precision package* docs (not checked on a GPU here; the CPU lists differ a little).


---

## 🛠️ The official recipe

```python
use_amp = True
net = make_model(in_size, out_size, num_layers)
opt = torch.optim.SGD(net.parameters(), lr=0.001)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

for epoch in range(epochs):
    for input, target in zip(data, targets):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            output = net(input)
            loss = loss_fn(output, target)
        scaler.scale(loss).backward()     # backward on loss × scale
        scaler.step(opt)                  # unscale; skip if inf/NaN
        scaler.update()                   # adjust scale
        opt.zero_grad()
```

- 🔀 `enabled=False` turns both off: one script, two modes

> From the official *Automatic Mixed Precision* recipe.


---

## 🟰 bf16: no scaler needed

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = loss_fn(model(x), y)
loss.backward()                           # no GradScaler: bf16 has fp32's range
optimizer.step()
```

- Check with `torch.cuda.is_bf16_supported()`
- Recipe tip: matrix dimensions that are multiples of 8 often map better to Tensor Core kernels
- The recipe reports significant speed-ups on Tensor Core GPUs, but the result is workload- and hardware-dependent


---

## 🖥️ Which 16-bit format on which hardware?

| Hardware | fp16 Tensor Cores | bf16 | Use |
|---|---|---|---|
| T4 (Colab) | ✅ | no native BF16 Tensor Cores | **fp16 + GradScaler** |
| A100, H100 | ✅ | ✅ | **bf16** |
| Intel Xeon with AMX (our CPU) | – | ✅ | bf16 |

**AMX** (Advanced Matrix Extensions) is Intel's on-chip matrix unit in recent Xeon CPUs; it computes in bf16 and int8, which is why our CPU shows speed-ups in the lab.


---

## 📊 Lab result: fp32 vs bf16 vs fp16

Small CNN, batch 64, 200 steps, 4 CPU threads with AMX (`06_amp_train.py`):

| Mode | ms per step | activation memory | test accuracy |
|---|---:|---:|---:|
| fp32 | 138 | 172 MB | 99.8% |
| bf16 autocast | **67** (2.0×) | **92 MB** (1.9×) | 99.8% |
| fp16 autocast + GradScaler | **65** (2.1×) | **92 MB** | 100.0% |

- "Activation memory" = bytes autograd saves for backward (counted with `saved_tensors_hooks`)
- GradScaler ended at 16 384 = $2^{16}/4$: **two steps** saw `inf` and were skipped
- 🧪 On a T4 run `--modes fp32 fp16`; the script also prints `torch.cuda.max_memory_allocated`


---

## 📉 The loss curves overlap

![h:380](img/w12-amp-loss.svg)

> ✅ Same curve, same accuracy, less time. 100.0% vs 99.8% is run-to-run noise, not a gain: try your own seed. Data: synthetic 3×32×32 images, 10 classes.


---

## 🔁 The same switch everywhere

| Tool | Mixed precision |
|---|---|
| PyTorch | `torch.autocast` + `GradScaler` |
| FSDP2 (Week 11) | `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)` |
| DeepSpeed | `"fp16": {"enabled": true}` or `"bf16": {"enabled": true}` in the config |
| 🤗 Accelerate | `Accelerator(mixed_precision="bf16")` |

- 🧾 Back to the ZeRO bill: the **2 + 2** bytes are the 16-bit copies; the **12** fp32 bytes are what keeps training stable


---

## 📌 Summary: mixed precision

```text
fp32 master weights
  │  copy to 16 bits
  ▼
forward + backward in fp16 / bf16 (Tensor Cores); fp16 uses loss × scale
  │
  ▼
16-bit gradients ─► unscale (÷ scale) ─► fp32 optimizer step ─► new fp32 master weights
```

| | fp16 | bf16 |
|---|---|---|
| range | small: tiny gradients become 0 | same as fp32 |
| `GradScaler` | **needed** | not needed |
| on a T4 (Colab) | ✅ Tensor Cores | ❌ (A100, H100, ...) |

```python
with torch.autocast("cuda", dtype=torch.float16):      # a dtype per operation
    loss = loss_fn(model(x), y)
scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
```


---

<!-- _class: lead -->

# ⚡ FP8: 8-bit training


---

## ⚡ FP8 on Hopper (H100) and Blackwell (B200) GPUs

- "H100 GPU introduced support for a new datatype, FP8"
- **E4M3**: "values up to +/-448" · **E5M2**: "values up to +/-57344"
- "forward activations and weights require more precision, so E4M3 datatype is best used during forward pass"; gradients use E5M2
- Too little range for one global scale: "each tensor has a single FP32 scaling factor"
- **Delayed scaling** picks the factor from a **history of recent maxima** (amax history)
- "Blackwell added support for NVFP4 and MXFP8 datatypes" (MXFP8: one scale per small block)

> Quotes from NVIDIA's *Transformer Engine FP8 primer*.


---

## 🛠️ Transformer Engine (NVIDIA's FP8 layers) in code

```python
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling, Format

my_linear = te.Linear(768, 768, bias=True)             # instead of nn.Linear
fp8_format = Format.HYBRID                             # E4M3 forward, E5M2 backward
fp8_recipe = DelayedScaling(fp8_format=fp8_format, amax_history_len=16,
                            amax_compute_algo="max")

with te.autocast(enabled=True, recipe=fp8_recipe):     # like torch.autocast
    out_fp8 = my_linear(inp)
```

- 🔁 Same pattern as AMP: swap the layer, wrap the forward in an autocast
- ⚠️ Needs FP8 hardware (Hopper or newer); a T4 cannot run it, so we only read this example

> From the official Transformer Engine FP8 primer (older releases call it `te.fp8_autocast`).


---

<!-- _class: lead -->

# 🗜️ INT8 quantization


---
## 💾 Why: bytes per parameter at inference

At inference the bill is just the **weights** (plus the KV cache, next week):

| Format | Bytes per parameter | 7 B model | Fits a 15 GB T4? |
|---|---:|---:|---|
| fp32 | 4 | 28 GB | ❌ |
| fp16 / bf16 | 2 | 14 GB | ⚠️ barely, no room left |
| **int8** | 1 | 7 GB | ✅ |
| int4 | 0.5 | 3.5 GB | ✅ |

- 🚚 Text generation is **memory-bound** (Week 9): fewer bytes = faster tokens
- 🎓 Project 2, Track B (inference): measure exactly this

**Question:** how can a weight take **1 byte**, and what do we lose?


---

## Quantisation: approximate a float with an integer

**Answer:** **quantisation** maps a continuous-looking range of floating-point values to a finite set of integer levels.

Two pieces of metadata make the mapping useful:

- **scale:** the floating-point distance between adjacent integer levels;
- **zero point:** the integer that represents floating-point zero.

```text
float x  -- quantise --> integer q  -- dequantise --> approximate float x_hat
```

We store or compute with `q`, but `x_hat` is generally not exactly `x`. The central question is therefore not only “How much memory did we save?” but also “How much accuracy did we lose?”

Next: a symmetric mapping for weights, an asymmetric one for activations.

---

## 🖼️ Map floats to a small set of integers

![h:400](img/w12-quantization.svg)

$$q = \text{round}(x / \text{scale}) + \text{zero\_point} \qquad \hat x = (q - \text{zero\_point}) \cdot \text{scale}$$


---

## 🧮 Worked example: symmetric (weights), `07_quantize_int8.py`

**Symmetric** (weights, centred on 0): zero point 0, $\text{scale} = \max|x| / 127$

```text
x       = [-1.0, 0.0, 0.5, 2.54]
scale   = 2.54 / 127 = 0.0200
q       = round(x / scale) = [-50, 0, 25, 127]     (1 byte each)
x_hat   = q * scale        = [-1.0, 0.0, 0.5, 2.54]
```

- ✅ Rounding error is at most scale / 2 **when the value is inside the represented range**; values outside it are clipped
- ⚠️ One huge value makes the scale big for **everyone** when all values share one scale


---

## 🧮 Worked example: asymmetric (activations)

Activations are often one-sided (ReLU ≥ 0) or skewed (GELU ≥ −0.17). Map $[x_{min}, x_{max}]$ onto **uint8**, the 256 values 0..255:

$$\text{scale} = \frac{x_{max} - x_{min}}{255} \qquad \text{zero\_point} = \text{round}\left(\frac{-x_{min}}{\text{scale}}\right)$$

```text
ReLU outputs [0, 0.7, 3, 6]      scale = 6/255    = 0.0235   zero_point = 0   q = [0, 30, 128, 255]
GELU outputs [-0.17, 0, 1, 6]    scale = 6.17/255 = 0.0242   zero_point = 7   q = [0, 7, 48, 255]
```

- ReLU: the minimum is 0, so the zero point happens to be 0; the gain is using **all 256 levels** for non-negative values
- GELU: the integer **7** stands for the float 0.0, exactly

> From `07_quantize_int8.py`.


---

## 🎯 Outliers: one scale per channel

Weight matrix 256 × 256, one row 50× larger than the rest:

| Scales | Error on the normal rows | Normal weights rounded to 0 |
|---|---:|---:|
| **per-tensor** (1 scale) | 5.7e-3 | **43%** ❌ |
| **per-channel** (256 scales, one per output row) | 1.2e-4 | ~0% ✅ |

- 📈 Per-channel: **48× smaller error**, using 256 scale values instead of one shared scale
- LLMs have outlier **activations** too: the reason for smarter schemes such as per-group scales, SmoothQuant (activations), GPTQ and AWQ (weights)


---

## 🧭 What to quantize, and when

| Mode | Weights | Activations | Scales from | Extra work |
|---|---|---|---|---|
| **weight-only** | int8 | float | the weights | none |
| **dynamic** (W8A8) | int8 | int8, at run time | the current activation tensor | none |
| **static** | int8 | int8 | calibration data | run representative samples first |
| **QAT** | int8 | int8 | learned | fine-tune with fake quantization |

- Post-training (first three): no retraining, minutes of work
- **Calibration** means observing representative inputs to choose activation ranges
- QAT = quantisation-aware training: use it when post-training quantisation loses too much accuracy


---

## 🛠️ torchao: PyTorch's quantization library

```python
from torchao.quantization import (quantize_, Int8WeightOnlyConfig,
                                  Int8DynamicActivationInt8WeightConfig)

model.eval()
quantize_(model, Int8WeightOnlyConfig())                    # every nn.Linear, in place
# or
quantize_(model, Int8DynamicActivationInt8WeightConfig())   # W8A8
model = torch.compile(model)                                # fuse the int8 kernels
```

- Layer weights become `Int8Tensor` objects; the model code does not change
- ⚠️ `torch.ao.quantization` is **deprecated**: PyTorch 2.15 warns "please migrate to use torchao eager mode quantize_ API"

> `quantize_` docstring (torchao 0.18): "Convert the weight of linear modules in the model with `config`".


---

## 📊 Demo: a trained MLP on CPU

MLP 256 → 1024 → 1024 → 1024 → 10 on a synthetic 10-class task (noisy clusters), `07_quantize_int8.py --compile`:

| Model | Size (MiB) | Accuracy | ms @ batch 1 | ms @ batch 256 |
|---|---:|---:|---:|---:|
| fp32 | 9.05 | 78.90% | 0.21 | 3.5 |
| int8 weight-only (eager) | **2.29** | 78.90% | 0.46 | 4.4 |
| W8A8 + `torch.compile` | **2.29** | 78.82% | 0.18 | **0.75** |

- 🗜️ **Always 4× smaller**, accuracy almost unchanged
- ⚡ **Faster only with the right kernel**: W8A8 + compile 4.7× faster at batch 256

> 📏 One run, 4 CPU threads with AMX int8: re-run and use your own numbers.


---

## 📌 Summary: 8-bit numbers

```text
weights            [-1.0,  0.0,  0.5,  2.54]       scale = max|w| / 127 = 0.02
q = round(w/scale) [ -50,    0,   25,   127]       1 byte each instead of 4
w ≈ q × scale      [-1.0,  0.0,  0.5,  2.54]       error at most scale / 2
```

| | FP8 | INT8 |
|---|---|---|
| mainly for | **training** | **inference** |
| hardware | H100, B200 (not the T4) | most GPUs and CPUs |
| in PyTorch | Transformer Engine | torchao `quantize_` |

- 🎯 One **scale per channel** keeps an outlier row from ruining the rest
- ⚡ 4× smaller always; **faster** only with a fused int8 kernel (`torch.compile`)


---
## Choose a technique from the bottleneck

| Observation | First technique to investigate |
|---|---|
| Model fits on one GPU; need more throughput | DDP |
| Optimiser states or gradients dominate memory | ZeRO-1 or ZeRO-2 |
| Full model states do not fit per GPU | ZeRO-3 / FSDP |
| One complete layer still does not fit | Tensor parallelism |
| Different groups of layers can run on different GPUs | Pipeline parallelism |
| GPU supports FP16/BF16 and training is stable | Mixed precision |
| Supported new GPU; FP8 recipe available | FP8 experiment |
| Inference model size or memory bandwidth dominates | INT8 / weight quantisation |

These are starting points, not universal rules. Always check **accuracy, memory, communication, and measured time** together.

---

<!-- _class: lead -->

# 🌍 Not only PyTorch


---

## 🔁 Keras mixed precision

```python
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy("mixed_float16")     # or "mixed_bfloat16"

inputs = keras.Input(shape=(784,))
x = layers.Dense(4096, activation="relu")(inputs)       # computes in float16
x = layers.Dense(10)(x)
outputs = layers.Activation("softmax", dtype="float32")(x)   # keep the output fp32
```

- "loss scaling is done for you" in `Model.fit`; custom loops wrap the optimizer in `LossScaleOptimizer`
- "When using `mixed_bfloat16` policy, there is no need to do loss scaling"
- The guide reports "more than 3 times on modern GPUs, 60% on TPUs and more than 2 times on latest Intel CPUs"

> Official TensorFlow *Mixed precision* guide (model lines abridged).


---

<!-- _class: lead -->

# 🧪 Lab


---
## Quick check before the lab

Answer without looking at the formulas:

1. Why does ZeRO-3 still need an all-gather?
2. Why does a pipeline need more than one micro-batch?
3. Why can GeLU run separately after a column split but not before partial row sums are combined?
4. Why can BF16 often train without loss scaling even though it has fewer mantissa bits than FP16?
5. Why can an INT8 model be four times smaller but not four times faster?

If any answer is unclear, revisit the corresponding diagram before running the scripts. The lab is intended to test these ideas, not only to produce numbers.

---

> "Scripts in `week12/`: all run on CPU; `06` also runs on a GPU."

## 🧪 Lab: split it, then shrink it

| Task | File |
|---|---|
| Pipeline bubble; a real 2-stage pipeline | `01_pipeline_schedule.py`, `02_pipeline_gloo.py` |
| Megatron MLP by hand | `03_tensor_parallel.py` |
| ZeRO memory; read a DeepSpeed config | `04_zero_memory.py`, `08_read_ds_config.py` |
| ZeRO-3 trace in Perfetto | `09_zero3_trace.py` |
| Overflow, underflow, loss scaling | `05_float_formats.py` |
| **CNN: fp32 vs bf16 / fp16** | `06_amp_train.py` |
| INT8 by hand and with torchao | `07_quantize_int8.py` |

**Predict first:** how much faster will mixed precision be on a T4? On your laptop?


---

## 🧾 Answer sheet

- `06_amp_train.py --plot loss.png` on Colab (T4, `--modes fp32 fp16`) and on your laptop: **ms per step, peak/activation memory, accuracy**, and the loss plot
- Complete this sentence:

> *"On ______, fp16/bf16 was ______× faster and used ______× less memory; the loss curves ______."*

- `01_pipeline_schedule.py --stages 8`: the smallest M with a bubble under 10% for S = 8
- `08_read_ds_config.py --params 7e9 --gpus 8`: which ZeRO stage fits a 40 GB GPU **and leaves at least 8 GB for activations**?
- Report Python, PyTorch and GPU / CPU model


---

## 🧭 The whole lecture on one slide

```text
Training does not fit, or is too slow. What is too big?

  the model states (16 B/param) ──► ZeRO-1/2/3, FSDP, offload        (DeepSpeed)
  the stack of layers            ──► pipeline: S stages, M micro-batches
  one layer                      ──► tensor parallel, inside one machine
  the bytes per number           ──► bf16 / fp16 (AMP) ─► FP8 ─► INT8

Combine the splits: tensor × pipeline × data = 3D parallelism
```

**The running example (P = 1 B, N = 4 GPUs):**

- Training: DDP **16 GB** per GPU → ZeRO-3 **4 GB** → ZeRO-3 + offload **1 GB**
- Inference weights: fp32 4 GB → fp16 **2 GB** → INT8 **1 GB**


---

## ✅ Takeaways

- 🧩 **Three splits:** data (batch), pipeline (layers), tensor (inside each layer)
- 💾 **ZeRO** shards optimizer states → gradients → parameters; ZeRO-3 = FSDP
- 🛠️ **DeepSpeed**: one config file; `initialize`, `backward`, `step`
- 🚰 Pipeline bubble $\frac{S-1}{M+S-1}$ (S stages, M micro-batches); tensor parallel needs **NVLink**
- 🔢 **AMP**: fp16/bf16 compute, fp32 master weights; fp16 needs a **GradScaler**, bf16 does not
- 🗜️ **INT8**: 4× smaller; per-channel scales beat outliers; speed needs fused kernels


---

## 🔭 Forward map and before next week

| Today | Returns in |
|---|---|
| bytes per parameter, INT8 | Week 13: memory-bound decoding, KV cache |
| `torch.compile` made int8 fast | Week 13: what the compiler does |
| AMP lab, quantization | Project 2, tracks A (training) and B (inference) |

**Before next week**
- ✍️ Finish the lab answer sheet
- 📖 Read the official *Automatic Mixed Precision* recipe
- 🤔 A chatbot answers one user at a time and the GPU is 90% idle. Why? (Hint: Week 9's roofline.)


---
## Compact glossary

| Term | Meaning in this lecture |
|---|---|
| Activation | Intermediate output produced by a layer |
| All-gather | Every participant receives all shards |
| Reduce-scatter | Values are summed, then each participant receives one shard |
| Rank | One process in a distributed job |
| Model states | Parameters, gradients, and optimiser states |
| Stage | Layers assigned to one pipeline participant |
| Micro-batch | One small piece of a mini-batch |

---
## Compact glossary (continued)

| Term | Meaning in this lecture |
|---|---|
| Tensor parallelism | Splitting operations inside a layer |
| Master weights | Higher-precision weights used for stable updates |
| Calibration | Representative inference runs used to choose quantisation ranges |
| Kernel | A concrete routine that executes an operation on hardware |
| NVLink / PCIe | Interconnects used for GPU–GPU / host–device communication |

---

## 📚 References

- ZeRO paper: Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) (2020)
- DeepSpeed: [Getting Started](https://www.deepspeed.ai/getting-started/) · [ZeRO tutorial](https://www.deepspeed.ai/tutorials/zero/) · [config reference](https://www.deepspeed.ai/docs/config-json/)
- GPipe: Huang et al., [arXiv 1811.06965](https://arxiv.org/abs/1811.06965) · Megatron-LM: Shoeybi et al., [arXiv 1909.08053](https://arxiv.org/abs/1909.08053)
- PyTorch: [Tensor Parallel tutorial](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html) · [pipelining](https://docs.pytorch.org/docs/stable/distributed.pipelining.html) · [AMP recipe](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html) · [AMP docs](https://docs.pytorch.org/docs/stable/amp.html)
- NVIDIA [Transformer Engine FP8 primer](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html) · TensorFlow [mixed precision guide](https://www.tensorflow.org/guide/mixed_precision)
- Gholami et al., [A Survey of Quantization Methods for Efficient Neural Network Inference](https://arxiv.org/abs/2103.13630) (2021) · [torchao](https://github.com/pytorch/ao)

Figures `img/w12-*.svg` are drawn by `week12/make_figures.py` and `06_amp_train.py`; see `img/CREDITS.md`.


---

<!-- _class: lead -->
<!-- _paginate: false -->

# Thank You

### Next week: fast inference (torch.compile, ONNX Runtime, KV cache, vLLM)

*YZM 513 – İstanbul Medeniyet Üniversitesi – Fall 2026*
