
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
- 💍 Ring all-reduce: about $2S$ bytes per GPU, almost independent of N
- 🧾 The bill: **16 bytes per parameter**; DDP keeps all of it on every GPU, FSDP keeps 1/N


---
## A running example

Imagine a model with **P = 1 billion parameters** and **N = 4 GPUs**.

Using the mixed-precision ZeRO accounting from this lecture:

```text
16-bit parameter copy                 2 bytes per parameter
16-bit gradient                       2 bytes per parameter
FP32 master weight + two Adam states 12 bytes per parameter
                                     
--------------------
Total persistent model states         16 bytes per parameter
```

A replicated DDP-style copy therefore needs about **16 GB per GPU** for model states alone. ZeRO asks a simple question: **why should every GPU store all 16 GB when they could share the storage?**

Activations are extra, so fitting model states does not guarantee that training will fit.

---
## First: what occupies GPU memory during training?

For a model with **P parameters**, keep four categories separate:

| Category | Plain-language meaning | Needed at inference? |
|---|---|---|
| **Parameters** | The learned weights and biases | Yes |
| **Gradients** | The update direction computed by backpropagation | No |
| **Optimiser states** | Adam's momentum and variance values | No |
| **Activations** | Intermediate layer outputs saved for backward | Only current forward values |

Temporary workspace, CUDA context, and communication buffers add more memory.

**Key distinction:** ZeRO mainly shards the first three persistent **model states**. Pipeline and tensor parallelism also divide computation and can reduce activation memory per GPU.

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
| **Data** (DDP, ZeRO, FSDP) | all layers (or 1/N shards) | gradients (+ params for ZeRO-3) | during backward / layer computation |
| **Pipeline** | a few whole layers | activations to the **next** GPU | per micro-batch |
| **Tensor** | a slice of **every** layer | activations, **all-reduce** | **every layer**, forward and backward |

- 🐢 Tensor parallelism talks the most: it usually needs a fast GPU-to-GPU link such as **NVLink** inside one machine
- **NVLink** connects GPUs directly; **PCIe** usually connects a GPU to the CPU and is slower
- These are typical design choices, not laws: actual performance depends on the model and hardware
- 🚚 Pipeline only talks to its neighbour: fine **across machines**
- 🧮 Data parallelism goes on top of both


---

<!-- _class: lead -->

# 💾 ZeRO: data parallel without the copies


---
## ZeRO: the name and the purpose

**ZeRO** means **Zero Redundancy Optimizer**. DeepSpeed is the library that implements it in this lecture.

Ordinary data parallelism gives every GPU a complete copy of the parameters, gradients, and optimiser states. ZeRO removes that redundancy in three steps:

```text
Stage 1   share optimiser states
Stage 2   share optimiser states + gradients
Stage 3   share optimiser states + gradients + parameters
```

At each stage, every GPU still processes its own batch of data. ZeRO therefore remains a form of **data parallelism**: it changes where model states live, not which data each GPU sees.

When computation needs a complete parameter tensor, ZeRO-3 temporarily gathers it. Sharding is not the same as never reconstructing a layer.

---

## 🧾 The bill, in mixed precision

Let **P** be the number of parameters and **N** the number of GPUs. In the standard mixed-precision ZeRO example, the model states take **16 bytes per parameter**, split as follows:

| Part | Bytes per parameter |
|---|---:|
| fp16 parameters (used in forward and backward) | 2 |
| fp16 gradients | 2 |
| fp32 master weights + Adam momentum + variance | 4 + 4 + 4 = **12** |
| **total** | **16** |

- 🤯 The **optimizer states are 3/4 of the bill**: shard them first
- The paper writes the fp32 portion as $K$; its value depends on the optimizer
- This table counts **persistent model states**, not temporary activations, communication buffers, or memory fragmentation


---

## 🖼️ ZeRO stages: what each GPU keeps (N = 4)

![h:480](img/w12-zero-stages.svg)


---
## Read the ZeRO stages with N = 4

Suppose one parameter contributes 16 bytes of model state in total. Per GPU, before temporary gathers:

| Stage | Optimiser states | Gradients | Parameters | Approximate total |
|---|---|---|---|---:|
| 0 / DDP | full | full | full | 16 bytes |
| 1 | 1/4 | full | full | 7 bytes |
| 2 | 1/4 | 1/4 | full | 4 bytes |
| 3 | 1/4 | 1/4 | 1/4 | 4 bytes |

For the mixed-precision breakdown used here, Stage 1 is `4P + 12P/N`, Stage 2 is `2P + 14P/N`, and Stage 3 is `16P/N`.

**Check:** Stage 2 and Stage 3 can have similar *persistent* memory when N is small. Their difference becomes important as N grows, and Stage 3 also changes when parameters are gathered.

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

| Without ZeRO | With ZeRO (DeepSpeed tutorial) |
|---|---|
| 1.5 B GPT-2 on eight V100s runs out of memory | stage 1 trains it |
| | stage 2: 10 B parameters on 32 V100s |

> Quotes from the official DeepSpeed ZeRO tutorial.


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

## 📄 A DeepSpeed config: `week12/ds_config.json`

The JSON config is a contract: it tells DeepSpeed the batch geometry, numeric format, ZeRO stage, and optional CPU offload.


```text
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

`08_read_ds_config.py` (no DeepSpeed needed) explains each key, checks the rule, and estimates memory for 1.3 B parameters on 4 GPUs:

```text
  ZeRO stage 0:   20.8 GB
  ZeRO stage 1:    9.1 GB
  ZeRO stage 2:    7.2 GB
  ZeRO stage 3:    5.2 GB  <- this config
```

> Launcher lines from the official Getting Started page. Activations are not counted.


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

stage 0 -> activations -> stage 1 -> activations -> ... -> stage P-1
```

The receiving GPU does **not** need the original input; it needs the previous stage's activations. During backward, gradients travel in the opposite direction.

A **pipeline bubble** is idle time while a stage waits for earlier or later stages to finish work.

---

## 🖼️ Split by layers, then fill the pipe

![h:500](img/w12-pipeline.svg)


---

## 🫧 The bubble

Assume **P equally fast stages**, **M equally sized micro-batches**, and ignore communication for this idealised estimate. Each GPU is then idle for a fraction

$$\text{bubble} = \frac{P-1}{M+P-1}$$

For $P = 4$ (from `01_pipeline_schedule.py`):

| M (micro-batches) | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| idle fraction | 75% | 43% | 27% | 16% | 9% |

- ➕ More micro-batches = smaller bubble
- ➖ But each micro-batch is smaller (less efficient matmuls), and GPipe keeps **all M** micro-batches' activations until their backward
- GPipe paper: the bubble becomes small when $M \ge 4P$; it does not disappear completely


---

## 🔀 Schedules: GPipe and 1F1B

```text
GPipe (P = 4, M = 4): all forwards, then all backwards
GPU 0:  F0 F1 F2 F3 .  .  .  .  .  .  B3 B2 B1 B0
GPU 3:  .  .  .  F0 F1 F2 F3 B3 B2 B1 B0 .  .  .

1F1B: after warm-up, each GPU alternates one forward, one backward
GPU 3:  .  .  .  F0 B0 F1 B1 F2 B2 F3 B3 .  .  .
```

- **1F1B** means *one forward, one backward*. It has the same ideal bubble, but the standard schedule stores activations for about **P** micro-batches per GPU rather than all **M**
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

<!-- _class: lead -->

# ✂️ Tensor parallelism (Megatron-style)


---
## Tensor parallelism: divide one matrix operation

A neural-network layer often contains a matrix multiplication:

$$Y = XW$$

Instead of giving the whole matrix `W` to every GPU, tensor parallelism gives each GPU a slice.

- A **column-parallel** layer splits the output features: each GPU computes some columns of `Y`.
- A **row-parallel** layer splits the input features: each GPU computes a partial contribution, then the contributions are added.

The important constraint is the operation between two layers:

- An element-wise operation such as ReLU or GeLU can run independently on each column shard.
- A nonlinearity cannot be distributed across partial sums that have not yet been added.

That is why the next MLP uses a column split, then a row split, and only one all-reduce.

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

MLP: $Y = \text{GeLU}(XW_1)\,W_2$. Split $W_1 = [A_1 \; A_2]$ by **columns** and $W_2$ by **rows** into $B_1$ (top half) and $B_2$ (bottom half):

$$Y = \text{GeLU}(XA_1)\,B_1 \;+\; \text{GeLU}(XA_2)\,B_2$$

- GPU 0 computes the first term, GPU 1 the second: **no talking** in the middle
- GeLU works element by element, so each GPU applies it to **its own** columns
- One **all-reduce** adds the two terms
- ❌ Split $W_1$ by rows instead: you need the **sum before** the GeLU, because GeLU(a + b) is **not** GeLU(a) + GeLU(b): an extra all-reduce
- The code on the next slide uses ReLU to make the same point; the column-then-row reasoning is identical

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

## 💥 Three ways to go wrong

| Problem | Example (`05_float_formats.py`) | fp16 | bf16 |
|---|---|---|---|
| **overflow** (too big) | 70 000 | `inf` ❌ | 70 144 ✅ |
| **underflow** (too small) | 1e-8, a small gradient | `0` ❌ | 1.0e-8 ✅ |
| **rounding** (too few digits) | 1 + 0.0004 | 1 ❌ | 1 ❌ |
| | 257 | 257 ✅ | 256 ❌ |

- 🧊 Rounding is why AMP keeps **fp32 master weights**: `w + lr * g` with a tiny update would round back to `w` in 16 bits
- 🧯 Underflow is why fp16 needs **loss scaling**


---

## 🖼️ Loss scaling: shift the gradients into range

![h:400](img/w12-loss-scaling.svg)

> Illustrative gradient sizes; orange = fp16 subnormals (few bits left). Multiply the loss by $S$, so every gradient is $S$ times bigger; divide by $S$ before the update.


---
## Loss scaling, step by step

Suppose a tiny gradient is `g = 1e-8`, and our FP16 representation would round it to zero.

1. Choose a scale, for example `S = 1024`.
2. Compute the scaled loss: `S × loss`.
3. Backpropagation produces `S × g = 1.024e-5`, which is easier to represent.
4. Before the optimiser update, divide the gradient by `S` to recover the correct scale.
5. If gradients contain `inf` or `NaN`, skip the update and reduce `S`.

The scale does **not** make the true gradient larger; it temporarily moves computation into a representable range.

`GradScaler` automates steps 2, 4, and 5. The optimiser still receives gradients in the original scale.

---

## 🧯 Loss scaling with numbers

100 000 gradient sizes spread from $10^{-10}$ to $10^{-1}$ (`05_float_formats.py`):

| | became 0 in fp16 | overflowed |
|---|---:|---:|
| cast directly | **27.4%** | 0% |
| scaled by $2^{16}$ = 65 536, then cast | **0.0%** | 0.0% |

`GradScaler` picks $S$ for you, **dynamically** (defaults in PyTorch 2.15):

- starts at $S = 65\,536$
- `inf`/`NaN` in the gradients: **skip** the step, halve $S$
- 2000 good steps in a row: double $S$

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
        scaler.scale(loss).backward()     # backward on loss × S
        scaler.step(opt)                  # unscale; skip if inf/NaN
        scaler.update()                   # adjust S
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

| GPU | fp16 Tensor Cores | bf16 | Use |
|---|---|---|---|
| T4 (Colab) | ✅ | no native BF16 Tensor Cores | **fp16 + GradScaler** |
| A100, H100 | ✅ | ✅ | **bf16** |
| Intel Xeon with AMX (our CPU) | – | ✅ | bf16 |

- Check with `torch.cuda.is_bf16_supported()`
- Recipe tip: matrix dimensions that are multiples of 8 often map better to Tensor Core kernels
- The recipe reports significant speed-ups on Tensor Core GPUs, but the result is workload- and hardware-dependent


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

![h:430](img/w12-amp-loss.svg)

> ✅ The check that matters: same curve, same accuracy, less time. Run it with your own seed.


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

<!-- _class: lead -->

# ⚡ FP8: 8-bit training


---

## ⚡ FP8 on Hopper and Blackwell

- "H100 GPU introduced support for a new datatype, FP8"
- **E4M3**: "values up to +/-448" · **E5M2**: "values up to +/-57344"
- "forward activations and weights require more precision, so E4M3 datatype is best used during forward pass"; gradients use E5M2
- Too little range for one global scale: "each tensor has a single FP32 scaling factor"
- **Delayed scaling** picks the factor from a **history of recent maxima** (amax history)
- "Blackwell added support for NVFP4 and MXFP8 datatypes" (MXFP8: one scale per small block)

> Quotes from NVIDIA's *Transformer Engine FP8 primer*.


---

## 🛠️ Transformer Engine in code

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
- ⚠️ FP8 acceleration requires supported hardware and software (for example, Hopper-class GPUs); a T4 will not provide it. We read this example rather than run it

> From the official Transformer Engine FP8 primer (older releases call it `te.fp8_autocast`).


---

<!-- _class: lead -->

# 🗜️ INT8 quantization


---
## Quantisation: approximate a float with an integer

**Quantisation** maps a continuous-looking range of floating-point values to a finite set of integer levels.

Two pieces of metadata make the mapping useful:

- **scale:** the floating-point distance between adjacent integer levels;
- **zero point:** the integer that represents floating-point zero.

```text
float x  -- quantise --> integer q  -- dequantise --> approximate float x_hat
```

We store or compute with `q`, but `x_hat` is generally not exactly `x`. The central question is therefore not only “How much memory did we save?” but also “How much accuracy did we lose?”

In the next example, weights use a symmetric signed mapping and ReLU activations use an asymmetric unsigned mapping.

---

## 💾 Why: bytes per parameter at inference

No gradients or Adam at inference: the bill is just the **weights** (plus the KV cache, next week).

| Format | Bytes per parameter | 7 B model | Fits a 15 GB T4? |
|---|---:|---:|---|
| fp32 | 4 | 28 GB | ❌ |
| fp16 / bf16 | 2 | 14 GB | ⚠️ barely, no room left |
| **int8** | 1 | 7 GB | ✅ |
| int4 | 0.5 | 3.5 GB | ✅ |

- 🚚 Generating text is **memory-bound** (Week 9): fewer bytes read = faster tokens
- 🎓 Project 2, Track B (inference): measure exactly this


---

## 🖼️ Map floats to a small set of integers

![h:400](img/w12-quantization.svg)

$$q = \text{round}(x / \text{scale}) + \text{zero\_point} \qquad \hat x = (q - \text{zero\_point}) \cdot \text{scale}$$


---

## 🧮 Worked example (`07_quantize_int8.py`)

**Symmetric** (weights, centred on 0): zero point 0, $\text{scale} = \max|x| / 127$

```text
x       = [-1.0, 0.0, 0.5, 2.54]
scale   = 2.54 / 127 = 0.0200
q       = round(x / scale) = [-50, 0, 25, 127]     (1 byte each)
x_hat   = q * scale        = [-1.0, 0.0, 0.5, 2.54]
```

**Asymmetric** (ReLU outputs $x=[0,0.7,3,6]$ in [0, 6]): uint8 has **256 values**, 0..255; here zero point 0 and $\text{scale} = 6/255$

```text
scale = 0.0235, zero_point = 0, q = [0, 30, 128, 255], x_hat = [0.0, 0.706, 3.012, 6.0]
```

- ✅ Rounding error is at most scale / 2 **when the value is inside the represented range**; values outside it are clipped
- ⚠️ One huge value makes the scale big for **everyone** when all values share one scale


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

MLP 256 → 1024 → 1024 → 1024 → 10 (`07_quantize_int8.py --compile`):

| Model | Size | Accuracy | ms @ batch 1 | ms @ batch 256 |
|---|---:|---:|---:|---:|
| fp32 | 9.05 MB | 78.90% | 0.21 | 3.5 |
| int8 weight-only (eager) | **2.29 MB** | 78.90% | 0.46 | 4.4 |
| W8A8 + `torch.compile` | **2.29 MB** | 78.82% | 0.18 | **0.75** |

- 🗜️ **Always 4× smaller**, accuracy almost unchanged
- ⚡ **Faster only with the right kernel**: W8A8 + compile 4.7× faster at batch 256

> 📏 One run, 4 CPU threads with AMX int8: re-run and use your own numbers.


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

- `01_pipeline_schedule.py`: the smallest M with a bubble under 10% for P = 8
- `08_read_ds_config.py --params 7e9 --gpus 8`: which ZeRO stage fits a 40 GB GPU?
- Report Python, PyTorch and GPU / CPU model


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

## ✅ Takeaways

- 🧩 **Three splits:** data (batch), pipeline (layers), tensor (inside each layer)
- 💾 **ZeRO** shards optimizer states → gradients → parameters; ZeRO-3 = FSDP
- 🛠️ **DeepSpeed**: one config file; `initialize`, `backward`, `step`
- 🚰 Pipeline bubble $\frac{P-1}{M+P-1}$; tensor parallel needs **NVLink**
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
- NVIDIA [Transformer Engine FP8 primer](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html) · TensorFlow [mixed precision guide](https://www.tensorflow.org/guide/mixed_precision)
- Gholami et al., [A Survey of Quantization Methods for Efficient Neural Network Inference](https://arxiv.org/abs/2103.13630) (2021) · [torchao](https://github.com/pytorch/ao)

Figures `img/w12-*.svg` are drawn by `week12/make_figures.py` and `06_amp_train.py`; see `img/CREDITS.md`.


---

<!-- _class: lead -->
<!-- _paginate: false -->

# Thank You

### Next week: fast inference (torch.compile, ONNX Runtime, KV cache, vLLM)

*YZM 513 – İstanbul Medeniyet Üniversitesi – Fall 2026*
