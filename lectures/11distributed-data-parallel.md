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

### Week 11: Many GPUs, One Model 🤝
### Data parallelism · DDP · all-reduce · FSDP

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
Week 8      writing kernels               indexing, bounds, launches, transfers
Week 9      making kernels FAST           memory hierarchy, tiling, profiling
Week 10     feeding the GPU               DataLoader pipelines
Week 11     many GPUs, data parallel      DDP, all-reduce, FSDP     ← TODAY
Week 12     big models, small numbers     pipeline / tensor parallel, ZeRO, AMP, INT8
Week 13     fast inference                torch.compile, ONNX, KV cache, vLLM
```

> 🤝 One GPU is not enough when the job is too slow, or the model is too big.

---

## 🔁 Last week: the input pipeline

```text
 disk ──► workers ──► pinned buffer ──► side-stream copy ──► GPU step
          decode       pin_memory       non_blocking          compute
          augment      (page-locked)    (own stream)

 GPU waiting for data  =  idle GPU  =  gap in the timeline
```

- 📏 **Measure the wait first** (`data_wait`, `torch.profiler`), then climb the ladder
- 🌊 Overlap needs a **pinned source, a side stream and a free copy engine**
- 🕵️ A hidden sync (`.item()`) can fake an input-bound job

> 🔗 Today each GPU gets **its own** pipeline, and the GPUs must stay in step.

---

## 🧠 One training step, for newcomers

```python
for x, y in loader:                  # x: a batch of samples
    loss = loss_fn(model(x), y)      # forward: how wrong are we?
    loss.backward()                  # backward: fills p.grad for every parameter p
    optimizer.step()                 # update:   p = p - lr * (a function of p.grad)
    optimizer.zero_grad()
```

- **Gradient** `p.grad`: for each parameter, which way to change it
- There is **one gradient per parameter**: a model with $P$ parameters has $P$ gradient numbers
- 📦 Remember this: **gradients are as big as the model**

---

<!-- _class: lead -->

# 🧱 Why more than one GPU

---

## 🎯 Two different problems

| Problem | What it looks like | Tool today |
|---|---|---|
| ⏱️ **Too slow** | one GPU works, but an epoch takes hours | **DDP**: every GPU trains a copy on different data |
| 💾 **Too big** | the model, gradients and optimizer state do not fit in one GPU | **FSDP**: shard them across GPUs |

Next week: when even FSDP is not enough (pipeline and tensor parallelism, DeepSpeed).

> 🧭 Start with DDP. Reach for FSDP only when memory forces you to.

---

## 🧑‍🤝‍🧑 Vocabulary: process, rank, world size

```text
        node 0 (one machine)                node 1 (another machine)
   ┌──────────────────────────┐       ┌──────────────────────────┐
   │ process  process         │       │ process  process         │
   │ rank 0   rank 1          │       │ rank 2   rank 3          │
   │ local 0  local 1         │       │ local 0  local 1         │
   │ GPU 0    GPU 1           │       │ GPU 0    GPU 1           │
   └──────────────────────────┘       └──────────────────────────┘
                        world size = 4
```

- **One process per GPU.** A process is a full Python program (Week 3: no shared GIL)
- **rank**: the process's id in the whole job · **local rank**: its id on its own machine
- **world size**: how many processes in total

---

<!-- _class: lead -->

# 🧮 Data parallelism

---

## 🖼️ The idea

![h:520](img/w11-data-parallel.svg)

---

## ➗ Why it is the same as one big batch

- The loss is a **mean** over the batch, so the gradient is a mean too
- With equal shards: **mean of the shard gradients = gradient of the whole batch**

$$g_{\text{batch}} = \frac{1}{N}\sum_{r=1}^{N} g_r \qquad (\text{each } g_r \text{ from } 1/N \text{ of the batch})$$

Our check (`03_ddp_equivalence.py`, 2 processes, 5 SGD steps):

| Run | max difference from single-process training |
|---|---|
| DDP | **1.5e-08** (float rounding) |
| all-reduce by hand | **1.5e-08** |
| no communication | **1.1e-01** (replicas drift apart) |

---

## 🔧 By hand, then with DDP

```python
# by hand: after backward, average every gradient across ranks
loss.backward()
for p in model.parameters():
    dist.all_reduce(p.grad)        # sum over all ranks
    p.grad /= world_size           # ... then average
optimizer.step()
```

```python
# with DDP: the same, but hidden inside backward()
model = DDP(model)
loss = loss_fn(model(x), y)
loss.backward()                    # gradients are averaged for you
optimizer.step()
```

> Full check of both against one process: `week11/03_ddp_equivalence.py`

---

<!-- _class: lead -->

# 📡 Collectives

---

## 🗣️ The collectives ranks use

Rank $r$ starts with `[10r, 10r+1, 10r+2, 10r+3]` (4 ranks, output of `01_collectives.py`):

```text
broadcast(src=0)     every rank:  [0 1 2 3]                 copy from one to all
reduce(dst=0, SUM)   rank 0:      [60 64 68 72]             sum, result on one rank
all_reduce(SUM)      every rank:  [60 64 68 72]             sum, result on all ranks
all_gather           every rank:  [0 1 2 3 10 11 ... 33]    everyone's piece, on all
reduce_scatter(SUM)  r0:[60] r1:[64] r2:[68] r3:[72]        sum, then each rank keeps a slice
```

- Also `scatter` (split one rank's tensor out) and `gather` (collect to one rank)
- 🧩 **all_reduce = reduce_scatter + all_gather**

> Official definitions: PyTorch tutorial *Writing Distributed Applications*.

---

## 💍 Ring all-reduce

![h:520](img/w11-ring-allreduce.svg)

---

## 📐 What a ring costs

Each rank sends $2\,(N-1)$ chunks of size $S/N$:

$$\text{bytes per rank} = 2\,\frac{N-1}{N}\,S \;\approx\; 2S$$

| N | 2 | 4 | 8 | 64 |
|---|---|---|---|---|
| per-rank traffic | 1.00 S | 1.50 S | 1.75 S | 1.97 S |

- ✅ **Almost independent of N**: adding GPUs does not add per-GPU traffic
- ⚠️ But $S$ = the size of **all gradients**, sent every step
- Written by hand with `send`/`recv` and checked against `dist.all_reduce`: `week11/02_ring_allreduce.py`

---

## 🔌 Backends: who moves the bytes

| Backend | Runs on | Use it for |
|---|---|---|
| **gloo** | CPU tensors, and GPU collectives | CPU runs, learning, laptops |
| **nccl** | CUDA tensors | GPU training (the docs call it best in class for CUDA tensors) |
| mpi | needs a hand-built PyTorch | HPC clusters |

- The tutorials' code picks the backend from the device; our scripts use `gloo` so **everyone can run them without a GPU**
- 🔁 Only the backend changes: the DDP code is the same

> Quotes from the PyTorch tutorial *Writing Distributed Applications*.

---

<!-- _class: lead -->

# 🚀 DDP in code

---

## 🚦 Starting the processes: `torchrun`

```bash
torchrun --nproc_per_node 2 train.py          # 2 processes on this machine
```

`torchrun` starts the processes and sets these environment variables for each:

| Variable | Meaning |
|---|---|
| `RANK` | global rank |
| `LOCAL_RANK` | rank on this machine (choose the GPU with it) |
| `WORLD_SIZE` | total number of processes |
| `MASTER_ADDR`, `MASTER_PORT` | where rank 0 listens (the rendezvous) |

> Official tutorial also shows `mp.spawn`; our scripts use it (`week11/dist_utils.py`).

---

## 🧩 The minimal DDP script

```python
def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    dist.init_process_group(backend, rank=rank, world_size=world_size)

def demo(rank, world_size):
    setup(rank, world_size)
    model = ToyModel().to(rank)
    ddp_model = DDP(model, device_ids=[rank])      # CPU: DDP(model)
    optimizer = optim.SGD(ddp_model.parameters(), lr=0.001)
    optimizer.zero_grad()
    loss_fn(ddp_model(inputs), labels).backward()  # all-reduce happens here
    optimizer.step()
    dist.destroy_process_group()

mp.spawn(demo, args=(world_size,), nprocs=world_size, join=True)
```

> From the official *Getting Started with DDP* tutorial (abridged). Full runnable version: `week11/03_ddp_equivalence.py`.

---

## ⚙️ What DDP does for you

1. **Construction:** rank 0 **broadcasts** its weights, so every replica starts identical
2. **Buckets:** gradients are grouped into buckets, roughly in **reverse** parameter order
3. **Hooks:** an autograd hook per parameter notices when a gradient is ready
4. **Overlap:** a full bucket starts an **asynchronous all-reduce** while backward keeps going

> "DDP's performance advantage comes from overlapping allreduce collectives with computations during backwards." (DDP design notes)

---

## 🌊 Overlap: the Week 10 trick again

![h:520](img/w11-ddp-overlap.svg)

---

## 🪣 What a "bucket" actually is

DDP does not launch one all-reduce per parameter 
   - a 100M-parameter model has thousands of tensors, and per-tensor collectives would be **latency-bound**.

Instead it flattens gradients into contiguous buffers of about `bucket_cap_mb`
bytes (default **25 MB**), filled in **reverse layer order** (backward visits the
last layer first).

```python
ddp = DDP(model, bucket_cap_mb=25)          # the knob
```

---

A 100M-parameter model (fp32) has **400 MB** of gradients:

| bucket size | buckets | when the first all-reduce can start | outcome |
|---:|---:|---|---|
| 400 MB | 1 | after the **last** backward | ❌ no overlap — the bottom trace |
| 25 MB (default) | 16 | after the first bucket fills | ✅ most of it hidden — the top trace |
| 1 MB | 400 | almost immediately | ⚠️ 400 small messages, latency-bound |

- A **full** bucket launches its all-reduce **asynchronously**; backward keeps running
- 🧱 The **last** bucket has no backward left to hide behind — that is the  *exposed communication* on the `05_ddp_scaling.py` table

> "Gradients become ready in reverse layer order; buckets follow the same order."

---

## 🔬 Seeing the overlap: `no_sync()`

How do you know the overlap is working? **Measure the step with and without
communication** and subtract:

```python
# inside a normal step: the all-reduce is launched by DDP's hooks, overlapped
loss = loss_fn(model(x), y)
loss.backward()

# same step, communication OFF: gradients accumulate, nothing is all-reduced
with ddp.no_sync():
    loss = loss_fn(model(x), y)
    loss.backward()
```

---
## 🧱 PyTorch `DataParallel`

>a module that enables single-machine, multi-GPU training by replicating the model across available GPUs and splitting the input batch into chunks for parallel processing

```Python
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
model.to(device)   
```

---

## ⚖️ DDP versus `DataParallel`

| | `DataParallel` | `DistributedDataParallel` |
|---|---|---|
| processes | one, with threads | **one per GPU** |
| machines | one | one or many |
| **Python GIL** | threads contend | **no sharing** |
| speed | usually slower, even on one machine | the recommended way |

- 🔁 Weeks 3–4: one process per core avoids the GIL. Same reason here.

> From the official DDP tutorial: DataParallel "is usually slower than DistributedDataParallel even on a single machine".
- due to the Global Interpreter Lock (GIL) bottleneck and significant overhead from replicating the model in every forward pass.

---

## 🕳️ Hangs and unused parameters

- All ranks must run the **same collectives in the same order**
- "Mismatched allreduce order across processes can lead to wrong results or DDP backward hang." (DDP notes)
- `find_unused_parameters=True` "allows running backward on a subgraph of the model"
- 🐢 It costs time: "only set `find_unused_parameters` to `True` when necessary"
- 🐛 A job that **hangs** (no error, no progress) is usually one rank doing something the others do not

---

## 🍰 `DistributedSampler`: different data per rank

```python
sampler = DistributedSampler(dataset)          # reads rank and world size
loader  = DataLoader(dataset, batch_size=16, sampler=sampler)

for epoch in range(num_epochs):
    sampler.set_epoch(epoch)                   # before creating the iterator!
    for x, y in loader:
        ...
```

- Each rank sees an **exclusive** 1/N of the data per epoch
- Without `set_epoch`, "the same ordering will be always used" (docs warning)

> Output of `week11/04_sampler_shards.py` on the next slide.

---

## 🔍 What the shards look like

10 samples, 4 ranks, `shuffle=False`:

```text
default (pad):     rank 0: [0 4 8]   rank 1: [1 5 9]   rank 2: [2 6 0]   rank 3: [3 7 1]
drop_last=True:    rank 0: [0 4]     rank 1: [1 5]     rank 2: [2 6]     rank 3: [3 7]
```

- Default: the sampler **repeats** indices (0 and 1 here) so every rank has the same count
- `drop_last=True`: it **drops** the tail instead
- Equal counts matter: every rank must run the **same number of steps**

---

## 🧮 Batch size arithmetic

```text
global batch  =  per-rank batch  ×  world size
```

- Our check used a global batch of 32: 2 ranks × 16
- Same per-rank batch with more GPUs means a **bigger global batch**: you may need to retune the **learning rate**
- 🧵 Each rank has **its own DataLoader**, with its own workers (Week 10)
- ⚙️ So CPU cores per GPU matter: `num_workers` is **per rank**

> Learning-rate retuning is a general rule of thumb, not from the official pages.

---

## 💾 Checkpoints and printing

```python
if rank == 0:                                     # save once
    torch.save(ddp_model.state_dict(), CHECKPOINT_PATH)
dist.barrier()                                    # others wait until it exists

map_location = {f"{acc}:0": f"{acc}:{rank}"}      # load onto this rank's device
ddp_model.load_state_dict(
    torch.load(CHECKPOINT_PATH, map_location=map_location, weights_only=True))
```

- Replicas are identical, so **one file** is enough
- Print and log from **rank 0 only**
- ⚠️ Without `map_location`, `torch.load` first loads onto the CPU

> Abridged from the official *Getting Started with DDP* tutorial.

---

<!-- _class: lead -->

# 📏 Does it scale?

---

## 📊 Measure it

Weak scaling (same per-rank batch), 1M-parameter MLP, CPU processes, gloo. Our run of `05_ddp_scaling.py` on a 4-core machine:

| N | step (ms) | compute only (ms) | exposed comm (ms) | samples/s | efficiency |
|---:|---:|---:|---:|---:|---:|
| 1 | 19.2 | 16.5 | 2.7 | 13,319 | 100% |
| 2 | 25.6 | 15.4 | 10.2 | 19,969 | 75% |
| 4 | 33.4 | 18.5 | 14.9 | 30,661 | 58% |

- **compute only** = same step inside `ddp.no_sync()` (no all-reduce)
- **exposed comm** = step − compute: what overlap could **not** hide
- 🐢 Processes share cores and memory here. A GPU cluster has its own numbers: **measure yours**

---

## 🧮 A cost model

```text
step time  ≈  compute  +  exposed communication
efficiency ≈  step time on 1 GPU  /  step time on N GPUs   (same per-GPU batch)
```

- Gradient size $S = 4P$ bytes in fp32. For $P = 1.5$ B parameters: **$S = 6$ GB**
- Ring traffic per rank per step: about $2S$ (more precisely $2\frac{N-1}{N}S$)
- Over a **12 GB/s** link (Week 10's PCIe figure): about **1 s** of communication per step
- If compute takes 2 s, overlap can hide most of it. If compute takes 0.2 s, you are **communication-bound**

> 📐 Arithmetic with round numbers: replace them with your model and your link.

---

## 🔭 Where to look in a trace

- Use the same `torch.profiler` recipe as Week 10 on **every rank** (or rank 0 and one more)
- 🔎 Look for: communication blocks **under** the backward blocks (overlap) or **after** them (exposed)
- 🔎 One rank much slower than the rest: everyone waits for it (the **straggler**, Week 5)
- 🔎 Uneven data per rank: the fast ranks sit idle in the all-reduce

> Rule from Week 10 still holds: **measure first, then tune**.

---

<!-- _class: lead -->

# 🧯 FSDP: when the model does not fit

---

## 🧾 The memory bill

fp32 weights and Adam: **4 + 4 + 8 = 16 bytes per parameter** (weights, gradients, two moments).

| Model | state | DDP per GPU | FSDP, N=4 | FSDP, N=8 |
|---|---:|---:|---:|---:|
| 0.5 B | 8 GB | 8 GB ✅ | 2 GB ✅ | 1 GB ✅ |
| 1.5 B | 24 GB | 24 GB ❌ | 6 GB ✅ | 3 GB ✅ |
| 7 B | 112 GB | 112 GB ❌ | 28 GB ❌ | 14 GB ✅ |

(on a 15 GB T4; activations and buffers **not** counted, from `06_memory_model.py`)

> 🧠 **DDP keeps the whole bill on every GPU.** Adding GPUs does not shrink it.

---

## 📉 The same, as a picture

![h:500](img/w11-memory.svg)

---

## 🧩 FSDP: shard everything, gather when needed

- Outside forward and backward, **parameters are fully sharded** (1/N per GPU)
- Before forward and backward, a layer's shards are **all-gathered**
- Inside backward, gradients are **reduce-scattered** into shards
- The optimizer updates **its own shard**: optimizer state is sharded too

> "FSDP can be considered a decomposition of DDP's all-reduce into reduce-scatter and all-gather operations" (official FSDP tutorial)

---

## 🌊 One layer at a time

![h:520](img/w11-fsdp-flow.svg)

---

## 🛠️ FSDP2 in code

```python
from torch.distributed.fsdp import fully_shard

for layer in model.layers:
    fully_shard(layer)            # shard each block ...
fully_shard(model)                # ... then the root

optim = torch.optim.Adam(model.parameters(), lr=1e-2)   # AFTER sharding
```

- The training loop **does not change**
- Parameters become **DTensors**, sharded on dim 0 by default
- `torchrun --nproc_per_node 2 train.py`

> From the official *Getting Started with FSDP2* tutorial (abridged). The tutorial notes that **FSDP1 is deprecated**.

---

## 🔬 What our demo shows

`07_fsdp_demo.py`: 2 CPU processes, a 5,313-parameter MLP, `fully_shard` per layer:

```text
parameters: 5313   held by rank 0 after fully_shard: 2689   (about 1/2)
first weight: global shape (64, 16) -> local shape (32, 16)   type DTensor
after 5 steps: max |w_fsdp - w_single_process| = 1.49e-08
```

- Each rank holds **half of every weight matrix**
- The result still equals one big-batch run
- `p.full_tensor()` gathers a full parameter, for example to save a checkpoint

---

## ⚖️ DDP or FSDP?

| | **DDP** | **FSDP** |
|---|---|---|
| each GPU holds | everything | $1/N$ of params, grads, optimizer state |
| communication per step | 1 all-reduce ($2\frac{N-1}{N}S$) | 2 all-gathers + 1 reduce-scatter ($3\frac{N-1}{N}S$) |
| ratio | 1× | about **1.5×** |
| use when | the model fits | the model does **not** fit |

- The official tutorial: FSDP "comes with the cost of increased communication volume"
- The 1.5× is **our arithmetic** from the three collectives, as in `06_memory_model.py`

---

## 🎛️ More FSDP2 knobs (from the tutorial)

- 🎚️ **Mixed precision:** `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)`
- 🧊 **CPU offload:** `offload_policy=CPUOffloadPolicy()`
- 🚀 **Prefetching:** implicit by default; the tutorial says to start there
- 💾 **Checkpoints:** gather with `full_tensor()`, or use the Distributed Checkpoint (DCP) APIs

> Read the tutorial before using any of these; we only name them.

---

<!-- _class: lead -->

# 🌍 Not only PyTorch

---

## 🔁 The same data-parallel idea in other libraries

| Library | Data-parallel entry point | Gradients |
|---|---|---|
| **PyTorch** | `DistributedDataParallel` | all-reduce, overlapped with backward |
| **TensorFlow** | `tf.distribute.MirroredStrategy` | "efficient all-reduce algorithms" |
| **🤗 Accelerate** | `accelerator.prepare(...)` | `accelerator.backward(loss)` |
| **JAX** | shard the batch over a device mesh (`PartitionSpec`) | see the JAX sharding docs |

```python
mirrored_strategy = tf.distribute.MirroredStrategy()
with mirrored_strategy.scope():
    model = tf.keras.Sequential([...])       # replicated on every GPU
    model.compile(loss="mse", optimizer="sgd")
```

---

## 🤗 Accelerate: change a few lines

```python
from accelerate import Accelerator
accelerator = Accelerator()

model, optimizer, training_dataloader, scheduler = accelerator.prepare(
    model, optimizer, training_dataloader, scheduler
)
...
accelerator.backward(loss)          # instead of loss.backward()
```

- `prepare` makes a dataloader "that can be sharded across processes"
- `backward()` "scales the gradients for you" and uses the right method for your distributed setup

> Official Accelerate migration guide. JAX: see the sharding docs; on Week 10's last slide each process shards its data with `process_index()`.

---

<!-- _class: lead -->

# 🧪 Lab

---

> "Scripts in week11/ · run them in order. They need no GPU: CPU processes with the gloo backend."

## 🧪 Lab: make the GPUs agree

| Task | File |
|---|---|
| Collectives: predict each output first | `01_collectives.py` |
| Ring: change N, check the traffic formula | `02_ring_allreduce.py` |
| DDP vs one process vs no communication | `03_ddp_equivalence.py` |
| Shards, padding, `set_epoch` | `04_sampler_shards.py` |
| Scaling table, N = 1, 2, 4 | `05_ddp_scaling.py` |
| Memory bill; FSDP shards | `06_memory_model.py`, `07_fsdp_demo.py` |

**Predict first:** which N is most efficient, and why can 4 processes on 4 cores not scale perfectly?

---

## 🧾 Answer sheet

- For `05_ddp_scaling.py` with `--width` 128 and 1024: **step time, exposed comm, efficiency** for N = 1, 2, 4
- Complete this sentence:

> *"With a model of ______ parameters, DDP efficiency at N = 4 was ______ %, because ______ ms of each ______ ms step was exposed communication."*

- Using `06_memory_model.py`: for a model of your choice, the **smallest N** where FSDP fits a 15 GB GPU
- Report Python and PyTorch versions and `os.cpu_count()`

---

## ✅ Takeaways

- 🤝 **DDP**: copy the model, shard the data, **average the gradients**. Same result as one big batch
- 📡 **All-reduce** is the heart: a ring sends about $2S$ per rank, almost independent of N
- 🌊 DDP **overlaps** the all-reduce with backward, bucket by bucket
- 🍰 `DistributedSampler` + `set_epoch`; every rank must run the **same collectives**
- 📏 Scaling is **measured**: step time, exposed communication, efficiency
- 🧯 **FSDP** shards parameters, gradients and optimizer state: **fits bigger models**, costs about 1.5× the communication

---

## 🔭 Forward map and before next week

| Today | Returns in |
|---|---|
| all-reduce, reduce-scatter, all-gather | tensor and pipeline parallelism, DeepSpeed ZeRO |
| the 16 bytes per parameter bill | ZeRO stages 1, 2, 3 (what gets sharded) |
| FSDP shards everything | mixed precision and quantisation shrink the bill |

**Before next week**
- ✍️ Finish the lab answer sheet
- 📖 Read the official *Getting Started with Distributed Data Parallel* tutorial
- 🤔 A model's **single layer** is too big for one GPU. DDP and FSDP both fail: why?

---

## 📚 References

- PyTorch tutorial: [Getting Started with Distributed Data Parallel](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html) · design notes: [DDP](https://docs.pytorch.org/docs/stable/notes/ddp.html)
- PyTorch tutorial: [Writing Distributed Applications with PyTorch](https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html) (collectives, backends)
- PyTorch tutorial: [Getting Started with Fully Sharded Data Parallel (FSDP2)](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- PyTorch video series: [DDP in PyTorch](https://docs.pytorch.org/tutorials/beginner/ddp_series_intro.html)
- Other libraries: [`tf.distribute` guide](https://www.tensorflow.org/guide/distributed_training) · [Accelerate migration guide](https://huggingface.co/docs/accelerate/basic_tutorials/migration) · [JAX sharding](https://docs.jax.dev/en/latest/sharded-computation.html)
- [Course repository](https://github.com/adaskin/hpc-for-ai-course) · scripts in `lectures/week11/`

Figures `img/w11-*.svg` are drawn by `week11/make_figures.py`; see `img/CREDITS.md`.

---

<!-- _class: lead -->
<!-- _paginate: false -->

# Thank You

### Next week: when even FSDP is not enough (pipeline and tensor parallelism, DeepSpeed)

*YZM 513 – İstanbul Medeniyet Üniversitesi – Fall 2026*
