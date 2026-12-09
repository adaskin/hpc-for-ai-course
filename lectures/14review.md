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

### Week 14: Review Lecture 🎓
### From one core to big-model serving

**İstanbul Medeniyet Üniversitesi**
AI Engineering M.Sc. – Fall 2026

Ammar Daşkın


---

## 🗺️ The whole semester in one picture

```text
Weeks 1–2    ONE CORE, MADE FAST           profile, vectorise, Numba
Weeks 3–4    ONE MACHINE, MANY CORES       threads, processes, GIL, async
Week 5       MANY MACHINES                 Dask, Ray
Week 6       ONE GPU, THOUSANDS OF CORES   architecture, CuPy, roofline
Week 7       MIDTERM
Week 8       WRITING KERNELS               CUDA C++, Numba CUDA
Week 9       KERNELS, MADE FAST            memory hierarchy, tiling, profiling
Week 10      FEEDING THE GPU               DataLoader pipelines
Week 11      MANY GPUs                     DDP, all-reduce, FSDP
Week 12      BIG MODELS, SMALL NUMBERS     ZeRO, pipeline, tensor, AMP, INT8
Week 13      FAST INFERENCE                compile, Triton, ONNX, KV cache, vLLM
Weeks 14–15  PROJECT PRESENTATIONS         (today: review)
```

> 🎯 One question throughout: **what is the bottleneck, and what is the cheapest way to remove it?**


---

## 🧰 The semester's tools, and what each one is for

| Tool | The problem it solves |
|---|---|
| `cProfile`, `torch.profiler` | where does the time go? |
| NumPy, Numba | Python loops are slow |
| threads, processes, Dask, Ray | one core, then one machine, is not enough |
| CuPy, Numba CUDA | thousands of simple cores |
| `DataLoader` | the GPU waits for data |
| DDP, FSDP (Fully Sharded Data Parallel) | one GPU is too slow, or too small |
| ZeRO, pipeline, tensor parallel | the model does not fit |
| AMP (automatic mixed precision), INT8 | too many bytes per number |
| `torch.compile`, Triton, ONNX | slow inference |
| KV cache, batching | many users, one model |


---

## 🧭 The recurring loop of the course

```text
   Write code
       │
       ▼
   PROFILE  -->  identify the bottleneck
       ▲                │
       │                ▼
   Re-profile   <--  OPTIMISE
```

- Week 1: `timeit`, `cProfile`, `line_profiler`, `py-spy`
- Weeks 9–10: `torch.profiler` (CPU and GPU, per operation)
- Week 12: a Perfetto trace of a ZeRO-3 step
- Week 13: warm-up versus steady state, first-call versus median latency

> **Never optimise what you have not measured.**


---

## 📐 Two laws we used all semester

**Amdahl's law**: the serial fraction is the ceiling.

$$S(N) = \frac{1}{(1-P) + P/N}$$

$P$ = parallel fraction, $N$ = workers. With $P = 0.95$ the limit is **20×**.

**Roofline model**: a program was limited by compute or by memory.

$$\text{arithmetic intensity} = \frac{\text{FLOPs}}{\text{bytes moved}}$$

- Left of the ridge: **memory-bound** (faster only if it moved fewer bytes)
- Right of the ridge: **compute-bound** (faster only with fewer FLOPs or specialised units)


---

## 📈 The roofline, as a picture

![h:430](img/w09-roofline.svg)

- T4 ridge ≈ **25 FLOP/byte** in fp32 (8.1 TFLOP/s ÷ 320 GB/s)
- ≈ **200 FLOP/byte** with fp16 Tensor Cores (65 TFLOP/s ÷ 320 GB/s)


---

## 📌 Where each week sits on the roofline

| Workload | Intensity | Bound by | Week |
|---|---|---|---|
| ReLU, `2x + 1`, any element-wise op | about 0.1 FLOP/byte | memory | 6, 8 |
| big matrix multiply (large $n$) | about $n/6$ FLOP/byte | compute | 6, 9 |
| LLM decoding (one token at a time) | very low | memory | 13 |
| the fix for memory-bound code | fewer bytes: fuse, tile, cache, shrink | | 8, 9, 12, 13 |

> The fix for a memory-bound kernel is **never** more cores. It is fewer bytes.


---

## Week 1: Why performance matters

**The frequency wall (about 2005):** clock speeds stopped growing. Since then, speed has come from **parallelism and specialisation**.

| Prefix | Value |
|---|---:|
| GFLOP/s (giga) | $10^9$ |
| TFLOP/s (tera) | $10^{12}$ |
| PFLOP/s (peta) | $10^{15}$ |
| EFLOP/s (exa) | $10^{18}$ |

**Memory wall:** compute outgrew DRAM (main memory) bandwidth by about 100×.


---

## Week 1: A FLOP budget in one line

An $n \times n$ matrix multiply costs about $2n^3$ FLOPs.

```text
n = 4096:   2 × 4096³ ≈ 1.4 × 10¹¹ FLOPs  ≈  140 GFLOP
RTX 4090:   about 73 TFLOP/s  →  1.4e11 / 7.3e13 ≈ 1.9 ms
```

- That is the **best case**. Real code reaches a fraction of the peak.
- We compared the measured time with this number: the gap showed how much was left to win.


---

## Week 1: Why Python is slow, and the escape hatch

CPython is an **interpreter**:
- bytecode dispatch
- dynamic type checks
- reference counting
- the GIL (Global Interpreter Lock) serialises Python bytecode

The escape hatch: call into **compiled C or CUDA libraries**.

```python
# 10⁶-element dot product (Week 1 demo)
# Python loop:    0.2819 s
# NumPy dot:      0.000053 s   →  about 5300×
```

> **Vectorise first.** Week 2 is entirely about this.


---

## Week 2: Vectorisation

**The principle:** replace element-wise Python loops with whole-array operations.

```python
# normalize rows: no loop
norms = np.linalg.norm(matrix, axis=1, keepdims=True)
out = matrix / norms

# softmax: three vectorised steps
shifted = logits - logits.max(axis=1, keepdims=True)
e = np.exp(shifted)
probs = e / e.sum(axis=1, keepdims=True)

# pairwise squared distances: the matmul trick
# A_sq, B_sq have shape (n, 1) and (m, 1)
dist_sq = A_sq + B_sq.T - 2 * A @ B.T
```

**NumPy memory model:** contiguous buffer + dtype + shape + strides. `keepdims=True` gives row and column operations without loops.


---

## Week 2: Numba

**When NumPy cannot express it** (custom loop, recurrence, data-dependent branching), we compiled the loop:

```python
from numba import njit, prange

@njit(parallel=True)
def f(A, B):
    for i in prange(A.shape[0]):   # independent iterations
        ...
```

- The first call compiled (slow); later calls ran at C speed.
- `prange` splits the iterations over cores: they must be **independent** (Week 3 races apply).


---

## Week 2: NumPy or Numba?

| | NumPy | Numba |
|---|---|---|
| Best for | standard array ops, BLAS (Basic Linear Algebra Subprograms) | custom loops |
| Code change | rewrite as array ops | add `@njit` |
| Compilation | pre-compiled C | JIT (just-in-time): first call is slow |
| Parallelism | implicit (BLAS threads) | explicit (`prange`) |

> They are **complementary**, not competing.


---

## Week 3: Threads, processes, race conditions

**Data parallelism:** same operation, different data (sum chunks, push a batch through a layer).
**Task parallelism:** different operations at once (load, augment, train).

| | Threads | Processes |
|---|---|---|
| Memory | shared | separate |
| Cost | light | heavy |
| Communication | shared variables (and locks) | serialise (pickle) |
| GIL | shared by all threads | one per process |

**Pickling cost:** passing 160 MB of chunks to 8 processes made the demo **8× slower** than serial (the compute alone was 0.36 s).
**Fix:** pass **bounds**, let `fork()` and copy-on-write share the data.


---

## Week 3: Synchronisation

**Race condition:** two threads touch shared state, at least one writes, and nothing orders the accesses.

```text
counter += 1 is LOAD, ADD, STORE: three steps
Two threads can both read the old value → one update is lost
```

| Primitive | Allows | Python |
|---|---|---|
| Lock (mutex) | 1 thread in the critical section | `threading.Lock()` |
| Semaphore(N) | N threads | `threading.Semaphore(N)` |
| Condition | wait for a signal | `threading.Condition()` |
| Barrier(N) | N threads meet | `threading.Barrier(N)` |
| Queue | producer and consumer | `queue.Queue(maxsize)` |

**Deadlock prevention:** take locks in one global order; keep critical sections small.


---

## Week 4: The GIL in depth

> The GIL is one mutex inside CPython: only one thread runs **Python bytecode** at a time.

| Operation | GIL held? | Threads in parallel? |
|---|---|---|
| pure Python loops, arithmetic | ✅ | ❌ |
| `time.sleep`, file and network I/O | ❌ | ✅ |
| NumPy and BLAS operations | ❌ | ✅ |
| PyTorch CUDA operations | ❌ | ✅ |
| Hugging Face `tokenizers` (Rust) | ❌ | ✅ |

> **The GIL blocks Python bytecode, not C/CUDA calls or I/O.**

Python 3.13+ has an experimental free-threaded build (`python3.13t`), but the rule stays: know what blocks.


---

## Week 4: Which executor for which AI workload

| AI workload | Use | Why |
|---|---|---|
| calling an LLM API | **threads** | the GIL is released while waiting for the network |
| loading images from disk | **threads** or **processes** | the GIL is released during I/O |
| pure-Python tokenizer | **processes** | the GIL blocks bytecode |
| Hugging Face `tokenizers`, NumPy or PIL augmentation | **threads** work | C and Rust code release the GIL |
| `model.forward()` on a GPU | **threads** work | CUDA calls release the GIL |
| custom Python training loop | **processes** | the GIL blocks bytecode |

**API:** `concurrent.futures` has one interface for both pools: change one word.


---

## 📌 Summary: one core, then one machine

- 🔎 We **profiled first**: `cProfile` before changing anything
- ➗ **Amdahl**: the serial part is the ceiling (95% parallel → 20×)
- 🧮 **Vectorise** (NumPy), then **JIT** (Numba) where vectorising fails
- 🧵 **Threads** share memory and need locks; **processes** copy data (pickling is the hidden cost)
- 🔒 The **GIL** blocks Python bytecode only: threads for I/O and C code, processes for pure Python


---

## Week 5: Many machines (Dask, Ray)

**The four questions** every distributed tool must answer: how to **split** the work, where to **assign** it, how to **move** the data, how to **wait** (and what to do when a worker fails).

- **Dask:** parallel collections (`dask.array`, `dask.dataframe`) and lazy task graphs; it answered the questions for us.
- **Ray:** distributed tasks and actors, an object store; used for hyperparameter search and serving.
- **Granularity:** a task must be big enough to pay for its own scheduling.
- **Cost of distribution:** serialisation, network latency, scheduling: the Week 3 pickling lesson, now across machines.

> Rule of thumb from Weeks 3–5: **move the fewest bytes possible; ideally zero.**


---

## Week 6: One GPU, thousands of cores

![h:400](img/w06-simt-hierarchy.svg)

- **SIMT** (single instruction, multiple threads): threads run in **warps** of 32
- **CuPy:** the NumPy API on the GPU. Launches are asynchronous: **synchronise before timing**


---

## Week 6: The GPU and its memory

On the GPU: registers → shared memory → L2 cache → VRAM (video RAM). The CPU's DRAM sits across the PCIe bus (Peripheral Component Interconnect Express, about 12–16 GB/s on a T4 in Colab).

| Device | Peak fp32 | Bandwidth | Ridge |
|---|---:|---:|---:|
| T4 | 8.1 TFLOP/s | 320 GB/s | **≈ 25 FLOP/byte** |
| A100 (80 GB) | 19.5 TFLOP/s | 2 TB/s | ≈ 10 FLOP/byte (fp32) |

- Element-wise operations and LLM decoding sit far left: **memory-bound**.
- Moving data over PCIe is far slower than VRAM: **transfer once, keep it there**.


---

## Week 7: Midterm

No new material. Weeks 1–6 were fair game:
- profiling, Amdahl, the memory wall
- vectorisation, broadcasting, Numba
- threads versus processes, races, synchronisation
- the GIL and what it blocks
- GPU architecture, the roofline, CuPy

> If a midterm question still feels hard, the practice questions at the end of this lecture are for you.


---

## 📌 Summary: many machines, one GPU

- 🌐 Distribution **costs** serialisation, latency and scheduling: split, assign, move, wait
- 📏 **Granularity**: tasks must be larger than their overhead
- 🧠 A GPU wins with **thousands of simple threads** doing the same thing on different data
- 📉 Most AI kernels are **memory-bound**: judge them in **GB/s**, not FLOP/s
- 🚚 PCIe transfers are the new hidden cost: **transfer once, compute a lot**


---

## Week 8: Writing kernels

**Numba CUDA: we wrote the work of one thread.**

```python
@cuda.jit
def axpb(x, y):
    i = cuda.grid(1)            # my global thread index
    if i < x.size:              # guard: the grid may be larger than the data
        y[i] = 2.0 * x[i] + 1.0
```

- A **grid** of **blocks**; each block has **threads**; hardware schedules blocks onto SMs (streaming multiprocessors).
- Thread index: `i = blockIdx.x * blockDim.x + threadIdx.x`
- CUDA C++ and Numba CUDA express the same model.
- **Kernels cannot cooperate across blocks** inside one launch.


---

## Week 8: Why write your own kernel? Fusion

Each separate operation reads its input from VRAM and writes its output back.

```text
y = relu(2x + 1)   as three kernels:   2x   →   +1   →   relu
unfused:  3 kernels × (4 B read + 4 B written) = 24 B per element
fused:    1 kernel: read x once, keep the rest in registers,
          write y once                           =  8 B per element
```

- The arithmetic is the same; the **bytes** are 3× fewer.
- For a memory-bound kernel, 3× fewer bytes means about 3× faster.
- `torch.compile` (Week 13) fused kernels for us, but we needed to know what fusion did.


---

## Week 9: The memory hierarchy

![h:430](img/w09-memory-hierarchy.svg)

> Every optimisation this semester moves data **up** this hierarchy, or **moves less of it**.


---

## Week 9: The hierarchy in one table

| Level | Size | Latency | Bandwidth | Scope |
|---|---:|---:|---:|---|
| Registers | KB | about 1 cycle | highest | per thread |
| Shared memory | about 48–164 KB | 20–30 cycles | T4: 8 TB/s in total (≈ 25× VRAM) | per block |
| L2 cache | MB | about 200 cycles | medium | whole GPU |
| VRAM (HBM or GDDR) | GB | 400–800 cycles | 320 GB/s (T4) to 3.35 TB/s (H100) | whole GPU |
| DRAM (CPU) | tens of GB | about 100 ns | tens of GB/s | per machine |
| NVMe (SSD) | TB | about 100 µs | GB/s | per machine |


---

## Week 9: Three tricks for the same bottleneck

| Trick | The idea | Gain |
|---|---|---|
| **Coalescing** | neighbouring threads read neighbouring addresses | one transaction serves 32 threads |
| **Tiling** | load a $T \times T$ tile into shared memory once, reuse it | VRAM traffic ÷ $T$ |
| **Avoiding bank conflicts** | different threads hit different shared-memory banks | no serialised accesses |

**We profiled before tuning:** `torch.profiler` showed kernel launches, memory copies and idle gaps.

> Week 9 applies Weeks 1–6 (profiling, bandwidth, the roofline) to GPU kernels.


---

## Week 10: Feeding the GPU

The training loop has eight steps, and **any of them can be the bottleneck**:

```text
1. load data (disk, network)        ← I/O
2. preprocess, augment (CPU)        ← CPU
3. copy the batch CPU → GPU         ← PCIe
4. forward pass                     ← GPU
5. loss                             ← GPU
6. backward pass                    ← GPU
7. optimiser step                   ← GPU
8. gradient sync (if distributed)   ← network
```

> `nvidia-smi` utilisation is a hint, not a diagnosis. **Profile.**


---

## Week 10: Symptoms and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| GPU utilisation 30% | data loading too slow | `DataLoader(num_workers=N)` |
| copy time dominates | pageable memory, copies not overlapped | `pin_memory=True`, `non_blocking=True` |
| workers restart every epoch | start-up cost | `persistent_workers=True` |
| loop looks input-bound | hidden syncs (`.item()`, `print`) | time with CUDA events |

- `num_workers=N` starts worker **processes** (Weeks 3–4 again): enough to feed the GPU, not so many that the CPU is oversubscribed.


---

## Week 11: Data parallelism and collectives

**DDP (DistributedDataParallel): every GPU holds the whole model and sees different data.**

```text
GPU 0  [ model ]  batch 0 ──┐
GPU 1  [ model ]  batch 1 ──┼--> all-reduce(gradients) --> same update
GPU 2  [ model ]  batch 2 ──┘
```

```python
dist.all_reduce(t)                          # every rank: the sum
dist.reduce_scatter_tensor(piece, t)        # rank k: piece k of the sum
dist.all_gather_into_tensor(full, piece)    # every rank: all the pieces
```

- Ring all-reduce: each GPU sends about $2\frac{N-1}{N}S$, so about **2× the gradient size $S$**, almost independent of $N$.
- `DistributedSampler` gives each rank different data; call `set_epoch`.


---

## Week 11: The memory bill

**The bill: 16 bytes per parameter** (fp16 weights 2 + fp16 gradients 2 + fp32 master weights, Adam $m$ and $v$ 12).

![h:330](img/w11-memory.svg)


---

## Week 11: FSDP

**FSDP shards parameters, gradients and optimizer states** across the data-parallel GPUs:
`all-gather a layer → compute → free it → reduce-scatter its gradients`

- Memory per GPU: about $16P/N$, plus activations and the one layer being gathered.
- **Limit:** a GPU may still need one whole layer → Week 12.


---

## 📌 Summary: feeding and scaling out

- 🍽️ A fast GPU is useless if the **input pipeline** is slow: workers, pinned memory, overlap
- 🔬 **Measure** with the profiler; `nvidia-smi` alone misleads
- 🤝 **DDP**: same model, different data, **all-reduce** the gradients
- 💾 The model states cost **16 bytes per parameter** in mixed-precision Adam
- 🧩 **FSDP** shards that bill; a single layer still has to fit


---

## Week 12: Where training memory goes

For $P$ parameters, mixed-precision Adam:

| Part | Bytes per parameter |
|---|---:|
| fp16 weights | 2 |
| fp16 gradients | 2 |
| fp32 master weights + Adam $m$ + $v$ | 12 |
| **total** | **16** |

Running example: $P = 1$ billion, $N = 4$ GPUs:

- DDP: **16 GB** per GPU · ZeRO-1: **7 GB** · ZeRO-2: **5.5 GB** · ZeRO-3: **4 GB**
- ZeRO-3 + CPU offload: about **1 GB** on the GPU

> **Optimizer states are 3/4 of the bill** (12 of 16 bytes): shard them first.


---

## Week 12: ZeRO stages

ZeRO (Zero Redundancy Optimizer) removes the copies that DDP keeps on every GPU.

| Stage | Shards | Memory per GPU |
|---|---|---|
| DDP | nothing | $16P$ |
| ZeRO-1 | optimizer states | $4P + 12P/N$ |
| ZeRO-2 | + gradients | $2P + 14P/N$ |
| ZeRO-3 | + parameters | $16P/N$ |

- ZeRO-3 is the same idea as FSDP (Week 11).
- Communication: ZeRO-1 and ZeRO-2 ≈ DDP; ZeRO-3 ≈ **1.5×**.
- Offload moves states to CPU RAM or NVMe: less GPU memory, more PCIe or disk time.


---

## Week 12: ZeRO in code, and the picture

```python
engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=params,
                                       config="ds_config.json")
```

A JSON config chooses the batch geometry, precision, ZeRO stage and offload.

![h:340](img/w12-zero-stages.svg)


---

## Week 12: Pipeline parallelism

Split the **layers** across GPUs; split the mini-batch into **micro-batches**. With $S$ stages and $M$ micro-batches:

$$\text{bubble} = \frac{S-1}{M+S-1}$$

| $S = 4$ stages | $M = 4$ | $M = 32$ |
|---|---:|---:|
| idle fraction | **43%** | **8.6%** |

- **GPipe:** all forwards, then all backwards.
- **1F1B** (one forward, one backward): the same bubble, less activation memory.
- A pipeline talks only to its neighbour, so it works **across machines**.


---

## Week 12: Pipeline in code

```python
schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)
schedule.step(x)                          # first stage feeds the input
schedule.step(target=y, losses=losses)    # last stage computes the loss
```

![h:340](img/w12-pipeline.svg)


---

## Week 12: Tensor parallelism

Split **inside a layer** (Megatron style): $Y = \text{GELU}(XW_1)\,W_2$

- Split $W_1$ by **columns**: each GPU computes some hidden features.
- Split $W_2$ by **rows**: each GPU computes a partial sum.
- One **all-reduce** adds the partial sums.

**Why this order?** GELU (Gaussian error linear unit) is element-wise, so it ran on each column shard alone. With a row split of $W_1$ we would have needed the sum **before** GELU, and
$\text{GELU}(a+b) \ne \text{GELU}(a)+\text{GELU}(b)$.

> One all-reduce per MLP in the forward pass and one in the backward pass: it needs **NVLink** (NVIDIA's fast GPU-to-GPU link), so keep it inside one machine.


---

## Week 12: 3D parallelism, and what to start with

```text
64 GPUs = 8 machines × 8 GPUs

tensor parallel   8   inside a machine (NVLink)    splits every layer
pipeline          2   across machines              splits the layer stack
data / ZeRO       4   across the rest              splits the batch and the bill
                  8 × 2 × 4 = 64 GPUs
```

| Your situation | Start with |
|---|---|
| the model fits on one GPU | DDP |
| the model state does not fit | FSDP or ZeRO-3 |
| one layer does not fit | + tensor parallel inside a machine |
| still too big, many machines | + pipeline across machines |


---

## Week 12: Mixed precision

**Idea:** compute with **16-bit copies**, keep **fp32 master weights** for stable updates.

| | fp16 | bf16 |
|---|---|---|
| Range | small | same as fp32 |
| Mantissa (digits) | more bits | fewer bits |
| `GradScaler` | **needed** | not needed |
| T4 Tensor Cores | ✅ | ❌ (A100 and H100 have them) |

**Loss scaling:** multiply the loss by a scale, backpropagate, divide by the scale before the optimiser step. Tiny gradients then stay above fp16's underflow limit.

**Autocast** picks a dtype per operation: matmuls and convolutions in 16 bits; softmax, layer norm and losses in fp32.


---

## Week 12: Mixed precision in code

```python
with torch.autocast("cuda", dtype=torch.float16):
    loss = loss_fn(model(x), y)
scaler.scale(loss).backward()
scaler.step(opt)
scaler.update()
```

**Lab result** (small CNN, batch 64, 4 CPU threads with Intel AMX, not a GPU):

| Mode | ms per step | activation memory | accuracy |
|---|---:|---:|---:|
| fp32 | 138 | 172 MB | 99.8% |
| bf16 autocast | **67** (2.0×) | **92 MB** (1.9×) | 99.8% |

On a T4, run it yourself with fp16 and compare.


---

## Week 12: FP8 and INT8

**FP8 (Hopper H100, Blackwell B200):** E4M3 (4 exponent bits, 3 mantissa bits) for forward activations and weights; E5M2 for gradients. Per-tensor scales; NVIDIA Transformer Engine.

**INT8 quantisation (inference):**

$$q = \text{round}(x/\text{scale}) + \text{zero\_point} \qquad \hat{x} = (q-\text{zero\_point})\cdot\text{scale}$$

| Format | Bytes per parameter | 7B model |
|---|---:|---:|
| fp32 | 4 | 28 GB |
| fp16 | 2 | 14 GB |
| int8 | 1 | 7 GB |
| int4 | 0.5 | 3.5 GB |


---

## Week 12: INT8, what to remember

- **Per-channel scales** handle outlier rows: 48× smaller error in the Week 12 demo.
- INT8 is **4× smaller than fp32** (2× smaller than fp16). It is **faster** only with **fused int8 kernels** (for example through `torch.compile`).
- Library: **torchao**.

> Quantise to save **memory and bandwidth**. Check accuracy every time.


---

## 📌 Summary: big models, small numbers

- 💾 **16 bytes per parameter** is the starting bill; ZeRO-1/2/3 shard it step by step
- 🧱 **Pipeline** splits the layer stack; the bubble is $(S-1)/(M+S-1)$
- ✂️ **Tensor parallel** splits inside a layer: column split, then row split, one all-reduce
- 🔢 **bf16/fp16** halve the bytes; fp16 needs loss scaling
- 🗜️ **INT8** quarters the bytes (versus fp32); speed needs fused kernels


---

## Week 13: Inference basics

```python
model.eval()
with torch.inference_mode():
    y = model(x)
```

- `eval()` turns off dropout and uses the running BatchNorm statistics.
- `inference_mode()` removes the autograd overhead.

| Metric | Meaning |
|---|---|
| latency (median, p95) | one request: typical, tail |
| throughput | samples/s, requests/s, tokens/s |
| TTFT | time to first token |
| TPOT | time per output token |

> Always **warm up**, and report the first-call time separately.


---

## Week 13: `torch.compile`

**Eager PyTorch launches many small kernels; each one reads and writes memory.**

```python
y = gelu(2*x + 1) * sigmoid(x)     # 5 kernels in eager mode
```

```text
bytes per element (fp32):  eager 44   →   fused 8
```

- **Dynamo** captures the PyTorch graph.
- **Inductor** fuses operations and writes the code (C++ with OpenMP on a CPU, Triton on a GPU).

**Lab result (CPU, 4M floats):** eager **14.2 ms**, compiled **1.7 ms** (about 8.5×). The first call took 880 ms.


---

## Week 13: `torch.compile`, what to watch for

- ⏱️ **first-call compilation cost**: fine for a service, bad for a short script
- ✂️ **graph breaks**: data-dependent Python control flow splits the graph
- 🔁 **recompilation** when shapes, dtypes or devices change

> Speed-up comes mainly from fewer memory reads and writes, and less Python overhead. A big matrix multiply gains almost nothing: its time is already in BLAS.


---

## Week 13: Triton

**A Python-like language for GPU kernels.** We wrote one **block** (program), not one thread.

```python
@triton.jit
def axpb_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                        # which block am I?
    offs = pid * BLOCK + tl.arange(0, BLOCK)      # my elements
    mask = offs < n                               # guard the tail
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, 2.0 * x + 1.0, mask=mask)
```

Every Triton kernel: **pid → offsets → mask → load → compute → store**.


---

## Week 13: Numba CUDA, Triton, `torch.compile`

| | Numba CUDA | Triton | `torch.compile` |
|---|---|---|---|
| You write | one thread | one block | nothing |
| Runs on | NVIDIA | NVIDIA, AMD | CPU, GPU |

- Same kernel as Week 8 (`y = 2x + 1`), written at three levels of control.
- No GPU? `TRITON_INTERPRET=1` runs a Triton kernel on a CPU for learning and correctness.


---

## Week 13: Export and runtimes

![h:290](img/w13-deploy-path.svg)

| Stage | Tool |
|---|---|
| ahead-of-time export | `torch.export` → `.pt2` (AOTInductor), `.pte` (ExecuTorch) |
| vendor-neutral file | **ONNX** (Open Neural Network Exchange) |
| run an ONNX file | **ONNX Runtime**, with execution providers (CPU, CUDA, TensorRT) |
| maximum speed on NVIDIA | **TensorRT** engine |


---

## Week 13: ONNX is a file, not an engine

- **ONNX** is a **file format** (graph, weights, inputs and outputs, opset).
- **ONNX Runtime** executes ONNX files.
- **TensorRT** is NVIDIA's engine builder.

**Benchmark (small CNN, CPU, one run on a shared container):**

| Batch | Eager | `torch.compile` | ONNX Runtime |
|---:|---:|---:|---:|
| 1 | 0.51 ms | 0.49 ms | **0.30 ms** |
| 64 | 21.3 ms | 7.3 ms | **4.9 ms** |

The numbers moved by 10–30% between runs, so we **measured our own model.**


---

## Week 13: KV cache

**Generation:** one forward pass per new token, but earlier tokens never change.

- **Q** (query): what the current token looks for
- **K** (key): what each earlier token can be matched against
- **V** (value): the information an earlier token passes on

The **KV cache** stores K and V of every earlier token, in every layer.

| Phase | What happens | Bound by |
|---|---|---|
| **Prefill** | the whole prompt in one pass; fills the cache | compute → TTFT |
| **Decode** | one token per step; reads weights and cache | memory → TPOT |


---

## Week 13: KV cache memory

$$\text{bytes per token} = 2 \times L \times H_{kv} \times D_{head} \times 2$$

$2$ = K and V; $L$ = layers; $H_{kv}$ = KV heads; $D_{head}$ = head size; last $2$ = bytes in fp16.

```text
Llama-2-7B:  2 × 32 × 32 × 128 × 2 = 524 288 B = 512 KiB per token
Llama-3-8B:  2 × 32 ×  8 × 128 × 2 = 131 072 B = 128 KiB per token  (GQA: 8 KV heads)
```

- GQA (grouped-query attention) shares each KV head between several query heads: **4× less cache**.
- A 4 096-token chat with Llama-3-8B needs 512 MiB of cache.


---

## Week 13: Serving many users

![h:420](img/w13-continuous-batching.svg)

> One GPU, many requests of different lengths: how did we keep every slot busy?


---

## Week 13: Static versus continuous batching

- **Static batching:** a batch runs until its longest request ends; finished slots idle.
- **Continuous batching:** after every decode step, finished requests leave and waiting ones join.

| Scheduler (simulation) | Tokens/s | Slots busy |
|---|---:|---:|
| static | 294 | 44% |
| **continuous** | **608** | **90%** |

The simulation assumes a step-time model; it is not a measured server.


---

## Week 13: PagedAttention and vLLM

**PagedAttention:** the KV cache is split into fixed-size **blocks**, like OS virtual memory.

- a block table maps logical blocks to physical blocks
- little memory is reserved and unused
- more users fit, so throughput rises

**vLLM** combines continuous batching, PagedAttention, prefix caching, quantisation and CUDA graphs.


---

## 📌 Summary: fast inference

- 📏 **Warm up**, then report median and p95, not the fastest run
- 🔗 **`torch.compile`** fuses kernels: fewer bytes, not fewer FLOPs
- 🧱 **Triton** when one custom kernel dominates
- 📦 **ONNX / ONNX Runtime / TensorRT** to leave PyTorch
- 🗝️ **KV cache** + **continuous batching** + **PagedAttention** for LLM serving


---

## 🧪 One notebook, one toy workload, every week

[`week14/review_running_example.ipynb`](week14/review_running_example.ipynb): one small section per week, all on **one toy workload**, the **feed-forward block of a transformer** (`Linear → GELU → Linear`). It runs **without a GPU**; GPU cells switch on when CUDA exists.

| Weeks | The notebook shows |
|---|---|
| 1–2 | profile it; loop vs NumPy vs Numba |
| 3–5 | split a batch over threads, processes and Dask |
| 6, 8–9 | GPU cells (skipped on a CPU); fusion bytes; access patterns |
| 10–11 | `DataLoader` workers; two "ranks" and a ring all-reduce by hand |
| 12 | ZeRO bill, tensor-parallel split, fp16 underflow, INT8 error |
| 13 | `torch.compile`, KV cache, continuous batching |

Open it in Colab: [adaskin/hpc-for-ai-course](https://colab.research.google.com/github/adaskin/hpc-for-ai-course/blob/main/lectures/week14/review_running_example.ipynb).


---

## 🧵 One thread through the whole course

| Week | Bottleneck | Technique | Recurring idea |
|---|---|---|---|
| 1 | the Python interpreter | profile | measure first |
| 2 | Python loops | vectorise, Numba | move work into compiled code |
| 3 | one core | threads, processes | shared state needs synchronisation |
| 4 | the GIL | choose threads or processes | know what blocks |
| 5 | one machine | Dask, Ray | distribution has a cost |
| 6 | one CPU | GPU | memory hierarchy, roofline |


---

## 🧵 One thread, continued: the GPU weeks

| Week | Bottleneck | Technique | Recurring idea |
|---|---|---|---|
| 8–9 | many small kernels, slow memory | fuse, tile | fewer bytes moved |
| 10 | an idle GPU | DataLoader, profiler | keep the GPU fed |
| 11 | one GPU | DDP, FSDP | collectives, sharding |
| 12 | the model is too big | ZeRO, pipeline, tensor, AMP | split memory and computation |
| 13 | slow inference | compile, KV cache, batching | fuse, cache, batch |


---

## 📐 The formula sheet

**Amdahl:** $S(N) = 1 / \big((1-P) + P/N\big)$

**Roofline:** intensity $= \text{FLOPs} / \text{bytes}$; T4 ridge ≈ 25 (fp32), ≈ 200 (fp16)

**Training memory** (mixed-precision Adam): $16$ bytes per parameter

**ZeRO** per GPU: Stage 1: $4P + 12P/N$ · Stage 2: $2P + 14P/N$ · Stage 3: $16P/N$

**Pipeline bubble:** $(S-1)/(M+S-1)$

**Ring all-reduce traffic per GPU:** $2\frac{N-1}{N}S$

**KV cache:** $2 \times L \times H_{kv} \times D_{head} \times 2$ bytes per token (fp16)

**Quantisation:** $q = \text{round}(x/\text{scale}) + \text{zero\_point}$; $\hat x = (q-\text{zero\_point})\cdot\text{scale}$


---

## 🧭 Decision flowchart: training

```text
The model does not fit, or is too slow. What is too big?

  the model states (16 B/param)  --> ZeRO-1/2/3, FSDP, offload
  the stack of layers            --> pipeline parallelism
  one layer                      --> tensor parallelism (inside one machine)
  the bytes per number           --> bf16 / fp16 (AMP) -> FP8 -> INT8

Combine: tensor × pipeline × data = 3D parallelism
```


---

## 🧭 Decision flowchart: inference

```text
Latency or cost too high. Where does the time go?

  many small ops, Python overhead --> torch.compile (fusion)
  one custom op dominates         --> Triton kernel
  must leave PyTorch              --> ONNX / ONNX Runtime
  one NVIDIA GPU, maximum speed   --> TensorRT
  LLM generation                  --> KV cache + continuous batching + PagedAttention
  the model is too large          --> INT8 / weight quantisation
```

> Always measure **median, p95, throughput, memory and correctness** together.


---

## ⚠️ The five mistakes we learned to avoid

1. **Optimising without profiling.** We fixed the wrong thing.
2. **Assuming threads always help.** The GIL blocks Python bytecode: use processes or C extensions.
3. **Passing large arrays through `ProcessPoolExecutor`.** Use `fork` and copy-on-write, `shared_memory`, or file names.
4. **Adding GPUs when the bottleneck is data loading or the serial fraction.** Amdahl still applies.
5. **Reporting the fastest run.** Report the **median and p95 after warm-up**, and check accuracy.


---

## 📝 Practice questions (try them before the next slide)

1. A training step has 95% parallel code. What is the maximum speedup with infinite cores?
2. You pass 100 MB arrays to 8 worker processes with `ex.map`. What happens?
3. A pure-Python tokenizer with 4 threads: faster or slower? Why?
4. NumPy `np.sin` with 4 threads: faster or slower? Why?
5. Model states = 16 GB, 4 GPUs. Which ZeRO stage gives 4 GB per GPU?


---

## 📝 Practice questions, continued

6. A pipeline with 8 stages and 32 micro-batches: what is the bubble?
7. Why does tensor parallelism need NVLink?
8. A tiny gradient in fp16 or bf16: which one underflows?
9. Llama-3-8B (32 layers, 8 KV heads, head size 128): bytes per token?
10. An INT8 model is 4× smaller. Why is it not always 4× faster?


---

## ✅ Practice answers

1. **20×**: $1/(1-0.95) = 20$.
2. About 800 MB is pickled and copied: usually **slower than serial**.
3. **Slower** (or no faster): the GIL lets one thread run bytecode at a time.
4. **Faster**: NumPy releases the GIL inside its C loops.
5. **ZeRO-3**: $16\text{ GB}/4 = 4$ GB.
6. $(8-1)/(32+8-1) = 7/39 \approx$ **18%**.
7. An all-reduce in **every layer**, forward and backward: only NVLink is fast enough.
8. **fp16**: its range is small; bf16 keeps fp32's range.
9. $2 \times 32 \times 8 \times 128 \times 2 =$ **131 072 B = 128 KiB**.
10. Speed needs **fused int8 kernels**; a separate dequantise step moves the bytes again.


---

## 🎓 What we learned to do

- **Profile** a Python or PyTorch workload and find the bottleneck.
- **Vectorise** with NumPy and **JIT** with Numba where vectorising fails.
- Choose **threads or processes** from the GIL.
- Explain the **roofline**: compute-bound or memory-bound?
- **Fuse kernels** with `torch.compile`, and write a **Triton** kernel when needed.
- **Export** a model to ONNX and run it with ONNX Runtime.
- **Train** a model that does not fit on one GPU: ZeRO or FSDP, pipeline, tensor parallelism.
- **Use mixed precision** safely (fp16 with `GradScaler`, or bf16).
- **Quantise** for inference with INT8, and explain per-channel scales.
- **Serve** an LLM with a KV cache, continuous batching and PagedAttention.


---

## 🔭 What comes next

- **Weeks 14–15: project presentations.** Pick your track from the Project 2 brief: A memory-efficient training, B inference, C custom kernels, D AI-directed weight editing, E your own project.
- Whatever the track: a **baseline**, a **profile**, at least two **controlled interventions**, and **measured** results.
- Design for the **Colab T4**: no native bf16, no FP8.

> Profile first, then optimise.


---

## 📚 References: training

- ZeRO: Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, arXiv 1910.02054
- GPipe: Huang et al., arXiv 1811.06965 · Megatron-LM: Shoeybi et al., arXiv 1909.08053
- DeepSpeed: Getting Started · ZeRO tutorial · config reference
- PyTorch: Tensor Parallel tutorial · pipelining docs · AMP recipe
- NVIDIA Transformer Engine FP8 primer · TensorFlow mixed precision guide


---

## 📚 References: inference

- PyTorch: `torch.compile` tutorial · export to ONNX tutorial
- NVIDIA TensorRT Quick Start Guide
- Gholami et al., *A Survey of Quantization Methods for Efficient Neural Network Inference*, arXiv 2103.13630
- vLLM blog post on PagedAttention (June 2023)
- torchao: github.com/pytorch/ao


---

<!-- _class: lead -->
<!-- _paginate: false -->

# Thank You

### Good luck with the projects, and remember: **profile first, then optimise.**

*YZM 513 – İstanbul Medeniyet Üniversitesi – Fall 2026*
