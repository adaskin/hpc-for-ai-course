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

### Week 13: Fast Inference 🚀
### torch.compile · Triton · ONNX Runtime · TensorRT · KV cache · vLLM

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
Week 12     big models, small numbers     model parallelism, ZeRO, AMP, INT8
Week 13     fast inference                compile, Triton, ONNX, KV cache  ← TODAY
Week 14–15  project presentations
```

> 🚀 Training happens once. **Inference runs every time a user asks.**


---
## Learning goals and the road through the lecture

By the end, you should be able to explain and test five different ideas:

1. **Run the existing PyTorch model efficiently:** `eval`, inference mode, `torch.compile`, and your own kernel in Triton.
2. **Move a model to another runtime:** what an ONNX (Open Neural Network Exchange) file contains, and why export needs an example input.
3. **Optimise for specific NVIDIA hardware:** how TensorRT differs from ONNX and ONNX Runtime.
4. **Generate text efficiently:** prefill, decode, and the KV (key-value) cache.
5. **Serve many users:** continuous batching and PagedAttention.

These are not five interchangeable buttons. Each solves a different bottleneck, so we will always ask: **what problem does this tool solve, what does it change, and how do we measure whether it helped?**

---

<!-- _class: lead -->

# 🔁 Review: what we need today


---

## 🧮 Review: the roofline (Weeks 6, 9)

![h:300](img/w09-roofline.svg)

- Left of the ridge the GPU (graphics processing unit) **waits for memory**. T4 ridge: **25** FLOP/byte (floating-point operations per byte) in fp32 (32-bit floats), about **200** in fp16 (16-bit floats) on Tensor Cores
- GELU (Gaussian error linear unit) and other element-wise ops, and LLM (large language model) decoding, sit far left: **move fewer bytes**


---

## 🗄️ Review: where the bytes live (Week 9)

![h:360](img/w09-memory-hierarchy.svg)

- Each **separate** PyTorch op reads its input from VRAM (video RAM, the GPU's own memory) and writes its result back to VRAM
- A **fused** kernel keeps the in-between values in **registers**: that is what `torch.compile` and Triton do today


---

## 🧵 Review: a kernel from Week 8 (Numba CUDA)

```python
from numba import cuda

@cuda.jit
def axpb(x, y):                    # runs once for EVERY thread
    i = cuda.grid(1)               # my element: blockIdx.x * blockDim.x + threadIdx.x
    if i < x.size:                 # the last block may stick out past the end
        y[i] = 2.0 * x[i] + 1.0

threads = 256                                  # threads per block
blocks = (x.size + threads - 1) // threads     # ceil(n / 256) blocks
axpb[blocks, threads](x, y)                    # launch the grid
```

- CUDA (Compute Unified Device Architecture) is NVIDIA's GPU programming platform; Numba CUDA writes CUDA kernels in Python
- You write the work of **one thread**; the GPU runs one copy per element
- Keep this kernel in mind: today we write it again in **Triton**


---

## 🖼️ Review: grid → blocks → threads

![h:430](img/w06-simt-hierarchy.svg)

> With 8 threads per block, thread 0 of block 1 computes element 1 × 8 + 0 = 8 (Week 6).


---

## 🔁 Last week: big models, small numbers

```text
 split the work                      shrink the numbers
 data      different batches         fp16 / bf16   2x less memory, Tensor Cores
 pipeline  different layers          fp16 needs a GradScaler (underflow)
 tensor    a slice of every layer    int8          4x less, a scale per channel

 ZeRO 1 → 2 → 3: shard optimizer states → + gradients → + parameters (= FSDP)
```

- 🫧 Pipeline bubble $\frac{S-1}{M+S-1}$ (S stages, M micro-batches) · ✂️ tensor parallel needs NVLink
- 🗜️ INT8 (8-bit integer) was **4× smaller** always, but **faster only with `torch.compile`**: today we see why


---

## 🤔 Last week's question: the idle chatbot

One user, a 0.5 B-parameter model in fp16 on a T4, generating one token:

| | Per new token |
|---|---|
| bytes read (all weights) | 0.5 B × 2 B ≈ **1 GB** (gigabyte, 10⁹ bytes) |
| arithmetic | 2 FLOPs per weight ≈ **1 GFLOP** (10⁹ FLOPs) |
| time to read at 320 GB/s | ≈ **3 ms** (milliseconds) |
| time to compute at 65 TFLOP/s (10¹² FLOPs per second, fp16) | ≈ **0.015 ms** |

> 📐 Our arithmetic with T4 data-sheet numbers; the KV cache adds more bytes (later today).


---

## 🐢 So the chatbot is memory-bound

- 📉 1 FLOP per byte, far below the ridge (Week 9: **25 FLOP/byte** in fp32, even higher with fp16 Tensor Cores)
- The GPU computes about **0.5%** of the time and waits for memory the rest
- ✅ Fix: serve **many users at once**: the weights are read once per step for the whole batch

```text
 batch 1:   read 1 GB of weights  ->  1 token        3 ms per token
 batch 32:  read 1 GB of weights  ->  32 tokens      up to about 32x, ideally
```

- Batch 32 ≈ 32 FLOP/byte, still below the fp16 ridge (65 TFLOP/s ÷ 320 GB/s ≈ 200). Only **weight** reads are shared: each user's **KV cache** (later today) is read separately

> 🔗 Why serving systems batch, and why INT8 speeds up generation.


---
## One model, four different questions

```text
Can PyTorch execute this model with less overhead?
    -> torch.compile

Must the model run without a PyTorch Python application?
    -> export to ONNX, then execute with ONNX Runtime

Do I need an NVIDIA-specific optimised engine?
    -> TensorRT, possibly using the same ONNX file as input

Am I serving an autoregressive LLM to many users?
    -> KV cache, continuous batching, PagedAttention, vLLM
```

A system can combine these answers. For example, ONNX Runtime can use TensorRT as an execution provider, and vLLM can use compilation and quantisation internally.

**Important:** exporting a model and serving a model are different tasks. Export produces a model artefact; serving manages requests, memory, scheduling, and responses.

---

## 🏁 Training vs inference

| | Training | Inference |
|---|---|---|
| passes | forward + backward + optimizer | **forward only** |
| memory | weights, grads, Adam, activations | weights (+ **KV cache** for LLMs) |
| batch | large and fixed | whatever users send: often **1** |
| goal | samples per second | **latency** (and cost per request) |
| numbers | bf16 (16-bit brain floating point) / fp16 | fp16, **int8**, int4 (4-bit integer) |

- 📏 Report **median and p95 (95th percentile) latency**, and throughput; the next slide defines these metrics
- 💬 For LLMs also report **TTFT** (time to first token) and **TPOT** (time per output token)


---
## Metrics: what exactly are we measuring?

| Metric | Student-friendly definition |
|---|---|
| **Latency** | Time from submitting one request to receiving its result |
| **Median latency** | The middle measured latency; half of calls are faster |
| **p95 latency** | 95% of calls finish within this time; it exposes slow tail cases |
| **Throughput** | Work completed per second: samples/s, requests/s, or tokens/s |
| **TTFT** | Time to first token: request submission to the first generated token |
| **TPOT** | Time per output token after generation has started |
| **First-call time** | Includes one-time work such as compilation or engine initialisation |
| **Steady-state time** | Measured after warm-up, when one-time setup is excluded |

Lower latency and higher throughput are related but not identical. A server can improve total throughput by batching while an individual request waits longer.


---

## 🧠 Primer: inference mode in PyTorch

```python
# 1. Nothing special — full autograd graph built
y = model(x)

# 2. no_grad — skips graph construction, but tensors still know about autograd
with torch.no_grad():
    y = model(x)

# 3. inference_mode — stricter and faster
with torch.inference_mode():
    y = model(x)
```

---
| | Builds graph? | Tensors usable in autograd later? | Speed |
|---|---|---|---|
| default | yes | yes | baseline |
| `no_grad()` | no | yes (can be re-enabled) | faster |
| `inference_mode()` | no | **no** (version counter not bumped) | **fastest** |

---

```python
model.eval()                        # dropout off, BatchNorm uses its running stats
with torch.inference_mode():        # no autograd graph: less memory, less overhead
    y = model(x)
```

> **`model.eval()`** makes the model *behave* correctly at inference (no dropout, fixed BatchNorm stats).
> **`torch.inference_mode()`** makes PyTorch *stop wasting memory and time* on autograd.
> **They are independent, and benchmarks need both** — one for correctness, one for performance.

---

<!-- _class: lead -->

# 🚚 From a trained model to a fast service


---

## 🤔 Question: the model is trained. Now what?

```text
Weeks 10-12: training                                today
model.pt  ─────────────►   ? ? ?   ─────────────►   a user gets an answer in 50 ms
```

**Question:** what has to happen between the saved weights and the answer? Who runs the model, on which machine, for how many users at once?


---

## 🚚 Answer: the deployment path

![h:310](img/w13-deploy-path.svg)

- **Deployment**: put a trained model where users or programs can call it. Each tool today fixes one stage
- The path depends on **where** it runs (a GPU server, a CPU server or a phone; CPU = central processing unit), **which language** calls it, and **how many users** come at once


---

## 🤔 Question: why is eager PyTorch slow for serving?

```python
y = torch.gelu(2 * x + 1) * torch.sigmoid(x)     # Python runs this line for EVERY request
```

```text
every request:  Python ─► ×2 ─► +1 ─► GELU ─► sigmoid ─► ×     5 kernel launches
                each result is written to VRAM and read back by the next kernel
```

**Question:** the model, the weights and the shapes are the same for every request. What could we do **once**, before the requests arrive?


---

## ⚙️ Answer: an ML compiler

An **ML (machine learning) compiler** reads the whole model as a **graph** (operations and their data dependencies), rewrites it, and generates code for one target, **before** the requests arrive.

```text
model code ─► capture a graph ─► optimise the graph ─► generate code ─► run
              (an IR)            fusion, constant      kernels for one
                                 folding, layouts      CPU or GPU
```

- **IR** (intermediate representation): the compiler's own description of the graph, between your Python and the machine code
- **Constant folding**: compute once, at compile time, whatever depends only on constants
- **Fusion** (next slides: five kernels become one) is one of these rewrites


---

## 🧰 ML compilers you will meet

| Compiler | Comes with | Generates code for |
|---|---|---|
| Inductor, inside `torch.compile` | PyTorch | CPUs (C++), GPUs (Triton) |
| XLA (Accelerated Linear Algebra) | JAX, TensorFlow, PyTorch/XLA | CPUs, GPUs, TPUs (tensor processing units) |
| Apache TVM | any framework | CPUs, GPUs, accelerators |
| ONNX Runtime | ONNX files | many devices (later today) |
| TensorRT | NVIDIA | NVIDIA GPUs (later today) |

> XLA README: "an open-source machine learning (ML) compiler for GPUs, CPUs, and ML accelerators". TVM README: "an open machine learning compilation framework".


---

## 🏋️ Not only for inference, but inference helps

ML compilers compile **training** too: JAX trains through XLA, and `torch.compile` also compiles the backward pass. Inference gives them more room:

- **forward only**: no backward graph, no activations kept for later
- **fixed weights**: they can be treated as constants and folded into the code
- **the same graph and shapes on every request**: compile once, reuse millions of times

Next slide: an optimisation that is only correct at inference.


---

## 🧮 Only at inference: fold BatchNorm into the convolution

In `eval()` mode, BatchNorm uses **fixed** statistics, so it is one scale and one shift:

$$\text{BN}(y) = \gamma\,\frac{y-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta,\quad y = Wx + b
\;\Rightarrow\; W' = \frac{\gamma\,W}{\sqrt{\sigma^2+\epsilon}},\;\; b' = \frac{\gamma\,(b-\mu)}{\sqrt{\sigma^2+\epsilon}} + \beta$$

One channel with W = 2, b = 1, γ = 3, β = 0.5, μ = 1, σ² + ε = 4:

```text
two ops:   y = 2x + 1,  then  BN(y) = 3·(y - 1)/2 + 0.5     x = 1:  y = 3,  BN = 3.5
folded:    W' = 3·2/2 = 3,  b' = 3·(1 - 1)/2 + 0.5 = 0.5    x = 1:  3·1 + 0.5 = 3.5  ✓
```

- One op instead of two, one memory trip fewer. In training, μ and σ² change with every batch and W with every step, so this is not allowed

> ONNX Runtime lists "Conv BatchNorm Fusion" among its basic graph optimisations. Inductor's `freezing` option will "inline weights as constants in optimization and run constant folding".


---

<!-- _class: lead -->

# ⚙️ torch.compile: PyTorch's own ML compiler


---
## Before compiling: eager mode, graphs, and kernels

PyTorch's usual **eager mode** executes Python statements one by one:

```python
y = torch.gelu(2 * x + 1) * torch.sigmoid(x)
```

Conceptually, this performs five operations: multiply, add, GELU, sigmoid, multiply.

A **kernel** is the concrete function that performs one operation on the CPU or GPU. Each kernel may read inputs from memory and write an output back to memory.

A **computation graph** records operations and their data dependencies. If the runtime can see several operations together, it may **fuse** them: execute the whole expression in one kernel and keep intermediate values in registers.

`torch.compile` tries to obtain larger graphs and generate efficient kernels. It does not remove the mathematical operations or reduce the model's parameter count.

---

## 🖼️ Fusion: one trip to memory instead of five

![h:440](img/w13-fusion.svg)

> Element-wise ops are memory-bound (Week 9): fewer trips to memory = faster.


---
## What `torch.compile` actually does

`torch.compile` is a **just-in-time compiler** for PyTorch programs. “Just in time” means compilation happens when representative inputs first execute, rather than when you write the function.

```text
Python function / module
        |
        v
Dynamo: capture supported PyTorch operations as graphs
        |
        v
Inductor: optimise and generate machine-specific code
        |
        +--> CPU: generated C++/OpenMP-style loops
        +--> GPU: generated Triton and other GPU kernels
```

You keep the same model and call it with tensors. The first invocation may be slow because the runtime is capturing, optimising, and compiling.

The generated code is cached and reused only while its assumptions—such as device, dtype, control flow, and compatible shapes—remain valid.


---

## 🛠️ Three ways to call it

```python
opt_foo1 = torch.compile(foo)       # a function

@torch.compile                      # a decorator
def opt_foo2(x, y):
    ...

mod1.compile()                      # a module, in place
mod2 = torch.compile(mod2)          # a module, wrapped
```

- Same model, same outputs, no rewrite
- Works for training too (it compiles the backward as well)

> From the official *Introduction to torch.compile* tutorial.


---

## 📊 Our numbers (`01_compile_basics.py`)

`y = gelu(2x + 1) * sigmoid(x)` on 4 M floats (16 MB: megabytes), 4 CPU threads:

| | ms per call |
|---|---:|
| eager (5 kernels) | 14.2 |
| `torch.compile` (1 fused loop) | **1.7** (8.5×) |
| first compiled call (includes compiling) | 880 |

- Tutorial: "`torch.compile` takes extra time to compile the model on the first few executions"
- Tutorial: "Speedup mainly comes from reducing Python overhead and GPU read/writes"
- ⏱️ Compilation is a **warm-up cost**, not steady-state inference time. It can be acceptable for a long-running service **if** nothing recompiles; it matters for short scripts or cold starts


---

## 🖼️ What happens inside

![h:430](img/w13-compile-stack.svg)

> **Dynamo** captures PyTorch operations from Python into graphs. **Inductor** lowers those graphs to generated CPU code or, on supported GPUs, Triton kernels. **Triton** is a Python-based language for writing GPU kernels; you do not need to write Triton yourself here.


---

## 🔬 The code Inductor wrote for our CPU

```cpp
extern "C"  void  kernel(const float* in_ptr0, float* out_ptr0)
{
    #pragma omp parallel                      // threads (Week 3-4)
    {
        #pragma omp for
        for(int64_t x0=0; x0<4000000L; x0+=16L)  // 16 floats at once: SIMD
        {
            auto tmp0 = Vectorized<float>::loadu(in_ptr0 + x0, 16);
            auto tmp3 = tmp0 * Vectorized<float>(2.0);
            auto tmp6 = tmp3 + Vectorized<float>(1.0);
            ...                               // gelu, sigmoid, *: in registers
```

- 🔁 One loop, **one load, one store**: everything in between stays in registers; on a GPU it becomes a **Triton** kernel
- `omp`: OpenMP (Open Multi-Processing) threads; `Vectorized<float>`: SIMD (single instruction, multiple data)

> Printed by `01_compile_basics.py` with `run_and_get_code` (shortened).


---

## 🧱 Graph breaks

```python
def g(x):
    y = x.sin()
    if y.sum() > 0:          # depends on the DATA: Dynamo stops
        return y.cos()
    return y.tan()

torch._dynamo.explain(g)(torch.randn(10))   # graphs: 2, breaks: 1
```

- Dynamo handles unsupported Python "by interrupting compilation, running the unsupported code" in plain Python
- Each break = smaller graphs = less fusion, more overhead
- A GPU tensor converted to a Python Boolean can also force a host synchronisation, so data-dependent branches may cost more than compilation overhead alone
- 🔎 See them: `torch._logging.set_logs(graph_breaks=True)` or `TORCH_LOGS=graph_breaks`

> Quotes from the *Introduction to torch.compile* tutorial.


---

## 🔁 Recompilation

New input shape → new compile? One observed run from `01_compile_basics.py`, counting Dynamo's graphs (behaviour depends on PyTorch version and dynamic-shape settings):

| Input size | Time | Graphs compiled |
|---:|---:|---|
| 1000 | 30 ms | 1 (new) |
| 1000 | 0.1 ms | 1 |
| 2000 | 62 ms | 2 (new: size becomes **symbolic**) |
| 3000, 4000 | 0.1 ms | 2 (reused) |

- ⚠️ A new dtype, device, control-flow path, or unsupported shape pattern can trigger another compilation
- Serving tip: **pad requests to a few fixed sizes**, or warm up every size before going live
- Tutorial troubleshooting: "Is your code recompiling excessively?"


---

## 🎛️ Modes

```python
torch.compile(model, mode="reduce-overhead")
```

| Mode | What it does (docstring) |
|---|---|
| `"default"` | "a good balance between performance and overhead" |
| `"reduce-overhead"` | "reduces the overhead of python with CUDA graphs, useful for small batches" |
| `"max-autotune"` | Triton or template matmuls, autotuned; CUDA graphs on GPU |

- 📦 **CUDA graphs**: record a sequence of GPU kernel launches once, then replay it with less CPU launch overhead
- CUDA graphs are most effective with stable execution patterns; changing shapes and dynamic control flow can limit their use
- Good for batch-1 inference, where launch overhead dominates

> From the `torch.compile` docstring in PyTorch 2.15.


---
## When compilation helps—and when it does not

Compilation is most promising when the model has:

- many small element-wise operations that can be fused;
- significant Python or kernel-launch overhead;
- repeated calls with stable shapes, dtypes, and control flow.

It may help little when:

- almost all time is already inside a large optimised BLAS (Basic Linear Algebra Subprograms) or cuDNN (CUDA Deep Neural Network library) operation;
- every call follows a different Python branch or unsupported operation;
- the program runs only once, so compilation cost dominates;
- graph breaks leave only tiny compiled regions.

Before moving on, check three measurements separately: **first-call time, warmed-up latency, and number of compilations**.

---

## 📌 Summary: torch.compile

```text
eager      t1 = 2x   t2 = t1 + 1   t3 = GELU(t2)   t4 = sigmoid(x)   y = t3 · t4
           5 kernels: every t is written to VRAM and read back

compiled   x ─► [ 2x, +1, GELU, sigmoid, · in ONE kernel ] ─► y
           1 kernel: read x once, write y once
```

```python
model = torch.compile(model)     # same model, same outputs
y = model(x)                     # 1st call: capture + compile (slow); later calls: fast
```

| Watch out for | Why | What to do |
|---|---|---|
| the first call | it compiles (880 ms in our run) | warm up before timing |
| graph breaks | Python the compiler cannot follow | `TORCH_LOGS=graph_breaks` |
| recompiles | a new shape or dtype | pad to a few sizes, warm them up |


---

<!-- _class: lead -->

# 🔱 Triton: writing the GPU kernel yourself


---

## 🤔 Question: we already have two ways to get a GPU kernel

```text
Week 8   Numba CUDA      you write everything, one THREAD at a time:
                         index, bounds check, shared memory, coalescing
Today    torch.compile   you write nothing: the compiler fuses and writes the kernel
```

**Question:** your model has a new operation that `torch.compile` does not fuse well, and a hand-tuned CUDA kernel would take days. Is there something **in between**?


---

## What is Triton?

**Answer:** **Triton**, a language and compiler for GPU kernels, written in Python. Like Numba CUDA, **you** write the kernel; unlike Numba CUDA, you write it for a whole **block** of elements, and the compiler handles the threads inside the block.

You have already used it: on a GPU, Inductor (inside `torch.compile`) writes its fused kernels in Triton.

Why write a kernel yourself?

- a new operation with no library kernel (a new attention or quantisation variant)
- one hot operation that the compiler does not fuse well
- Project 2, Track C (custom kernels)

> ⚠️ Not **NVIDIA Triton Inference Server**, the serving product from Week 4: same name, different tool.


---

## 🖼️ Three routes to a GPU kernel

![h:450](img/w13-kernel-routes.svg)

> Numba CUDA and Triton: **you** write the kernel. `torch.compile`: Inductor writes a **Triton** kernel for you (on a CPU, a C++ loop).


---

## 🆚 Numba CUDA vs Triton vs torch.compile

| | Numba CUDA | Triton | `torch.compile` |
|---|---|---|---|
| who writes the kernel | you | you | Inductor |
| you write the work of | one **thread** | one **block** | nothing: plain PyTorch |
| my element(s) | `cuda.grid(1)` | `pid*B + tl.arange(0,B)` | – |
| bounds check | `if i < n:` | `mask = offs < n` | – |
| shared memory | you (Week 9) | the compiler | the compiler |
| runs on | NVIDIA | NVIDIA, AMD | CPUs, GPUs |

> Triton's guide: CUDA is "Scalar Program, Blocked Threads"; Triton is "Blocked Program, Scalar Threads". AMD: Advanced Micro Devices.


---

## 🖼️ One thread per element vs one program per block

![h:440](img/w13-cuda-vs-triton.svg)

> The same tiny run as `05_triton_kernels.py`: 10 elements, block size 4, so 3 blocks (CUDA) or 3 programs (Triton). The last one has 2 empty slots.


---

## 🧩 The review kernel `y = 2x + 1`, now in Triton

```python
import triton
import triton.language as tl

@triton.jit                                    # compiled for the GPU at the first launch
def axpb_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):   # runs once per PROGRAM
    pid = tl.program_id(0)                     # which program am I?  (Numba: block index)
    offs = pid * BLOCK + tl.arange(0, BLOCK)   # ALL my indices at once: a vector
    mask = offs < n                            # True where the index is real (Numba: if i < n)
    x = tl.load(x_ptr + offs, mask=mask)       # read BLOCK numbers in one statement
    tl.store(y_ptr + offs, 2.0 * x + 1.0, mask=mask)   # (Numba: y[i] = 2.0 * x[i] + 1.0)

axpb_kernel[(triton.cdiv(n, 256),)](x, y, n, BLOCK=256)  # grid = how many programs
```

- Same maths as Numba's `axpb`; the difference is **one index vs a vector of indices**
- `BLOCK: tl.constexpr` is fixed when the kernel compiles, so it can be a vector length


---

## 🔍 Line by line, with n = 10 and BLOCK = 4

`triton.cdiv(10, 4)` = **3 programs**. Program 2 runs:

```text
pid  = 2
offs = 2*4 + [0, 1, 2, 3]   = [8, 9, 10, 11]
mask = offs < 10            = [T, T, F, F]
x    = load(x_ptr + offs)   = [x8, x9, -, -]       masked lanes are not loaded
store(y_ptr + offs, 2x+1)  -> y8 and y9 written; 10 and 11 untouched
```

| Numba CUDA | Triton |
|---|---|
| 3 blocks × 4 threads; each thread computes **one** `i` | 3 programs; each computes **4** offsets |
| `if i < n:` idles 2 threads | `mask` switches off 2 lanes |

> Part 1 of `05_triton_kernels.py` prints who owns each element: `[0, 0, 0, 0, 1, 1, 1, 1, 2, 2]`.


---

## 🛠️ Vector add: the official first tutorial, same pattern

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)                       # which program am I?
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)  # the block I own: a vector of indices
    mask = offsets < n_elements                       # the last block may stick out
    x = tl.load(x_ptr + offsets, mask=mask)           # load the whole block at once
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)
```

- A tensor argument is "implicitly converted into a pointer to its first element"
- `BLOCK_SIZE: tl.constexpr` is known at compile time, so it can be used as a shape
- No loop over elements and no `if`: the **mask** replaces CUDA's `if (i < n)`

> From Triton's *Vector Addition* tutorial; also part 2 of `week13/05_triton_kernels.py`.


---

## 🚀 Launching it: the grid

```python
def add(x, y):
    output = torch.empty_like(x)                      # preallocate the output
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)   # how many programs
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output                                     # asynchronous, like a CUDA launch
```

**Worked numbers** (the tutorial's size, deliberately not a multiple of 1024):

- n = 98 432, `BLOCK_SIZE` = 1024 → `cdiv(98432, 1024)` = **97 programs**
- programs 0–95 are full: 96 × 1024 = 98 304 elements
- program 96 has 98 432 − 98 304 = **128** real elements; the mask switches off the other 896

Check it as the tutorial does: `(add(x, y) - (x + y)).abs().max()` prints `0.0`


---

## 🔗 Our running example as one Triton kernel

`y = gelu(2x + 1) * sigmoid(x)`: the same skeleton as `axpb_kernel`; only the maths in the middle changes.

```python
@triton.jit
def fused_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)                               # the same first four
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)     # lines as axpb_kernel
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)                   # read x ONCE
    z = x * 2.0 + 1.0                                         # eager ops 1-2: 2x + 1
    gelu = 0.5 * z * (1.0 + tl.erf(z * 0.7071067811865476))   # op 3: GELU (0.707 = 1/√2)
    sig = 1.0 / (1.0 + tl.exp(-x))                            # op 4: sigmoid(x)
    tl.store(out_ptr + offsets, gelu * sig, mask=mask)        # op 5: multiply; write y ONCE
```


---

## 🔗 What the fused kernel saves

```text
eager PyTorch    5 kernels    x -> t1 -> t2 -> t3 --+
                              x -> t4 --------------+--> y     every t: to VRAM and back
fused (Triton)   1 kernel     x -> registers -> y              read x once, write y once
```

- Bytes per element (fp32): eager **44**, fused **8** (counted at the end of the lecture)
- GELU here is PyTorch's exact default, $\tfrac{1}{2}z\,(1 + \text{erf}(z/\sqrt{2}))$; max \|error\| against PyTorch is 1.2e-06 (fp32 rounding)
- `torch.compile` writes a kernel like this for you. See it on a GPU: `TORCH_LOGS=output_code python 01_compile_basics.py`


---

## 🧪 No GPU? Run Triton on the CPU

```python
import os
os.environ["TRITON_INTERPRET"] = "1"     # must come before `import triton`
import triton
```

- Kernels are "simulated by the interpreter using numpy equivalents"; `print()` works inside them
- Good for learning and checking correctness; not for timing, since programs run one after another
- `05` and `06` switch it on when there is no GPU; on a GPU they time with `triton.testing.do_bench`

> ⚠️ Triton's README lists NVIDIA "Compute Capability 8.0+"; the T4 is 7.5. PyTorch allows 7.0+, and our kernels compiled for the T4 (`sm_75`) with Triton 3.9. fp32 and fp16 are fine; bf16 is not (Week 12).


---

## Where Triton fits

| You want | Reach for |
|---|---|
| a faster PyTorch model, no new code | `torch.compile` (it writes Triton for you) |
| one custom operation, still in Python, block by block | Triton |
| per-thread control in Python, a CPU simulator for learning | Numba CUDA (Week 8) |
| full control of threads, shared memory and warps | CUDA C++ (Weeks 8–9) |

All of them can run **inside PyTorch**, on PyTorch tensors. At the end of the lecture we put every GPU tool of the course side by side on one kernel.


---

## 📌 Summary: Triton

```text
Numba CUDA     you write one THREAD    i = cuda.grid(1)                   if i < n: ...
Triton         you write one BLOCK     offs = pid*B + tl.arange(0, B)     mask = offs < n
torch.compile  you write nothing       Inductor writes the Triton kernel for you
```

Every Triton kernel today had the same six steps:

```text
who am I (pid) ─► my offsets ─► mask ─► load ─► compute ─► store
```

- Launch: `kernel[(triton.cdiv(n, B),)](...)`: the grid is the **number of programs**
- No GPU: `TRITON_INTERPRET=1` runs it on the CPU, for learning and checking
- Write one when a custom op dominates and `torch.compile` does not fuse it well

The next section addresses a different requirement: using the model in another language, runtime, or deployment environment.


---

<!-- _class: lead -->

# 📦 A portable model: ONNX


---
## Why would we export a model at all?

A trained PyTorch model normally needs PyTorch and a compatible Python environment. That is convenient for research, but deployment can have different constraints:

- the application is written in C++, C#, Java, or JavaScript;
- the target is a mobile device, web browser, or edge device;
- the production environment should not install the full training stack;
- a hardware vendor provides its own optimised inference runtime;
- a standard model artefact must move between teams and tools.

Exporting creates a **deployment artefact** from the trained model.

ONNX is one common artefact format. It addresses portability and interoperability; it does **not** automatically guarantee a speed-up. Performance still depends on the runtime, hardware, supported operators, and graph optimisations.


---
## What is ONNX?

**ONNX** stands for **Open Neural Network Exchange**.

It is an **open standard for representing a machine-learning model**, not a Python library that trains the model and not a hardware accelerator.

An ONNX model describes:

- a graph of operators: convolution, matmul, ReLU (rectified linear unit);
- named inputs and outputs, with data types and shape information;
- tensors flowing between graph nodes;
- learned weights, usually stored as graph initialisers or external tensor data;
- metadata such as the ONNX operator-set version.

Think of the `.onnx` file as a **portable model description plus its learned parameters**. Something still has to execute that description.


---
## ONNX is a file format—not an execution engine

This distinction prevents three common misunderstandings:

| Statement | Correct view |
|---|---|
| “ONNX runs my model.” | An engine such as **ONNX Runtime** executes the graph. |
| “ONNX is always faster than PyTorch.” | The same model may be faster, slower, or unchanged; benchmark it. |
| “Exporting changes the learning algorithm.” | Export captures the trained inference computation; it does not retrain the model. |
| “An ONNX file works everywhere without checks.” | The runtime must support the model's operators, opset (operator-set version), shapes, and data types. |
| “I no longer need to validate outputs.” | Always compare exported outputs with the original model on representative inputs. |

The original model remains useful as the correctness reference. Keep the export script and dependency versions with the generated file.


---
## ONNX, ONNX Runtime, and TensorRT are different layers

```text
ONNX
  an open model format: graph + weights + interface metadata
          |
          v
ONNX Runtime
  an inference engine that loads and executes an ONNX model
          |
          v
Execution providers
  backends such as CPU, CUDA, TensorRT, OpenVINO, CoreML, DirectML
          |
          v
Hardware
  CPU, NVIDIA GPU, Intel accelerator, Apple device, ...
```

**TensorRT** is NVIDIA's optimisation and runtime toolkit. It can consume ONNX, select kernels and precision, and build an optimised **engine** for a target environment.

So “ONNX vs TensorRT” is usually the wrong comparison. A common path is **PyTorch -> ONNX -> ONNX Runtime with TensorRT provider**.

---

## 🖼️ Three roads to a faster model

![h:440](img/w13-export-paths.svg)


---
## The export workflow, before looking at the code

1. Put the model in evaluation mode with `model.eval()`.
2. Create an **example input** with the correct device, dtype, and shape.
3. Call the exporter. It executes or captures the model to discover the operator graph.
4. Mark dimensions that should vary—often the batch dimension—as dynamic.
5. Save the `.onnx` file.
6. Load it in the target runtime and inspect input/output names.
7. Compare outputs with PyTorch, then benchmark with representative inputs.

The example input is not training data and is not stored as the model's only allowed input forever. It tells the exporter what a valid invocation looks like.

Fixed shapes are easiest to optimise. Dynamic shapes are more flexible but can restrict some optimisations or require extra runtime work.


---
## Export PyTorch to ONNX

```python
import torch

model = make_cnn().eval()                  # defined in week13/02_benchmark.py
example = torch.randn(2, 3, 32, 32)        # batch, channels, height, width
batch_dim = torch.export.Dim("batch")     # this dimension may change

onnx_program = torch.onnx.export(
    model,
    (example,),                            # a tuple of positional model inputs
    dynamo=True,                           # use PyTorch's Dynamo-based exporter
    dynamic_shapes=({0: batch_dim},),
)
onnx_program.save("cnn.onnx")
```

- `(example,)` is a one-element tuple because this model has one input.
- `dynamo=True` selects the exporter; you do **not** need to call `torch.compile` first.
- The file represents the model. It has not been executed on a user's request yet.


---
## Execute the file with ONNX Runtime

```python
import onnxruntime as ort

session = ort.InferenceSession(
    "cnn.onnx", providers=["CPUExecutionProvider"]
)
input_name = session.get_inputs()[0].name  # read the interface from the file

x = torch.randn(1, 3, 32, 32)              # dynamic batch is now 1
y_ort = session.run(None, {input_name: x.numpy()})[0]

with torch.inference_mode():
    y_torch = model(x)
torch.testing.assert_close(
    torch.from_numpy(y_ort), y_torch, rtol=1e-4, atol=1e-4
)
```

`InferenceSession` loads and prepares the graph. `run` accepts NumPy arrays keyed by ONNX input names; `None` requests all outputs.

For a GPU, use a compatible ONNX Runtime build, place the original model and example input correctly for export, and select the CUDA or TensorRT provider.


---
## Opsets, dynamic shapes, and exporter limitations

An **opset** is a versioned specification of ONNX operators and their behaviour. A model exported with a newer opset may require a runtime that supports that version. Usually you choose a supported default rather than changing it arbitrarily.

A **dynamic shape** marks a dimension that can vary between calls:

```text
fixed export:   input = [2, 3, 32, 32]
dynamic batch:  input = [batch, 3, 32, 32]
```

Dynamic batch does not make every dimension dynamic; height, width, and channels remain fixed here.

Export can become difficult when Python control flow depends on tensor values, custom operators have no ONNX equivalent, or shapes change in unsupported ways. Possible remedies include simplifying control flow, writing a custom runtime operator, keeping part of the application in the original framework, or choosing another export path.


---

## 🔌 Execution providers

```python
providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
session = onnxruntime.InferenceSession("model.onnx", providers=providers)
```

- An **execution provider** is the backend that executes supported graph nodes on particular hardware
- The list is a **priority order**: each supported part of the graph goes to the first provider that can handle it; unsupported nodes may fall back to another provider
- Same file, different hardware: CPU, CUDA, TensorRT, OpenVINO (Intel's Open Visual Inference and Neural network Optimization), CoreML (Apple), DirectML (Windows' Direct Machine Learning)
- GPU: `pip install onnxruntime-gpu`
- `session.get_providers()` reports the session's provider order; inspect logs as well when you need to confirm that a particular node did not fall back to CPU

> Provider names from the ONNX Runtime documentation; our runs used only `CPUExecutionProvider`.


---
## A provider list is not proof of full GPU execution

```python
providers = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]
```

If a node is unsupported by TensorRT, ONNX Runtime may place it on CUDA or CPU. The model can still be correct, but transfers and fallback kernels can erase the expected speed-up.

Check all of the following:

- installed package and available providers;
- session provider priority and runtime logs;
- operator compatibility and opset;
- numerical agreement with the original model;
- end-to-end latency, including host–device transfers;
- the shapes and batch sizes used in production.

**Deployment optimisation is an experiment, not a file-extension change.**


---

## 🏎️ TensorRT (NVIDIA)

- "an SDK that takes a trained deep learning model and turns it into a fast, GPU-specific program" (SDK: software development kit)
- "The builder picks the fastest available GPU kernel ... for each layer in your network"; you **select a precision** (fp16, int8, ...)
- Ways in (API: application programming interface): from ONNX ("using the TensorRT API or `trtexec`"), **Torch-TensorRT** ("model conversion and a high-level runtime API"), or ONNX Runtime's TensorRT provider
- A TensorRT **engine** is the optimised, executable plan built from a model; it is not the portable ONNX file
- ⚠️ Engines are tied to a target environment and build configuration. GPU architecture, TensorRT/CUDA versions, precision, and shape profiles can require a rebuild
- For variable input shapes, configure optimisation profiles and benchmark every expected shape range

> Quotes from the TensorRT *Quick Start Guide*. Not run here (no GPU).


---
## Why add TensorRT after ONNX?

ONNX Runtime provides a portable execution layer. TensorRT adds aggressive NVIDIA-specific optimisation.

The builder can inspect the graph and target GPU, choose kernels, fuse operations, and select supported lower-precision execution. The resulting engine is then loaded for inference.

```text
portable ONNX model + target GPU + precision + shape profiles
                         |
                         v
                 TensorRT build step
                         |
                         v
                optimised engine file
```

Use TensorRT when its measured end-to-end benefit justifies a more hardware-specific build and deployment process. Do not use it merely because the model is already in ONNX format.


---
## Choose a runtime from the requirement

| Requirement | Reasonable first experiment |
|---|---|
| Keep the current PyTorch application | Eager baseline, then `torch.compile` |
| Run on CPU or across several languages | ONNX + ONNX Runtime |
| Use an NVIDIA GPU with a supported graph | ONNX Runtime CUDA provider |
| Need NVIDIA-specific graph/precision optimisation | TensorRT directly or through ONNX Runtime |
| Frequently changing research code | Keep eager/compile until export stabilises |
| Unsupported custom operators | Simplify/export custom operators, or keep a hybrid application |

For every option, keep the same evaluation data and correctness check. A fast runtime that calls the wrong operators or silently falls back is not a successful optimisation.

---

<!-- _class: lead -->

# 🧪 The benchmark: eager vs compile vs ONNX


---
## A fair benchmark: keep everything else fixed

To compare eager, compiled, and ONNX execution:

1. Use the **same trained weights**, input tensors, batch sizes, device, and precision.
2. Call `eval()` and disable gradient recording for every PyTorch path.
3. Warm up each runtime; report compilation/export separately from steady-state latency.
4. On a GPU, synchronise around timing so asynchronous work is actually complete.
5. Repeat enough calls; report median and tail latency, not only the fastest call.
6. Fix and report CPU thread counts where relevant.
7. Compare outputs with an explicit numerical tolerance.
8. Record hardware and software versions.

The lab's first-call column and median column answer different questions. Do not mix them when calculating speed-up.


---

## 🛠️ `02_benchmark.py`: the core

```python
model = make_cnn().eval()

def eager(x):
    with torch.inference_mode():
        return model(x)

compiled_model = torch.compile(model)

def compiled(x):
    with torch.inference_mode():
        return compiled_model(x)

onnx_program = torch.onnx.export(model, (example,), dynamo=True,
                                 dynamic_shapes=({0: torch.export.Dim("batch")},))
onnx_program.save(path)
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
onnxrt = lambda x: session.run(None, {in_name: x.numpy()})[0]
```

- `Dim("batch")`: one ONNX file for **any** batch size
- `session.run(None, ...)` requests all model outputs; the dictionary key must match the ONNX input name
- Timing: warm up, then the **median** of 50 calls; outputs checked with `assert_close`
- The full script also selects input names and devices; this slide shows only the central calls


---

## 📊 Results: a small CNN (554 k parameters)

4 CPU threads, PyTorch 2.15, ONNX Runtime 1.29:

| Batch | Runtime | First call | Median | Samples/s | Speed-up |
|---:|---|---:|---:|---:|---:|
| 1 | eager | 0.04 s | 0.51 ms | 1 959 | 1.0× |
| 1 | `torch.compile` | 0.91 s | 0.49 ms | 2 052 | 1.05× |
| 1 | ONNX Runtime | 0.001 s | **0.30 ms** | 3 298 | **1.7×** |
| 64 | eager | 0.06 s | 21.3 ms | 3 010 | 1.0× |
| 64 | `torch.compile` | 0.20 s | 7.3 ms | 8 780 | 2.9× |
| 64 | ONNX Runtime | 0.01 s | **4.9 ms** | 12 936 | **4.3×** |

- All three outputs agree within `rtol = atol = 1e-4`; this is a numerical tolerance, not bit-for-bit equality
- These are CPU results on one shared container. Do not assume the same ranking on a GPU
- ONNX export took 1.5 s; the file is 2.1 MiB (mebibytes, 2²⁰ bytes each)


---

## 🤷 Results: an MLP of big matmuls (5.3 M parameters)

| Batch | eager | `torch.compile` | ONNX Runtime |
|---:|---:|---:|---:|
| 1 | 0.41 ms | 0.39 ms | 0.36 ms |
| 64 | 2.52 ms | 2.59 ms | 2.29 ms |

- 🧮 Almost **no gain**: the time is in big matmuls, and those already call the best BLAS kernels (Week 2)
- 🧩 The CNN (convolutional neural network) gained because conv + BatchNorm + ReLU and the small ops get **fused**
- 📏 Lesson: **measure your own model**. Compilers remove overhead and memory trips, not FLOPs

> One run each on a shared container (`--model mlp` for this table): numbers move by 10–30% between runs.


---

## 📌 Summary: ONNX, runtimes and the benchmark

```text
export   torch.onnx.export(model, (example,), dynamo=True)  ─►  model.onnx (graph + weights)
run      ort.InferenceSession("model.onnx", providers=[...])
where    CPUExecutionProvider · CUDAExecutionProvider · TensorrtExecutionProvider
```

| | What it is | Use it when |
|---|---|---|
| `torch.compile` | a compiler inside PyTorch | you stay in Python and PyTorch |
| ONNX | a **file format** | the model must leave PyTorch |
| ONNX Runtime | an **engine** that runs ONNX files | C++, C#, Java, JS (JavaScript), CPU servers |
| TensorRT | NVIDIA's **engine builder** | an NVIDIA GPU, maximum speed |

- 📏 Our CPU benchmark: the CNN gained (fusion), the big-matmul MLP (multilayer perceptron) almost nothing: **measure your own model**


---

<!-- _class: lead -->

# 💬 Serving LLMs


---
## From one forward pass to a generated sequence

The CNN and MLP benchmarks produce an output in one model call. An autoregressive language model is different:

```text
prompt tokens
    -> model -> token 1
    -> model -> token 2
    -> model -> token 3
    -> ... until an end condition
```

Each new token depends on the sequence before it. Naively recomputing the whole prefix for every token repeats work.

LLM serving therefore introduces two questions that did not appear in the CNN benchmark:

1. How do we reuse earlier attention computations? **KV cache.**
2. How do we keep GPUs busy when requests arrive and finish at different times? **Continuous batching.**

First we separate the two phases of generation: prefill and decode.

---

## 🖼️ Prefill and decode

![h:370](img/w13-prefill-decode.svg)

- **Prefill**: process the prompt's tokens, build the initial KV cache, and produce the first new token; usually compute-bound and closely related to **TTFT**
- **Decode**: each iteration uses the latest token and the cache to produce one more token; usually memory-bandwidth-bound and closely related to **TPOT**
- A request alternates no further: it has one prefill phase followed by many decode iterations


---
## Attention vocabulary: query, key, and value

For each token position, a transformer attention layer constructs three vectors:

- **Query (Q):** what the current token is looking for.
- **Key (K):** what each earlier token can be matched against.
- **Value (V):** the information copied from an earlier token when attention selects it.

At a high level:

```text
attention scores = compare current Q with earlier K vectors
output           = weighted mixture of earlier V vectors
```

When generation advances by one token, earlier tokens have not changed. Their K and V vectors for a given layer can therefore be reused instead of recomputed.

The **KV cache** stores these per-layer K and V tensors for the sequence. Queries still need to be computed for the new token.

---

## 🖼️ The KV cache

![h:430](img/w13-kv-cache.svg)

- Attention for the new token needs the **keys and values of every earlier token**
- They do not change: compute them once, **keep them**


---
## Why caching avoids repeated work

Suppose the prompt is `A B C`, and generation produces `D`, then `E`.

```text
Without a cache:
  produce D: process A B C
  produce E: process A B C D       <- A B C are recomputed

With a KV cache:
  prefill:   process A B C, save K/V for A B C
  produce D: use prompt computation and saved K/V
  produce E: process only D, append its K/V, attend to A B C D
```

The exact implementation processes the first output token at the end of prefill, but the principle is the same: **each earlier token's K/V is computed once per layer**.

Caching exchanges memory for less repeated computation. It does not make attention free: a new query still reads an increasingly long cache.


---

## 🛠️ The KV cache in code: the core lines

```python
def forward(self, x, cache=None):
    T = x.shape[1]       # x: (B, T, D); T = new token positions in this call
    q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)   # x: the NEW token(s)
    ...
    if cache is not None:
        if "k" in cache:                               # append to what we kept
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        cache["k"], cache["v"] = k, v
    a = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
```

- Prefill: run the whole prompt once, filling the cache
- Decode: feed **one token**, attend to the cache
- This is an abridged cache excerpt: the full script reshapes Q/K/V into heads, finishes the transformer block, and returns the cache

> Full tiny decoder: `week13/03_kv_cache.py`


---

## 📊 With and without the cache

Tiny decoder (3.9 M parameters, 4 layers), prompt 32, 480 new tokens, CPU:

| Sequence length t | ms per token, no cache | ms per token, KV cache |
|---:|---:|---:|
| 40 | 2.3 | 0.69 |
| 256 | 7.5 | 0.84 |
| 504 | 12.6 | 0.87 |

- ✅ **Same tokens** with and without the cache (greedy decoding)
- Total: 3.8 s → 0.39 s (**9.8×**); without the cache the cost per token **grows with t**


---
## 🤔 Question: same size, four times less cache?

| Model | Layers | Attention heads | Head width | KV cache per token (fp16) |
|---|---:|---:|---:|---:|
| Llama-2-7B | 32 | 32 | 128 | **512 KiB** |
| Llama-3-8B | 32 | 32 | 128 | **128 KiB** |

Same number of layers, same number of attention heads, similar size. (KiB = kibibyte = 2¹⁰ = 1 024 bytes.)

**Question:** why does Llama-3-8B store **4× less** cache per token? To answer it we need one more word of attention vocabulary: **heads**.


---

## Attention heads, and sharing them (GQA)

- **Heads:** attention runs as **H** small attentions in parallel. Each head has its own Q, K and V vectors of width $D_{head} = D / H$ (Llama: 4096 / 32 = 128), so each head can look for a different pattern
- **Multi-head attention (MHA):** every query head has its own key/value head: $H_{kv} = H$ (Llama-2-7B: 32)
- **Grouped-query attention (GQA):** a group of query heads **shares** one key/value head: $H_{kv} < H$ (Llama-3-8B: 32 query heads, **8** key/value heads)

```text
MHA:   q1 q2 q3 q4              GQA:   q1 q2 q3 q4
       k1 k2 k3 k4                     k1    k2       one K/V head per 2 query heads
```

**Answer:** the cache stores K and V for each **key/value** head: 32 → 8 heads is **4× less** cache.


---
## KV-cache memory: one worked calculation

For one sequence and FP16/BF16 storage:

$$\text{bytes/token} = 2 \times L \times H_{kv} \times D_{head} \times 2$$

- first `2`: one tensor for **K** and one for **V**;
- `L`: number of layers;
- `H_kv`: number of key/value heads (previous slide);
- `D_head`: dimensions per head;
- final `2`: bytes per 16-bit value.

For Qwen2.5-0.5B: $2 \times 24 \times 2 \times 64 \times 2 = 12{,}288$ bytes = **12 KiB per token**.

Then:

$$\text{cache bytes} = \text{bytes/token} \times \text{tokens/sequence} \times \text{sequences}$$

Weights, activations, allocator overhead, and serving buffers still need separate memory.


---

## 💾 The price: cache memory

For one sequence, bytes per token $= 2 \times \text{layers} \times \text{KV heads} \times \text{head dim} \times 2$ bytes (fp16). Multiply by cached tokens and concurrent sequences:

| Model | Layers | KV heads | Head dim | Per token | 2 048 tokens | 32 users |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 24 | 2 | 64 | 12 KiB | 0.02 GiB | 0.8 GiB |
| Llama-3-8B | 32 | 8 | 128 | 128 KiB | 0.25 GiB | 8 GiB |
| Llama-2-7B | 32 | 32 | 128 | 512 KiB | 1.0 GiB | 32 GiB |
| LLaMA-13B | 40 | 40 | 128 | 800 KiB | 1.56 GiB | 50 GiB |

- vLLM blog: the KV cache "Takes up to 1.7GB for a single sequence in LLaMA-13B"
- 🧠 Fewer **KV heads** (grouped-query attention) is why newer models need less

> GiB = gibibyte = 2³⁰ bytes ≈ 1.07 GB. Configs from the models' published `config.json` files; sizes computed by `03_kv_cache.py`.


---

## 🤔 Question: the request that finished early

A server decodes **8 requests** together (8 "slots"). One request needs **9** output tokens, another needs **473**. The batch keeps running until its **longest** request is done.

**Question:** what does the slot of the 9-token request do for the other 464 steps? What would you change?


---

## 🖼️ Static vs continuous batching

![h:400](img/w13-continuous-batching.svg)

> **Answer:** with static batching the slot sits empty. **Continuous batching** gives it to a waiting request after every decode step.


---

## 📊 The simulation (`04_batching_sim.py`)

64 requests, 9 to 473 output tokens, 8 slots; one decode step = 10 ms + 0.25 ms per sequence:

| Scheduler | Total | Tokens/s | Slots busy | Mean wait | p95 wait |
|---|---:|---:|---:|---:|---:|
| static | 32.8 s | 294 | 44% | 19.3 s | 32.0 s |
| **continuous** | **15.9 s** | **608** | **90%** | **8.7 s** | **14.3 s** |

- **Static**: a batch runs until its **longest** request ends; finished slots sit empty
- **Continuous**: after **every step**, finished requests leave and waiting ones join
- 📐 A simulation with an assumed step-time model, not a measured server


---
## Why continuous batching also needs memory management

Continuous batching lets requests join and leave at every decode iteration. That creates a practical problem: every active sequence has a different, growing KV-cache length.

A simple allocator may reserve space for each sequence's maximum possible length or keep every cache in one contiguous region. This can waste memory through **over-reservation** and **fragmentation**.

- **Over-reservation:** space is allocated for tokens that may never be generated.
- **Fragmentation:** free memory exists, but not in the right contiguous place or block layout.

vLLM combines continuous batching with **PagedAttention**, which organises KV storage in fixed-size blocks. Better memory utilisation leaves room for more concurrent sequences, which can improve throughput.


---

## 🧩 vLLM and PagedAttention

- Problem: "existing systems waste 60% – 80% of memory due to fragmentation and over-reservation"
- **PagedAttention**: "inspired by the classic idea of virtual memory and paging in operating systems"
- The cache lives in fixed-size **blocks**: "blocks as pages, tokens as bytes, and sequences as processes"
- Result: "near-optimal memory usage, with a mere waste of under 4%" → more users per GPU; shared prompts share blocks
- Reported in 2023: "up to 24x higher throughput compared to HF and up to 3.5x higher throughput than TGI" (HF: Hugging Face Transformers; TGI: Text Generation Inference, Hugging Face's server)
- Treat these as historical results for particular models and hardware, not a promised speed-up today

> Quotes from the vLLM blog post (June 2023). 🔁 Week 3–4: an OS (operating system) idea, reused.


---
## PagedAttention: the operating-system analogy

In virtual memory, a program sees pages that need not occupy one uninterrupted physical region. A page table maps logical pages to physical frames.

PagedAttention applies a similar idea to KV cache:

```text
logical token sequence -> list of KV blocks -> physical KV storage
```

- A sequence uses fixed-size token blocks rather than one large contiguous reservation.
- Blocks can be allocated as the sequence grows.
- Shared prefixes can reference shared blocks with appropriate copy-on-write handling.

The attention kernel reads the necessary blocks. Paging does **not** remove the KV cache or reduce the bytes required per stored token; it reduces allocation waste and enables more flexible sharing.


---

## 🛠️ vLLM in code

```python
from vllm import LLM, SamplingParams

prompts = ["Hello, my name is", "The capital of France is", "The future of AI is"]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

llm = LLM(model="facebook/opt-125m")
outputs = llm.generate(prompts, sampling_params)     # batched for you
for output in outputs:
    print(output.prompt, output.outputs[0].text)
```

- The docs list: PagedAttention, "Continuous batching of incoming requests, chunked prefill, prefix caching", CUDA graphs, quantization (INT8, FP8, GPTQ/AWQ), speculative decoding, `torch.compile`
- Also an OpenAI-compatible HTTP (Hypertext Transfer Protocol) server

> vLLM quickstart and docs. Needs an NVIDIA GPU (check T4 support). FP8: 8-bit floats; AWQ: Activation-aware Weight Quantization.


---

## 📌 Summary: serving LLMs

```text
prompt ─► PREFILL: all prompt tokens at once (compute-bound) ─► fills the KV cache
          DECODE:  one token per step (memory-bound): read weights + cache, append 1 K,V
```

- 💾 **KV cache**: keep K and V of past tokens; bytes/token = 2 × L × H_kv × D_head × 2 (fp16)
  - Llama-3-8B: **128 KiB** per token; 2 048 tokens × 32 users = **8 GiB**
- 🚦 **Continuous batching**: refill a slot as soon as its request ends (simulation: 294 → 608 tokens/s)
- 📄 **PagedAttention** (vLLM): the cache in fixed-size pages, like virtual memory, so little is wasted

```python
llm = LLM(model="facebook/opt-125m")                    # all of the above, inside vLLM
outputs = llm.generate(prompts, SamplingParams(temperature=0.8))
```


---

<!-- _class: lead -->

# 🌍 Not only PyTorch


---

## 🔁 The same ideas elsewhere

| Need | PyTorch | Elsewhere |
|---|---|---|
| compile | `torch.compile` | TensorFlow `jit_compile=True`, JAX `jax.jit` (XLA) |
| model file | ONNX | TF (TensorFlow) SavedModel; ONNX from many frameworks |
| NVIDIA engine | Torch-TensorRT | TensorRT from ONNX (`trtexec`) |
| LLM serving | vLLM | SGLang (Structured Generation Language), TensorRT-LLM, TGI, llama.cpp (CPU) |

- 🧭 Same three tricks everywhere: **fuse** ops, **batch** requests, **cache** what does not change
- ONNX Runtime also has C, C++, C#, Java and JavaScript APIs

> A map, not a recommendation; check each project's docs before using it.


---
## A final decision map for inference and serving

```text
Start with a correct eager baseline and representative inputs.
             |
             +-- many small ops / launch overhead? -> torch.compile
             |
             +-- another language or portable runtime? -> ONNX Runtime
             |
             +-- NVIDIA-specific optimisation needed? -> TensorRT experiment
             |
             +-- autoregressive generation? -> KV cache
             |
             +-- many variable-length requests? -> continuous batching
             |
             +-- KV allocation limits concurrency? -> PagedAttention / vLLM
```

At every step, verify correctness and measure the full request path. The best design can combine several rows because they address different costs.


---

## 🎓 Project 2, Track B: optimising inference

Topics in the brief: weight quantisation · `torch.compile` · KV-cache size · static vs dynamic batching · continuous batching (check T4 support) · speculative decoding (a small draft model proposes tokens; the big model checks them in one pass) · prompt and generation length

**Measure like today:**

| Metric | How |
|---|---|
| latency | median and p95 over many calls, after warm-up |
| LLM speed | TTFT, TPOT, tokens per second |
| memory | `torch.cuda.max_memory_allocated()`, weights + KV cache |
| correctness | same outputs (`assert_close`) or same accuracy |


---

<!-- _class: lead -->

# 🏁 One kernel, every GPU tool of the course


---
## The same expression, seven ways

`y = gelu(2x + 1) * sigmoid(x)` on 16 M floats, with every GPU tool of the term:

| Tool | Kernels | What you write | Met in |
|---|---:|---|---|
| eager PyTorch | 5 | library calls | Week 6 |
| `torch.compile` | 1 | nothing: Inductor writes it | today |
| CuPy arrays | 11 | NumPy-style expressions | Week 6 |
| CuPy elementwise | 1 | C++ body for one element | new |
| Numba CUDA | 1 | Python for one thread | Week 8 |
| CUDA C++ | 1 | C++ for one thread | Week 8 |
| Triton | 1 | Python for one block | today |

> CuPy elementwise = `cp.ElementwiseKernel`; the CUDA C++ kernel runs through `cp.RawKernel`. Week 6 fused with `cp.fuse`.


---

## 🧭 "Which element is mine?" in each tool

```python
# CUDA C++: one thread -> one element
int i = blockIdx.x * blockDim.x + threadIdx.x;      if (i < n) { ... }

# Numba CUDA: one thread -> one element
i = cuda.grid(1)                                    # if i < x.size: ...

# Triton: one program -> one block of elements
offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # mask = offsets < n

# CuPy ElementwiseKernel: you write only the body; CuPy writes the index and the launch
cp.ElementwiseKernel("float32 x", "float32 y", "float z = 2.0f * x + 1.0f; y = ...;")

# torch.compile: you write nothing; Inductor writes a Triton kernel like the one above
```

The maths is the same in all of them. What changes is **who computes the index**: you, or the tool.

> All seven share the **same** GPU tensor, no copies (**DLPack**: a standard for sharing GPU arrays). Code: `week13/06_compare_backends.py`.


---

## ⚠️ A Numba detail that matters on a T4

```python
from numba import cuda, float32 as f32

@cuda.jit
def numba_kernel(x, out):
    i = cuda.grid(1)
    if i < x.size:
        v = x[i]
        z = f32(2.0) * v + f32(1.0)
        out[i] = (f32(0.5) * z * (f32(1.0) + math.erf(z * f32(SQRT1_2)))
                  / (f32(1.0) + math.exp(-v)))
```

- A Python literal such as `2.0` is a **float64**, so `2.0 * v` is computed in double precision
- The T4 runs fp64 at 1/32 of its fp32 rate (Week 6 spec sheet)
- We compiled both versions for the T4 (`sm_75`): with plain literals the PTX (Parallel Thread Execution) has **98** fp64 (64-bit float) instructions, with `f32(...)` it has **none**


---

## 🧮 Predict before you measure: count the bytes

Element-wise work is **memory-bound** (Weeks 6, 9). Bytes per element, fp32:

| Eager kernel | Reads | Writes | Bytes |
|---|---|---|---:|
| `t1 = 2 * x` | x | t1 | 8 |
| `t2 = t1 + 1` | t1 | t2 | 8 |
| `t3 = gelu(t2)` | t2 | t3 | 8 |
| `t4 = sigmoid(x)` | x | t4 | 8 |
| `y = t3 * t4` | t3, t4 | y | 12 |
| **eager total** | | | **44** |
| **any fused kernel** | x | y | **8** |

By the same count, CuPy's 11 NumPy-style kernels move **96** bytes per element.


---

## ⏱️ From bytes to milliseconds on a T4

Our arithmetic, not a measurement: 16 M floats (≈ 16.8 million) at the T4's 320 GB/s.

| Version | Bytes moved | Lower bound | Your T4 (ms) |
|---|---:|---:|---:|
| CuPy NumPy-style (11 kernels) | 1.61 GB | ≈ 5.0 ms | |
| eager PyTorch (5 kernels) | 0.74 GB | ≈ 2.3 ms | |
| any fused kernel (1 kernel) | 0.13 GB | ≈ 0.42 ms | |

- Not compute: 40 FLOPs / 8 bytes = 5 FLOP/byte, below the T4 ridge of 8 TFLOP/s ÷ 320 GB/s = 25
- Prediction: **the five fused versions land close together**, about 5× faster than eager
- Real kernels reach less than 320 GB/s, so measured times will be higher


---

## ✅ What we could check without a GPU

| Tool | Checked here | Result |
|---|---|---|
| `torch.compile` | run on the CPU | error 7.2e-07 |
| Triton | CPU interpreter; built for `sm_75` | 7.2e-07; builds |
| Numba CUDA | simulator; built for `sm_75` | 9.5e-07; no fp64 |
| CUDA C++ | NVRTC (NVIDIA Runtime Compilation) for `compute_75` | builds |
| CuPy elementwise | NVRTC for `compute_75` | builds |
| CuPy arrays | not run (needs a GPU) | |

- **NVRTC** is CUDA's runtime compiler, the one CuPy uses; errors are against eager PyTorch on 4 096 floats (about 1e-6 is fp32 rounding)
- **Lab:** run `06_compare_backends.py` on a Colab T4 and fill in the ms column


---

## 🧭 Which tool when?

- **Eager PyTorch** first, measured; then **`torch.compile`**: no new code, it fuses for you
- **Triton**: one custom operation dominates and the compiler does not fuse it well
- **CuPy**: NumPy-shaped scientific code, not a PyTorch model (`cp.fuse`, `ElementwiseKernel`)
- **Numba CUDA**: per-thread control in Python; its simulator runs on a laptop
- **CUDA C++**: full control (shared memory, warps, C++ libraries), the most code to maintain

> 💡 On a memory-bound operation the tool changes **how much you write**, not how many bytes the GPU must move. Project 2, Track C asks this kind of question; `06_compare_backends.py` is a starting point.


---

<!-- _class: lead -->

# 🧪 Lab


---

> "Scripts in `week13/`: all run on a CPU; `02` also uses a GPU if there is one."

## 🧪 Lab: make it fast, prove it is the same

| Task | File |
|---|---|
| Fusion, generated code, graph breaks, recompiles | `01_compile_basics.py` |
| **Eager vs `torch.compile` vs ONNX Runtime** | `02_benchmark.py` (`--model cnn`, `--model mlp`) |
| KV cache: same tokens, how much faster | `03_kv_cache.py` |
| Static vs continuous batching | `04_batching_sim.py` (`--slots 8`, `32`) |

**Predict first:** on a Colab T4, which runtime wins at batch 1? At batch 64?


---

## 🧪 Lab: one kernel, seven tools

| Task | File |
|---|---|
| Triton: who does what, vector add, our fused kernel | `05_triton_kernels.py` |
| **The same kernel in seven tools** | `06_compare_backends.py` |

Both check correctness on a CPU (Triton interpreter, Numba simulator); timing needs a GPU.

On Colab (Runtime → T4 GPU): `pip install cupy-cuda12x numba-cuda`, then run both scripts.

**Predict first:** which tool is slowest, and how close do the five fused kernels come to each other?


---

## 🧾 Answer sheet

- `02_benchmark.py` on Colab (T4, `pip install onnxruntime-gpu`) and on your laptop: the full table for both models
- Complete this sentence:

> *"For the ______ model at batch ______, ______ was ______× faster than eager, because ______."*

- `06_compare_backends.py` on the T4: fill in the ms column of the bytes-to-milliseconds slide. What fraction of 320 GB/s does your fastest kernel reach?
- `03_kv_cache.py --new 960`: how does ms per token grow without the cache?
- From the KV table: how many 2 048-token users fit in the KV cache of Llama-3-8B on a 24 GiB GPU after 16 GiB of fp16 weights?
- Report Python, PyTorch, ONNX Runtime versions and GPU / CPU model


---

## 🧭 The whole lecture on one slide

```text
a trained model
  ├─ stay in PyTorch   eval() + inference_mode() ─► torch.compile (Triton on a GPU)
  ├─ one custom op     write the kernel yourself in Triton
  ├─ leave PyTorch     torch.onnx.export ─► model.onnx ─► ONNX Runtime (CPU, CUDA, TensorRT)
  └─ generate text     prefill + decode ─► KV cache ─► continuous batching ─► vLLM
```

Inference is mostly **memory-bound**, so every tool today does one of four things:

- **fuse** ops (fewer trips to VRAM) · **batch** users (share each weight read)
- **cache** what does not change (K, V) · **measure** before and after, with the same inputs


---

## ✅ Takeaways

- 🧠 Inference = forward only; `model.eval()` + `torch.inference_mode()`
- ⚙️ `torch.compile`: Dynamo captures, Inductor **fuses**; mind **graph breaks** and **recompiles**
- 🔱 Triton: write one **block**'s work in Python; fused kernels all move the same bytes
- 📦 ONNX is a portable model file; ONNX Runtime executes it through providers; TensorRT builds a hardware-specific optimised engine
- 📏 Gains depend on the model: small ops fuse well, big matmuls are already fast
- 💬 LLM decode is **memory-bound**: batch users together
- 💾 **KV cache**: compute keys and values once; it costs memory per token
- 🚦 **Continuous batching** + **PagedAttention** (vLLM) keep the GPU busy and the memory full


---

## 🔭 The whole course in one table

| Idea | Where it came back today |
|---|---|
| Week 2: vectorise, BLAS | Inductor's SIMD loop; matmuls already optimal |
| Week 3–4: threads, OS ideas | OpenMP in the generated code; PagedAttention = virtual memory |
| Week 6, 9: memory-bound, roofline | fusion; decode reads every weight per token |
| Week 6, 8: CuPy, Numba, CUDA C++ | one kernel in seven tools, next to Triton |
| Week 10: overlap, idle GPU | continuous batching fills empty slots |
| Week 11–12: memory bill, int8 | KV cache bill; quantised serving |

**Next weeks:** 🎤 Project presentations (Weeks 14–15): problem, approach, **benchmark**


---
## Compact glossary

| Term | Meaning in this lecture |
|---|---|
| Eager execution | Running Python/PyTorch operations as they are encountered |
| Kernel | Concrete CPU/GPU routine implementing an operation |
| Fusion | Combining operations to reduce launches and memory traffic |
| Triton program | One kernel instance (`tl.program_id`) that works on a block of elements |
| Graph break | Point where Dynamo stops capturing and returns to normal Python |
| ONNX | Open standard file format for model graphs and weights |
| ONNX Runtime | Engine that executes ONNX models |
| Execution provider | Hardware/backend implementation used by ONNX Runtime |

---
## Compact glossary (continued)

| Term | Meaning in this lecture |
|---|---|
| Opset | Versioned specification of ONNX operators |
| TensorRT engine | NVIDIA-targeted optimised executable inference plan |
| Prefill / decode | Prompt-processing / token-by-token generation phases |
| KV cache | Stored keys and values reused during generation |
| Continuous batching | Replacing finished sequences between decode iterations |
| PagedAttention | Block-based KV-cache memory management |

---

## 📚 References

- PyTorch: [Introduction to torch.compile](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) · [`torch.compile` API](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
- Triton: [Introduction](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html) · [Vector Addition tutorial](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html) · [Debugging and the interpreter](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html) · Tillet, Kung, Cox, *Triton: an intermediate language and compiler for tiled neural network computations* (MAPL 2019: ACM Workshop on Machine Learning and Programming Languages)
- CuPy: [User-defined kernels](https://docs.cupy.dev/en/stable/user_guide/kernel.html) (`ElementwiseKernel`, `RawKernel`)


---

## 📚 References (continued)

- PyTorch: [Export a PyTorch model to ONNX](https://docs.pytorch.org/tutorials/beginner/onnx/export_simple_model_to_onnx_tutorial.html) · [ONNX introduction](https://onnx.ai/onnx/intro/) · [ONNX Runtime docs](https://onnxruntime.ai/docs/) · [execution providers](https://onnxruntime.ai/docs/execution-providers/)
- NVIDIA: [TensorRT Quick Start Guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/quick-start-guide.html)
- Kwon et al., [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://vllm.ai/blog/2023-06-20-vllm) (blog, 2023) · [vLLM docs](https://docs.vllm.ai/)
- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (SOSP 2023: ACM Symposium on Operating Systems Principles)
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022: USENIX Symposium on Operating Systems Design and Implementation): iteration-level (continuous) batching

Figures `img/w13-*.svg` are drawn by `week13/make_figures.py`; see `img/CREDITS.md`.


---

<!-- _class: lead -->
<!-- _paginate: false -->

# Thank You

### Next: project presentations (Weeks 14–15) 🎤

*YZM 513 – İstanbul Medeniyet Üniversitesi – Fall 2026*
