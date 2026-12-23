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

## 🤔 Question: the model is trained. Now what?

```text
Weeks 10-12: training                                today
model.pt  ─────────────►   ? ? ?   ─────────────►   a user gets an answer in 50 ms
```

**Question:** what has to happen between the saved weights and the answer? Who runs the model, on which machine, for how many users at once?


---

## 🚚 Answer: the deployment path, today in one picture

**Answer:** five stages take the saved weights to a user. Each tool today fixes one stage (bottom row).

![h:300](img/w13-deploy-path.svg)

> The path depends on **where** it runs (GPU server, CPU server or phone), **which language** calls it, and **how many users** come at once. GPU: graphics processing unit; CPU: central processing unit.

---

## 🧰 Today's tools, and what each one is for

| Stage | Tool | The problem it solves |
|---|---|---|
| run | `eval()`, `inference_mode()` | skip training-only work |
| optimise | `torch.compile` (ML compiler) | too many small kernels |
| optimise | Triton | an op no compiler makes fast |
| package | `torch.export`, ONNX + ONNX Runtime | the target cannot run Python |
| run | TensorRT | top speed on one NVIDIA GPU |
| serve | KV cache | generation recomputes the past |
| serve | continuous batching, vLLM | many users, many lengths |

> We meet them in this order: each section opens with a 🤔 question and closes with a 📌 summary. ML: machine learning · ONNX: Open Neural Network Exchange · KV: key-value

---

## 🎯 Learning goals

By the end of the lecture you can:

1. Run a trained model for inference, and compile it with `torch.compile`
2. Write a small GPU kernel in Triton, and say how it differs from Numba CUDA (Compute Unified Device Architecture)
3. Export a model to ONNX, run it with ONNX Runtime, and say what TensorRT adds
4. Explain why text generation keeps a KV cache, and what it costs in memory
5. Explain how continuous batching and PagedAttention serve many users at once

For every tool we ask: **what problem does it solve, what does it change, and how do we measure that it helped?**

---

<!-- _class: lead -->

# 🔁 Review: what we need today


---

## 🧮 Review: the roofline (Weeks 6, 9)

![h:300](img/w09-roofline.svg)

- Left of the ridge the GPU **waits for memory**. T4 ridge: **25** FLOP/byte (floating-point operations per byte) in fp32 (32-bit floats), about **200** in fp16 (16-bit floats) on Tensor Cores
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

- CUDA is NVIDIA's GPU programming platform; Numba CUDA writes CUDA kernels in Python
- You write the work of **one thread**; the GPU runs one copy per element
- Keep this kernel in mind: today we write it again in **Triton**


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

<!-- _class: lead -->

# 🧠 Inference basics in PyTorch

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

## 📌 Summary: inference basics

```python
model.eval()                        # dropout off, BatchNorm uses its running stats
with torch.inference_mode():        # no autograd graph: less memory, less overhead
    y = model(x)
```

- `model.eval()` makes the model **behave** correctly at inference; `torch.inference_mode()` stops PyTorch **wasting** memory and time on autograd. Benchmarks need **both**
- Report **median and p95 latency** after warm-up, and throughput; for text generation also **TTFT** and **TPOT**
- This is the **baseline**: every tool from now on is measured against it

---

<!-- _class: lead -->

# ⚙️ Compile the model: ML compilers and torch.compile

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

## 🖼️ Answer: fuse the five operations into one kernel

**Answer:** look at the whole line as a **graph** of operations and **fuse** them: one kernel reads `x` once, keeps every intermediate value in registers, and writes `y` once.

![h:350](img/w13-fusion.svg)

> Element-wise ops are memory-bound (Week 9): fewer trips to memory, less time.

---

## ⚙️ The tool that fuses for you: an ML compiler

An **ML (machine learning) compiler** reads the whole model as a **graph** (operations and their data dependencies), rewrites it, and generates code for one target, **before** the requests arrive.

```text
model code -> capture a graph -> optimise the graph -> generate code -> run
              (an IR)            fusion, constant      kernels for one
                                 folding, layouts      CPU or GPU
```

- **IR** (intermediate representation): the compiler's own description of the graph, between your Python and the machine code
- **Constant folding**: compute once, at compile time, whatever depends only on constants
- **Fusion** (previous slide) is one of these rewrites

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

## 🖼️ Inside torch.compile

![h:275](img/w13-compile-stack.svg)

- `torch.compile` is PyTorch's own ML compiler. It compiles **just in time** (at the first call, with real inputs) and reuses the code while device, dtype and shapes stay the same
- **Dynamo** captures your PyTorch operations as graphs; **Inductor** fuses them and writes C++ loops for a CPU or **Triton** kernels for a GPU (Triton: a Python language for GPU kernels, next section)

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

- Tutorial: "Speedup mainly comes from reducing Python overhead and GPU read/writes"
- ⏱️ The first call pays for compiling: a **warm-up cost**. Fine for a long-running service if nothing recompiles; it hurts short scripts and cold starts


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
- Each break means smaller graphs: less fusion, more overhead (on a GPU, also a wait for the data)
- 🔎 See them: `TORCH_LOGS=graph_breaks`

> Quote from the *Introduction to torch.compile* tutorial.

---

## 🔁 Recompilation

New input shape, new compile? One run of `01_compile_basics.py`, counting Dynamo's graphs:

| Input size | Time | Graphs compiled |
|---:|---:|---|
| 1000 | 30 ms | 1 (new) |
| 1000 | 0.1 ms | 1 |
| 2000 | 62 ms | 2 (new: size becomes **symbolic**) |
| 3000, 4000 | 0.1 ms | 2 (reused) |

- ⚠️ A new dtype, device or control-flow path can also recompile
- Serving tip: **pad requests to a few fixed sizes**, and warm each one up before going live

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

- 📦 **CUDA graphs**: record a sequence of GPU kernel launches once, then replay it with a single call from the CPU. Best for batch-1 inference with fixed shapes

> From the `torch.compile` docstring in PyTorch 2.15.

---

## ⚖️ When compilation helps, and when it does not

✅ **Helps**
- many small element-wise ops that can be fused
- Python or kernel-launch overhead
- repeated calls with the same shapes and dtypes

❌ **Helps little**
- the time is already in a big BLAS (Basic Linear Algebra Subprograms) or cuDNN (CUDA Deep Neural Network library) call
- a different Python branch on every call, or many graph breaks
- a script that runs once: compiling costs more than it saves

> 📏 Measure three things separately: first-call time, warmed-up latency, number of compilations.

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

## 🆕 A close cousin: NVIDIA's CUDA Tile (cuTile)

**cuTile Python**: NVIDIA's own block-level DSL (domain-specific language) in Python, for CUDA 13.1+. Same idea as Triton, a different route to the GPU:

| | Triton | cuTile Python |
|---|---|---|
| you write | one block (a "program") | one block, on **tiles** |
| my data | `pid*B + tl.arange(0, B)` | `ct.load(x, index=(bid,), shape=(B,))` |
| array edge | you write a mask | the load pads the edge tile |
| runs on | NVIDIA, AMD | NVIDIA, compute capability 8.x+ |

> cuTile docs: tile programs have "no exposure to individual threads within the block". It does not run on the T4 (7.5), so the labs use Triton.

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

> Part 1 of `05_triton_kernels.py` prints who owns each element: `[0, 0, 0, 0, 1, 1, 1, 1, 2, 2]`; part 2 is Triton's first tutorial, *Vector Addition*: this kernel with two inputs.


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

# 📦 Leave PyTorch: deployment roads, ONNX, TensorRT

---

## 🤔 Question: one trained model, many places to run it

```text
a Python web server            PyTorch is installed
a C++ server                   no Python at all
a phone or a small device      little memory, a battery, its own chips
engines from other vendors     NVIDIA, Intel, a web browser, ...
```

**Question:** can one recipe serve all four places? What does each one need from us: a compiler, a file, or both?

> Vendor engines: NVIDIA's TensorRT, Intel's OpenVINO (Open Visual Inference and Neural network Optimization).

---

## 🗺️ Answer: the target decides the road

**Answer:** compile **just in time** (JIT) in Python, or **ahead of time** (AOT) into a file:

![h:460](img/w13-deploy-targets.svg)

> GGUF: Stores tensor weights, tokenizer, and architectural metadata; relies on the runtime (llama.cpp) to hardcode the model's execution logic.
> ONNX: Stores a complete, hardware-agnostic computation graph (operators) alongside weights, making it self-contained for any compatible inference engine.

---

## 🧭 The roads in one table

| Target | You ship | Runs it | Speed from |
|---|---|---|---|
| Python server | nothing new | PyTorch + Inductor | `torch.compile` |
| C++ server | AOTInductor `.pt2` | C++ with libtorch | compiled ahead of time |
| phone, edge | ExecuTorch `.pte` | ExecuTorch + XNNPACK, Core ML | quantisation per chip |
| any vendor | `.onnx` | ONNX Runtime, TensorRT, OpenVINO | fusion, quantisation |
| many users | any file above | Triton Inference Server, vLLM | continuous batching |

> ⚠️ **Do not confuse:** NVIDIA **Triton Inference Server** is a serving system. The **Triton** language, which we used to write GPU kernels, is a different tool with the same name.

---

## 🧩 `torch.export`: the shared first step

```python
from torch.export import Dim
ep = torch.export.export(model, (example,),                    # one whole graph,
                         dynamic_shapes=({0: Dim("batch")},))   # ahead of time

pt2 = torch._inductor.aoti_compile_and_package(ep, package_path="cnn.pt2")
runner = torch._inductor.aoti_load_package(pt2)   # C++: AOTIModelPackageLoader
y = runner(x)                                      # same output as eager, any batch
```

- **AOTInductor** builds "shared libraries ... for deployment in non-Python environments". ExecuTorch and the ONNX exporter (`dynamo=True`) build on the same exported graph
- ⚠️ **One whole graph or nothing**: a branch on tensor values is an **error** here, where `torch.compile` only adds a graph break

> `07_export_targets.py`: the `.pt2` (3.8 MiB, mebibytes) and `.onnx` both match eager; ExecuTorch not run here.

---

## 🤔 Question: one file that every vendor's engine can read

```text
the same model must run on:   an NVIDIA GPU server     with NVIDIA's engine
                              an Intel CPU server      with Intel's engine
                              a web page               in the browser
                              a C# desktop app         no Python at all
```

`.pt2` and `.pte` files are read only by PyTorch's own runtimes. **Question:** is there one file format that engines from **different vendors** all read?

---

## 📦 Answer: export the model to a file (ONNX)

**Answer:** save the computation itself as a **file**, so any program with a matching engine can run it. **ONNX** (Open Neural Network Exchange) is the open standard for that file:

- a **graph** of operators: convolution, matmul, ReLU (rectified linear unit), ...
- the learned **weights**
- named **inputs and outputs**, with dtypes and shapes
- an **opset** (operator-set version): which version of each operator's definition

ONNX is about **portability**, not speed: some engine still has to run the file, and the engine decides the speed.

---

## ⚠️ ONNX is a file format, not an execution engine

| Statement | Correct view |
|---|---|
| "ONNX runs my model." | An engine such as **ONNX Runtime** executes the graph. |
| "ONNX is always faster than PyTorch." | It may be faster, slower or the same: benchmark it. |
| "An ONNX file works everywhere." | The runtime must support its operators, opset, shapes and dtypes. |
| "I no longer need to check outputs." | Always compare with the original PyTorch model on real inputs. |

Keep the export script and the library versions next to the `.onnx` file.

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

### Similarly 

```text
GGUF
  a self-contained binary format: weights + tokenizer + architecture metadata
          |
          v
llama.cpp (and wrappers like Ollama / LM Studio)
  an inference engine with hardcoded C++ model architectures
          |
          v
GGML Compute Backends
  low-level tensor libraries (CPU SIMD/AVX, CUDA, Metal, Vulkan, ROCm)
          |
          v
Hardware
  CPU, NVIDIA GPU, Apple Silicon, AMD GPU, ...
```

---

## 🖼️ Three roads to a faster model

![h:440](img/w13-export-paths.svg)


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

- The **example input** is not training data: one run on it records the graph
- `(example,)`: a tuple of inputs (here one); `Dim("batch")`: the batch size may change
- `dynamo=True` picks the exporter; no `torch.compile` needed first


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


---

## 🧷 Opsets, dynamic shapes and export limits

- **Opset**: a versioned set of ONNX operator definitions. The runtime must support the file's opset, so keep the exporter's default
- **Dynamic shape**: a dimension allowed to change between calls; only the ones you mark

```text
fixed export:   input = [2, 3, 32, 32]
dynamic batch:  input = [batch, 3, 32, 32]      channels, height, width stay fixed
```

- ⚠️ Export gets hard with branches that depend on tensor values, custom operators with no ONNX version, or unusual shape changes
- Fixes: simplify the control flow, write a custom runtime operator, or keep that part in PyTorch

---

## 🔌 Execution providers: where each node runs

```python
providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
session = onnxruntime.InferenceSession("model.onnx", providers=providers)
```

- An **execution provider** is a backend for one kind of hardware. The list is a **priority order**: each node of the graph goes to the first provider that supports it
- ⚠️ Unsupported nodes **fall back** to a later provider, often the CPU. The output stays correct, but copies between CPU and GPU can erase the speed-up
- ✅ Check `session.get_providers()`, the runtime logs, and the end-to-end time with your real shapes. GPU builds: `pip install onnxruntime-gpu`

> Other providers: OpenVINO (Intel's Open Visual Inference and Neural network Optimization), CoreML (Apple), DirectML (Windows' Direct Machine Learning). Our runs used only `CPUExecutionProvider`.

---

## 🤔 Question: one NVIDIA GPU, and every millisecond counts

ONNX Runtime runs one file on almost any device. That is its strength, and its limit: it cannot prepare every kernel for one particular GPU.

```text
ONNX Runtime   one file  ->  many devices         portable
    ?          one file  ->  ONE GPU model        as fast as possible there
```

**Question:** if we know the exact GPU (say, the T4 in Colab), what could we prepare **once, in advance**?

---

## 🏎️ Answer: TensorRT builds an engine for one GPU

**Answer:** **TensorRT**, NVIDIA's "SDK that takes a trained deep learning model and turns it into a fast, GPU-specific program" (SDK: software development kit).

![h:285](img/w13-nv-trt-dev-cycle.svg)

- The **builder** "picks the fastest available GPU kernel ... for each layer"
- Its output, an **engine** ("plan file"), is saved; a **runtime** loads and runs it

> Figure and quotes: NVIDIA, TensorRT *Quick Start Guide* (link in the references).

---

## 🛣️ Four ways into TensorRT

![h:480](img/w13-nv-trt-pathways.svg)

> Figure: NVIDIA, TensorRT *Quick Start Guide*.

---

## 🧭 Which road into TensorRT?

- **ONNX export + TensorRT parser**: marked "Most Common". It needs "full operator coverage": TensorRT must support every operator in the file
- **Torch-TensorRT**: stays in PyTorch, and "can fall back to PyTorch implementations where TensorRT does not support a particular operator"
- **Nsight Deep Learning Designer**, a "GUI-based tool" (graphical user interface), or the **TensorRT Network API** (application programming interface): build the network by hand
- ⚠️ An engine is built for one GPU, one TensorRT version and a range of input shapes: rebuild when any of them changes

> Quotes from NVIDIA's TensorRT *Quick Start Guide*; not run here (no GPU). The figure's "Triton Inference Server" is a server, not the Triton language.

---

## 🧪 Measure it: a fair benchmark

To compare eager, `torch.compile` and ONNX Runtime on the same model:

1. Same weights, inputs, batch sizes, device and precision
2. `eval()` and `inference_mode()` on every PyTorch path
3. Warm up; report the first-call time **separately**
4. On a GPU, `torch.cuda.synchronize()` before reading the clock
5. Many calls: report the **median** and p95, not the fastest
6. Fix the CPU thread count; write down hardware and versions
7. Check that the outputs agree (`assert_close`, with a tolerance)

---

## 🛠️ `02_benchmark.py`: the core

```python
model = make_cnn().eval()
compiled_model = torch.compile(model)
def eager(x):
    with torch.inference_mode():
        return model(x)
def compiled(x):
    with torch.inference_mode():
        return compiled_model(x)

onnx_program = torch.onnx.export(model, (example,), dynamo=True,
                                 dynamic_shapes=({0: torch.export.Dim("batch")},))
onnx_program.save(path)

session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
onnxrt = lambda x: session.run(None, {in_name: x.numpy()})[0]
```

- Timing: warm up, then the **median** of 50 calls; outputs checked with `assert_close`. One ONNX file serves every batch size; exporting took 1.5 s and wrote 2.1 MiB (mebibytes, 2²⁰ bytes each)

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

- Outputs agree within `rtol = atol = 1e-4`. CPU only: a GPU may rank them differently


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
| `torch.export` | one graph, ahead of time | the first step to `.pt2`, `.pte`, `.onnx` |
| ONNX | a **file format** | the model must leave PyTorch |
| ONNX Runtime | an **engine** for ONNX files | C++, C#, Java, JS (JavaScript), CPU servers |
| TensorRT | NVIDIA's **engine builder** | an NVIDIA GPU, maximum speed |

- 📏 Our CPU benchmark: the CNN gained (fusion), the big-matmul MLP (multilayer perceptron) almost nothing: **measure your own model**


---

<!-- _class: lead -->

# 💬 Serving LLMs: KV cache and batching

---

## 🤔 Question: a chatbot writes 500 tokens, one at a time

```text
"The GPU is"                 -> model -> "fast"
"The GPU is fast"            -> model -> "because"
"The GPU is fast because"    -> model -> "it"       ... 500 calls for 500 tokens
```

The CNN gave its answer in one call. A language model calls itself once per new token (**autoregressive** generation), and every call sees the whole text so far.

**Question:** the earlier tokens never change. Which work repeats in every call, and could we keep it instead?

---

## 🔑 Answer: keep what attention computed for earlier tokens

**Answer:** each attention layer turns every token into three vectors. Those of earlier tokens never change, so we can keep them:

- **Query (Q):** what the current token is looking for
- **Key (K):** what each earlier token can be matched against
- **Value (V):** the information an earlier token passes on when it is selected

```text
attention scores = compare the new Q with every earlier K
output           = weighted mixture of the earlier V vectors
```

The **KV cache** stores K and V of every earlier token, in every layer. Only the new token's Q, K and V are computed.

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

The exact implementation processes the first output token at the end of **prefill** (the pass over the prompt, next slide), but the principle is the same: **each earlier token's K/V is computed once per layer**.

Caching exchanges memory for less repeated computation. It does not make attention free: a new query still reads an increasingly long cache.


---

## 🖼️ Prefill and decode: the two phases of generation

![h:305](img/w13-prefill-decode.svg)

- **Prefill**: the whole prompt in one pass; fills the KV cache and gives the first token. Compute-bound; sets **TTFT**
- **Decode**: one token per pass, reading the weights and the cache. Memory-bound; sets **TPOT**
- Each request has one prefill, then many decode steps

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

## 💾 KV-cache memory: the formula and the bill

$$\text{bytes per token} = 2 \times L \times H_{kv} \times D_{head} \times 2$$

K and V · $L$ layers · $H_{kv}$ key/value heads · $D_{head}$ numbers per head · 2 bytes each (fp16). Qwen2.5-0.5B: $2 \times 24 \times 2 \times 64 \times 2 = 12\,288$ bytes = **12 KiB per token**. Then multiply by tokens and by users:

| Model | Layers | KV heads | Head dim | Per token | 2 048 tokens | 32 users |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 24 | 2 | 64 | 12 KiB | 0.02 GiB | 0.8 GiB |
| Llama-3-8B | 32 | 8 | 128 | 128 KiB | 0.25 GiB | 8 GiB |
| Llama-2-7B | 32 | 32 | 128 | 512 KiB | 1.0 GiB | 32 GiB |

> GiB = gibibyte = 2³⁰ bytes. Configs from each model's `config.json`; sizes from `03_kv_cache.py`. Weights and activations need memory on top of this.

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

## 🤔 Question: whose memory is it?

With continuous batching, requests join and leave at every step. Each one's KV cache grows by one token per step, up to a length nobody knows in advance. A simple server reserves one region per request, big enough for the **maximum** length:

```text
| A: used ..... reserved | B: used . reserved | free | C: used ... reserved |
                                                ^ new request D needs a long region: no fit
```

**Question:** reserved but unused space, and free gaps too small to use, waste memory. Where have we seen this problem solved before? (Hint: Weeks 3-4, the operating system.)

---

## 🧩 Answer: PagedAttention (vLLM)

**Answer:** do what the OS (operating system) does with RAM (random-access memory): cut the cache into small fixed-size **blocks**, like pages, and hand them out one at a time.

- The problem: "existing systems waste 60% – 80% of memory due to fragmentation and over-reservation"
- **PagedAttention** is "inspired by the classic idea of virtual memory and paging in operating systems"
- Result: "near-optimal memory usage, with a mere waste of under 4%": more users per GPU, and "up to 24x higher throughput compared to HF" (Hugging Face Transformers)

> Quotes from the vLLM blog post (June 2023): historical numbers, not a promise. **vLLM** is the serving engine built around PagedAttention.

---

## 📄 PagedAttention: a page table for KV blocks

Each request keeps a **block table**: its blocks, in order, point to physical blocks anywhere in GPU memory.

```text
request A, logical blocks:   0      1      2
block table:                 7      1      3        (physical block numbers)

GPU memory:   [0] [1:A] [2:B] [3:A] [4] [5:B] [6] [7:A] [8] ...
```

- The attention **kernel** follows the table to find K and V: the change PagedAttention makes
- A new block only when the last one is full: little is reserved and unused
- Requests with the same prompt can point to the **same** blocks (copied only on write)

> Paging does not shrink the bytes per token; it removes the waste around them.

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

- The docs list: PagedAttention, "Continuous batching of incoming requests, chunked prefill, prefix caching", CUDA graphs, quantization (INT8, FP8 and more), speculative decoding, `torch.compile`
- Also an OpenAI-compatible HTTP (Hypertext Transfer Protocol) server

> vLLM quickstart and docs. Needs an NVIDIA GPU (check T4 support). FP8: 8-bit floats.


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

> A map, not a recommendation. TGI: Hugging Face's Text Generation Inference.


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
| Export once: `.pt2` and `.onnx` | `07_export_targets.py` |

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

![h:300](img/w13-deploy-path.svg)

The opening picture, now with every box filled in. Inference is mostly **memory-bound**, so every tool did one of four things:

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
| `torch.export` | One whole graph captured ahead of time (an `ExportedProgram`) |
| AOTInductor | Inductor run ahead of time: a `.pt2` package that C++ can load |
| ExecuTorch | PyTorch's runtime for phones and edge devices (`.pte` files) |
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
- Deployment: [torch.export](https://docs.pytorch.org/docs/stable/export.html) · [AOTInductor](https://docs.pytorch.org/docs/stable/torch.compiler_aot_inductor.html) · [ExecuTorch](https://github.com/pytorch/executorch) · [Triton Inference Server, PyTorch backend](https://github.com/triton-inference-server/pytorch_backend) · [TorchServe](https://github.com/pytorch/serve) (now "no longer actively maintained")
- NVIDIA: [cuTile Python](https://docs.nvidia.com/cuda/cutile-python/) ([execution model](https://docs.nvidia.com/cuda/cutile-python/execution.html))
- CuPy: [User-defined kernels](https://docs.cupy.dev/en/stable/user_guide/kernel.html) (`ElementwiseKernel`, `RawKernel`)


---

## 📚 References (continued)

- PyTorch: [Export a PyTorch model to ONNX](https://docs.pytorch.org/tutorials/beginner/onnx/export_simple_model_to_onnx_tutorial.html) · [ONNX introduction](https://onnx.ai/onnx/intro/) · [ONNX Runtime docs](https://onnxruntime.ai/docs/) · [execution providers](https://onnxruntime.ai/docs/execution-providers/)
- NVIDIA: [TensorRT Quick Start Guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/quick-start-guide.html)
- Kwon et al., [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://vllm.ai/blog/2023-06-20-vllm) (blog, 2023) · [vLLM docs](https://docs.vllm.ai/)
- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (SOSP 2023: ACM Symposium on Operating Systems Principles)
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022: USENIX Symposium on Operating Systems Design and Implementation): iteration-level (continuous) batching

Figures: `week13/make_figures.py`; the two `w13-nv-*` are NVIDIA's (`img/CREDITS.md`).


---

<!-- _class: lead -->
<!-- _paginate: false -->

# Thank You

### Next: project presentations (Weeks 14–15) 🎤

*YZM 513 – İstanbul Medeniyet Üniversitesi – Fall 2026*
