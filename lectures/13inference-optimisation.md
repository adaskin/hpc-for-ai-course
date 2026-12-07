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
### torch.compile · ONNX Runtime · TensorRT · KV cache · vLLM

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
Week 13     fast inference                torch.compile, ONNX, KV cache   ← TODAY
Week 14–15  project presentations
```

> 🚀 Training happens once. **Inference runs every time a user asks.**

---

## 🔁 Last week: big models, small numbers

```text
 split the work                      shrink the numbers
 data      different batches         fp16 / bf16   2x less memory, Tensor Cores
 pipeline  different layers          fp16 needs a GradScaler (underflow)
 tensor    a slice of every layer    int8          4x less, a scale per channel

 ZeRO 1 → 2 → 3: shard optimizer states → + gradients → + parameters (= FSDP)
```

- 🫧 Pipeline bubble $\frac{P-1}{M+P-1}$ · ✂️ tensor parallel needs NVLink
- 🗜️ INT8 was **4× smaller** always, but **faster only with `torch.compile`**: today we see why

---

## 🤔 Last week's question: the idle chatbot

One user, a 0.5 B-parameter model in fp16 on a T4, generating one token:

| | Per new token |
|---|---|
| bytes read (all weights) | 0.5 B × 2 B ≈ **1 GB** |
| arithmetic | 2 FLOPs per weight ≈ **1 GFLOP** |
| time to read at 320 GB/s | ≈ **3 ms** |
| time to compute at 65 TFLOP/s (fp16) | ≈ **0.015 ms** |

> 📐 Our arithmetic with T4 data-sheet numbers; the KV cache adds more bytes (later today).

---

## 🐢 So the chatbot is memory-bound

- 📉 1 FLOP per byte, far below the ridge (Week 9: **25 FLOP/byte** in fp32, even higher with fp16 Tensor Cores)
- The GPU computes about **0.5%** of the time and waits for memory the rest
- ✅ Fix: serve **many users at once**: the weights are read once per step for the whole batch

```text
 batch 1:   read 1 GB of weights  ->  1 token        3 ms per token
 batch 32:  read 1 GB of weights  ->  32 tokens      about 32x the tokens per second
```

> 🔗 This is why serving systems batch, and why INT8 (fewer bytes) speeds up generation.

---

## 🏁 Training vs inference

| | Training | Inference |
|---|---|---|
| passes | forward + backward + optimizer | **forward only** |
| memory | weights, grads, Adam, activations | weights (+ **KV cache** for LLMs) |
| batch | large and fixed | whatever users send: often **1** |
| goal | samples per second | **latency** (and cost per request) |
| numbers | bf16 / fp16 | fp16, **int8**, int4 |

- 📏 Report **median and p95 latency**, and throughput
- 💬 For LLMs: **TTFT** (time to first token) and **TPOT** (time per output token)

---

## 🧠 Primer: inference mode in PyTorch

```python
model.eval()                        # dropout off, BatchNorm uses its running stats
with torch.inference_mode():        # no autograd graph: less memory, less overhead
    y = model(x)
```

- ⚠️ Forget `model.eval()` and the outputs change from call to call (dropout) or with the batch (BatchNorm)
- `torch.inference_mode()` is a stricter, faster `torch.no_grad()`
- 🧪 Every benchmark today uses both

---

<!-- _class: lead -->

# ⚙️ torch.compile

---

## 🖼️ Fusion: one trip to memory instead of five

![h:440](img/w13-fusion.svg)

> Element-wise ops are memory-bound (Week 9): fewer trips to memory = faster.

---

## 📊 Our numbers (`01_compile_basics.py`)

`y = gelu(2x + 1) * sigmoid(x)` on 4 M floats (16 MB), 4 CPU threads:

| | ms per call |
|---|---:|
| eager (5 kernels) | 14.2 |
| `torch.compile` (1 fused loop) | **1.7** (8.5×) |
| first compiled call (includes compiling) | 880 |

- Tutorial: "`torch.compile` takes extra time to compile the model on the first few executions"
- Tutorial: "Speedup mainly comes from reducing Python overhead and GPU read/writes"
- ⏱️ Compile once, then serve millions of requests: the first call does not matter, **if** nothing recompiles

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

## 🖼️ What happens inside

![h:430](img/w13-compile-stack.svg)

> "tracing through your Python code, looking for PyTorch operations" (tutorial). Inductor's targets from the `torch.compile` docstring and our generated code.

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

- 🔁 One loop, **one load, one store**: everything in between stays in registers
- On a GPU the same graph becomes a **Triton** kernel instead

> Printed by `01_compile_basics.py` with `torch._inductor.utils.run_and_get_code` (shortened).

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
- 🔎 See them: `torch._logging.set_logs(graph_breaks=True)` or `TORCH_LOGS=graph_breaks`

> Quotes from the *Introduction to torch.compile* tutorial.

---

## 🔁 Recompilation

New input shape → new compile? `01_compile_basics.py`, counting Dynamo's graphs:

| Input size | Time | Graphs compiled |
|---:|---:|---|
| 1000 | 30 ms | 1 (new) |
| 1000 | 0.1 ms | 1 |
| 2000 | 62 ms | 2 (new: size becomes **symbolic**) |
| 3000, 4000 | 0.1 ms | 2 (reused) |

- ⚠️ Shapes that change in other ways (new dtype, new branch) compile again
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

- 📦 **CUDA graphs**: record the whole sequence of kernel launches once, replay it with one call
- Good for batch-1 inference, where launch overhead dominates

> From the `torch.compile` docstring in PyTorch 2.15.

---

<!-- _class: lead -->

# 📦 Leaving Python: ONNX and TensorRT

---

## 🖼️ Three roads to a faster model

![h:440](img/w13-export-paths.svg)

---

## 📤 Export to ONNX, run with ONNX Runtime

```python
onnx_program = torch.onnx.export(torch_model, example_inputs, dynamo=True)
onnx_program.save("image_classifier_model.onnx")

ort_session = onnxruntime.InferenceSession(
    "./image_classifier_model.onnx", providers=["CPUExecutionProvider"])
onnxruntime_outputs = ort_session.run(None, onnxruntime_input)[0]

torch.testing.assert_close(torch_output, torch.tensor(onnxruntime_output))   # always check!
```

- "ONNX is a flexible open standard format for representing machine learning models"
- The `.onnx` file runs **without PyTorch**: C++, C#, Java, JavaScript, mobile
- `pip install onnx onnxscript onnxruntime`

> From the official *Export a PyTorch model to ONNX* tutorial (abridged).

---

## 🔌 Execution providers

```python
providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
session = onnxruntime.InferenceSession("model.onnx", providers=providers)
```

- The list is a **priority order**: each part of the graph goes to the first provider that supports it
- Same file, different hardware: CPU, CUDA, TensorRT, OpenVINO (Intel), CoreML (Apple), DirectML (Windows)
- GPU: `pip install onnxruntime-gpu`
- `session.get_providers()` shows what is really in use

> Provider names from the ONNX Runtime documentation; our runs used only `CPUExecutionProvider`.

---

## 🏎️ TensorRT (NVIDIA)

- "an SDK that takes a trained deep learning model and turns it into a fast, GPU-specific program"
- "The builder picks the fastest available GPU kernel ... for each layer in your network"; you **select a precision** (fp16, int8, ...)
- Ways in: from ONNX ("using the TensorRT API or `trtexec`"), **Torch-TensorRT** ("model conversion and a high-level runtime API"), or ONNX Runtime's TensorRT provider
- ⚠️ The engine is built for **one GPU model**: rebuild for a different GPU

> Quotes from the TensorRT *Quick Start Guide*. Not run here (no GPU).

---

<!-- _class: lead -->

# 🧪 The benchmark: eager vs compile vs ONNX

---

## 🛠️ `02_benchmark.py`: the core

```python
model = make_cnn().eval()

def eager(x):
    with torch.inference_mode():
        return model(x)

compiled_model = torch.compile(model)

onnx_program = torch.onnx.export(model, (example,), dynamo=True,
                                 dynamic_shapes=({0: torch.export.Dim("batch")},))
onnx_program.save(path)
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
onnxrt = lambda x: session.run(None, {in_name: x.numpy()})[0]
```

- `Dim("batch")`: one ONNX file for **any** batch size
- Timing: warm up, then the **median** of 50 calls; outputs checked with `assert_close`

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

- All three outputs agree (`rtol = atol = 1e-4`)
- ONNX export took 1.5 s; the file is 2.1 MB

---

## 🤷 Results: an MLP of big matmuls (5.3 M parameters)

| Batch | eager | `torch.compile` | ONNX Runtime |
|---:|---:|---:|---:|
| 1 | 0.41 ms | 0.39 ms | 0.36 ms |
| 64 | 2.52 ms | 2.59 ms | 2.29 ms |

- 🧮 Almost **no gain**: the time is in big matmuls, and those already call the best BLAS kernels (Week 2)
- 🧩 The CNN gained because conv + BatchNorm + ReLU and the small ops get **fused**
- 📏 Lesson: **measure your own model**. Compilers remove overhead and memory trips, not FLOPs

> One run each on a shared container (`--model mlp` for this table): numbers move by 10–30% between runs.

---

<!-- _class: lead -->

# 💬 Serving LLMs

---

## 🖼️ Prefill and decode

![h:370](img/w13-prefill-decode.svg)

- **Prefill**: the prompt's tokens in one big pass: compute-bound, sets **TTFT**
- **Decode**: one token per step, all weights read each step: memory-bound, sets **TPOT**

---

## 🖼️ The KV cache

![h:430](img/w13-kv-cache.svg)

- Attention for the new token needs the **keys and values of every earlier token**
- They do not change: compute them once, **keep them**

---

## 🛠️ A KV cache in four lines

```python
def forward(self, x, cache=None):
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

## 💾 The price: cache memory

Bytes per token $= 2 \times \text{layers} \times \text{KV heads} \times \text{head dim} \times 2$ bytes (fp16):

| Model | Layers | KV heads | Head dim | Per token | 2 048 tokens | 32 users |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 24 | 2 | 64 | 12 KiB | 0.02 GiB | 0.8 GiB |
| Llama-3-8B | 32 | 8 | 128 | 128 KiB | 0.25 GiB | 8 GiB |
| Llama-2-7B | 32 | 32 | 128 | 512 KiB | 1.0 GiB | 32 GiB |
| LLaMA-13B | 40 | 40 | 128 | 800 KiB | 1.56 GiB | 50 GiB |

- vLLM blog: the KV cache "Takes up to 1.7GB for a single sequence in LLaMA-13B"
- 🧠 Fewer **KV heads** (grouped-query attention) is why newer models need less

> Configs from the models' published `config.json` files; sizes computed by `03_kv_cache.py`.

---

## 🖼️ Static vs continuous batching

![h:450](img/w13-continuous-batching.svg)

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

## 🧩 vLLM and PagedAttention

- Problem: "existing systems waste 60% – 80% of memory due to fragmentation and over-reservation"
- **PagedAttention**: "inspired by the classic idea of virtual memory and paging in operating systems"
- The cache lives in fixed-size **blocks**: "blocks as pages, tokens as bytes, and sequences as processes"
- Result: "near-optimal memory usage, with a mere waste of under 4%" → more users per GPU; shared prompts share blocks
- Reported: "up to 24x higher throughput compared to HF and up to 3.5x higher throughput than TGI"

> Quotes from the vLLM blog post (June 2023). 🔁 Week 3–4: an OS idea, reused.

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

- The docs list: PagedAttention, "Continuous batching of incoming requests, chunked prefill, prefix caching", CUDA graphs, quantization (INT8, FP8, GPTQ/AWQ, ...), speculative decoding, `torch.compile`
- Also an OpenAI-compatible HTTP server

> From the vLLM quickstart and docs front page. Needs an NVIDIA GPU; check T4 support for your version.

---

<!-- _class: lead -->

# 🌍 Not only PyTorch

---

## 🔁 The same ideas elsewhere

| Need | PyTorch | Elsewhere |
|---|---|---|
| compile | `torch.compile` | TensorFlow `jit_compile=True`, JAX `jax.jit` (XLA) |
| model file | ONNX | TF SavedModel; ONNX from many frameworks |
| NVIDIA engine | Torch-TensorRT | TensorRT from ONNX (`trtexec`) |
| LLM serving | vLLM | SGLang, TensorRT-LLM, TGI, llama.cpp (CPU) |

- 🧭 Same three tricks everywhere: **fuse** ops, **batch** requests, **cache** what does not change
- ONNX Runtime also has C, C++, C#, Java and JavaScript APIs

> A map, not a recommendation; check each project's docs before using it.

---

## 🎓 Project 2, Track B: optimising inference

Topics in the brief: weight quantisation · `torch.compile` · KV-cache size · static vs dynamic batching · continuous batching (check T4 support) · speculative decoding · prompt and generation length

**Measure like today:**

| Metric | How |
|---|---|
| latency | median and p95 over many calls, after warm-up |
| LLM speed | TTFT, TPOT, tokens per second |
| memory | `torch.cuda.max_memory_allocated()`, weights + KV cache |
| correctness | same outputs (`assert_close`) or same accuracy |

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

## 🧾 Answer sheet

- `02_benchmark.py` on Colab (T4, `pip install onnxruntime-gpu`) and on your laptop: the full table for both models
- Complete this sentence:

> *"For the ______ model at batch ______, ______ was ______× faster than eager, because ______."*

- `03_kv_cache.py --new 960`: how does ms per token grow without the cache?
- From the KV table: how many 2 048-token users fit in the KV cache of Llama-3-8B on a 24 GB GPU after 16 GB of fp16 weights?
- Report Python, PyTorch, ONNX Runtime versions and GPU / CPU model

---

## ✅ Takeaways

- 🧠 Inference = forward only; `model.eval()` + `torch.inference_mode()`
- ⚙️ `torch.compile`: Dynamo captures, Inductor **fuses**; mind **graph breaks** and **recompiles**
- 📦 ONNX + ONNX Runtime: one file, many runtimes and languages; TensorRT: an engine per GPU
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
| Week 10: overlap, idle GPU | continuous batching fills empty slots |
| Week 11–12: memory bill, int8 | KV cache bill; quantised serving |

**Next weeks:** 🎤 Project presentations (Weeks 14–15): problem, approach, **benchmark**

---

## 📚 References

- PyTorch: [Introduction to torch.compile](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) · [`torch.compile` API](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
- PyTorch: [Export a PyTorch model to ONNX](https://docs.pytorch.org/tutorials/beginner/onnx/export_simple_model_to_onnx_tutorial.html) · [ONNX Runtime docs](https://onnxruntime.ai/docs/)
- NVIDIA: [TensorRT Quick Start Guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/quick-start-guide.html)
- Kwon et al., [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://vllm.ai/blog/2023-06-20-vllm) (blog, 2023) · [vLLM docs](https://docs.vllm.ai/)
- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (SOSP 2023)
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022): iteration-level (continuous) batching

Figures `img/w13-*.svg` are drawn by `week13/make_figures.py`; see `img/CREDITS.md`.

---

<!-- _class: lead -->
<!-- _paginate: false -->

# Thank You

### Next: project presentations (Weeks 14–15) 🎤

*YZM 513 – İstanbul Medeniyet Üniversitesi – Fall 2026*
