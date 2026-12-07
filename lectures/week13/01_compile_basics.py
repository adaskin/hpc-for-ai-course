"""Week 13: what torch.compile does, seen on a CPU.

1. fusion: a chain of 5 element-wise ops. Eager runs 5 loops over memory; Inductor writes ONE loop
   (C++ with OpenMP on a CPU, Triton on a GPU). First call = compile time; later calls are fast.
2. the generated code: we print the start of the C++ kernel Inductor wrote
3. graph breaks: Python that Dynamo cannot trace (a data-dependent `if`, a print) splits the graph
4. recompilation: a new input shape triggers a new compile; after that Dynamo marks the size dynamic

Needs a C++ compiler on CPU (gcc/clang; Colab has one).
Run:  python 01_compile_basics.py
"""
import statistics
import time

import torch
import torch._dynamo
from torch._inductor.utils import run_and_get_code


def f(x):                                            # 5 element-wise ops: *, +, gelu, sigmoid, *
    return torch.nn.functional.gelu(x * 2.0 + 1.0) * torch.sigmoid(x)


def bench(fn, x, reps=30):
    for _ in range(3):
        fn(x)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(ts)


def fusion():
    print("1) fusion: y = gelu(2x + 1) * sigmoid(x),  x has 4M floats (16 MB)")
    x = torch.randn(4_000_000)
    cf = torch.compile(f)
    t0 = time.perf_counter()
    y, code = run_and_get_code(cf, x)                # first call: trace + compile + run
    first = time.perf_counter() - t0
    torch.testing.assert_close(y, f(x), rtol=1e-5, atol=1e-5)
    e, c = bench(f, x), bench(cf, x)
    print(f"   first compiled call (includes compiling): {first:6.2f} s")
    print(f"   eager    : {e:6.2f} ms per call   (each op reads and writes 16 MB)")
    print(f"   compiled : {c:6.2f} ms per call   (one loop: read 16 MB once, write once)  -> {e / c:.1f}x")

    print("\n2) the kernel Inductor wrote (first lines):")
    src = code[0]
    start = src.find('extern "C"')
    lines = [l for l in src[start:].splitlines() if l.strip()][:22]
    print("\n".join("   | " + l[:96] for l in lines))
    print("   | ...")


def g(x):
    y = x.sin()
    if y.sum() > 0:                                  # depends on the DATA: Dynamo must stop here
        return y.cos()
    return y.tan()


def graph_breaks():
    print("\n3) graph breaks: an `if` on a tensor value")
    ex = torch._dynamo.explain(g)(torch.randn(10))
    print(f"   graphs: {ex.graph_count}, graph breaks: {ex.graph_break_count}")
    for b in ex.break_reasons:
        print(f"   reason: {str(b.reason)[:90]}")
    print("   (see all breaks with TORCH_LOGS=graph_breaks python your_script.py)")


def recompiles():
    print("\n4) recompilation when the input shape changes")
    from torch._dynamo.utils import counters
    torch._dynamo.reset()
    counters.clear()
    h = torch.compile(lambda x: (x * 2).sin().sum())
    seen = 0
    for n in (1000, 1000, 2000, 3000, 4000):
        t0 = time.perf_counter()
        h(torch.randn(n))
        ms = 1e3 * (time.perf_counter() - t0)
        graphs = counters["stats"]["unique_graphs"]
        note = "new compile" if graphs > seen else "reused"
        seen = graphs
        print(f"   size {n:5d}: {ms:8.1f} ms   graphs compiled so far: {graphs}  ({note})")
    print("   after the second shape, Dynamo compiles a version with a symbolic size and reuses it")
    print("   (compile times are short when Inductor finds the kernels in its on-disk cache)")


if __name__ == "__main__":
    print(f"torch {torch.__version__}, {torch.get_num_threads()} CPU threads\n")
    fusion()
    graph_breaks()
    recompiles()
