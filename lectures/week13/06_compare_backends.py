"""Week 13 wrap-up: ONE kernel written with every GPU tool of the course.

    y = gelu(2x + 1) * sigmoid(x)          (element-wise: 4 bytes read + 4 bytes written per element)

  backend                   kernels   you write                         course week
  eager PyTorch             5         nothing (library calls)           this week
  torch.compile             1         nothing (Inductor writes Triton)  this week
  CuPy, array syntax        11        NumPy-style code                  Week 6
  CuPy ElementwiseKernel    1         the C body for ONE element        Week 6
  Numba CUDA (@cuda.jit)    1         Python for ONE thread             Week 8
  CUDA C++ (cupy.RawKernel) 1         C++ for ONE thread                Week 8
  Triton (@triton.jit)      1         Python for ONE BLOCK of elements  this week

All backends read the SAME GPU tensor (no copies: DLPack / __cuda_array_interface__).
On a GPU: median time, effective bandwidth (8 bytes per element) and max |error| vs eager.
Without a GPU: Numba runs in its simulator and Triton in its interpreter on a small input,
to check correctness only; CuPy needs a GPU and is skipped.

Run (Colab, T4):  pip install cupy-cuda12x numba-cuda   then   python 06_compare_backends.py
"""
import importlib
import math
import os
import statistics
import sys

import torch

GPU = torch.cuda.is_available()
if not GPU:
    os.environ["NUMBA_ENABLE_CUDASIM"] = "1"      # must be set before importing numba
    os.environ["TRITON_INTERPRET"] = "1"          # must be set before importing triton
N = 16 * 2**20 if GPU else 4096                   # 16M floats = 64 MB in, 64 MB out
SQRT1_2 = 0.7071067811865476

# ---------------------------------------------------------------- PyTorch
def eager(x):
    return torch.nn.functional.gelu(2.0 * x + 1.0) * torch.sigmoid(x)


compiled = torch.compile(eager)

# ---------------------------------------------------------------- CUDA C++ and CuPy sources
CUDA_SRC = r"""
extern "C" __global__
void fused(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;      // my element
    if (i < n) {
        float v = x[i];
        float z = 2.0f * v + 1.0f;
        out[i] = 0.5f * z * (1.0f + erff(z * 0.70710678f)) / (1.0f + expf(-v));
    }
}
"""
ELEMENTWISE_BODY = ("float z = 2.0f * x + 1.0f;"
                    "y = 0.5f * z * (1.0f + erff(z * 0.70710678f)) / (1.0f + expf(-x));")


def make_cupy():
    import cupy as cp
    from cupyx.scipy.special import erf
    raw = cp.RawKernel(CUDA_SRC, "fused")
    ew = cp.ElementwiseKernel("float32 x", "float32 y", ELEMENTWISE_BODY, "fused_ew")

    def cupy_arrays(x):                           # NumPy style: one kernel per operation
        xc = cp.from_dlpack(x)
        z = 2.0 * xc + 1.0
        return 0.5 * z * (1.0 + erf(z * SQRT1_2)) / (1.0 + cp.exp(-xc))

    def cupy_elementwise(x):
        return ew(cp.from_dlpack(x))

    def cuda_cpp(x):
        xc = cp.from_dlpack(x)
        out = cp.empty_like(xc)
        threads = 256
        blocks = (xc.size + threads - 1) // threads
        raw((blocks,), (threads,), (xc, out, cp.int32(xc.size)))
        return out

    return {"CuPy, array syntax": cupy_arrays, "CuPy ElementwiseKernel": cupy_elementwise,
            "CUDA C++ (RawKernel)": cuda_cpp}


# ---------------------------------------------------------------- Numba CUDA
try:                                              # module level: the simulator needs `cuda` global
    from numba import cuda, float32 as f32

    @cuda.jit
    def numba_kernel(x, out):
        i = cuda.grid(1)                          # my element
        if i < x.size:
            v = x[i]
            z = f32(2.0) * v + f32(1.0)           # float32 constants: Python floats are float64
            out[i] = (f32(0.5) * z * (f32(1.0) + math.erf(z * f32(SQRT1_2)))
                      / (f32(1.0) + math.exp(-v)))
except ImportError:
    cuda = None


def make_numba():
    if cuda is None:
        raise ImportError("pip install numba-cuda")

    def numba_fn(x):
        out = torch.empty_like(x)
        xd = cuda.as_cuda_array(x) if GPU else x.numpy()
        od = cuda.as_cuda_array(out) if GPU else out.numpy()
        threads = 256
        numba_kernel[(x.numel() + threads - 1) // threads, threads](xd, od)
        return out

    return {"Numba CUDA": numba_fn}


# ---------------------------------------------------------------- Triton (from 05_triton_kernels.py)
def make_triton():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return {"Triton": importlib.import_module("05_triton_kernels").fused}


def bench(fn, x, reps=100):
    for _ in range(10):
        fn(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(x)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def as_torch(y, like):
    return y if isinstance(y, torch.Tensor) else torch.from_dlpack(y).to(like.device)


if __name__ == "__main__":
    backends = {"eager PyTorch": eager, "torch.compile": compiled}
    for name, make in [("CuPy", make_cupy), ("Numba", make_numba), ("Triton", make_triton)]:
        if name == "CuPy" and not GPU:
            print("CuPy skipped: it needs a GPU")
            continue
        try:
            backends.update(make())
        except ImportError as e:
            print(f"{name} skipped: {e}")

    torch.manual_seed(0)
    x = torch.randn(N, device="cuda" if GPU else "cpu")
    ref = eager(x)
    print(f"\n{N:,} floats on {torch.cuda.get_device_name() if GPU else 'the CPU (simulators, correctness only)'}\n")
    print(f"{'backend':24s} {'max |err|':>10s}" + (f" {'median ms':>10s} {'GB/s':>7s} {'vs eager':>9s}" if GPU else ""))
    base = None
    for name, fn in backends.items():
        err = (as_torch(fn(x), x) - ref).abs().max().item()
        line = f"{name:24s} {err:10.1e}"
        if GPU:
            ms = bench(fn, x)
            base = base or ms
            line += f" {ms:10.3f} {8 * N / ms / 1e6:7.0f} {base / ms:8.2f}x"
        print(line)
    if GPU:
        print("\nGB/s counts 4 bytes read + 4 bytes written per element: the fused kernels should sit near")
        print("the GPU's memory bandwidth (T4: 320 GB/s on the data sheet); the multi-kernel ones far below.")
