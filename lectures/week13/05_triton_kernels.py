"""Week 13: writing GPU kernels in Triton (the language torch.compile generates on GPUs).

1. who does what: 10 elements, BLOCK = 4 -> 3 "programs"; each writes its program_id
2. vector add, as in the official Triton tutorial (01-vector-add), checked against x + y
3. our running example y = gelu(2x + 1) * sigmoid(x) as ONE Triton kernel, checked against PyTorch;
   on a GPU also timed against eager PyTorch and torch.compile

No GPU? The script switches on Triton's interpreter (TRITON_INTERPRET=1): the same kernels run
on the CPU with NumPy, slowly, which is enough to learn and to check correctness. Timing needs a GPU.
Run:  python 05_triton_kernels.py            (Colab: Runtime -> T4 GPU)
"""
import os

import torch

GPU = torch.cuda.is_available()
if not GPU:
    os.environ["TRITON_INTERPRET"] = "1"         # must be set before importing triton
import triton                                     # noqa: E402
import triton.language as tl                      # noqa: E402

DEV = "cuda" if GPU else "cpu"


@triton.jit
def who_kernel(out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)                   # which program am I? (like blockIdx.x)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # the BLOCK of elements I own
    mask = offsets < n_elements                   # the last block may stick out
    tl.store(out_ptr + offsets, pid + tl.zeros([BLOCK_SIZE], dtype=tl.int32), mask=mask)


@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)       # one load of a whole block
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)


def add(x, y):
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)   # number of programs
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output


@triton.jit
def fused_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)       # read x once
    z = x * 2.0 + 1.0
    gelu = 0.5 * z * (1.0 + tl.erf(z * 0.7071067811865476))
    sig = 1.0 / (1.0 + tl.exp(-x))
    tl.store(out_ptr + offsets, gelu * sig, mask=mask)   # write y once


def fused(x):
    out = torch.empty_like(x)
    n = x.numel()
    fused_kernel[(triton.cdiv(n, 1024),)](x, out, n, BLOCK_SIZE=1024)
    return out


def reference(x):
    return torch.nn.functional.gelu(x * 2.0 + 1.0) * torch.sigmoid(x)


if __name__ == "__main__":
    print(f"triton {triton.__version__}, torch {torch.__version__}, "
          f"{'GPU: ' + torch.cuda.get_device_name() if GPU else 'no GPU: Triton interpreter on the CPU'}\n")

    print("1) 10 elements, BLOCK_SIZE = 4 -> cdiv(10, 4) = 3 programs. Who wrote each element?")
    out = torch.full((10,), -1, dtype=torch.int32, device=DEV)
    who_kernel[(triton.cdiv(10, 4),)](out, 10, BLOCK_SIZE=4)
    print(f"   {out.tolist()}   (program 2 had 4 slots, the mask switched 2 of them off)\n")

    torch.manual_seed(0)
    n = 98_432 if GPU else 10_000                  # the tutorial's odd size: not a multiple of 1024
    x, y = torch.rand(n, device=DEV), torch.rand(n, device=DEV)
    print(f"2) vector add, n = {n}: max |triton - torch| = {(add(x, y) - (x + y)).abs().max().item():.1e}")

    x = torch.randn(n, device=DEV)
    print(f"3) fused gelu(2x+1)*sigmoid(x): max |triton - torch| = "
          f"{(fused(x) - reference(x)).abs().max().item():.1e}")

    if GPU:
        from triton.testing import do_bench
        x = torch.randn(16 * 2**20, device=DEV)    # 16M floats = 64 MB
        compiled = torch.compile(reference)
        compiled(x)
        print("\n   16M floats on the GPU (median ms, triton.testing.do_bench):")
        for name, fn in [("eager PyTorch", reference), ("torch.compile", compiled), ("Triton (ours)", fused)]:
            ms = do_bench(lambda: fn(x))
            gbs = 2 * x.numel() * 4 / ms / 1e6        # one read + one write of 4-byte floats
            print(f"   {name:15s} {ms:8.3f} ms   {gbs:7.1f} GB/s (counting 1 read + 1 write)")
    else:
        print("\n   timing skipped: the interpreter is for learning and checking, not for speed")
