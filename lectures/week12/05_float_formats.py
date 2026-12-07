"""Week 12: what fp32, fp16, bf16 and fp8 can and cannot hold. CPU only.

1. range and precision of each format (torch.finfo)
2. overflow, underflow and rounding, with numbers
3. why fp16 training needs loss scaling: small gradients become 0, scaled ones survive
Run:  python 05_float_formats.py
"""
import torch

fmts = [("float32", torch.float32, "1 | 8 | 23"), ("float16", torch.float16, "1 | 5 | 10"),
        ("bfloat16", torch.bfloat16, "1 | 8 | 7"), ("float8_e4m3fn", torch.float8_e4m3fn, "1 | 4 | 3"),
        ("float8_e5m2", torch.float8_e5m2, "1 | 5 | 2")]
print(f"{'format':14s} {'sign|exp|mant':>14s} {'max':>11s} {'smallest normal':>16s} {'eps (step at 1)':>16s}")
for name, dt, bits in fmts:
    f = torch.finfo(dt)
    print(f"{name:14s} {bits:>14s} {f.max:11.3g} {f.smallest_normal:16.3g} {f.eps:16.3g}")


def show(label, value, dt):
    print(f"  {label:34s} fp32: {value:<12.6g} -> {str(dt).split('.')[-1]}: "
          f"{torch.tensor(value, dtype=torch.float32).to(dt).float().item():.6g}")


print("\noverflow (too big):")
show("70000", 70000.0, torch.float16)
show("70000", 70000.0, torch.bfloat16)
print("underflow (too small):")
show("1e-8 (a small gradient)", 1e-8, torch.float16)
show("1e-8 (a small gradient)", 1e-8, torch.bfloat16)
print("rounding (too few mantissa bits):")
show("1 + 0.0004", 1.0004, torch.float16)
show("1 + 0.0004", 1.0004, torch.bfloat16)
show("256 + 1", 257.0, torch.bfloat16)

print("\nloss scaling: gradients of a real network span many orders of magnitude")
torch.manual_seed(0)
grads = 10 ** torch.empty(100_000).uniform_(-10, -1)          # gradient sizes from 1e-10 to 1e-1
lost = (grads.half() == 0).float().mean().item()
print(f"  cast to fp16:              {lost:6.1%} of the gradients become exactly 0")
S = 2.0 ** 16                                                   # GradScaler's default init_scale = 65536
lost_s = ((grads * S).half() == 0).float().mean().item()
over = torch.isinf((grads * S).half()).float().mean().item()
print(f"  scaled by 2^16, then fp16: {lost_s:6.1%} become 0, {over:.1%} overflow")
back = ((grads * S).half().float() / S)
ok = ((back - grads).abs() / grads)[back != 0].max().item()
print(f"  after unscaling (in fp32): largest relative error of the survivors = {ok:.1e}")
print("  bf16 has fp32's exponent range, so it does not need loss scaling.")
