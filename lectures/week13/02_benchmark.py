"""Week 13 lab: the same small model three ways: PyTorch eager, torch.compile, ONNX Runtime.

Steps (the official recipes):
  eager    : model.eval(); with torch.inference_mode(): model(x)
  compiled : torch.compile(model)                       ("torch.compile" tutorial)
  ONNX     : torch.onnx.export(model, (x,), dynamo=True) -> .onnx file
             onnxruntime.InferenceSession(path, providers=[...]).run(None, {name: x})
                                                         ("Export a PyTorch model to ONNX" tutorial)
For each: first-call time, median latency at batch 1 and batch 64, throughput, and a check that
all three give the same outputs (torch.testing.assert_close).

Run:  pip install onnx onnxscript onnxruntime     then   python 02_benchmark.py [--model cnn|mlp]
On a GPU: pip install onnxruntime-gpu; the script then uses CUDAExecutionProvider.
"""
import argparse
import os
import statistics
import tempfile
import time
import warnings

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")


def make_cnn(width=32, classes=10):
    return nn.Sequential(
        nn.Conv2d(3, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
        nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
        nn.MaxPool2d(2), nn.Flatten(), nn.Linear(2 * width * 8 * 8, 128), nn.ReLU(),
        nn.Linear(128, classes))


def make_mlp(d=512, classes=10):
    return nn.Sequential(nn.Linear(d, 2048), nn.GELU(), nn.LayerNorm(2048), nn.Linear(2048, 2048),
                         nn.GELU(), nn.LayerNorm(2048), nn.Linear(2048, classes))


def timed(fn, x, reps):
    t0 = time.perf_counter()
    fn(x)                                             # first call (compile / session warm-up)
    first = time.perf_counter() - t0
    for _ in range(3):
        fn(x)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t0)
    return first, 1e3 * statistics.median(ts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cnn", "mlp"], default="cnn")
    p.add_argument("--reps", type=int, default=50)
    a = p.parse_args()
    import onnxruntime as ort

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = (make_cnn() if a.model == "cnn" else make_mlp()).to(device).eval()
    shape = (3, 32, 32) if a.model == "cnn" else (512,)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)

    # 1) eager
    def eager(x):
        with torch.inference_mode():
            y = model(x)
        sync()
        return y

    # 2) torch.compile
    compiled_model = torch.compile(model)

    def compiled(x):
        with torch.inference_mode():
            y = compiled_model(x)
        sync()
        return y

    # 3) ONNX export (dynamic batch size) + ONNX Runtime
    path = os.path.join(tempfile.mkdtemp(), f"{a.model}.onnx")
    example = torch.randn(2, *shape, device=device)
    t0 = time.perf_counter()
    onnx_program = torch.onnx.export(model, (example,), dynamo=True, verbose=False,
                                     dynamic_shapes=({0: torch.export.Dim("batch")},))
    onnx_program.save(path)
    export_s = time.perf_counter() - t0
    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda"
                 else ["CPUExecutionProvider"])
    session = ort.InferenceSession(path, providers=providers)
    in_name = session.get_inputs()[0].name

    def onnxrt(x):
        return session.run(None, {in_name: x.cpu().numpy()})[0]

    print(f"torch {torch.__version__}, onnxruntime {ort.__version__}, device {device}, "
          f"{torch.get_num_threads()} threads; model {a.model}, "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"ONNX export: {export_s:.1f} s, file {os.path.getsize(path) / 2**20:.2f} MiB, "
          f"providers {session.get_providers()}\n")

    print(f"{'batch':>5s} {'runtime':>14s} {'first call':>11s} {'median ms':>10s} "
          f"{'samples/s':>10s} {'speed-up':>9s}")
    for batch in (1, 64):
        x = torch.randn(batch, *shape, device=device)
        base = None
        for name, fn in [("eager", eager), ("torch.compile", compiled), ("ONNX Runtime", onnxrt)]:
            first, ms = timed(fn, x, a.reps)          # the first compiled call includes compiling
            base = base or ms
            print(f"{batch:5d} {name:>14s} {first:10.3f}s {ms:10.3f} {batch / ms * 1e3:10.0f} "
                  f"{base / ms:8.2f}x")
        ref = eager(x)
        torch.testing.assert_close(compiled(x), ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(torch.from_numpy(onnxrt(x)).to(device), ref, rtol=1e-4, atol=1e-4)
    print("\noutputs of all three agree (assert_close, rtol = atol = 1e-4)")


if __name__ == "__main__":
    main()
