"""Week 13: one torch.export, several deployment roads (the "roads" slides).

  road 1  torch.compile          just in time, stays in Python           (see 01, 02)
  road 2  torch.export -> AOTInductor -> model.pt2   a C++ program can load it, no Python
  road 4  torch.export -> ExecuTorch  -> model.pte   phones and edge devices (if installed)
  road 5  torch.onnx.export(dynamo=True) -> model.onnx, built on the same ExportedProgram

It also shows the price of exporting ahead of time: torch.export needs ONE whole graph, so a
branch on tensor values is an error, where torch.compile would only add a graph break.

Run:  python 07_export_targets.py       (CPU is fine; AOTInductor needs a C++ compiler, about 40 s)
Official recipes: the torch.export docs, "AOTInductor: Ahead-Of-Time Compilation for
Torch.Export-ed Models", "Export a PyTorch model to ONNX", and the ExecuTorch README.
"""
import contextlib
import importlib.util
import io
import os
import tempfile
import time
import warnings
from pathlib import Path

import logging

import torch
from torch.export import Dim

warnings.filterwarnings("ignore")
torch._logging.set_logs(dynamo=logging.CRITICAL, export=logging.CRITICAL)   # keep the output short
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bench", HERE / "02_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)                       # reuse make_cnn() from the lab


def main():
    torch.manual_seed(0)
    model = bench.make_cnn().eval()                  # eval(): BatchNorm uses its running stats
    example = torch.randn(2, 3, 32, 32)              # shapes only: not training data
    x = torch.randn(5, 3, 32, 32)                    # a different batch size, to test Dim("batch")
    with torch.inference_mode():
        ref = model(x)                               # eager result = the correctness reference
    out = Path(tempfile.mkdtemp())

    # the shared first step: one whole graph, captured ahead of time
    ep = torch.export.export(model, (example,), dynamic_shapes=({0: Dim("batch")},))
    ops = [n for n in ep.graph.nodes if n.op == "call_function"]
    print(f"torch.export: {type(ep).__name__} with {len(ops)} ATen operators, e.g. {ops[0].target}")

    # road 2: AOTInductor compiles the graph into a .pt2 package (a shared library inside)
    t = time.perf_counter()
    pt2 = torch._inductor.aoti_compile_and_package(ep, package_path=str(out / "cnn.pt2"))
    print(f"AOTInductor: compiled in {time.perf_counter() - t:.0f} s, "
          f"{os.path.getsize(pt2) / 2**20:.1f} MiB")
    runner = torch._inductor.aoti_load_package(pt2)  # C++: torch::inductor::AOTIModelPackageLoader
    with torch.inference_mode():
        torch.testing.assert_close(runner(x), ref, rtol=1e-4, atol=1e-4)
    print("  .pt2 output matches eager at batch 5")

    # road 4: ExecuTorch (optional: pip install executorch)
    try:
        from executorch.exir import to_edge_transform_and_lower
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
        et = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()]).to_executorch()
        (out / "cnn.pte").write_bytes(et.buffer)
        print(f"ExecuTorch: cnn.pte, {len(et.buffer) / 2**20:.1f} MiB (XNNPACK backend)")
    except ImportError:
        print("ExecuTorch: not installed, skipped (pip install executorch)")

    # road 5: ONNX; dynamo=True builds the file from an ExportedProgram too
    try:
        import onnxruntime as ort
        prog = torch.onnx.export(model, (example,), dynamo=True,
                                 dynamic_shapes=({0: Dim("batch")},))
        prog.save(str(out / "cnn.onnx"))
        sess = ort.InferenceSession(str(out / "cnn.onnx"), providers=["CPUExecutionProvider"])
        y = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
        torch.testing.assert_close(torch.from_numpy(y), ref, rtol=1e-4, atol=1e-4)
        print("ONNX: .onnx output from ONNX Runtime matches eager at batch 5")
    except ImportError:
        print("ONNX: skipped (pip install onnx onnxscript onnxruntime)")

    # the price of "ahead of time": a branch on tensor VALUES cannot be exported
    class Branchy(torch.nn.Module):
        def forward(self, x):
            y = x.sin()
            if y.sum() > 0:                          # torch.compile: a graph break
                return y.cos()                       # torch.export: an error
            return y.tan()

    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            torch.export.export(Branchy(), (torch.randn(10),))   # (quiet: it prints the graph)
        print("Branchy exported (unexpected)")
    except Exception as e:                           # to export a branch, write it with torch.cond
        print(f"torch.export refused Branchy: {type(e).__name__} (data-dependent branch)")


if __name__ == "__main__":
    main()
