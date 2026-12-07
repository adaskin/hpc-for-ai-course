"""Week 12: walk through a DeepSpeed config file, key by key. Pure Python, DeepSpeed not needed.

1. explains each key of ds_config.json (the meanings follow the DeepSpeed Getting Started
   page, the ZeRO tutorial and the configuration reference)
2. checks DeepSpeed's batch-size rule:
       train_batch_size = train_micro_batch_size_per_gpu * gradient_accumulation_steps * GPUs
3. estimates the model-state memory per GPU for this ZeRO stage (same formula as 04_zero_memory.py)

Run:  python 08_read_ds_config.py [--gpus 4] [--params 1.3e9] [--config ds_config.json]
With DeepSpeed installed the same file is used as:
      deepspeed --num_gpus 4 train.py --deepspeed --deepspeed_config ds_config.json
"""
import argparse
import json

MEANING = {
    "train_batch_size": "global batch: samples per optimizer step, summed over all GPUs",
    "train_micro_batch_size_per_gpu": "samples one GPU processes in one forward/backward",
    "gradient_accumulation_steps": "micro-batches accumulated before each optimizer step",
    "optimizer": "DeepSpeed builds the optimizer (Adam here) from this block",
    "scheduler": "learning-rate schedule, stepped by model_engine.step()",
    "fp16": "mixed precision with fp16; loss_scale 0 = dynamic loss scaling, "
            "start at 2^initial_scale_power",
    "bf16": "mixed precision with bf16 (A100/H100); no loss scaling needed",
    "gradient_clipping": "clip the global gradient norm to this value",
    "zero_optimization.stage": "0 = off (plain data parallel), 1 = shard optimizer states, "
                               "2 = + gradients, 3 = + parameters",
    "zero_optimization.overlap_comm": "overlap gradient communication with backward",
    "zero_optimization.contiguous_gradients": "copy gradients into one buffer (less fragmentation)",
    "zero_optimization.reduce_bucket_size": "elements reduced at a time (like DDP's bucket_cap_mb)",
    "zero_optimization.offload_optimizer": "ZeRO-Offload: keep optimizer states (and the Adam step) "
                                           "in CPU memory",
    "zero_optimization.offload_param": "ZeRO-Infinity: keep parameters in CPU (or NVMe) memory, "
                                       "stage 3 only",
    "steps_per_print": "print progress every N steps",
}


def walk(cfg, prefix=""):
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if key == "zero_optimization":
            walk(v, "zero_optimization.")
            continue
        shown = json.dumps(v) if not isinstance(v, dict) or len(json.dumps(v)) < 25 else "{...}"
        print(f"  {key:42s} {shown:24s} {MEANING.get(key, '')}")


def model_state_gb(params, stage, gpus, K=12):
    """Mixed-precision Adam: 2 B fp16 weights + 2 B fp16 grads + K=12 B fp32 copies (ZeRO paper)."""
    p, g, o = 2 * params, 2 * params, K * params
    if stage >= 1: o /= gpus
    if stage >= 2: g /= gpus
    if stage >= 3: p /= gpus
    return (p + g + o) / 1e9


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="ds_config.json")
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--params", type=float, default=1.3e9, help="model size, e.g. 1.3e9")
    a = ap.parse_args()
    cfg = json.load(open(a.config))

    print(f"{a.config}, key by key:")
    walk(cfg)

    mb, acc = cfg["train_micro_batch_size_per_gpu"], cfg["gradient_accumulation_steps"]
    print(f"\nbatch-size rule with {a.gpus} GPUs: {mb} x {acc} x {a.gpus} = {mb * acc * a.gpus}"
          f"   (train_batch_size = {cfg['train_batch_size']}: "
          f"{'OK' if mb * acc * a.gpus == cfg['train_batch_size'] else 'MISMATCH, DeepSpeed will refuse'})")

    z = cfg.get("zero_optimization", {})
    stage = z.get("stage", 0)
    print(f"\nmodel states per GPU for {a.params / 1e9:.1f}B parameters on {a.gpus} GPUs "
          f"(activations not counted):")
    for s in range(4):
        mark = "  <- this config" if s == stage else ""
        print(f"  ZeRO stage {s}: {model_state_gb(a.params, s, a.gpus):6.1f} GB{mark}")
    if "offload_optimizer" in z:
        on_cpu = 12 * a.params / 1e9
        print(f"  with offload_optimizer the {on_cpu:.1f} GB of fp32 optimizer states "
              f"(all ranks together) move to CPU RAM")
