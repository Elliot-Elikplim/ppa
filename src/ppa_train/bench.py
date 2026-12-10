"""Speed of the real training loop at a run's shape, on generated tokens.

    torchrun --nproc_per_node=8 -m ppa_train.bench --config configs/validate-1b.toml [--steps 80]

What: rank 0 writes generated token shards (word frequencies follow a Zipf law, like text, so the vocabulary blocks
and their capacity behave as in training), all ranks wait, then the SAME `train.loop.run` trains for --steps steps
(model, data prefetch, bf16 autocast, compile, clipping, AdamW: everything a training step does). The first
--warmup-logs log intervals (compilation) are dropped; the speed is the median of the rest.
Output: receipt V1-B0_LOOP_SPEED (printed between RECEIPT_JSON markers under the cloud launcher, else written to
<run_dir>/bench_receipt.json). Numbers are MEASURED unique tokens/s for the whole cluster (each token counted once).
The token content is generated, so the loss is meaningless here; only the time is measured.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
import os
import statistics
import subprocess
import sys

import numpy as np
import torch
import torch.distributed as dist

from .config import ModelConfig, share_params
from .data.shards import write_token_shards
from .train.loop import run
from .train.run_config import load_run_config


def _gpus() -> list:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                       text=True).strip().splitlines()
    except Exception:
        return []


def make_tokens(out_dir: str, n_tokens: int, vocab: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    ids = (rng.zipf(1.1, n_tokens) - 1) % vocab
    write_token_shards(ids, out_dir, source=f"generated: Zipf(1.1) over {vocab} ids, seed {seed}")


def parse_variants(spec: str) -> list:
    """'base:;fx:exchange_impl=functional,overlap_chunks=2' -> [("base", {}), ("fx", {...})]. Values become bool,
    int, float or text; keys starting with "model." set [model] keys (for example model.attention=segment)."""
    out = []
    for item in filter(None, (x.strip() for x in spec.split(";"))):
        name, _, body = item.partition(":")
        settings = {}
        for kv in filter(None, body.split(",")):
            k, _, v = kv.partition("=")
            v = v.strip()
            if v.lower() in ("true", "false"):
                val = v.lower() == "true"
            else:
                try:
                    val = int(v)
                except ValueError:
                    try:
                        val = float(v)
                    except ValueError:
                        val = v
            settings[k.strip()] = val
        out.append((name.strip(), settings))
    if not out:
        raise ValueError("no variants")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure the training loop's speed on generated tokens.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--warmup-logs", type=int, default=2)
    ap.add_argument("--fp8-head", choices=("config", "on", "off"), default="config")
    ap.add_argument("--work-dir", default="/tmp/ppa_bench")
    ap.add_argument("--variants", default="config:",
                    help='"name:key=value,key=value;name2:..." run settings to compare in one job')
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cuda = a.device == "cuda"
    if cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl" if cuda else "gloo", timeout=_dt.timedelta(minutes=10))
    rank, world = dist.get_rank(), dist.get_world_size()
    over = {"data_dir": os.path.join(a.work_dir, "tokens"), "run_dir": os.path.join(a.work_dir, "run"),
            "steps": a.steps, "log_every": a.log_every, "ckpt_every": 10 ** 9, "max_cost_usd": 0.0,
            "final_checkpoint": False}
    if a.fp8_head != "config":
        over["fp8_head"] = a.fp8_head == "on"
    rc = load_run_config(a.config, **over)
    try:
        variants = parse_variants(a.variants)
        if rank == 0:
            vocab = rc.model.get("vocab_size", 200_704)
            need = max((v.get("steps", rc.steps) + v.get("capacity_scan_steps", rc.capacity_scan_steps) + 10)
                       * v.get("batch", rc.batch) * v.get("seq", rc.seq) for _, v in variants)   # largest variant
            make_tokens(rc.data_dir, need, vocab, rc.seed)
        dist.barrier()
        results, receipt = [], None
        for name, settings in variants:
            model = dict(rc.model, **{k[6:]: v for k, v in settings.items() if k.startswith("model.")})
            plain = {k: v for k, v in settings.items() if not k.startswith("model.")}
            vrc = dataclasses.replace(rc, run_dir=os.path.join(a.work_dir, f"run_{name}"), model=model, **plain)
            vrc.check()
            if rank == 0 and os.path.exists(os.path.join(vrc.run_dir, "metrics.jsonl")):
                os.remove(os.path.join(vrc.run_dir, "metrics.jsonl"))
            torch._dynamo.reset()
            try:
                receipt = run(vrc, rank, world, torch.device(a.device))
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower():
                    raise
                # every rank runs the same shapes, so every rank runs out together; record it and go on
                if rank == 0:
                    results.append({"variant": name, "overrides": settings, "status": "out of memory",
                                    "tokens_per_step": vrc.batch * vrc.seq, "error": str(e)[:300]})
                    print(f"[bench] {name:24s} OUT OF MEMORY at {vrc.batch * vrc.seq:,} tokens per step", flush=True)
                del e
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                dist.barrier()
                continue
            if rank == 0:
                with open(os.path.join(vrc.run_dir, "metrics.jsonl"), encoding="utf-8") as f:
                    rows = [json.loads(x) for x in f]
                kept = rows[a.warmup_logs:]
                res = {"variant": name, "overrides": settings, "status": receipt["status"],
                       "tokens_per_step": vrc.batch * vrc.seq,
                       "peak_mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None,
                       "unique_tokens_per_s_median": statistics.median(r["unique_tokens_per_s"] for r in kept),
                       "step_ms_median": statistics.median(r["step_ms"] for r in kept),
                       "intervals_kept": len(kept), "metrics": rows}
                results.append(res)
                print(f"[bench] {name:24s} {world} GPUs, {res['unique_tokens_per_s_median']:,.0f} unique tokens/s, "
                      f"{res['step_ms_median']:.2f} ms/step (median of {len(kept)} intervals), peak memory "
                      f"{res['peak_mem_gib'] or 0:.1f} GiB per GPU", flush=True)
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            dist.barrier()
        if rank == 0:
            out = {"id": "V1-B0_LOOP_SPEED", "kind": "MEASURED training-loop speed on generated tokens",
                   "date_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                   "git_commit": os.environ.get("PPA_GIT_COMMIT", "local"),
                   "environment": {"torch": torch.__version__, "gpus": _gpus(), "world": world},
                   "model": receipt["model"] if receipt else None, "settings": dataclasses.asdict(rc),
                   "params_per_share": share_params(ModelConfig(**receipt["model"])) if receipt else None,
                   "intervals_dropped_for_compile": a.warmup_logs, "variants": results}
            done = [r for r in results if "step_ms_median" in r]
            if done:      # the first variant that ran, for the launcher's one-line summary
                out["unique_tokens_per_s_median"] = done[0]["unique_tokens_per_s_median"]
                out["step_ms_median"] = done[0]["step_ms_median"]
            text = json.dumps(out, indent=2, default=str)
            if os.environ.get("PPA_GIT_COMMIT"):
                print("RECEIPT_JSON_BEGIN", flush=True)
                print(text, flush=True)
                print("RECEIPT_JSON_END", flush=True)
            else:
                with open(os.path.join(a.work_dir, "bench_receipt.json"), "w", encoding="utf-8") as f:
                    f.write(text)
    finally:
        dist.destroy_process_group()
    sys.exit(0)


if __name__ == "__main__":
    main()
