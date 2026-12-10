"""Command line: start or resume a training run.

    torchrun --nproc_per_node=8 -m ppa_train.train --config configs/validate-1b.toml

One process per GPU (N = number of processes). Runs that already have checkpoints in run_dir resume from the newest
complete one. On a machine without CUDA, or with --device cpu, it runs on the CPU with the gloo backend (small checks only).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os

import torch
import torch.distributed as dist

from .loop import run
from .run_config import load_run_config


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a PPA model (ShardPPA).")
    ap.add_argument("--config", required=True, help="run settings (TOML)")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                    help="auto: one GPU per process when CUDA is present, else CPU")
    a = ap.parse_args()
    rc = load_run_config(a.config)
    cuda = a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available())
    if cuda:
        local = int(os.environ.get("LOCAL_RANK", 0))
        if local >= torch.cuda.device_count():
            raise SystemExit(f"process {local} needs GPU {local}, but this machine has {torch.cuda.device_count()}: "
                             "start one process per GPU, or pass --device cpu")
        torch.cuda.set_device(local)
    dist.init_process_group("nccl" if cuda else "gloo", timeout=_dt.timedelta(minutes=10))
    try:
        device = torch.device("cuda") if cuda else torch.device("cpu")
        run(rc, dist.get_rank(), dist.get_world_size(), device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
