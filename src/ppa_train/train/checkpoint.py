"""Sharded checkpoints with exact resume.

Layout: <run_dir>/checkpoints/step_<k>/rank_<g>.pt (one per GPU: model share, optimizer state) and manifest.json
(written last, by rank 0, only after every rank has saved: step, world size, model shape, run time so far, SHA-256 of
every file). A directory without a manifest is incomplete and ignored.

What: save(run_dir, step, model, opt, rank, world, extra) writes one checkpoint and keeps the last `keep_last`;
latest(run_dir) -> manifest of the newest complete checkpoint or None; load(run_dir, manifest, model, opt, rank)
restores this rank's share after checking its checksum.
Errors: RuntimeError when a file fails its checksum or the world size differs (fail closed: never train on a damaged
or mismatched checkpoint). Files are written to a temporary name and renamed, so a crash never leaves a half file
under the real name.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil

import torch
import torch.distributed as dist

from ..parallel.collectives import group_active


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _ckpt_root(run_dir: str) -> str:
    return os.path.join(run_dir, "checkpoints")


def save(run_dir: str, step: int, model, opt, rank: int, world: int, extra: dict, keep_last: int) -> str:
    d = os.path.join(_ckpt_root(run_dir), f"step_{step:08d}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"rank_{rank:05d}.pt")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step}, path + ".tmp")
    os.replace(path + ".tmp", path)
    shas = [None] * world
    if group_active():
        dist.all_gather_object(shas, _sha256(path))
    else:
        shas[0] = _sha256(path)
    if rank == 0:
        manifest = {"step": step, "world": world, "files": {f"rank_{g:05d}.pt": s for g, s in enumerate(shas)}, **extra}
        with open(os.path.join(d, "manifest.json.tmp"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        os.replace(os.path.join(d, "manifest.json.tmp"), os.path.join(d, "manifest.json"))
        complete = sorted(p for p in os.listdir(_ckpt_root(run_dir))
                          if os.path.exists(os.path.join(_ckpt_root(run_dir), p, "manifest.json")))
        for old in complete[:-keep_last]:
            shutil.rmtree(os.path.join(_ckpt_root(run_dir), old), ignore_errors=True)
    if group_active():
        dist.barrier()
    return d


def latest(run_dir: str) -> dict | None:
    root = _ckpt_root(run_dir)
    if not os.path.isdir(root):
        return None
    for name in sorted(os.listdir(root), reverse=True):
        m = os.path.join(root, name, "manifest.json")
        if os.path.exists(m):
            with open(m, encoding="utf-8") as f:
                manifest = json.load(f)
            manifest["dir"] = os.path.join(root, name)
            return manifest
    return None


def _checked_state(manifest: dict, rank: int, world: int, device) -> dict:
    """This rank's checkpoint file, after every rank has checked its own file's checksum (all ranks raise together)."""
    if manifest["world"] != world:
        raise RuntimeError(f"checkpoint was written by {manifest['world']} GPUs, this run has {world}")
    name = f"rank_{rank:05d}.pt"
    path = os.path.join(manifest["dir"], name)
    ok = os.path.exists(path) and _sha256(path) == manifest["files"].get(name)
    bad = torch.tensor([0 if ok else 1])
    if group_active():
        dist.all_reduce(bad)
    if int(bad.item()):
        raise RuntimeError(f"checkpoint {manifest['dir']}: {int(bad.item())} file(s) do not match their checksum")
    return torch.load(path, map_location=device, weights_only=True)


def read_manifest(ckpt_dir: str) -> dict:
    """The manifest of one checkpoint directory (step_<k>), for starting a new stage from it."""
    path = os.path.join(ckpt_dir, "manifest.json")
    if not os.path.exists(path):
        raise RuntimeError(f"{ckpt_dir} has no manifest.json: not a complete checkpoint")
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    manifest["dir"] = ckpt_dir
    return manifest


def vocab_perm_of(manifest: dict, world: int) -> torch.Tensor | None:
    """The vocabulary ordering a checkpoint was trained with (every rank holds the same copy; read rank 0's).
    A new stage must keep it: each GPU's vocabulary block of the trained weights depends on it."""
    state = torch.load(os.path.join(manifest["dir"], "rank_00000.pt"), map_location="cpu", weights_only=True)
    return state["model"].get("vocab_perm")


def load_weights(manifest: dict, model, rank: int, world: int) -> None:
    """Start a new stage from a checkpoint: the model's weights only (fresh optimizer, step count from 0)."""
    state = _checked_state(manifest, rank, world, next(model.parameters()).device)
    model.load_state_dict(state["model"])


def load(manifest: dict, model, opt, rank: int, world: int) -> int:
    """Every rank checks its own file, then all ranks agree: if any check fails, EVERY rank raises (one rank stopping
    alone would leave the others waiting in a collective forever)."""
    state = _checked_state(manifest, rank, world, next(model.parameters()).device)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    return int(state["step"])
