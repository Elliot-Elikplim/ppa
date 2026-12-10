"""The training run: one process per GPU, each holding one share; every process reads the same batch.

    torchrun --nproc_per_node=8 -m ppa_train.train --config configs/validate-1b.toml

What: run(rc, rank, world, device) trains from step 0, or from the newest complete checkpoint in rc.run_dir, until
rc.steps, a time limit or a cost limit. N = world (one share per process).
Each step: next batch (prefetched), forward + backward (bf16 autocast on CUDA), gradient clipping over all shares,
AdamW step. Every log_every steps rank 0 writes one line of metrics (loss, unique tokens/s, step time, run time,
estimated cost) to metrics.jsonl and the console. Checkpoints every ckpt_every steps and at the end.
Stops: rc.steps reached -> "finished"; max_hours or max_cost_usd reached (counted across resumes) -> checkpoint, then
"stopped at limit". A vocabulary block over its capacity raises (the loss would silently change otherwise).
Output: <run_dir>/receipt.json (settings, model shape, measured speed, final loss, status).
"""
from __future__ import annotations

import dataclasses
import json
import os
import time

import torch
import torch.distributed as dist

from ..data.prefetch import Prefetcher
from ..data.shards import StepBatches, TokenShards
from ..data.vocab import balanced_frequency_blocks, scan_capacity
from ..model.shard import ShardPPA
from ..parallel.collectives import group_active
from . import checkpoint
from .optim import build_optimizer, clip_global, lr_at
from .run_config import RunConfig, model_config


def _max_across(x: float, device) -> float:
    t = torch.tensor([x], dtype=torch.float64, device=device)
    if group_active():
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _setup_data(rc: RunConfig, mc, rank: int, perm: torch.Tensor | None = None):
    """Data order, vocabulary blocks and block capacity. Every rank computes the same (deterministic) values;
    rank 0 also records them in the run directory. A given `perm` (a later stage) is kept, not recomputed."""
    shards = TokenShards(rc.data_dir)
    batches = StepBatches(shards, rc.seq, rc.batch, rc.seed)
    if perm is None and rc.frequency_blocks:
        counts = torch.from_numpy(shards.token_counts(mc.vocab_size, rc.count_tokens))
        perm = balanced_frequency_blocks(counts, mc.n_shares)
    cap = scan_capacity(batches, rc.capacity_scan_steps, mc.n_shares, mc.vocab_size, perm, rc.capacity_margin)
    if rank == 0:
        with open(os.path.join(rc.run_dir, "data_plan.json"), "w", encoding="utf-8") as f:
            json.dump({"data": shards.meta, "steps_per_epoch": batches.steps_per_epoch, "capacity": cap,
                       "frequency_blocks": rc.frequency_blocks}, f, indent=2)
    return shards, batches, perm, cap


def run(rc: RunConfig, rank: int, world: int, device, log=print) -> dict:
    os.makedirs(rc.run_dir, exist_ok=True)
    mc = model_config(rc, world)
    manifest = checkpoint.latest(rc.run_dir)
    stage_from = None
    if manifest is None and rc.init_from:                  # a new stage, started from an earlier stage's weights
        stage_from = checkpoint.read_manifest(rc.init_from)
    perm_from = checkpoint.vocab_perm_of(manifest or stage_from, world) if (manifest or stage_from) else None
    shards, batches, perm, cap = _setup_data(rc, mc, rank, perm_from)
    if rank == 0:
        shards.verify()                                    # checksum of every token file before any GPU time is spent
    model = ShardPPA(mc, rank, vocab_perm=perm, vocab_cap=cap["cap"], fp8_head=rc.fp8_head,
                     exchange_impl=rc.exchange_impl, overlap_chunks=rc.overlap_chunks, recompute=rc.recompute,
                     head_chunk_rows=rc.head_chunk_rows).to(device)
    model.init_weights(rc.seed)
    opt = build_optimizer(model, rc)
    start, elapsed_before = 0, 0.0
    if stage_from is not None:
        checkpoint.load_weights(stage_from, model, rank, world)
        if rank == 0:
            log(f"[train] new stage: weights from {stage_from['dir']} (step {stage_from['step']})")
    if manifest is not None:
        start = checkpoint.load(manifest, model, opt, rank, world)
        elapsed_before = manifest.get("elapsed_seconds", 0.0)
        if rank == 0:
            log(f"[train] resumed from step {start} ({manifest['dir']})")
    if rc.compile and device.type == "cuda":
        import torch._inductor.config as inductor_config
        inductor_config.reorder_for_compute_comm_overlap = rc.compile_overlap
    step_fn = torch.compile(model) if (rc.compile and device.type == "cuda") else model
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=(rc.precision == "bf16" and device.type == "cuda"))
    tokens_per_step = rc.batch * rc.seq
    gpus = world

    def cost(seconds: float) -> float:
        return seconds / 3600 * gpus * rc.gpu_hour_usd

    if rank == 0:
        log(f"[train] {world} shares (one per process), model {mc.n_layers} layers, width {mc.dim}, "
            f"{world * _params(model) / 1e6:,.1f}M parameters ({_params(model) / 1e6:,.1f}M per share), "
            f"{tokens_per_step:,} tokens per step, vocabulary capacity {cap['cap']}, "
            f"CUDA graph {'on' if (rc.cuda_graph and device.type == 'cuda') else 'off'}")
    fwd_bwd = _graphed_step(model, step_fn, autocast, rc, device) if (rc.cuda_graph and device.type == "cuda") else None
    val_batches = StepBatches(TokenShards(rc.val_dir), rc.seq, rc.batch, seed=12345) if rc.val_dir else None

    def evaluate_maybe(done: int) -> dict:
        """Held-out loss on the same fixed batches every time (val step k = the k-th fixed batch)."""
        if val_batches is None or not rc.eval_every or (done % rc.eval_every and done != rc.steps):
            return {}
        keep = model.dropped          # under a CUDA graph this is the graph's own buffer: keep the reference
        model.eval()
        total, dropped = 0.0, 0
        with torch.no_grad(), autocast:
            for k in range(min(rc.eval_batches, val_batches.steps_per_epoch)):
                ids, tgt = (torch.from_numpy(a).to(device) for a in val_batches.get(k))
                total += float(model(ids, tgt))
                dropped += int(model.dropped)
        model.train()
        model.dropped = keep
        n = min(rc.eval_batches, val_batches.steps_per_epoch)
        return {"val_loss": total / n, "val_tokens": n * rc.batch * rc.seq, "val_rows_over_capacity": dropped}

    t_run = time.perf_counter()
    t_log, loss_sum, dropped_sum, logged = t_run, None, None, 0
    status, last_loss, done = "finished", None, start
    stream = Prefetcher(batches, device, start)
    try:
        for step, ids, tgt in stream:
            if step >= rc.steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step, rc)
            if fwd_bwd is not None:
                loss = fwd_bwd(ids, tgt)                       # one CUDA graph replay: forward + backward
            else:
                with autocast:
                    loss = step_fn(ids, tgt)
                loss.backward()
            clip_global(list(model.parameters()), rc.grad_clip)
            opt.step()
            if fwd_bwd is None:
                opt.zero_grad(set_to_none=True)                # graphed: each replay overwrites the gradients
            # clone: under a graph, loss and dropped are the graph's own buffers, overwritten by the next replay
            loss_sum = loss.detach().clone() if loss_sum is None else loss_sum + loss.detach()
            dropped_sum = model.dropped.clone() if dropped_sum is None else dropped_sum + model.dropped
            done, logged = step + 1, logged + 1
            if done % rc.log_every == 0 or done == rc.steps:
                if _max_across(float(dropped_sum), device) > 0:
                    raise RuntimeError(f"vocabulary capacity {cap['cap']} exceeded before step {done}; raise "
                                       "capacity_margin or capacity_scan_steps")
                now = time.perf_counter()
                run_s = elapsed_before + (now - t_run)
                last_loss = float(loss_sum) / logged
                rec = {"step": done, "loss": last_loss, "lr": lr_at(step, rc), **evaluate_maybe(done),
                       "unique_tokens_per_s": logged * tokens_per_step / (now - t_log),
                       "step_ms": (now - t_log) / logged * 1000, "run_hours": run_s / 3600,
                       "cost_usd_estimate": cost(run_s)}
                if rank == 0:
                    with open(os.path.join(rc.run_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    val = f"  val {rec['val_loss']:.4f}" if "val_loss" in rec else ""
                    log(f"[train] step {done:7d}  loss {rec['loss']:.4f}{val}  {rec['unique_tokens_per_s']:,.0f} tok/s  "
                        f"{rec['step_ms']:.1f} ms/step  {rec['run_hours']:.2f} h  ${rec['cost_usd_estimate']:.2f}")
                # restart the interval clock after logging, so evaluation time is not counted as training speed
                t_log, loss_sum, dropped_sum, logged = time.perf_counter(), None, None, 0
                over_time = run_s / 3600 >= rc.max_hours
                over_cost = rc.max_cost_usd > 0 and cost(run_s) >= rc.max_cost_usd
                if _max_across(float(over_time or over_cost), device) > 0 and done < rc.steps:
                    status = "stopped at limit: " + ("time" if over_time else "cost")
                    break
            if done % rc.ckpt_every == 0 and done < rc.steps:
                _save(rc, done, model, opt, rank, world, mc, elapsed_before + (time.perf_counter() - t_run))
    finally:
        stream.close()
    if done > start and rc.final_checkpoint:   # at the end or at a limit (nothing new to save otherwise)
        _save(rc, done, model, opt, rank, world, mc, elapsed_before + (time.perf_counter() - t_run))
    receipt = {"status": status, "final_loss": last_loss, "steps": rc.steps, "world": world,
               "model": dataclasses.asdict(mc), "settings": dataclasses.asdict(rc),
               "run_hours": (elapsed_before + time.perf_counter() - t_run) / 3600,
               "git_commit": os.environ.get("PPA_GIT_COMMIT", "local")}
    if rank == 0:
        with open(os.path.join(rc.run_dir, "receipt.json"), "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
        log(f"[train] {status}")
    return receipt


def _graphed_step(model, step_fn, autocast, rc, device):
    """Forward + backward captured once as a CUDA graph, then replayed every step (launch overhead removed: measured
    in the research prototype at 7.65 -> 7.09 ms per step on one H100). Warm-up (where torch.compile compiles) runs on a side stream;
    the gradients are created inside the capture, so every replay writes them afresh (no zeroing between steps).
    The optimizer and gradient clipping run outside the graph. Returns fn(ids, tgt) -> loss (a graph buffer)."""
    static_ids = torch.zeros((rc.batch, rc.seq), dtype=torch.long, device=device)
    static_tgt = torch.zeros((rc.batch, rc.seq), dtype=torch.long, device=device)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            with autocast:
                step_fn(static_ids, static_tgt).backward()
    torch.cuda.current_stream().wait_stream(side)
    model.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with autocast:
            static_loss = step_fn(static_ids, static_tgt)
        static_loss.backward()

    def run(ids, tgt):
        static_ids.copy_(ids, non_blocking=True)
        static_tgt.copy_(tgt, non_blocking=True)
        graph.replay()
        return static_loss

    return run


def _params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def _save(rc, step, model, opt, rank, world, mc, elapsed):
    checkpoint.save(rc.run_dir, step, model, opt, rank, world,
                    {"elapsed_seconds": elapsed, "model": dataclasses.asdict(mc)}, rc.keep_last)
