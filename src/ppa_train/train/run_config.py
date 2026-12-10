"""Run settings, read from a TOML file (configs/*.toml).

What: RunConfig holds everything one training run needs; load_run_config(path) reads and checks it; model_config(rc,
world) gives the model shape, with N taken from the number of processes (one per GPU).
Model shape: [model] shape = "auto" uses the 170M-per-share rule (config.shape_for); "explicit" takes width_per_share
and n_layers from the file (small test models).
Errors: ValueError for unknown keys, missing required keys, or values out of range (fail closed: a typo never turns
into a silent default).
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields

from ..config import VOCAB, ModelConfig, shape_for


@dataclass
class RunConfig:
    data_dir: str
    run_dir: str
    seq: int = 512                     # tokens per sequence
    batch: int = 64                    # sequences per step (the same on every GPU: all GPUs eat the same tokens)
    steps: int = 1000
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 0
    precision: str = "bf16"            # "bf16" (autocast on CUDA, fp32 master weights) or "fp32"
    compile: bool = True
    cuda_graph: bool = True            # forward + backward as one CUDA graph (GPUs only)
    exchange_impl: str = "functional"  # "functional": traceable all-to-all (one compiled graph, can overlap)
    overlap_chunks: int = 1            # rows per mix split into chunks so exchanges overlap matmuls
    compile_overlap: bool = True       # let the compiler reorder communication around computation
    recompute: bool = False            # recompute each layer in backward (long windows: memory per token falls)
    head_chunk_rows: int = 0           # vocabulary loss in chunks of this many rows (0 = one piece)
    fp8_head: bool = False
    frequency_blocks: bool = True      # equal-load vocabulary blocks (counts from the training data)
    count_tokens: int = 100_000_000    # tokens read to count word frequencies
    capacity_scan_steps: int = 200
    capacity_margin: float = 1.1
    log_every: int = 10
    ckpt_every: int = 500
    keep_last: int = 3
    final_checkpoint: bool = True      # save at the end or at a limit (benchmarks turn it off)
    init_from: str = ""                # a new stage: start from this checkpoint directory's weights (step_<k>)
    val_dir: str = ""                  # held-out token shards; empty = no evaluation
    eval_every: int = 0                # held-out loss every this many steps (and at the end); 0 = never
    eval_batches: int = 4              # batches of `batch` x `seq` held-out tokens per evaluation
    max_hours: float = 24.0            # hard limits across all resumes of this run
    max_cost_usd: float = 0.0          # 0 = no cost limit
    gpu_hour_usd: float = 0.0          # price per GPU-hour, for the cost estimate
    model: dict = field(default_factory=lambda: {"shape": "auto"})

    def check(self) -> None:
        if min(self.seq, self.batch, self.steps, self.log_every, self.ckpt_every, self.keep_last) < 1:
            raise ValueError("seq, batch, steps, log_every, ckpt_every and keep_last must be at least 1")
        if not (0 < self.lr < 1) or not (0 <= self.min_lr_ratio <= 1) or self.grad_clip <= 0:
            raise ValueError("lr, min_lr_ratio or grad_clip out of range")
        if self.exchange_impl not in ("autograd", "functional") or self.overlap_chunks < 1:
            raise ValueError("exchange_impl must be autograd or functional, overlap_chunks at least 1")
        if self.precision not in ("bf16", "fp32"):
            raise ValueError("precision must be bf16 or fp32")
        if self.capacity_margin <= 0 or self.capacity_scan_steps < 1:
            raise ValueError("capacity_margin must be positive and capacity_scan_steps at least 1")
        if self.max_hours <= 0 or self.max_cost_usd < 0 or self.gpu_hour_usd < 0:
            raise ValueError("limits must be positive")
        if self.max_cost_usd > 0 and self.gpu_hour_usd <= 0:
            raise ValueError("a cost limit needs gpu_hour_usd")
        if self.model.get("shape") not in ("auto", "explicit"):
            raise ValueError("[model] shape must be auto or explicit")


def load_run_config(path: str, **overrides) -> RunConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    raw.update(overrides)
    known = {f.name for f in fields(RunConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    rc = RunConfig(**raw)
    rc.check()
    return rc


def model_config(rc: RunConfig, world: int) -> ModelConfig:
    """[model] keys: shape ("auto" or "explicit"), doc_len (color segment), vocab_size, rope_base, attention ("full":
    causal over the whole sequence, so the context window is seq; "segment": inside each segment only),
    avs_anchor_every (0: attention everywhere; k: AVS in all layers but every k-th), shared_colors (shared + own color
    weights), and for explicit shapes width_per_share and n_layers. The auto shape keeps 170M per share with them."""
    m = dict(rc.model)
    shape = m.pop("shape")
    common = {"doc_len": int(m.pop("doc_len", 64)), "vocab_size": int(m.pop("vocab_size", VOCAB)),
              "rope_base": float(m.pop("rope_base", 10_000.0)), "attention": str(m.pop("attention", "full")),
              "avs_anchor_every": int(m.pop("avs_anchor_every", 0)), "shared_colors": bool(m.pop("shared_colors", False))}
    if shape == "auto":
        if m:
            raise ValueError(f"unknown [model] keys for shape = auto: {sorted(m)}")
        c = shape_for(world, **common)
    else:
        try:
            c = ModelConfig(n_shares=world, dim=int(m.pop("width_per_share")) * world, n_layers=int(m.pop("n_layers")),
                            **common)
        except KeyError as e:
            raise ValueError(f"[model] shape = explicit needs {e}") from None
        if m:
            raise ValueError(f"unknown [model] keys: {sorted(m)}")
        c.validate()
    if rc.seq % (c.doc_len * world):
        raise ValueError(f"seq {rc.seq} must hold a whole number of segments per color ({c.doc_len} x {world})")
    return c
