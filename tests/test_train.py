"""Training across real processes (gloo, CPU, fp32, tiny model): resume continues exactly, limits stop the run with a
checkpoint, training lowers the loss. Negative controls: a damaged checkpoint and a vocabulary block over its capacity
are refused instead of training on."""
import datetime
import json
import os
import socket

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ppa_train.data.shards import write_token_shards
from ppa_train.train.run_config import RunConfig

WORLD = 2


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, q, rc):
    os.environ.setdefault("USE_LIBUV", "0")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(minutes=3))   # a hang fails the test instead of waiting
    try:
        from ppa_train.train.loop import run
        torch.use_deterministic_algorithms(True)
        q.put((rank, run(rc, rank, world, torch.device("cpu"), log=lambda s: None)))
    except Exception as e:
        q.put((rank, f"{type(e).__name__}: {e}"))
    finally:
        dist.destroy_process_group()


def _train(rc):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    ps = [ctx.Process(target=_worker, args=(r, WORLD, port, q, rc)) for r in range(WORLD)]
    for p in ps:
        p.start()
    res = dict(q.get(timeout=600) for _ in ps)
    for p in ps:
        p.join(timeout=120)
    return res


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    phrase = rng.integers(0, 512, 37)                                  # repeated text: learnable
    ids = np.concatenate([np.tile(phrase, 300), rng.integers(0, 512, 2_000)])
    d = tmp_path / "data"
    write_token_shards(ids, str(d), shard_tokens=5_000)
    return str(d)


def _rc(data_dir, run_dir, **kw):
    base = dict(data_dir=data_dir, run_dir=run_dir, seq=64, batch=2, steps=6, lr=3e-3, min_lr_ratio=1.0,
                warmup_steps=1, precision="fp32", compile=False, log_every=1, ckpt_every=3, keep_last=5,
                count_tokens=100_000, capacity_scan_steps=1_000, capacity_margin=1.5,
                model={"shape": "explicit", "width_per_share": 64, "n_layers": 2, "vocab_size": 512, "doc_len": 16})
    base.update(kw)
    rc = RunConfig(**base)
    rc.check()
    return rc


def _losses(run_dir):
    with open(os.path.join(run_dir, "metrics.jsonl"), encoding="utf-8") as f:
        return {r["step"]: r["loss"] for r in map(json.loads, f)}


def _weights(run_dir, step):
    d = os.path.join(run_dir, "checkpoints", f"step_{step:08d}")
    return [torch.load(os.path.join(d, f"rank_{g:05d}.pt"), weights_only=True)["model"] for g in range(WORLD)]


def test_resume_continues_exactly(data_dir, tmp_path):
    straight = str(tmp_path / "straight")
    _train(_rc(data_dir, straight))
    split = str(tmp_path / "split")
    first = _train(_rc(data_dir, split, steps=3))
    assert first[0]["status"] == "finished"
    second = _train(_rc(data_dir, split, steps=6))
    assert second[0]["status"] == "finished"
    a, b = _losses(straight), _losses(split)
    assert [a[k] for k in (4, 5, 6)] == [b[k] for k in (4, 5, 6)]
    for wa, wb in zip(_weights(straight, 6), _weights(split, 6), strict=True):
        assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_negative_control_damaged_checkpoint_refused(data_dir, tmp_path):
    run_dir = str(tmp_path / "run")
    _train(_rc(data_dir, run_dir, steps=3))
    path = os.path.join(run_dir, "checkpoints", "step_00000003", "rank_00001.pt")
    with open(path, "r+b") as f:
        f.seek(os.path.getsize(path) // 2)
        f.write(b"\x00" * 8)
    res = _train(_rc(data_dir, run_dir, steps=6))
    assert all(isinstance(r, str) and "checksum" in r for r in res.values())


def test_cost_limit_stops_with_checkpoint(data_dir, tmp_path):
    run_dir = str(tmp_path / "run")
    res = _train(_rc(data_dir, run_dir, steps=50, max_cost_usd=1e-9, gpu_hour_usd=1.0))
    assert res[0]["status"] == "stopped at limit: cost"
    assert os.path.exists(os.path.join(run_dir, "checkpoints", "step_00000001", "manifest.json"))


def test_negative_control_capacity_overflow_raises(data_dir, tmp_path):
    res = _train(_rc(data_dir, str(tmp_path / "run"), capacity_margin=0.2))
    assert all(isinstance(r, str) and "capacity" in r for r in res.values())


def test_training_lowers_the_loss(data_dir, tmp_path):
    run_dir = str(tmp_path / "run")
    _train(_rc(data_dir, run_dir, steps=40, log_every=5, ckpt_every=100))
    losses = _losses(run_dir)
    assert losses[40] < losses[5] - 0.5, losses


@pytest.fixture
def val_dir(tmp_path):
    rng = np.random.default_rng(1)
    phrase = rng.integers(0, 512, 37)
    d = tmp_path / "val"
    write_token_shards(np.tile(phrase, 60), str(d), shard_tokens=5_000)
    return str(d)


def _val_losses(run_dir):
    with open(os.path.join(run_dir, "metrics.jsonl"), encoding="utf-8") as f:
        return {r["step"]: r["val_loss"] for r in map(json.loads, f) if "val_loss" in r}


def test_new_stage_starts_from_earlier_weights(data_dir, val_dir, tmp_path):
    stage1 = str(tmp_path / "stage1")
    _train(_rc(data_dir, stage1, steps=6, val_dir=val_dir, eval_every=1))
    end_of_stage1 = _val_losses(stage1)[6]
    ckpt = os.path.join(stage1, "checkpoints", "step_00000006")
    # a near-zero learning rate: after one step the weights are still stage 1's final weights
    stage2 = str(tmp_path / "stage2")
    _train(_rc(data_dir, stage2, steps=1, lr=1e-9, val_dir=val_dir, eval_every=1, init_from=ckpt))
    assert abs(_val_losses(stage2)[1] - end_of_stage1) < 1e-4
    # negative control: the same stage without init_from starts from fresh weights and is far away
    fresh = str(tmp_path / "fresh")
    _train(_rc(data_dir, fresh, steps=1, lr=1e-9, val_dir=val_dir, eval_every=1))
    assert abs(_val_losses(fresh)[1] - end_of_stage1) > 1e-3     # ten times the match tolerance above


def test_negative_control_new_stage_from_damaged_checkpoint_refused(data_dir, tmp_path):
    stage1 = str(tmp_path / "stage1")
    _train(_rc(data_dir, stage1, steps=3))
    ckpt = os.path.join(stage1, "checkpoints", "step_00000003")
    path = os.path.join(ckpt, "rank_00000.pt")
    with open(path, "r+b") as f:
        f.seek(os.path.getsize(path) // 2)
        f.write(b"\x00" * 8)
    res = _train(_rc(data_dir, str(tmp_path / "stage2"), steps=2, init_from=ckpt))
    assert all(isinstance(r, str) and "checksum" in r for r in res.values())
