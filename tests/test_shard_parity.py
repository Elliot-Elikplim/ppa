"""ShardPPA across real processes (gloo, float64): N processes, each holding one share, reproduce the single-process
reference exactly (loss and every gradient). Negative controls: wrong colors and a too-small vocabulary capacity are
caught. Lossy and measurement-only exchange modes are checked for what they claim."""
import datetime
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ppa_train.config import ModelConfig
from ppa_train.model.shard import ShardPPA, ShardPPAReference

TOL = 1e-10


def _cfg(n, attention="full"):
    return ModelConfig(n_shares=n, dim=64 * n, n_layers=2, vocab_size=512, doc_len=16, attention=attention)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, q, opts):
    os.environ.setdefault("USE_LIBUV", "0")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(minutes=3))   # a stalled process fails fast
    try:
        c = _cfg(world, opts.get("attention", "full"))
        dtype = torch.float32 if opts.get("comm", "real") != "real" else torch.float64
        torch.manual_seed(7)
        vp = torch.randperm(c.vocab_size, generator=torch.Generator().manual_seed(3)) if opts.get("perm") else None
        avs = opts.get("avs", ())
        shared = ("attn", "mix", "ffn") if opts.get("shared") else ()
        ref = ShardPPAReference(c, vocab_perm=vp, avs_layers=avs, shared_colors=shared).to(dtype)
        if shared:                                    # own terms start at zero; give them values so both terms count
            with torch.no_grad():
                for L in ref.layers:
                    for name, prm in L.named_parameters():
                        if not name.startswith(("s_", "n1", "n2", "conv", "dt_bias", "log_A", "D_skip")):
                            prm.normal_(0, 0.02)
        g = torch.Generator().manual_seed(11)
        ids = torch.randint(0, c.vocab_size, (2, c.doc_len * world * 2), generator=g)
        tgt = torch.randint(0, c.vocab_size, (2, c.doc_len * world * 2), generator=g)
        ref_loss = ref(ids, tgt)
        ref_loss.backward()
        cap = opts.get("cap")
        if cap == "max":
            t = tgt.reshape(-1) if vp is None else vp[tgt.reshape(-1)]
            cap = int(torch.bincount(t // c.vocab_block, minlength=world).max())
        m = ShardPPA(c, rank, vocab_perm=vp, color_offset=opts.get("offset", 0), vocab_cap=cap,
                     comm=opts.get("comm", "real"), exchange_impl=opts.get("impl", "autograd"),
                     overlap_chunks=opts.get("chunks", 1), recompute=opts.get("recompute", False),
                     head_chunk_rows=opts.get("head_chunk_rows", 0), avs_layers=avs,
                     shared_colors=bool(shared)).to(dtype)
        m.load_from_reference(ref)
        loss = m(ids, tgt)
        loss.backward()
        rg = m.reference_grads(ref)
        worst, cos = 0.0, 1.0
        for name, p in m.named_parameters():
            r = rg[name]
            worst = max(worst, ((p.grad - r).abs().max() / r.abs().max().clamp_min(1e-30)).item())
            if r.abs().sum() > 0:
                cos = min(cos, torch.nn.functional.cosine_similarity(p.grad.flatten(), r.flatten(), dim=0).item())
        q.put({"rank": rank, "loss_err": abs(loss.item() - ref_loss.item()),
               "loss_rel": abs(loss.item() - ref_loss.item()) / ref_loss.item(), "grad_err": worst, "cos": cos,
               "dropped": int(m.dropped)})
    finally:
        dist.destroy_process_group()


def _run(world, **opts):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    ps = [ctx.Process(target=_worker, args=(r, world, port, q, opts)) for r in range(world)]
    for p in ps:
        p.start()
    res = [q.get(timeout=600) for _ in ps]
    for p in ps:
        p.join(timeout=120)
    return res


@pytest.mark.parametrize("world", [2, 4])
def test_shares_reproduce_reference_exactly(world):
    for r in _run(world):
        assert r["loss_err"] < 1e-12 and r["grad_err"] < TOL, r


def test_frequency_vocabulary_blocks_exact():
    for r in _run(2, perm=True):
        assert r["loss_err"] < 1e-12 and r["grad_err"] < TOL, r


def test_static_capacity_at_max_load_exact():
    for r in _run(2, cap="max"):
        assert r["dropped"] == 0 and r["loss_err"] < 1e-12 and r["grad_err"] < TOL, r


def test_negative_control_wrong_colors():
    assert max(max(r["loss_err"], r["grad_err"]) for r in _run(2, offset=1)) > 1e-3


def test_negative_control_capacity_too_small():
    res = _run(2, cap=4)
    assert all(r["dropped"] > 0 for r in res)
    assert max(max(r["loss_err"], r["grad_err"]) for r in res) > 1e-3


def test_fp8_exchange_close_to_exact():
    for r in _run(2, comm="fp8"):
        assert r["loss_rel"] < 0.02 and r["cos"] > 0.99, r


def test_local_mode_is_not_exact():
    assert max(r["loss_rel"] for r in _run(2, comm="local")) > 1e-6


def test_functional_exchange_exact():
    for r in _run(2, impl="functional"):
        assert r["loss_err"] < 1e-12 and r["grad_err"] < TOL, r


def test_chunked_overlap_exact():
    for r in _run(4, impl="functional", chunks=2):
        assert r["loss_err"] < 1e-12 and r["grad_err"] < TOL, r


def test_segment_attention_exact():
    for r in _run(2, attention="segment"):
        assert r["loss_err"] < 1e-12 and r["grad_err"] < TOL, r


def test_negative_control_full_attention_reaches_across_segments():
    """Same weights and tokens: attention over the whole sequence must give a different loss from attention inside
    each segment (else the long window would not be doing anything)."""
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(0, 512, (2, 16 * 2 * 4), generator=g)
    losses = []
    for att in ("full", "segment"):
        torch.manual_seed(7)
        losses.append(ShardPPAReference(_cfg(2, att)).double()(ids, ids.roll(-1, 1)).item())
    assert abs(losses[0] - losses[1]) > 1e-6, losses


def test_recompute_and_chunked_vocabulary_loss_exact():
    for r in _run(2, recompute=True, head_chunk_rows=16):
        assert r["loss_err"] < 1e-12 and r["grad_err"] < TOL, r


@pytest.mark.parametrize("world", [2, 4])
def test_avs_hybrid_exact(world):
    """AVS in layer 0, full attention in layer 1: N processes reproduce the reference (loss and every gradient)."""
    for r in _run(world, avs=(0,), impl="functional"):
        assert r["loss_err"] < 1e-12 and r["grad_err"] < TOL, r


def test_avs_recompute_exact():
    for r in _run(2, avs=(0, 1), impl="functional", recompute=True):
        assert r["loss_err"] < 1e-12 and r["grad_err"] < TOL, r


def test_avs_negative_control_wrong_colors():
    assert max(max(r["loss_err"], r["grad_err"]) for r in _run(2, avs=(0, 1), offset=1)) > 1e-3


@pytest.mark.parametrize("world", [2, 4])
def test_shared_colors_with_avs_exact(world):
    """Shared + own color weights with an AVS hybrid: N processes reproduce the reference, shared terms included."""
    for r in _run(world, avs=(0,), shared=True, impl="functional"):
        assert r["loss_err"] < 1e-12 and r["grad_err"] < TOL, r


def test_shared_colors_negative_control_wrong_colors():
    assert max(max(r["loss_err"], r["grad_err"]) for r in _run(2, avs=(0,), shared=True, offset=1)) > 1e-3


def _gather_worker(rank, world, port, q, opts):
    """load_from_reference then reference_state: rank 0 must get back the reference's state exactly."""
    os.environ.setdefault("USE_LIBUV", "0")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(minutes=3))
    try:
        c = ModelConfig(n_shares=world, dim=64 * world, n_layers=3, vocab_size=512, doc_len=16, attention="full",
                        avs_anchor_every=3, shared_colors=True)
        torch.manual_seed(7)
        vp = torch.randperm(c.vocab_size, generator=torch.Generator().manual_seed(3))
        ref = ShardPPAReference(c, vocab_perm=vp, shared_colors=("attn", "mix", "ffn")).double()
        with torch.no_grad():                         # every parameter distinct, so a misplaced piece shows
            for prm in ref.parameters():
                prm.normal_(0, 1)
        m = ShardPPA(c, (rank + opts.get("shift", 0)) % world, vocab_perm=vp, shared_colors=True).double()
        m.load_from_reference(ref)
        m.rank = rank                                 # the gather order follows the process rank
        st = m.reference_state()
        if rank == 0:
            want = ref.state_dict()
            missing = sorted(set(want) ^ set(st))
            worst = max((st[k] - want[k]).abs().max().item() for k in want if k in st and want[k].is_floating_point())
            q.put({"missing": missing, "worst": worst})
    finally:
        dist.destroy_process_group()


def _run_gather(world, **opts):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    ps = [ctx.Process(target=_gather_worker, args=(r, world, port, q, opts)) for r in range(world)]
    for p in ps:
        p.start()
    res = q.get(timeout=600)
    for p in ps:
        p.join(timeout=120)
    return res


@pytest.mark.parametrize("world", [2, 4])
def test_reference_state_round_trip_exact(world):
    """Shares gathered back into one model equal the reference they came from (AVS, shared colors, vocab blocks)."""
    r = _run_gather(world)
    assert r["missing"] == [] and r["worst"] == 0.0, r


def test_reference_state_negative_control_wrong_share_order():
    """Each process holding the wrong share must not gather back to the reference."""
    r = _run_gather(2, shift=1)
    assert r["worst"] > 1e-3, r
