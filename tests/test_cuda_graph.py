"""CUDA graph training step (GPU only): a graphed run gives exactly the same losses as an ungraphed run (one share, fp32,
no compile). Negative control: a different seed is caught as different, so the comparison can fail. One share needs no
process group: the training loop skips every collective when it runs alone."""
import json
import os

import numpy as np
import pytest
import torch

from ppa_train.data.shards import write_token_shards
from ppa_train.train.loop import run
from ppa_train.train.run_config import RunConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _losses(tmp_path, name, data, graph, seed=0):
    rc = RunConfig(data_dir=data, run_dir=str(tmp_path / name), seq=128, batch=4, steps=12, lr=2e-3,
                   warmup_steps=3, precision="fp32", compile=False, cuda_graph=graph, seed=seed, log_every=1,
                   ckpt_every=10 ** 9, final_checkpoint=False, count_tokens=1_000_000, capacity_scan_steps=200,
                   capacity_margin=1.5,
                   model={"shape": "explicit", "width_per_share": 64, "n_layers": 2, "vocab_size": 4096, "doc_len": 64})
    rc.check()
    run(rc, 0, 1, torch.device("cuda"), log=lambda s: None)
    with open(os.path.join(rc.run_dir, "metrics.jsonl"), encoding="utf-8") as f:
        return [json.loads(x)["loss"] for x in f]


def test_graphed_equals_ungraphed(tmp_path):
    rng = np.random.default_rng(0)
    data = str(tmp_path / "data")
    write_token_shards((rng.zipf(1.2, 60_000) - 1) % 4096, data)
    plain = _losses(tmp_path, "plain", data, graph=False)
    graphed = _losses(tmp_path, "graphed", data, graph=True)
    assert plain == graphed
    other_seed = _losses(tmp_path, "seed1", data, graph=True, seed=1)
    assert other_seed != graphed
