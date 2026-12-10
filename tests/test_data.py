"""Token shards and the step-addressed order: windows read back exactly, the order is a fixed function of (seed, step),
each epoch visits every window once. Negative controls: a changed shard file fails its checksum; ids outside uint32
are refused."""
import os

import numpy as np
import pytest
import torch

from ppa_train.data.shards import StepBatches, TokenShards, write_token_shards
from ppa_train.data.vocab import balanced_frequency_blocks


@pytest.fixture
def shard_dir(tmp_path):
    ids = np.arange(10_000) % 997
    write_token_shards(ids, str(tmp_path), shard_tokens=3_000, source="test")
    return str(tmp_path), ids


def test_windows_read_back(shard_dir):
    d, ids = shard_dir
    s = TokenShards(d)
    s.verify()
    x, y = s.window(0, 64)
    assert (x == ids[:64]).all() and (y == ids[1:65]).all()
    second_shard_first = s.windows_per_shard(64)[0]
    x, _ = s.window(second_shard_first, 64)
    assert (x == ids[3_000:3_064]).all()


def test_order_fixed_by_seed_and_step(shard_dir):
    s = TokenShards(shard_dir[0])
    a, b, c = StepBatches(s, 64, 4, seed=1), StepBatches(s, 64, 4, seed=1), StepBatches(s, 64, 4, seed=2)
    assert all((a.get(k)[0] == b.get(k)[0]).all() for k in (0, 5, 40))
    assert not (a.get(0)[0] == c.get(0)[0]).all()


def test_each_epoch_visits_every_window_once(shard_dir):
    sb = StepBatches(TokenShards(shard_dir[0]), 64, 4, seed=0)
    seen = np.concatenate([sb.window_ids(k) for k in range(sb.steps_per_epoch)])
    assert len(set(seen.tolist())) == len(seen) == sb.steps_per_epoch * 4


def test_negative_control_changed_file_fails_checksum(shard_dir):
    d, _ = shard_dir
    with open(os.path.join(d, "tokens_00001.bin"), "r+b") as f:
        f.seek(100)
        f.write(b"\x01\x02\x03\x04")
    with pytest.raises(RuntimeError, match="checksum"):
        TokenShards(d).verify()


def test_ids_outside_uint32_refused(tmp_path):
    with pytest.raises(ValueError):
        write_token_shards(np.array([-1, 2]), str(tmp_path))


def test_frequency_blocks_balance_load():
    counts = torch.tensor([1000, 500, 250, 125] + [10] * 60, dtype=torch.long)
    perm = balanced_frequency_blocks(counts, 4)
    assert sorted(perm.tolist()) == list(range(64))
    load = torch.zeros(4)
    load.index_add_(0, perm // 16, counts.float())
    assert load.max() / load.sum() < 0.6          # the top word alone is 40% of all occurrences
