"""The shape rule: the first production shape, the exact parameter count, and the guards (negative controls)."""
import pytest
import torch

from ppa_train.config import ModelConfig, shape_for, share_params
from ppa_train.model.shard import ShardPPA


def test_validate_1b_shape():
    c = shape_for(8)
    assert (c.dim, c.n_layers, c.width, c.attn_channels) == (2048, 11, 256, 32)
    assert abs(share_params(c) - 170e6) < 5e6
    assert 1.3e9 < 8 * share_params(c) < 1.45e9


@pytest.mark.parametrize("n,layers,avs,shared", [(2, 2, 0, False), (4, 3, 0, False), (8, 11, 0, False),
                                                 (4, 8, 4, False), (4, 8, 0, True), (8, 11, 4, True)])
def test_share_params_matches_the_model(n, layers, avs, shared):
    c = ModelConfig(n_shares=n, dim=256 * n, n_layers=layers, avs_anchor_every=avs, shared_colors=shared)
    with torch.device("meta"):
        m = ShardPPA(c, rank=0)
    assert share_params(c) == sum(p.numel() for p in m.parameters())


def test_shape_past_the_known_limit_is_refused():
    with pytest.raises(ValueError, match="design work"):
        shape_for(32)


def test_vocabulary_must_split():
    with pytest.raises(ValueError, match="vocabulary"):
        ModelConfig(n_shares=8, dim=2048, n_layers=2, vocab_size=1000).validate()


def test_avs_and_shared_keep_the_share_size():
    """With AVS (anchor every 4th layer) and shared + own weights, the auto shape still holds 170M per share."""
    c = shape_for(8, vocab_size=100352, avs_anchor_every=4, shared_colors=True)
    assert abs(share_params(c) - 170e6) < 5e6
    assert c.avs_layers == tuple(i for i in range(c.n_layers) if (i + 1) % 4)
