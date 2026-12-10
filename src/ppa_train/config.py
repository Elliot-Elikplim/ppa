"""Model configuration and the shape rule: the model's shape follows from the number of shares N.

What: `ModelConfig` holds one model's shape; `shape_for(n)` returns the shape whose per-GPU share is closest to the
fixed share size (170M parameters) at N shares; `share_params(cfg)` counts one GPU's parameters exactly.
Why: N comes from the cluster. Adding GPUs adds shares of the same size, so the shape is computed, not written by hand.
Errors: `shape_for` raises ValueError when no shape at N keeps the minimum depth (the known ShardPPA limit past 8
GPUs, the Limits section of README.md), and `ModelConfig.validate` raises when N does not split the width or the vocabulary.
"""
from __future__ import annotations

from dataclasses import dataclass

SHARE_PARAMS = 170_000_000      # fixed per-GPU share
VOCAB = 200_704                 # SuperBPE 200k, padded; fixed at every N
WIDTH_PER_SHARE = 256           # w: each GPU's slice of every token's state
MIN_LAYERS = 4


@dataclass(frozen=True)
class ModelConfig:
    n_shares: int                 # N: one per GPU
    dim: int                      # d = N x w
    n_layers: int
    vocab_size: int = VOCAB
    doc_len: int = 64             # color segment: consecutive tokens that use one color's blocks in a layer
    rope_base: float = 10_000.0   # raise it for long windows (each context-extension stage sets its own)
    attention: str = "full"       # "full": causal over the whole sequence; "segment": inside each segment only
    norm_eps: float = 1e-5
    avs_anchor_every: int = 0     # 0: attention in every layer; k: AVS in every layer except each k-th (the anchor)
    shared_colors: bool = False   # color weights = (shared + own) / 2 in every part (attention or AVS, mixes, FFN)

    @property
    def avs_layers(self) -> tuple:
        """Layers that use AVS (ANITE Void Scan) instead of attention: all but every k-th (k = avs_anchor_every)."""
        k = self.avs_anchor_every
        return () if k <= 0 else tuple(i for i in range(self.n_layers) if (i + 1) % k)

    @property
    def width(self) -> int:       # w, one GPU's slice of the state
        return self.dim // self.n_shares

    @property
    def attn_channels(self) -> int:   # a = w / N, attention channels per share per color
        return self.width // self.n_shares

    @property
    def heads_per_share(self) -> int:
        return max(1, self.attn_channels // 32)

    @property
    def head_dim(self) -> int:
        return self.attn_channels // self.heads_per_share

    @property
    def ffn_per_color(self) -> int:
        """SwiGLU width per share per color: the layer's parameters match a dense layer's 12 d^2 split N^2 ways."""
        w, a = self.width, self.attn_channels
        return max(8, int(round((9 * w - 4 * a) / 3 / 8)) * 8)

    @property
    def vocab_block(self) -> int:     # words per GPU in the two-level vocabulary head
        return self.vocab_size // self.n_shares

    def validate(self) -> None:
        n = self.n_shares
        if n < 1 or self.dim % n or self.width % n:
            raise ValueError(f"width {self.dim} must split into {n} shares and each share into {n} pieces")
        if self.vocab_size % n or self.vocab_block % 16:
            raise ValueError(f"vocabulary {self.vocab_size} must split into {n} blocks, each a multiple of 16")
        if self.attention not in ("full", "segment"):
            raise ValueError("attention must be full or segment")
        if self.avs_anchor_every < 0:
            raise ValueError("avs_anchor_every must be 0 (no AVS) or a positive layer interval")
        if self.attn_channels % self.heads_per_share or self.head_dim % 2:
            raise ValueError("attention channels per share must split into heads of even size")


def share_params(c: ModelConfig) -> int:
    """Exact parameter count on one GPU (checked against the model in the tests)."""
    n, w, d, a, f = c.n_shares, c.width, c.dim, c.attn_channels, c.ffn_per_color
    colors = n + 1 if c.shared_colors else n                  # the shared term is one more block of each weight
    rest = a * w + 3 * w * w + 3 * w * f                      # mixes and FFN
    attn_layer = colors * (w * 3 * a + rest) + 2 * w
    avs_layer = colors * (w * 2 * a + 3 * a * a + rest) + 2 * w + 7 * a   # + conv (4a), dt_bias, log_A, D_skip
    n_avs = len(c.avs_layers)
    return (c.vocab_size * w + w + c.vocab_block * d + n * w + (c.n_layers - n_avs) * attn_layer
            + n_avs * avs_layer)


def shape_for(n: int, share: int = SHARE_PARAMS, width_per_share: int = WIDTH_PER_SHARE, **kw) -> ModelConfig:
    """The shape at N shares whose per-GPU share is closest to `share`."""
    best = None
    for layers in range(1, 129):
        c = ModelConfig(n_shares=n, dim=width_per_share * n, n_layers=layers, **kw)
        gap = abs(share_params(c) - share)
        if best is None or gap < best[0]:
            best = (gap, c)
    c = best[1]
    c.validate()
    if c.n_layers < MIN_LAYERS:
        raise ValueError(f"at N={n} a {share / 1e6:.0f}M share leaves only {c.n_layers} layers (minimum "
                         f"{MIN_LAYERS}); ShardPPA needs design work past this point (the Limits section of README.md)")
    return c


# Named presets. "validate-1b": the first production model, 8 GPUs (README.md).
PRESETS = {"validate-1b": lambda: shape_for(8)}
