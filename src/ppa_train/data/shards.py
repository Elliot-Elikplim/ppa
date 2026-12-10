"""Token shards on disk and the step-addressed batch order.

Format "ppa-tokens-v1": flat uint32 files (tokens_00000.bin, ...) of token ids, read zero-copy through the page cache,
plus tokens.json with each file's token count and SHA-256. Nothing is packed on disk.

What:
  write_token_shards(ids, out_dir, ...)  1-D ids -> shard files + tokens.json
  TokenShards(dir)                       read-only view; window(i, seq) -> (ids, targets) of non-overlapping window i;
                                         verify() checks every file against its SHA-256
  StepBatches(shards, seq, batch, seed)  batch k is a fixed function of (seed, k): every GPU computes the same batch
                                         from the step number alone, and a resumed run gets exactly the same tokens.
                                         Each epoch visits every window once, in an order shuffled by (seed, epoch).
Errors: ValueError for an unknown format, ids outside uint32, or too little data for one batch; RuntimeError when a
file fails its checksum.
Origin: our research prototype's memmap_stream.py (same addressing), plus checksums.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

FORMAT = "ppa-tokens-v1"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def write_token_shards(ids, out_dir: str, shard_tokens: int = 1 << 28, source: str = "") -> dict:
    ids = np.asarray(ids)
    if ids.size == 0 or ids.min() < 0 or ids.max() >= 2 ** 32:
        raise ValueError("token ids must be non-empty and fit in uint32")
    os.makedirs(out_dir, exist_ok=True)
    shards = []
    for k, start in enumerate(range(0, len(ids), shard_tokens)):
        name = f"tokens_{k:05d}.bin"
        path = os.path.join(out_dir, name)
        ids[start:start + shard_tokens].astype(np.uint32).tofile(path)
        shards.append({"file": name, "tokens": int(min(shard_tokens, len(ids) - start)), "sha256": _sha256(path)})
    meta = {"format": FORMAT, "dtype": "uint32", "total_tokens": int(len(ids)), "shards": shards, "source": source}
    with open(os.path.join(out_dir, "tokens.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


class TokenShards:
    def __init__(self, shard_dir: str):
        self.dir = shard_dir
        with open(os.path.join(shard_dir, "tokens.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"unknown token-shard format {self.meta.get('format')!r}")
        self.maps = [np.memmap(os.path.join(shard_dir, s["file"]), dtype=np.uint32, mode="r", shape=(s["tokens"],))
                     for s in self.meta["shards"]]

    def verify(self) -> None:
        for s in self.meta["shards"]:
            if _sha256(os.path.join(self.dir, s["file"])) != s["sha256"]:
                raise RuntimeError(f"token shard {s['file']} does not match its checksum")

    def windows_per_shard(self, seq: int) -> list[int]:
        return [(len(m) - 1) // seq for m in self.maps]          # a window needs seq + 1 tokens (targets)

    def window(self, i: int, seq: int):
        for m, nw in zip(self.maps, self.windows_per_shard(seq), strict=True):
            if i < nw:
                raw = np.asarray(m[i * seq:i * seq + seq + 1], dtype=np.int64)
                return raw[:-1], raw[1:]
            i -= nw
        raise IndexError("window index out of range")

    def token_counts(self, vocab_size: int, max_tokens: int | None = None) -> np.ndarray:
        """How often each id occurs (over the first max_tokens tokens, or all)."""
        counts = np.zeros(vocab_size, dtype=np.int64)
        left = max_tokens
        for m in self.maps:
            part = m if left is None else m[:left]
            counts += np.bincount(np.asarray(part), minlength=vocab_size)[:vocab_size]
            if left is not None:
                left -= len(part)
                if left <= 0:
                    break
        return counts


class StepBatches:
    def __init__(self, shards: TokenShards, seq: int, batch: int, seed: int = 0):
        self.shards, self.seq, self.batch, self.seed = shards, seq, batch, seed
        self.total = sum(shards.windows_per_shard(seq))
        if self.total < batch:
            raise ValueError(f"{self.total} windows of {seq} tokens is less than one batch of {batch}")
        self.steps_per_epoch = self.total // batch
        self._perm: dict[int, np.ndarray] = {}

    def _order(self, epoch: int) -> np.ndarray:
        if epoch not in self._perm:
            self._perm = {epoch: np.random.default_rng([self.seed, epoch]).permutation(self.total)}
        return self._perm[epoch]

    def window_ids(self, step: int) -> np.ndarray:
        epoch, k = divmod(step, self.steps_per_epoch)
        return self._order(epoch)[k * self.batch:(k + 1) * self.batch]

    def get(self, step: int):
        """(ids, targets) as int64 arrays [batch, seq] for this step."""
        pairs = [self.shards.window(int(i), self.seq) for i in self.window_ids(step)]
        return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
