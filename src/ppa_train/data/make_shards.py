"""Turn text files into token shards (format ppa-tokens-v1) with the SuperBPE tokenizer.

    python -m ppa_train.data.make_shards --tokenizer vocab/tokenizer.json --out /data/tokens text1.txt text2.txt

What: reads each text file in ~200k-character pieces cut at line ends, encodes them with the Hugging Face `tokenizers`
library, appends the end-of-text id between files when --eos is given, and writes uint32 shards with checksums.
Inputs: UTF-8 text files; a tokenizer.json whose ids fit the model vocabulary (--vocab-size, default 200,704).
Errors: ValueError when an id is outside the vocabulary (the model would index past its embedding).
"""
from __future__ import annotations

import argparse

import numpy as np

from ..config import VOCAB
from .shards import write_token_shards


def _pieces(path: str, size: int = 200_000):
    cur, n = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            cur.append(line)
            n += len(line)
            if n >= size:
                yield "".join(cur)
                cur, n = [], 0
    if cur:
        yield "".join(cur)


def main() -> None:
    ap = argparse.ArgumentParser(description="Text files -> token shards.")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eos", type=int, default=None, help="id appended after each file")
    ap.add_argument("--vocab-size", type=int, default=VOCAB)
    ap.add_argument("--shard-tokens", type=int, default=1 << 28)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    parts = []
    for path in a.files:
        batch = list(_pieces(path))
        for enc in tok.encode_batch(batch):
            parts.append(np.asarray(enc.ids, dtype=np.int64))
        if a.eos is not None:
            parts.append(np.array([a.eos], dtype=np.int64))
    ids = np.concatenate(parts)
    if ids.max() >= a.vocab_size:
        raise ValueError(f"token id {int(ids.max())} is outside the vocabulary of {a.vocab_size}")
    meta = write_token_shards(ids, a.out, a.shard_tokens, source=", ".join(a.files))
    print(f"wrote {meta['total_tokens']:,} tokens in {len(meta['shards'])} shard(s) to {a.out}")


if __name__ == "__main__":
    main()
