# Architecture

One Python package, `ppa_train` . Modules depend in one direction:

```
config  ->  model (ShardPPA, reference, FP8)  ->  parallel (collectives, exchange)
config  ->  data (shards, order, vocabulary blocks, prefetch)
model + data  ->  train (settings, optimizer, checkpoints, loop)
planned: eval, launch
```

## Model

ShardPPA trains one dense model on N GPUs. Each GPU (one process, rank g) holds a w = d / N slice of every token's
state and one 170M-parameter share. Per layer, a document of color c uses only color c's blocks on every share, so each
share does 1/N of the work for every unique token.

* **Attention sublayer:** RMSNorm of the slice, attention on a = w / N channels, then a Monarch mix: a per-share
  matrix, one all-to-all (piece h of every share's slice goes to share h), a second per-share matrix.
* **Attention reach:** each 64-token segment computes its queries, keys and values with its own color's blocks;
  attention then runs in sequence order over the whole sequence (the context window is the sequence length), and the
  result goes back into color-group layout for the mix. The q, k and v moved for this are a = w / N channels wide.
* **FFN sublayer:** RMSNorm, SwiGLU of color c, the same mix.
* **Vocabulary head (two levels):** p(block) from N numbers per token summed over shares; then each token's slices go
  to the GPU owning its target word's block, which computes the word probability inside the block (optionally FP8).

## Correctness

`ShardPPAReference` runs all N shares in one process and defines correct behaviour. `ShardPPA` runs one share per
process. The tests compare them in float64 across real processes (loss and every gradient) and include negative
controls. The reference matches our research prototype's on the same weights.

## Scaling

The shape is computed from N (`config.shape_for`): width d = 256 x N, layers chosen so each share stays near 170M.
Today's design keeps enough depth up to 16 GPUs; past that it refuses (see Limits in README.md).

## Data

Token ids live in flat uint32 files with a SHA-256 each (`data/shards.py`). Batch k is a fixed function of (seed, k),
so every GPU reads the same batch without communicating and a resumed run continues with exactly the same tokens.
Vocabulary blocks are cut by word frequency so each GPU's block gets about 1/N of the targets; the rows each block
receives per step are fixed by a scan before training (static shapes, no host synchronisation).

## Training run

`python -m ppa_train.train --config <file>` under `torchrun`, one process per GPU. Each step: prefetched batch, forward
and backward (bf16 autocast on GPUs, fp32 master weights), gradient clipping over all shares, AdamW. Checkpoints are
one file per GPU plus a manifest written last; a run resumes from the newest complete one. Time and cost limits count
across resumes. Rank 0 writes `metrics.jsonl` and `receipt.json`.
