# PPA

PPA (Parallel Plexus Algorithm) is a way to train one dense language model across N GPUs where each GPU does 1/N of
the work for every token, and the model gets bigger as you add GPUs. This repository holds ShardPPA, the version of
PPA I use for real training runs, along with its tests and the measurements behind the numbers below.

## The idea

The usual ways of training on many GPUs either copy the whole model onto every GPU (data parallel) or cut each layer
into pieces that have to talk to each other all the time (tensor parallel). PPA does something different.

Each GPU holds a fixed share of the model (the shape is sized for about 170M parameters per GPU; the current
formula lands at 140M to 160M) and a slice of every token's state. With N GPUs a
token's state is split into N slices of width d / N. Each layer runs its attention (or AVS) and feed-forward work on
the local slice, then mixes across GPUs with one all-to-all exchange: piece h of every GPU's slice goes to GPU h.
Tokens are assigned colours, and a token of colour c only uses colour c's weights on every share, so each GPU spends
1/N of the full per-token compute on every unique token.

Two things follow from that:

* the work per GPU per token shrinks as 1/N while the model grows with N, and
* the bytes each GPU sends per token go down as N goes up, because the slices get thinner.

The second point is why I think PPA fits training on many loosely connected GPUs, not just one tightly linked
cluster.

## What has been measured

All numbers come from the files in `receipts/` unless marked as counted.

| What | Result |
|---|---|
| Work per GPU per token, N = 2, 4, 8, 16 | 0.457, 0.219, 0.109, 0.054 of the full token (target 1/N), counted |
| Bytes sent per GPU per token | 15,232 at N = 8 and 7,560 at N = 64, counted |
| Training speed, 8 x H100, 32,768 tokens per step | 3.70M unique tokens/s, 3.90M with the FP8 vocabulary head |
| Exactness | 2 and 4 real processes match the single-process reference in loss and every gradient (float64) |
| Quality at small scale (N = 4, width 256, WikiText-2, 600 steps) | validation loss 6.779 against 6.478 for a dense model of the same size on the same tokens: 0.30 nats behind |
| Against dense tensor parallel on the same GPUs (compiled, same model shape) | 8 x B300: 1.27M against 322k tokens/s (3.9x); 4 x B300: 440k against 178k (2.5x). PPA is faster because each GPU does 1/N of the work per token; the quality row above is the price at small scale |
| FP8 vocabulary head | changes the loss by -0.0017 and -0.0007 nats, inside the bound set before the run |

## Limits

These are worth knowing before you use it.

* Everything above was measured inside one machine. Running across machines over ordinary network links is the
  next thing I am testing.
* At 4 GPUs in one machine, the previous design (ColorPPA) was faster. ShardPPA starts to win from 8 GPUs.
* The shape is computed from N and the current design keeps enough depth up to 16 GPUs. Past that, `config.py`
  refuses instead of building a model that would train badly.
* The quality results are small scale. Closing the gap to a dense model at equal tokens is ongoing work.
* About 81% of a step on 8 x H100 goes to compute and layout copies; the layers are limited by memory traffic and
  small kernels, not by matrix maths. There is speed left to find.

## AVS

The model can use AVS (ANITE Void Scan) in place of attention in most layers, keeping full attention in every k-th
layer as an anchor. AVS is a selective scan with a fixed-size state, so memory does not grow with sequence length.
Each share scans its own channels, so it needs no extra communication.

## Getting started

Python 3.11 or newer and PyTorch 2.6 or newer.

```bash
pip install -e ".[dev]"
pytest
```

The tests run on CPU. They include multi-process checks with the gloo backend that compare ShardPPA against the
single-process reference, plus negative controls that make sure a wrong setup is caught. Run them on Linux: on my
Windows machine multi-process gloo hangs even for a two-process all-reduce with no PPA code involved, so the
multi-process tests do not finish there.

Train on your own text:

```bash
# turn text into token shards (needs a tokenizer.json)
pip install -e ".[data]"
python -m ppa_train.data.make_shards --tokenizer tokenizer.json --out /data/tokens corpus.txt

# one process per GPU
torchrun --nproc_per_node=8 -m ppa_train.train --config configs/validate-1b.toml
```

Measure speed on your hardware with generated tokens:

```bash
torchrun --nproc_per_node=8 -m ppa_train.bench --config configs/validate-1b.toml --steps 80
```

## Layout

| Path | What it holds |
|---|---|
| `src/ppa_train/config.py` | model shape computed from N |
| `src/ppa_train/model/shard.py` | ShardPPA (one share per process) and ShardPPAReference (all shares in one process) |
| `src/ppa_train/model/fp8.py` | FP8 matmul for the vocabulary head |
| `src/ppa_train/parallel/` | collectives and the all-to-all exchange between shares |
| `src/ppa_train/data/` | token shards with checksums, step-addressed batches, vocabulary blocks, prefetch |
| `src/ppa_train/train/` | run settings, AdamW and schedule, checkpoints, the training loop |
| `src/ppa_train/bench.py` | speed of the real training loop on generated tokens |
| `docs/ARCHITECTURE.md` | how the pieces fit together |
| `receipts/` | the measurements behind the table above |

## Author

Elliot Elikplim Akpalu, ANITE Research.

## License

Apache License 2.0, see `LICENSE`.
