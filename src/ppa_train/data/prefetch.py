"""Background batch loading: the next steps' batches are read and copied to the device while the GPU computes.

What: Prefetcher(batches, device, start_step, depth) is an iterator over (step, ids, targets) with ids and targets on
`device` (int64 [batch, seq]). A worker thread reads `depth` steps ahead into pinned memory (on CUDA); the copy to the
GPU is non-blocking. close() stops the thread.
Errors: an exception in the worker is raised in the training thread at the next step (never swallowed).
"""
from __future__ import annotations

import queue
import threading

import torch


class Prefetcher:
    def __init__(self, batches, device, start_step: int, depth: int = 3):
        self.batches, self.device, self.step = batches, torch.device(device), start_step
        self._q: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._work, args=(start_step,), daemon=True)
        self._t.start()

    def _work(self, step: int):
        pin = self.device.type == "cuda"
        while not self._stop.is_set():
            try:
                ids, tgt = self.batches.get(step)
                item = (step, torch.from_numpy(ids), torch.from_numpy(tgt))
                if pin:
                    item = (step, item[1].pin_memory(), item[2].pin_memory())
            except Exception as e:  # handed to the training thread
                item = e
            while not self._stop.is_set():
                try:
                    self._q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue
            if isinstance(item, Exception):
                return
            step += 1

    def __iter__(self):
        return self

    def __next__(self):
        item = self._q.get()
        if isinstance(item, Exception):
            raise item
        step, ids, tgt = item
        nb = self.device.type == "cuda"
        return step, ids.to(self.device, non_blocking=nb), tgt.to(self.device, non_blocking=nb)

    def close(self):
        self._stop.set()
        self._t.join(timeout=5)
