from __future__ import annotations

from dataclasses import dataclass
import gc
import time
from typing import Callable, TypeVar

import torch

T = TypeVar("T")


@dataclass(frozen=True)
class StepProfile:
    """Synchronized wall time and allocated peak (MiB, despite the legacy name)."""

    elapsed_s: float
    peak_memory_mb: float
    backend: str
    num_alloc_retries: int = 0
    num_ooms: int = 0
    midpoint_s: float = 0.0

    @property
    def valid(self) -> bool:
        return self.num_alloc_retries == 0 and self.num_ooms == 0


def measure_step(
    fn: Callable[[], T], *, device: str | torch.device | None = None,
    disable_gc: bool = False,
) -> StepProfile:
    """Measure a callback; CUDA OOM propagates and never becomes a valid sample."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_stats(device) if cuda else {}
    gc_enabled = gc.isenabled()
    if disable_gc:
        gc.disable()
    try:
        start = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize(device)
        end = time.perf_counter()
    finally:
        if disable_gc and gc_enabled:
            gc.enable()
    after = torch.cuda.memory_stats(device) if cuda else {}
    return StepProfile(
        elapsed_s=end - start,
        peak_memory_mb=float(torch.cuda.max_memory_allocated(device)) / 1024**2 if cuda else 0.0,
        backend=device.type,
        num_alloc_retries=after.get("num_alloc_retries", 0) - before.get("num_alloc_retries", 0),
        num_ooms=after.get("num_ooms", 0) - before.get("num_ooms", 0),
        midpoint_s=(start + end) / 2,
    )


__all__ = ["StepProfile", "measure_step"]
