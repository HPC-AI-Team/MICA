"""Model-independent callbacks for protected memory and paired-time calibration."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import copy
import random
from statistics import fmean
from typing import Callable

import torch
import numpy as np

from .profiling import measure_step


class TrainingState:
    """CPU snapshot for matched measurements; restore outside timed regions.

    Includes parameters, registered buffers, gradients, optimizer and Python,
    NumPy, CPU/CUDA RNG states. The caller releases completed checkpoint graphs
    before restoration. A context restores the original state on every exit.
    """

    def __init__(self, model, optimizer):
        from torch.utils._pytree import tree_map

        self.model, self.optimizer = model, optimizer
        cpu = lambda x: x.detach().cpu().clone() if torch.is_tensor(x) else copy.deepcopy(x)
        self.weights = tree_map(cpu, model.state_dict())
        self.temporary_buffers = [(m, name, cpu(value), value.device if value is not None else None)
                                  for m in model.modules() for name, value in m._buffers.items()
                                  if name in m._non_persistent_buffers_set]
        self.gradients = [cpu(p.grad) for p in model.parameters()]
        self.optimizer_state = tree_map(cpu, optimizer.state_dict())
        self.training = [(m, m.training) for m in model.modules()]
        self.python_rng, self.numpy_rng = random.getstate(), np.random.get_state()
        self.cpu_rng = torch.random.get_rng_state()
        devices = {p.device for p in model.parameters() if p.is_cuda}
        self.cuda_rng = {d: torch.cuda.get_rng_state(d) for d in devices}

    def restore(self):
        if hasattr(self.model, "clear_runtime_state"):
            self.model.clear_runtime_state()
        self.model.load_state_dict(self.weights)
        for module, name, value, device in self.temporary_buffers:
            current = module._buffers[name]
            if value is None:
                module._buffers[name] = None
            elif current is None or current.shape != value.shape:
                module._buffers[name] = value.to(device=device).clone()
            else:
                current.copy_(value)
        self.optimizer.load_state_dict(copy.deepcopy(self.optimizer_state))
        for p, value in zip(self.model.parameters(), self.gradients, strict=True):
            if value is None:
                p.grad = None
            elif p.grad is None:
                p.grad = value.to(device=p.device, dtype=p.dtype).clone()
            else:
                p.grad.copy_(value)
        for module, training in self.training:
            module.training = training
        random.setstate(self.python_rng)
        np.random.set_state(self.numpy_rng)
        torch.random.set_rng_state(self.cpu_rng)
        for device, rng in self.cuda_rng.items():
            torch.cuda.set_rng_state(rng, device)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore()


def measure_policy_memory(
    prepare: Callable[[dict[str, str]], None], step: Callable[[], None],
    cleanup: Callable[[], None], *, region_families: dict[str, str],
    repeats: int = 3, device: str | torch.device = "cuda",
) -> dict:
    """Measure an all-M0 step, then one changed region per complete step.

    prepare(policy) restores the same weights, optimizer, gradients, batch and
    RNG outside measurement. step() runs the actual forward, force, loss backward
    and optimizer update; cleanup() releases graph/batch references on every exit.
    All policies must fit on the calibration device. OOM or allocator retries
    fail collection. No local replay or reconstructed phase peak is used.

    Return the mean M0 peak and signed M0-minus-M1/M2 peak differences, averaged
    per family. These marginal savings remain an additive approximation for
    mixed policies, since different regions can share the whole-step peak.
    """
    if torch.device(device).type != "cuda":
        raise ValueError("Whole-step memory calibration requires CUDA")
    if not region_families or repeats < 1:
        raise ValueError("Provide regions and repeats >= 1")
    baseline = dict.fromkeys(region_families, "M0")
    peaks, savings, measurements = [], defaultdict(lambda: defaultdict(list)), []

    def measure(policy, repeat, region=None, mode="M0"):
        try:
            prepare(policy)
            profile = measure_step(step, device=device)
            if not profile.valid:
                raise RuntimeError("Allocator retries/OOM invalidate whole-step memory calibration")
            measurements.append(dict(repeat=repeat, region=region, mode=mode, **asdict(profile)))
            return profile.peak_memory_mb
        finally:
            cleanup()

    for repeat in range(repeats):
        peak = measure(baseline.copy(), repeat)
        peaks.append(peak)
        for name, family in region_families.items():
            for mode in ("M1", "M2"):
                changed = measure({**baseline, name: mode}, repeat, name, mode)
                savings[family][f"{mode.lower()}_saving_mb"].append(peak - changed)
    return dict(peak_mb=fmean(peaks),
                regions={family: {key: fmean(values) for key, values in modes.items()}
                         for family, modes in savings.items()},
                memory_measurements=measurements)


def measure_group_time(
    prepare: Callable[[str], None], step: Callable[[], None], cleanup: Callable[[], None],
    *, group_size: int = 1, repeats: int = 3, warmup: int = 1,
    device: str | torch.device = "cuda",
) -> dict:
    """Change one same-family group; other regions must remain M2.

    prepare(mode) restores the same batch, RNG, weights and optimizer state,
    and selects the group's mode. Preparation/cleanup are outside timing.
    Use a single region by default. OOM propagates; retry-contaminated cycles
    are excluded, and insufficient clean cycles raise instead of fabricating
    costs. Choose any larger group only when it fits in available memory.
    """
    if group_size < 1 or repeats < 1 or warmup < 0:
        raise ValueError("Invalid group size or repetition count")
    costs = defaultdict(list)
    peak = 0.0
    for cycle in range(warmup + repeats + 2):
        order = ("M0", "M1") if cycle % 2 == 0 else ("M1", "M0")
        rows = []
        for mode in ("M2", *order, "M2"):
            try:
                prepare(mode)
                profile = measure_step(step, device=device, disable_gc=True)
                rows.append(profile)
                peak = max(peak, profile.peak_memory_mb)
            finally:
                cleanup()
        if cycle < warmup or not all(p.valid for p in rows):
            continue
        left, right = rows[0], rows[-1]
        measured = dict(zip(order, rows[1:3]))
        zero, one = measured["M0"], measured["M1"]
        fraction = (zero.midpoint_s - left.midpoint_s) / (right.midpoint_s - left.midpoint_s)
        anchor_s = left.elapsed_s + fraction * (right.elapsed_s - left.elapsed_s)
        costs["m1_cost_ms"].append((one.elapsed_s - zero.elapsed_s) * 1000 / group_size)
        costs["m2_cost_ms"].append((anchor_s - zero.elapsed_s) * 1000 / group_size)
        if len(costs["m1_cost_ms"]) == repeats:
            return {**{key: fmean(values) for key, values in costs.items()},
                    "accepted_cycles": repeats, "collector_peak_mb": peak}
    raise RuntimeError("Insufficient allocator-retry-free timing cycles")
