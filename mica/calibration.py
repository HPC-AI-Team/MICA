"""Whole-step calibration with continuous, fixed family policies."""
from __future__ import annotations

from collections import defaultdict
import copy
from math import isfinite
import random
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


def calibration_policies(region_families: dict[str, str]) -> dict[str, dict[str, str]]:
    """All M0, then all regions of one family in M1/M2; others stay M0."""
    if not region_families or any(not f.isidentifier() for f in region_families.values()):
        raise ValueError("Provide regions with identifier-like family names")
    baseline = dict.fromkeys(region_families, "M0")
    policies = {"M0": baseline}
    for family in sorted(set(region_families.values())):
        for mode in ("M1", "M2"):
            policies[f"{family}:{mode}"] = {
                name: mode if kind == family else "M0"
                for name, kind in region_families.items()
            }
    return policies


def calibration_ids(batch_ids, warmup: int) -> list[str]:
    """The ordered ID list includes the warmup prefix and measured batches."""
    ids = [str(value) for value in batch_ids]
    if (not isinstance(warmup, int) or warmup < 1 or len(ids) < warmup + 2
            or len(set(ids)) != len(ids) or any(not x.isdecimal() for x in ids)):
        raise ValueError("Provide unique integer IDs for warmup >= 1 and at least two measured batches")
    return ids


def measure_policy_sequence(
    load_batch: Callable, step: Callable, cleanup: Callable[[], None],
    features: Callable, *, batch_ids, warmup: int = 10,
    device: str | torch.device = "cuda",
) -> list[dict]:
    """Run one fixed policy through warmup and continuous measured updates.

    The caller sets the policy and matched initial training/RNG state once.
    step(batch) performs the real forward, force, loss backward and optimizer
    update, including any caller-owned clipping or scheduler. No state is reset
    between batches. Loading/features/cleanup stay outside timing. Both peak
    allocated memory and time come from the same step, with no empty_cache().
    """
    ids = calibration_ids(batch_ids, warmup)
    if torch.device(device).type != "cuda":
        raise ValueError("Whole-step calibration requires CUDA")
    rows = []
    for index, batch_id in enumerate(ids):
        batch = None
        try:
            batch = load_batch(batch_id)
            values = dict(features(batch))
            profile = measure_step(lambda: step(batch), device=device)
            if index >= warmup:
                if not profile.valid:
                    raise RuntimeError("Allocator retries/OOM invalidate calibration; rerun the whole policy")
                rows.append(dict(id=batch_id, features=values, peak_mb=profile.peak_memory_mb,
                                 elapsed_s=profile.elapsed_s, valid=True))
        finally:
            cleanup()
            del batch
    return rows


def combine_calibration_runs(runs: dict[str, list[dict]],
                             region_families: dict[str, str]) -> dict:
    """Pair continuous trajectories by ordered ID/features and divide by family size.

    Savings = (M0 peak - family-mode peak) / count; costs =
    (family-mode time - M0 time) / count. Negative differences are retained.
    The caller must use identical initial states and input sequences for all runs.
    """
    if set(runs) != set(calibration_policies(region_families)):
        raise ValueError("Need exactly the M0 and all family M1/M2 runs")
    base = runs["M0"]
    ids = [row["id"] for row in base]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("Need at least two distinct measured batch IDs")
    for name, rows in runs.items():
        if len(rows) != len(base):
            raise ValueError(f"Incomplete calibration run: {name}")
        for baseline, row in zip(base, rows, strict=True):
            if row["id"] != baseline["id"] or row["features"] != baseline["features"]:
                raise ValueError(f"Mismatched calibration batch ID/features: {name}")
            if (not row.get("valid", True)
                    or any(not isfinite(float(row[k])) or row[k] < 0
                           for k in ("peak_mb", "elapsed_s"))):
                raise ValueError(f"Invalid calibration measurement: {name}")
    counts = defaultdict(int)
    for family in region_families.values():
        counts[family] += 1
    batches = []
    for index, baseline in enumerate(base):
        targets = {}
        for family, count in counts.items():
            targets[family] = {}
            for mode in ("M1", "M2"):
                row = runs[f"{family}:{mode}"][index]
                targets[family][f"{mode.lower()}_saving_mb"] = (baseline["peak_mb"] - row["peak_mb"]) / count
                targets[family][f"{mode.lower()}_cost_ms"] = (row["elapsed_s"] - baseline["elapsed_s"]) * 1000 / count
        batches.append(dict(id=baseline["id"], features=baseline["features"],
                            peak_mb=baseline["peak_mb"], regions=targets, valid=True))
    return dict(batches=batches, region_families=dict(region_families), policy_measurements=runs)
