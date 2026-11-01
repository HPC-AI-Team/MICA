"""UMA calibration and training on user-provided, already constructed graphs.

Run from the repository root: python -m examples.uma_training --help.
The provider is an importable ``module:function`` accepting a torch.device and
returning backbone, head, optimizer, load_batch(id), train_batches() and loss_fn
in a dict. Load native weights before returning the model.
No datasets, model weights, targets or graph construction are supplied here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from mica.adapters.uma import FEATURE_COLUMNS, UMAAdapter
from mica.calibration import (
    calibration_ids, calibration_policies, combine_calibration_runs, measure_policy_sequence,
)
from mica.planner import AdaptiveSafetyState, solve_budget_plan
from mica.predictor import PredictionBundle, fit_bundle
from mica.profiling import measure_step


def _device(model):
    return next(model.parameters()).device


def _policy(model, mode):
    return dict.fromkeys(model.regions, mode)


def _step(model, optimizer, batch, loss_fn):
    # Match the experiment protocol: release old gradients before forward.
    # Clear completed graphs separately, outside measured steps.
    optimizer.zero_grad(set_to_none=True)
    outputs = model(batch)
    loss = loss_fn(outputs, batch)
    loss.backward()
    optimizer.step()


def calibrate(provider, batch_ids, *, device="cuda", warmup=10, seed=0,
              edge_chunk_size=2048, joint_backward=True):
    """Collect one continuous trajectory per policy, each in a fresh process.

    The provider must construct the same initial model/optimizer and replay the
    same batches under the supplied seed. Each policy includes its own warmup;
    its updates continue without per-batch state or RNG restoration. No live
    caller-owned model is changed. Memory and time use the same all-M0 baseline.
    """
    ids = calibration_ids(batch_ids, warmup)
    if torch.device(device).type != "cuda":
        raise ValueError("Calibration requires CUDA")
    runs, families = {}, None
    pending = ["M0"]
    with TemporaryDirectory(prefix="mica-calibration-") as directory:
        for name in pending:
            path = Path(directory) / "policy.json"
            command = [sys.executable, "-m", "examples.uma_training", "--provider", provider,
                       "--action", "calibrate", "--device", str(device), "--warmup", str(warmup),
                       "--seed", str(seed), "--edge-chunk-size", str(edge_chunk_size),
                       "--calibration-policy", name, "--output", str(path), "--ids", *ids]
            if not joint_backward:
                command.append("--no-joint-backward")
            subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1],
                           env={**os.environ, "PYTHONHASHSEED": str(seed)})
            result = json.loads(path.read_text())
            if families is None:
                families = result["region_families"]
                pending.extend(key for key in calibration_policies(families) if key != "M0")
            elif families != result["region_families"]:
                raise ValueError("Provider changed the region layout between calibration policies")
            runs[name] = result["rows"]
    records = combine_calibration_runs(runs, families)
    records.update(columns=list(FEATURE_COLUMNS), warmup_ids=ids[:warmup], seed=seed)
    return records, fit_bundle(records)


def _plan(model, bundle, features, budget_mb, reserve_mb):
    plan = solve_budget_plan(bundle.candidates(features, model.region_families),
        predicted_no_checkpoint_peak_mb=bundle.peak.predict(features),
        target_budget_mb=budget_mb, safety_margin_mb=reserve_mb)
    if not plan.feasible:
        raise RuntimeError(f"No feasible checkpoint policy: need {plan.required_saving_mb:.1f} MiB, "
                           f"available {plan.predicted_saving_mb:.1f} MiB")
    return plan


def train(model, optimizer, batches, loss_fn, *, mode="M2", bundle=None,
          budget_mb=None, reserve_mb=5120., warmup=10):
    """Yield real measurements for each update; data loading is outside timing.

    Budget mode consumes the first ``warmup`` batches as real all-M2 updates,
    marked in the output. These initialize optimizer state before
    applying the calibrated predictor. They are not predicted budget guarantees.
    """
    if bundle is not None:
        if budget_mb is None or _device(model).type != "cuda" or warmup < 1:
            raise ValueError("Budget mode requires CUDA, budget_mb and warmup >= 1")
    model.train()
    safety = AdaptiveSafetyState(initial_margin_mb=reserve_mb)
    for index, batch in enumerate(batches):
        warming = bundle is not None and index < warmup
        info = {"warmup": warming}

        def execute():
            # Include feature extraction and planning in end-to-end step wall time.
            features = model.features(batch)
            if warming:
                model.set_policy(_policy(model, "M2"))
            elif bundle is None:
                model.set_policy(_policy(model, mode))
            else:
                plan = _plan(model, bundle, features, budget_mb, safety.safety_margin_mb)
                model.set_policy(plan.mode_by_region)
                peak, extra = bundle.predict_policy(features, plan.mode_by_region, model.region_families)
                info.update(predicted_peak_mb=peak, predicted_extra_ms=extra,
                            safety_margin_mb=safety.safety_margin_mb)
            _step(model, optimizer, batch, loss_fn)

        try:
            profile = measure_step(execute, device=_device(model))
        finally:
            model.clear_runtime_state()
        if bundle is not None and not warming:
            safety.update(observed_peak_mb=profile.peak_memory_mb, target_budget_mb=budget_mb)
        yield dict(step=index, policy=model.policy, **info, **asdict(profile))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True, help="importable module:function")
    parser.add_argument("--action", choices=("calibrate", "train"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("M0", "M1", "M2", "budget"), default="M2")
    parser.add_argument("--ids", nargs="+", help="ordered warmup + calibration IDs passed to load_batch")
    parser.add_argument("--predictor", type=Path)
    parser.add_argument("--output", type=Path, help="local calibration JSON")
    parser.add_argument("--budget-mb", type=float, help="allocated memory budget in MiB")
    parser.add_argument("--reserve-mb", type=float, default=5120.)
    parser.add_argument("--edge-chunk-size", type=int, default=2048)
    parser.add_argument("--no-joint-backward", dest="joint_backward", action="store_false",
                        help="avoid deferred-gradient buffers; recalibrate predictors for this setting")
    parser.add_argument("--warmup", type=int, default=10, help="initial real updates excluded from fitting")
    parser.add_argument("--seed", type=int, default=0, help="initial model/training seed shared by policies")
    parser.add_argument("--calibration-policy", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seed < 0 or args.seed > 2**32 - 1:
        parser.error("--seed must be between 0 and 2**32 - 1")
    if args.calibration_policy is not None and args.action != "calibrate":
        parser.error("--calibration-policy requires --action calibrate")
    if args.action == "calibrate":
        if not args.ids or args.output is None:
            parser.error("calibrate requires --ids and --output")
        try:
            calibration_ids(args.ids, args.warmup)
        except ValueError as error:
            parser.error(str(error))
        if args.calibration_policy is None:
            if args.predictor is None:
                parser.error("calibrate requires --predictor")
            records, bundle = calibrate(args.provider, args.ids, device=args.device,
                warmup=args.warmup, seed=args.seed, edge_chunk_size=args.edge_chunk_size,
                joint_backward=args.joint_backward)
            args.predictor.parent.mkdir(parents=True, exist_ok=True)
            bundle.save(args.predictor)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
            return
    elif args.mode == "budget" and args.predictor is None:
        parser.error("budget training requires --predictor")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    module, function = args.provider.rsplit(":", 1)
    user = getattr(importlib.import_module(module), function)(torch.device(args.device))
    model = UMAAdapter(user["backbone"], user["head"], edge_chunk_size=args.edge_chunk_size,
                       joint_backward=args.joint_backward)
    optimizer, loss_fn = user["optimizer"], user["loss_fn"]
    optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
    owned = {id(p) for p in model.parameters()}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if not trainable <= optimized <= owned:
        raise ValueError("Optimizer must cover trainable model parameters and contain no foreign parameters")
    if args.action == "calibrate":
        policies = calibration_policies(model.region_families)
        if args.calibration_policy not in policies:
            parser.error("unknown calibration policy")
        model.train()
        model.set_policy(policies[args.calibration_policy])
        rows = measure_policy_sequence(user["load_batch"],
            lambda batch: _step(model, optimizer, batch, loss_fn), model.clear_runtime_state,
            model.features, batch_ids=args.ids, warmup=args.warmup, device=_device(model))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(region_families=model.region_families, rows=rows),
                                          allow_nan=False) + "\n")
    else:
        bundle = PredictionBundle.load(args.predictor) if args.mode == "budget" else None
        for row in train(model, optimizer, user["train_batches"](), loss_fn, mode=args.mode,
                         bundle=bundle, budget_mb=args.budget_mb, reserve_mb=args.reserve_mb,
                         warmup=args.warmup):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
