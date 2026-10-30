"""UMA calibration and training on user-provided, already constructed graphs.

Run from the repository root: python -m examples.uma_training --help.
The provider is an importable ``module:function`` accepting a torch.device and
returning backbone, head, optimizer, load_batch(id), train_batches(), loss_fn,
and workload_id in a dict. Load native weights before returning the model.
No datasets, model weights, targets or graph construction are supplied here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path

import torch

from mica.adapters.uma import FEATURE_COLUMNS, UMAAdapter
from mica.calibration import TrainingState, measure_group_time, measure_policy_memory
from mica.planner import AdaptiveSafetyState, solve_budget_plan
from mica.predictor import PredictionBundle, fit_bundle
from mica.profiling import measure_step


def _device(model):
    return next(model.parameters()).device


def _policy(model, mode):
    return dict.fromkeys(model.regions, mode)


def _step(model, optimizer, batch, loss_fn):
    # Persistent gradients and warmed optimizer state are part of the memory
    # protocol. Clear completed graphs separately, outside measured steps.
    optimizer.zero_grad(set_to_none=False)
    outputs = model(batch)
    loss = loss_fn(outputs, batch)
    loss.backward()
    optimizer.step()


def configuration(model, optimizer, workload_id):
    if not isinstance(workload_id, str) or not workload_id.strip():
        raise ValueError("Provide workload_id describing loss, precision and task settings")
    device = _device(model)
    runtime = {}
    for name in ("checkpoint", "autograd", "_grad_demand", "_joint_backward", "selective", "calibration", "profiling"):
        source = Path(importlib.import_module(f"mica.{name}").__file__)
        runtime[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    from mica.checkpoint import _BACKWARD_EXECUTION_ID
    metadata = dict(model=model.configuration_identity(), workload_id=workload_id,
                    backward_execution=_BACKWARD_EXECUTION_ID,
                    runtime_sha256=runtime,
                    matmul_precision=torch.get_float32_matmul_precision(),
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                    optimizer=f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
                    optimizer_groups=[{k: v for k, v in group.items() if k != "params"}
                                      for group in optimizer.param_groups],
                    device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                    memory_protocol="whole_step_all_m0_marginals_v1",
                    time_protocol="paired_all_m2_family_groups_v1",
                    optimizer_storage="warmed_optimizer_persistent_gradients_v1")
    return json.loads(json.dumps(metadata, allow_nan=False))


def _warmup(model, optimizer, load_batch, batch_id, loss_fn, count):
    model.set_policy(_policy(model, "M2"))
    for _ in range(count):
        batch = load_batch(batch_id)
        model.features(batch)
        _step(model, optimizer, batch, loss_fn)
        model.clear_runtime_state()
    optimizer.zero_grad(set_to_none=False)


def calibrate(model, optimizer, load_batch, batch_ids, loss_fn, *, workload_id,
              warmup=2, repeats=3):
    """Return portable labels and a fitted bundle; restore user training state.

    load_batch(id) must return a fresh, replayable batch on the model's device.
    Memory uses all-M0 and single-region whole-step differences; paired timing
    switches one family in an all-M2 background. Both use the actual loss and
    optimizer. Family-average savings and time costs are additive estimates.
    """
    ids = [str(value) for value in batch_ids]
    if len(ids) < 2 or len(set(ids)) != len(ids) or any(not x.isdecimal() for x in ids):
        raise ValueError("Provide at least two distinct integer calibration IDs")
    if _device(model).type != "cuda" or warmup < 1 or repeats < 1:
        raise ValueError("Calibration requires CUDA, warmup >= 1 and repeats >= 1")
    metadata, original_policy = configuration(model, optimizer, workload_id), model.policy
    rows = []
    try:
        with TrainingState(model, optimizer):
            model.train()
            _warmup(model, optimizer, load_batch, ids[0], loss_fn, warmup)
            matched = TrainingState(model, optimizer)
            for batch_id in ids:
                matched.restore()
                batch = load_batch(batch_id)
                features = model.features(batch)
                del batch
                active = {}

                def prepare(policy):
                    matched.restore()
                    model.set_policy(policy)
                    active["batch"] = load_batch(batch_id)
                    model.features(active["batch"])

                def cleanup():
                    active.clear()
                    model.clear_runtime_state()

                step = lambda: _step(model, optimizer, active["batch"], loss_fn)
                labels = measure_policy_memory(prepare, step, cleanup,
                    region_families=model.region_families, repeats=repeats, device=_device(model))
                costs = {}
                for family in sorted(set(model.region_families.values())):
                    group = [name for name, kind in model.region_families.items() if kind == family]

                    def prepare_group(mode):
                        prepare({**_policy(model, "M2"), **dict.fromkeys(group, mode)})

                    timing = measure_group_time(prepare_group, step, cleanup,
                        group_size=len(group), warmup=warmup, repeats=repeats, device=_device(model))
                    costs[family] = timing
                    labels["regions"][family].update({key: timing[key]
                        for key in ("m1_cost_ms", "m2_cost_ms")})
                rows.append(dict(id=batch_id, features=features, **labels,
                                 time_measurements=costs, valid=True))
    finally:
        model.clear_runtime_state()
        model.set_policy(original_policy)
    records = dict(columns=list(FEATURE_COLUMNS), metadata=metadata, batches=rows)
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
          workload_id, budget_mb=None, reserve_mb=5120., warmup=2):
    """Yield real measurements for each update; data loading is outside timing.

    Budget mode consumes the first ``warmup`` batches as real all-M2 updates,
    marked in the output. These initialize optimizer/gradient storage before
    applying the calibrated predictor. They are not predicted budget guarantees.
    """
    if bundle is not None:
        bundle.require_metadata(configuration(model, optimizer, workload_id))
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
    parser.add_argument("--ids", nargs="+", help="integer IDs passed as strings to load_batch")
    parser.add_argument("--predictor", type=Path)
    parser.add_argument("--output", type=Path, help="local calibration JSON")
    parser.add_argument("--budget-mb", type=float, help="allocated memory budget in MiB")
    parser.add_argument("--reserve-mb", type=float, default=5120.)
    parser.add_argument("--edge-chunk-size", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if (args.action == "calibrate" or args.mode == "budget") and args.predictor is None:
        parser.error("calibrate and budget training require --predictor")
    module, function = args.provider.rsplit(":", 1)
    user = getattr(importlib.import_module(module), function)(torch.device(args.device))
    model = UMAAdapter(user["backbone"], user["head"], edge_chunk_size=args.edge_chunk_size)
    optimizer, loss_fn = user["optimizer"], user["loss_fn"]
    optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
    owned = {id(p) for p in model.parameters()}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if not trainable <= optimized <= owned:
        raise ValueError("Optimizer must cover trainable model parameters and contain no foreign parameters")
    common = dict(workload_id=user["workload_id"])
    if args.action == "calibrate":
        if not args.ids or args.output is None:
            parser.error("calibrate requires --ids and --output")
        result, bundle = calibrate(model, optimizer, user["load_batch"], args.ids, loss_fn,
                                   **common, warmup=args.warmup, repeats=args.repeats)
        args.predictor.parent.mkdir(parents=True, exist_ok=True)
        bundle.save(args.predictor)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        bundle = PredictionBundle.load(args.predictor) if args.mode == "budget" else None
        for row in train(model, optimizer, user["train_batches"](), loss_fn, mode=args.mode,
                         bundle=bundle, budget_mb=args.budget_mb, reserve_mb=args.reserve_mb,
                         warmup=args.warmup, **common):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
