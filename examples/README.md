# UMA integration

[Back to MICA](../README.md) · [Example source](uma_training.py)

## Model and dependencies

This example additionally requires FairChem with UMA support.
Follow its installation instructions for the full model environment; FairChem's
Python/PyTorch requirements are separate from the [core-only setup](../README.md#installation).

Set `otf_graph=False` and disable upstream activation checkpointing.

Load pretrained weights before wrapping the model:

```python
import torch
from mica.adapters.uma import UMAAdapter

model = UMAAdapter(backbone, head, mode="M2", edge_chunk_size=2048)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
optimizer.zero_grad(set_to_none=True)
outputs = model(batch)
loss_fn(outputs, batch).backward()
optimizer.step()
model.clear_runtime_state()  # Only after the complete backward.
```

Restore saved MICA model weights into a model wrapped with the same layout.
Set `edge_chunk_size=0` to disable edge chunking.
Set `joint_backward=False` to avoid deferred-gradient buffers in M1/M2.

The adapter reuses each MoLE layer's mixed expert weights across edge chunks
within one edgewise region forward, avoiding repeated weight mixing. This applies
to M0/M1/M2; each checkpoint recomputation builds fresh mixed weights.

## User data interface

Supply already constructed UMA batches with positions, atomic numbers, structure
assignments, `natoms`, `edge_index`, `nedges`, cell and cell offsets, plus fields
required by your model and loss. Atoms and edges must be grouped by structure;
edges cannot cross structures. `model.features(batch)` checks graph counts and
ordering. Data, graph construction, weights and loss targets are user-provided.

For the command-line example, provide an importable
`your_project.mica_input:build(device)` returning a dict:

| Key | User-provided value |
| --- | --- |
| `backbone`, `head` | Initialized model objects on `device`, with weights loaded. |
| `optimizer` | Optimizer covering their trainable parameters; wrapping preserves them. |
| `load_batch` | Callable `load_batch(id)` returning a fresh, reproducible batch on `device`, including labels. IDs are integer strings. |
| `train_batches` | Callable returning a training iterable with fresh position tensors each step. |
| `loss_fn` | Callable `loss_fn(outputs, batch)` returning a scalar loss from `energy` and/or `forces`. |

## Commands

Run from the repository root after implementing your provider (see above).

Start with a fixed checkpoint mode; no calibration or predictor is needed:

```bash
python -m examples.uma_training --provider your_project.mica_input:build \
  --action train --mode M2
```

Replace `M2` with `M0` or `M1` to use another fixed mode.
Add `--no-joint-backward` to disable backward merging. Use the same setting for
calibration and training; changing it requires recalibrating the predictor.

For automatic policy selection, run these two steps in order. Replace the example
IDs with your own batches: the first 10 IDs are warmup, followed by 200 measured IDs.

```bash
# 1. Calibrate and save the predictor.
python -m examples.uma_training --provider your_project.mica_input:build \
  --action calibrate --ids $(seq 0 209) \
  --predictor outputs/predictor.json --output outputs/calibration.json

# 2. Train using the saved predictor and a 50 GiB memory budget.
python -m examples.uma_training --provider your_project.mica_input:build \
  --action train --mode budget --budget-mb 51200 \
  --predictor outputs/predictor.json
```

Calibration and budget training require CUDA. Use `--help` for options.

## Calibration and budget behavior

Calibration runs all M0, then switches one family of regions together to M1 or M2
with every other family in M0. Each policy runs in its own process from the same
initial state: 10 warmup updates (`--warmup`), then continuous measured updates,
once per batch. Warmup updates are retained; there are no per-batch state resets.
For UMA's two families this is five trajectories, each using the same input order.

Memory savings are `(M0 peak - family-mode peak) / family size`; time costs are
`(family-mode time - M0 time) / family size`. Both use the same measured steps.
The peak is allocated memory; signed differences are kept for fitting. Data
loading and feature extraction are outside calibration timing. No step calls
`empty_cache()`. The output records retain each policy's measured peaks and times.
Both memory and time targets use quadratic ordinary least squares.

The calibration GPU must fit all M0. Recalibrate when the model, precision,
chunk size, implementation or workload changes, including predictors from the
previous single-region collector. Predictor compatibility is not checked automatically.

Budget training starts with M2 warmup updates outside budget planning.
The planner then selects a fixed policy before each step and raises an error
if no feasible plan exists. The safety reserve starts at 5120 MiB
(`--reserve-mb`) and can increase between steps. Memory predictions are estimates,
not hard budget guarantees.

## Independent APIs

| Module | Entry points |
| --- | --- |
| [profiling](../mica/profiling.py) | `measure_step`: elapsed time, allocated peak and allocator retries. |
| [calibration](../mica/calibration.py) | `calibration_policies`, `measure_policy_sequence`, `combine_calibration_runs`; `TrainingState` for caller-managed snapshots. |
| [predictor](../mica/predictor.py) | `fit_bundle`, `PredictionBundle.save/load`. |
| [planner](../mica/planner.py) | `solve_budget_plan`, `AdaptiveSafetyState`: budget policies and step-boundary reserve. |
