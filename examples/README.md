# UMA integration

[Back to MICA](../README.md) · [Example source](uma_training.py)

## Model and dependencies

This example integrates MICA with UMA and requires fairchem to be installed.

Set `otf_graph=False` and disable upstream activation checkpointing.

Load pretrained weights before wrapping the model:

```python
import torch
from mica.adapters.uma import UMAAdapter

model = UMAAdapter(backbone, head, mode="M2", edge_chunk_size=2048)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
optimizer.zero_grad(set_to_none=False)
outputs = model(batch)
loss_fn(outputs, batch).backward()
optimizer.step()
model.clear_runtime_state()  # Only after the complete backward.
```

Restore saved MICA model weights into a model wrapped with the same layout.
Set `edge_chunk_size=0` to disable edge chunking.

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

For automatic policy selection under a memory budget, run these two steps in order. The first creates `outputs/predictor.json`. Replace the example IDs with representative calibration batches.

```bash
# 1. Calibrate and save the predictor.
python -m examples.uma_training --provider your_project.mica_input:build \
  --action calibrate --ids 0 1 2 3 \
  --predictor outputs/predictor.json --output outputs/calibration.json

# 2. Train using the saved predictor and a memory budget.
python -m examples.uma_training --provider your_project.mica_input:build \
  --action train --mode budget --budget-mb 50000 \
  --predictor outputs/predictor.json
```

Calibration and budget training require CUDA. Use `--help` for options.

## Calibration and budget behavior

Calibration uses real training steps to estimate memory savings and time costs.
It defaults to two warmup steps and three repetitions (`--warmup`, `--repeats`),
then restores the original training state. The GPU must have enough memory
to run all M0. Recalibrate when the model, precision, chunk size, implementation
or training workload changes; predictor compatibility is not checked automatically.

Budget training starts with M2 warmup updates outside budget planning.
The planner then selects a fixed policy before each step and raises an error
if no feasible plan exists. The safety reserve starts at 5120 MiB
(`--reserve-mb`) and can increase between steps. Memory predictions are estimates,
not hard budget guarantees.

## Independent APIs

| Module | Entry points |
| --- | --- |
| [profiling](../mica/profiling.py) | `measure_step`: elapsed time, allocated peak and allocator retries. |
| [calibration](../mica/calibration.py) | `measure_policy_memory`, paired timing and training-state restoration. |
| [predictor](../mica/predictor.py) | `fit_bundle`, `PredictionBundle.save/load`. |
| [planner](../mica/planner.py) | `solve_budget_plan`, `AdaptiveSafetyState`: budget policies and step-boundary reserve. |
