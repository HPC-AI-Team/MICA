# MICA

MICA reduces activation memory for energy–force training in PyTorch through
higher-order checkpointing. It provides region-level checkpoint modes,
memory-budget planning, and an optional UMA adapter.

## Installation

Tested with Python 3.10 and PyTorch 2.6.0+cu124. From the repository root:

```bash
conda env create -f environment.yml
conda activate mica
```

Run the examples from this directory. UMA requires
[additional dependencies](examples/README.md#model-and-dependencies).

## Quick start

Wrap a region, compute forces with `mica.autograd.grad`, then backpropagate the loss:

```python
import torch
from mica import double_backward_checkpoint_module
from mica.autograd import grad

region = double_backward_checkpoint_module(
    torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.SiLU(), torch.nn.Linear(16, 1)),
    mode="M2",
)
x = torch.randn(8, 3, requires_grad=True)
energy = region(x).sum()
force = -grad(energy, x, create_graph=True)[0]
(energy.square() + force.square().mean()).backward()
region.clear_runtime_state()  # Release state after the complete backward.
```

Nested tensor inputs/outputs, keyword arguments and RNG replay are supported.

## Modes

| Mode | Behavior |
| --- | --- |
| M0 | Execute the original module without checkpointing. |
| M1 | Checkpoint first-backward activations; retain the local forward graph. |
| M2 | Checkpoint both forward and first-backward activations. |

The wrapper accepts M1/M2 (`ho_only`/`full` aliases). For M0, call the original
module; use [selective regions](mica/selective.py) for a mixed M0/M1/M2 policy.
`higher_order_grad` is an alias for the `mica.autograd.grad` entry point.

## Usage example

The [UMA example](examples/README.md) connects calibration → predictor fitting →
planner → training. Supply your own model, prepared graph
batches, optimizer and loss. It also supports manually selected M0/M1/M2 modes.

The guide covers the fixed UMA dependency, data interface, commands and
measurement protocol. Profiling, prediction and planner APIs can also be used independently.

## Usage notes

- Use `mica.autograd.grad` to compute forces. Complete each forward/backward
  cycle before starting the next one or changing the checkpoint policy.
- Pass external differentiable tensors explicitly as region inputs, including
  tensors otherwise read through shared objects.
- M2 does not support active CPU/CUDA autocast. Disable it for forward and backward.
- Predicted memory is an estimate; budget planning does not provide a hard memory guarantee.
