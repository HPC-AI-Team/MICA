"""Capture internal forward cotangents for a later joint local backward.

The caller owns scheduling, RNG/autocast replay and generation identity. This
module neither changes a checkpoint policy nor retains a forward graph after
the capture context exits. Only detached cotangent copies and graph metadata
survive. Third and higher derivatives are intentionally unsupported.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Sequence

import torch
from torch.autograd.graph import GradientEdge


# Delay costly native matrix/convolution reverse operations. Let inexpensive
# view/elementwise nodes execute immediately: their cotangents can then merge
# before reaching this frontier. In particular, saving every parameter view's
# cotangent can duplicate a weight-sized buffer for every use of that view.
# These are native autograd node types, independent of any model architecture.
_DEFERRED_NODE_TYPES = frozenset({
    "MmBackward0", "AddmmBackward0", "BmmBackward0", "AddbmmBackward0",
    "BaddbmmBackward0", "MvBackward0", "DotBackward0",
    "ConvolutionBackward0", "ConvolutionBackward1",
})


class UnsupportedForwardGraph(RuntimeError):
    """The caller should use its existing, unmerged backward path."""


@dataclass(frozen=True)
class ForwardGraphInspection:
    """Tensor-free, deterministic topology description for eager graph replay."""

    outputs: tuple[tuple[int, int] | None, ...]
    # Node type, ordered next edges, and output gradient shape/dtype/device.
    nodes: tuple[tuple[str, tuple[tuple[int, int] | None, ...], tuple], ...]
    leaf_indices: tuple[int, ...]
    unsupported_nodes: tuple[str, ...]

    @property
    def supported(self) -> bool:
        return not self.unsupported_nodes


def _collect_graph(flat_outputs: Sequence[torch.Tensor]):
    root_edges = [torch.autograd.graph.get_gradient_edge(tensor)
                  if tensor.requires_grad else None for tensor in flat_outputs]
    queue = deque(edge.node for edge in root_edges if edge is not None)
    indices = {}
    nodes = []
    while queue:
        node = queue.popleft()
        if node in indices:
            continue
        indices[node] = len(nodes)
        nodes.append(node)
        queue.extend(child for child, _slot in node.next_functions if child is not None)
    records = []
    leaves = []
    unsupported = []
    for index, node in enumerate(nodes):
        kind = type(node).__name__
        if kind == "AccumulateGrad":
            leaves.append(index)
        # Custom Functions remain opaque nodes. Only the native matrix frontier
        # below is deferred; Python implementation alone is not a reason to
        # disable merging for the entire region.
        edges = tuple((indices[child], slot) if child is not None else None
                      for child, slot in node.next_functions)
        metadata = tuple((tuple(int(size) for size in item.shape), str(item.dtype), str(item.device))
                         for item in node._input_metadata)
        records.append((kind, edges, metadata))
    roots = tuple((indices[edge.node], edge.output_nr) if edge is not None else None for edge in root_edges)
    inspection = ForwardGraphInspection(roots, tuple(records), tuple(leaves), tuple(unsupported))
    return inspection, nodes


def inspect_forward_graph(flat_outputs: Sequence[torch.Tensor]) -> ForwardGraphInspection:
    """Inspect without installing hooks, including opaque custom Functions.

    Operators must support double backward. A custom Function that calls
    set_materialize_grads(False) must handle undefined (None) gradients, as
    required by PyTorch. Exceptions propagate; we do not retry a partially
    executed backward or silently replace an operator.
    """
    inspection, _nodes = _collect_graph(flat_outputs)
    return inspection


class PendingForwardCotangents:
    def __init__(self, inspection: ForwardGraphInspection, generation: int | None):
        self.inspection = inspection
        self.generation = generation
        self._cotangents: dict[tuple[int, int], torch.Tensor] = {}
        self._closed = False
        self._valid = True

    @property
    def empty(self) -> bool:
        return not self._cotangents

    @property
    def supported(self) -> bool:
        return self.inspection.supported

    @property
    def unsupported_names(self) -> tuple[str, ...]:
        return self.inspection.unsupported_nodes

    @property
    def cut_count(self) -> int:
        return len(self._cotangents)

    @property
    def total_bytes(self) -> int:
        """Logical bytes of stored cotangent copies; no device synchronization."""
        return sum(value.numel() * value.element_size() for value in self._cotangents.values())

    @property
    def cut_node_types(self) -> tuple[str, ...]:
        return tuple(self.inspection.nodes[index][0] for index, _slot in self._cotangents)

    def _check_ready(self):
        if not self._closed or not self._valid:
            raise RuntimeError("forward cotangent capture has not completed successfully")

    def merge(self, other: "PendingForwardCotangents") -> None:
        """Accumulate captures from the same caller-owned forward generation."""
        self._check_ready()
        other._check_ready()
        if self.generation != other.generation or self.inspection != other.inspection:
            raise RuntimeError("cannot merge forward cotangents from different generations or graph topologies")
        with torch.no_grad():
            for key, value in other._cotangents.items():
                previous = self._cotangents.get(key)
                self._cotangents[key] = value.clone() if previous is None else previous + value

    def replay(self, flat_outputs: Sequence[torch.Tensor], *, generation: int | None = None):
        """Return replay graph edges and cotangents to join with ordinary seeds.

        The returned edges belong to the *new* graph. The pending object never
        stores them. A generation supplied during capture must match here.
        """
        self._check_ready()
        if generation != self.generation:
            raise RuntimeError("forward cotangent replay generation mismatch")
        inspection, nodes = _collect_graph(flat_outputs)
        if inspection != self.inspection:
            raise RuntimeError("forward cotangent replay topology/shape mismatch")
        edges = tuple(GradientEdge(nodes[index], slot) for index, slot in self._cotangents)
        return edges, tuple(self._cotangents.values())

    def clear(self) -> None:
        """Release pending tensor storage after the caller consumes it."""
        self._cotangents.clear()


@contextmanager
def capture_forward_cotangents(
    flat_outputs: Sequence[torch.Tensor], *, generation: int | None = None, strict: bool = False,
) -> Iterator[PendingForwardCotangents]:
    """Stop Phase 3 at a native matrix/convolution frontier, saving cotangents.

    Install this AFTER rebuilding the first-gradient graph and only around its
    final reverse traversal. None cotangents require no storage. There are no
    CUDA value reads, zero tests or synchronization calls. Leaf accumulation
    nodes remain untouched, so direct parameter/input derivatives still flow.
    Cheap view and elementwise backward operations can run in both traversals;
    this tradeoff avoids saving their often much larger intermediate buffers.
    Unsupported graphs yield an empty inactive pending object with no hooks,
    preserving the original traversal. Set strict=True to reject them instead.
    """
    inspection, nodes = _collect_graph(flat_outputs)
    if not inspection.supported and strict:
        raise UnsupportedForwardGraph("cannot defer Python custom backward nodes: "
                                      + ", ".join(inspection.unsupported_nodes))
    pending = PendingForwardCotangents(inspection, generation)
    leaves = set(inspection.leaf_indices)
    handles = []
    try:
        for index, node in enumerate(nodes if inspection.supported else ()):
            if index in leaves or type(node).__name__ not in _DEFERRED_NODE_TYPES:
                continue

            def capture(grad_outputs, index=index):
                if torch.is_grad_enabled():
                    raise UnsupportedForwardGraph("joint forward cotangents do not support create_graph=True in final backward")
                for slot, cotangent in enumerate(grad_outputs):
                    if cotangent is not None:
                        key = (index, slot)
                        previous = pending._cotangents.get(key)
                        value = cotangent.detach()
                        # Own the storage: a view could otherwise pin an entire
                        # activation allocation or alias an engine-owned buffer.
                        pending._cotangents[key] = value.clone() if previous is None else previous + value
                return tuple(None for _ in grad_outputs)

            handles.append(node.register_prehook(capture))
        yield pending
    except BaseException:
        pending._valid = False
        pending.clear()
        raise
    finally:
        for handle in handles:
            handle.remove()
        pending._closed = True
