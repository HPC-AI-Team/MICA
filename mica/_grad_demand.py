"""Conservative demand for first gradients at checkpoint input boundaries.

This concerns which *first-gradient outputs* are needed. An unneeded input
must still participate in the differentiable forward graph and remain a
target of later derivative computations.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from threading import RLock

import torch
from torch.autograd.graph import GradientEdge, get_gradient_edge


GradInput = torch.Tensor | GradientEdge


class _Demand:
    def __init__(self, inputs: tuple[GradInput, ...]) -> None:
        self.requested = frozenset(
            value if isinstance(value, GradientEdge) else get_gradient_edge(value)
            for value in inputs
        )
        self.cache: dict[GradientEdge, bool] = {}

    def needed(self, start: GradientEdge) -> bool:
        pending = [start]
        visited: set[GradientEdge] = set()
        while pending:
            edge = pending.pop()
            if edge in visited:
                continue
            if edge in self.requested or self.cache.get(edge) is True:
                self.cache[start] = True
                return True
            if self.cache.get(edge) is False:
                continue
            visited.add(edge)
            try:
                # Node topology gives possible dependencies, not output-specific
                # ones. Keep their union for multi-output Functions.
                for node, output_nr in edge.node.next_functions:
                    if node is not None:
                        pending.append(GradientEdge(node, output_nr))
            except (AttributeError, RuntimeError, TypeError):
                # An opaque/unsupported edge must never cause a false prune.
                self.cache[start] = True
                return True
        self.cache.update((edge, False) for edge in visited)
        return False


# Autograd can invoke Python backward functions on a worker thread, where a
# caller's thread-local state or ContextVar is unavailable. Overlapping scopes
# therefore contribute a union of demands. This may keep extra first gradients
# for nested/concurrent calls, but cannot drop a gradient either call needs.
_active_demands: dict[object, _Demand] = {}
_lock = RLock()


@contextmanager
def requested_grad_inputs(inputs: GradInput | Iterable[GradInput]) -> Iterator[None]:
    """Expose a grad call's requested inputs to its autograd workers.

    Accept a Tensor, GradientEdge, or an iterable of these. The scope must span
    the synchronous autograd call. Overlapping scopes are conservatively
    combined; leaving a scope, including through an exception, releases its
    graph references. No tensor values or gradients are changed.
    """
    if isinstance(inputs, (torch.Tensor, GradientEdge)):
        values = (inputs,)
    else:
        values = tuple(inputs)
    if not all(isinstance(value, (torch.Tensor, GradientEdge)) for value in values):
        raise TypeError("requested gradient inputs must be Tensors or GradientEdges")
    demand = _Demand(values)
    token = object()
    with _lock:
        _active_demands[token] = demand
    try:
        yield
    finally:
        with _lock:
            del _active_demands[token]


def input_needed(tensor: torch.Tensor) -> bool:
    """Whether an original boundary tensor can lead to a requested gradient.

    Query the original graph-connected tensor, before detaching it for remat.
    Save this decision for later rebuilds; do not query a rebuilt detached leaf.
    Without an active request, all requires-grad inputs are conservatively kept.
    Graph topology is inspected without running backward or reading tensor data.
    """
    if not tensor.requires_grad:
        return False
    with _lock:
        demands = tuple(_active_demands.values())
    if not demands:
        return True
    try:
        edge = get_gradient_edge(tensor)
    except (AttributeError, RuntimeError, TypeError):
        return True
    return any(demand.needed(edge) for demand in demands)
