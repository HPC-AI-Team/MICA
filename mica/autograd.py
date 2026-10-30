from __future__ import annotations

from .checkpoint import higher_order_grad


def grad(*outputs, **kwargs):
    """Compute gradients through MICA regions using autograd's calling forms.

    Use this entry point for the first ``create_graph=True`` gradient call.
    M2 automatically selects the boundary gradients needed by ``inputs``;
    subsequent loss.backward() calls still compute all required parameter gradients.
    """
    return higher_order_grad(*outputs, **kwargs)


__all__ = ["grad"]
