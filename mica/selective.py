"""Apply an externally selected M0/M1/M2 policy at region boundaries."""

from __future__ import annotations

from typing import Any, Callable, Literal

from torch import nn

from .checkpoint import higher_order_checkpoint_module, normalize_mode


ShouldCheckpointFn = Callable[[str, int | None], bool]
CheckpointMode = Literal["none", "ho_only", "full"]
CheckpointModeFn = Callable[[str, int | None], str]


def _normalize_selective_mode(mode: str) -> CheckpointMode:
    if str(mode).strip().lower() in {"m0", "mode0", "mode_0", "none"}:
        return "none"
    return normalize_mode(mode)


class PlannerSelectableHigherOrderRegion(nn.Module):
    """Read the mode once at forward; keep the policy fixed through backward."""

    def __init__(
        self,
        module: nn.Module,
        *,
        family_name: str,
        block_idx: int | None,
        should_checkpoint: ShouldCheckpointFn | None = None,
        checkpoint_mode: CheckpointModeFn | None = None,
        joint_backward: bool = True,
    ) -> None:
        super().__init__()
        self.family_name = str(family_name)
        self.block_idx = block_idx
        self.should_checkpoint_fn = should_checkpoint
        self.checkpoint_mode_fn = checkpoint_mode
        self.region = higher_order_checkpoint_module(module, joint_backward=joint_backward)

    @property
    def module(self) -> nn.Module:
        return self.region.module

    def _checkpoint_mode(self) -> CheckpointMode:
        if self.checkpoint_mode_fn is not None:
            mode = self.checkpoint_mode_fn(self.family_name, self.block_idx)
        elif self.should_checkpoint_fn is not None:
            mode = "full" if self.should_checkpoint_fn(self.family_name, self.block_idx) else "none"
        else:
            mode = "none"
        return _normalize_selective_mode(mode)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        mode = self._checkpoint_mode()
        if mode == "none":
            self.region.clear_runtime_state()
            return self.module(*args, **kwargs)
        self.region.mode = mode
        return self.region(*args, **kwargs)


def selective_higher_order_checkpoint_module(
    module: nn.Module,
    *,
    family_name: str,
    block_idx: int | None,
    should_checkpoint: ShouldCheckpointFn | None = None,
    checkpoint_mode: CheckpointModeFn | None = None,
    joint_backward: bool = True,
) -> PlannerSelectableHigherOrderRegion:
    return PlannerSelectableHigherOrderRegion(
        module,
        family_name=family_name,
        block_idx=block_idx,
        should_checkpoint=should_checkpoint,
        checkpoint_mode=checkpoint_mode,
        joint_backward=joint_backward,
    )


__all__ = [
    "PlannerSelectableHigherOrderRegion",
    "selective_higher_order_checkpoint_module",
]
