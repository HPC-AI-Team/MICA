from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite

# Public *_mb fields use MiB; time costs use milliseconds.


@dataclass(frozen=True)
class CandidateRegion:
    name: str
    m1_saving_mb: float
    m2_saving_mb: float
    m1_cost_ms: float
    m2_cost_ms: float


@dataclass(frozen=True)
class BudgetPlan:
    """Savings are unrounded; feasibility uses conservatively rounded savings."""

    target_budget_mb: float
    safety_margin_mb: float
    effective_budget_mb: float
    predicted_no_checkpoint_peak_mb: float
    required_saving_mb: float
    predicted_saving_mb: float
    predicted_extra_cost_ms: float
    mode_by_region: dict[str, str]
    feasible: bool


@dataclass(frozen=True)
class AdaptiveSafetyUpdate:
    safety_margin_used_mb: float
    safety_margin_next_mb: float
    overflow_mb: float
    headroom_mb: float
    headroom_shortfall_mb: float
    increment_mb: float


@dataclass
class AdaptiveSafetyState:
    initial_margin_mb: float = 5 * 1024.0
    buffer_mb: float = 0.0
    max_margin_mb: float | None = None

    def __post_init__(self) -> None:
        self.initial_margin_mb = max(float(self.initial_margin_mb), 0.0)
        self.safety_margin_mb = float(self.initial_margin_mb)

    def update(
        self, *, observed_peak_mb: float, target_budget_mb: float, plan_feasible: bool = True
    ) -> AdaptiveSafetyUpdate:
        """Update the next step; suppress headroom growth for an infeasible plan."""
        used_margin_mb = float(self.safety_margin_mb)
        overflow_mb = max(float(observed_peak_mb) - float(target_budget_mb), 0.0)
        headroom_mb = float(target_budget_mb) - float(observed_peak_mb)
        headroom_shortfall_mb = max(float(self.initial_margin_mb) - headroom_mb, 0.0)
        increment_mb = 0.0
        next_margin_mb = used_margin_mb
        if headroom_shortfall_mb > 0.0 and (plan_feasible or overflow_mb > 0.0):
            increment_mb = headroom_shortfall_mb + max(float(self.buffer_mb), 0.0)
            next_margin_mb = used_margin_mb + increment_mb
            if self.max_margin_mb is not None and self.max_margin_mb > 0.0:
                next_margin_mb = min(max(float(self.max_margin_mb), used_margin_mb), next_margin_mb)
            self.safety_margin_mb = next_margin_mb
        return AdaptiveSafetyUpdate(
            safety_margin_used_mb=used_margin_mb,
            safety_margin_next_mb=next_margin_mb,
            overflow_mb=overflow_mb,
            headroom_mb=headroom_mb,
            headroom_shortfall_mb=headroom_shortfall_mb,
            increment_mb=max(next_margin_mb - used_margin_mb, 0.0),
        )


def _ceil_bucket(value_mb: float, bucket_mb: float) -> int:
    return int(ceil(max(float(value_mb), 0.0) / bucket_mb))


def _floor_bucket(value_mb: float, bucket_mb: float) -> int:
    return int(floor(max(float(value_mb), 0.0) / bucket_mb))


def _nonnegative(value: float) -> float:
    value = float(value)
    if not isfinite(value):
        raise ValueError("Planner predictions must be finite")
    return max(value, 0.0)


def solve_budget_plan(
    regions: list[CandidateRegion],
    *,
    predicted_no_checkpoint_peak_mb: float,
    target_budget_mb: float,
    safety_margin_mb: float = 0.0,
    bucket_mb: float = 16.0,
) -> BudgetPlan:
    bucket_mb = float(bucket_mb)
    if not isfinite(bucket_mb) or bucket_mb <= 0.0:
        raise ValueError("bucket_mb must be positive and finite")
    target_budget_mb = float(target_budget_mb)
    if not isfinite(target_budget_mb) or target_budget_mb < 0.0:
        raise ValueError("target_budget_mb must be nonnegative and finite")
    predicted_no_checkpoint_peak_mb = _nonnegative(predicted_no_checkpoint_peak_mb)
    safety_margin_mb = _nonnegative(safety_margin_mb)
    effective_budget_mb = target_budget_mb - safety_margin_mb
    required_saving_mb = max(predicted_no_checkpoint_peak_mb - effective_budget_mb, 0.0)
    if required_saving_mb <= 0.0:
        return BudgetPlan(
            target_budget_mb=float(target_budget_mb),
            safety_margin_mb=float(safety_margin_mb),
            effective_budget_mb=effective_budget_mb,
            predicted_no_checkpoint_peak_mb=float(predicted_no_checkpoint_peak_mb),
            required_saving_mb=0.0,
            predicted_saving_mb=0.0,
            predicted_extra_cost_ms=0.0,
            mode_by_region={region.name: "none" for region in regions},
            feasible=True,
        )

    target_units = _ceil_bucket(required_saving_mb, bucket_mb)
    dp: dict[int, tuple[float, float, dict[str, str]]] = {0: (0.0, 0.0, {})}

    for region in regions:
        choices = [
            ("none", 0.0, 0.0),
            ("M1", _nonnegative(region.m1_saving_mb), _nonnegative(region.m1_cost_ms)),
            ("M2", _nonnegative(region.m2_saving_mb), _nonnegative(region.m2_cost_ms)),
        ]
        next_dp: dict[int, tuple[float, float, dict[str, str]]] = {}
        for units, state in dp.items():
            current_cost, current_saving, current_modes = state
            for mode, saving_mb, cost_ms in choices:
                new_units = min(target_units, units + _floor_bucket(saving_mb, bucket_mb))
                new_cost = current_cost + cost_ms
                new_saving = current_saving + saving_mb
                previous = next_dp.get(new_units)
                if previous is None or new_cost < previous[0]:
                    candidate_modes = {**current_modes, region.name: mode}
                    next_dp[new_units] = (new_cost, new_saving, candidate_modes)
        dp = next_dp

    feasible = target_units in dp
    selected_units = target_units if feasible else max(dp)
    cost_ms, saving_mb, mode_by_region = dp[selected_units]
    return BudgetPlan(
        target_budget_mb=float(target_budget_mb),
        safety_margin_mb=float(safety_margin_mb),
        effective_budget_mb=effective_budget_mb,
        predicted_no_checkpoint_peak_mb=float(predicted_no_checkpoint_peak_mb),
        required_saving_mb=required_saving_mb,
        predicted_saving_mb=saving_mb,
        predicted_extra_cost_ms=cost_ms,
        mode_by_region=mode_by_region,
        feasible=feasible,
    )


__all__ = [
    "AdaptiveSafetyState",
    "AdaptiveSafetyUpdate",
    "BudgetPlan",
    "CandidateRegion",
    "solve_budget_plan",
]
