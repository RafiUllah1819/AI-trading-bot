from __future__ import annotations

import math
from dataclasses import dataclass

from goldbot.phase3.domain import ExpectedValueDecision, QualityEstimate


@dataclass(frozen=True)
class ExecutionEconomics:
    stop_distance: float
    target_distance: float
    tick_size: float
    spread_price: float
    slippage_price: float
    expected_time_exit_r: float = 0.0
    gap_loss_r: float = 0.0
    gap_probability: float = 0.0
    commission_r: float = 0.0
    holding_cost_r: float = 0.0


class CostAwareExpectedValueEngine:
    """Conservative candidate gate. It has no connection to an execution gateway."""

    def __init__(
        self,
        minimum_samples: int = 100,
        uncertainty_margin_r: float | None = None,
    ) -> None:
        self._minimum_samples = minimum_samples
        self._margin = uncertainty_margin_r

    def evaluate(
        self,
        estimate: QualityEstimate,
        economics: ExecutionEconomics,
    ) -> ExpectedValueDecision:
        reasons: list[str] = []
        if economics.stop_distance <= 0 or economics.tick_size <= 0:
            return ExpectedValueDecision(False, None, None, 0.0, ("invalid price economics",))
        if estimate.sample_size < self._minimum_samples:
            reasons.append("insufficient candidate-quality sample")
        probabilities = (
            estimate.probability_win,
            estimate.probability_loss,
            estimate.probability_time_exit,
        )
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in probabilities):
            reasons.append("invalid probability estimate")
        if abs(sum(probabilities) - 1.0) > 0.02:
            reasons.append("outcome probabilities do not sum to one")
        if not 0 <= estimate.probability_lower_bound <= estimate.probability_win:
            reasons.append("invalid uncertainty bound")
        spread_ticks = math.ceil(economics.spread_price / economics.tick_size)
        slippage_ticks = math.ceil(economics.slippage_price / economics.tick_size)
        price_cost = (spread_ticks + 2.0 * slippage_ticks) * economics.tick_size
        cost_r = (
            price_cost / economics.stop_distance + economics.commission_r + economics.holding_cost_r
        )
        win_r = economics.target_distance / economics.stop_distance
        gap_penalty = economics.gap_probability * economics.gap_loss_r
        net = (
            estimate.probability_win * win_r
            - estimate.probability_loss
            + estimate.probability_time_exit * economics.expected_time_exit_r
            - cost_r
            - gap_penalty
        )
        conservative = (
            estimate.probability_lower_bound * win_r
            - (1.0 - estimate.probability_lower_bound - estimate.probability_time_exit)
            + estimate.probability_time_exit * min(economics.expected_time_exit_r, 0.0)
            - cost_r
            - gap_penalty
        )
        if estimate.calibration_error is None:
            reasons.append("calibration reliability is unavailable")
            calibration_penalty = 0.0
        else:
            calibration_penalty = estimate.calibration_error * (win_r + 1.0)
        required_margin = self._margin if self._margin is not None else calibration_penalty
        if conservative <= required_margin:
            reasons.append(
                "conservative net expectancy is not positive after calibrated uncertainty"
            )
        return ExpectedValueDecision(
            accepted=not reasons,
            net_expectancy_r=round(net, 6),
            conservative_expectancy_r=round(conservative, 6),
            estimated_cost_r=round(cost_r, 6),
            reasons=tuple(reasons),
        )
