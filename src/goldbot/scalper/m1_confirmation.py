from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from goldbot.domain import Decision
from goldbot.phase2.strategies import primary_value


@dataclass(frozen=True)
class M1Confirmation:
    """Closed-candle M1 timing evidence for an already-qualified M5 setup."""

    status: str
    direction: Decision
    evidence_score: int
    required_score: int
    evaluated_at: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_m1_confirmation(row: pd.Series, direction: Decision) -> M1Confirmation:
    """Evaluate causal M1 entry timing; never creates a trade by itself.

    The row must be produced by ``build_primary_table(..., "M1")``. All inputs
    therefore belong to a fully closed M1 candle and closed higher-timeframe
    context available at that candle's decision timestamp.
    """
    if str(row.get("primary_timeframe", "")) != "M1":
        raise ValueError("M1 confirmation requires an M1 primary table row")
    values = {
        name: primary_value(row, name)
        for name in ("open", "close", "ema_20", "macd_hist", "rsi_14")
    }
    if not all(np.isfinite(value) for value in values.values()):
        return M1Confirmation(
            "PENDING",
            direction,
            0,
            4,
            pd.Timestamp(row["decision_time"]).isoformat(),
            ("M1 indicators are not initialized",),
        )
    sign = 1 if direction == Decision.BUY else -1
    directional = (
        sign * (values["close"] - values["open"]) > 0,
        sign * (values["close"] - values["ema_20"]) > 0,
        sign * values["macd_hist"] > 0,
        values["rsi_14"] >= 52 if sign > 0 else values["rsi_14"] <= 48,
    )
    opposing = (
        sign * (values["close"] - values["open"]) < 0,
        sign * (values["close"] - values["ema_20"]) < 0,
        sign * values["macd_hist"] < 0,
        values["rsi_14"] <= 48 if sign > 0 else values["rsi_14"] >= 52,
    )
    score = sum(directional)
    opposite_score = sum(opposing)
    status = "CONFIRMED" if score == 4 else "OPPOSED" if opposite_score >= 3 else "PENDING"
    labels = ("candle body", "EMA20", "MACD histogram", "RSI")
    reasons = tuple(label for label, passed in zip(labels, directional, strict=True) if not passed)
    return M1Confirmation(
        status,
        direction,
        score,
        4,
        pd.Timestamp(row["decision_time"]).isoformat(),
        reasons,
    )
