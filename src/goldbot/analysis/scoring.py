from __future__ import annotations

import numpy as np
import pandas as pd


def _finite(row: pd.Series, names: tuple[str, ...]) -> None:
    invalid = [name for name in names if not np.isfinite(float(row[name]))]
    if invalid:
        raise ValueError(f"directional inputs are not finite: {invalid}")


def direction_score(row: pd.Series, prefix: str = "") -> float:
    """Score one timeframe using that timeframe's own point-in-time close."""
    key = f"{prefix}_" if prefix else ""
    names = (
        f"{key}close",
        f"{key}ema_20",
        f"{key}ema_50",
        f"{key}ema_200",
        f"{key}ema_20_slope",
        f"{key}macd_hist",
    )
    _finite(row, names)
    score = 0.0
    score += 0.35 if row[f"{key}ema_20"] > row[f"{key}ema_50"] else -0.35
    score += 0.25 if row[f"{key}ema_50"] > row[f"{key}ema_200"] else -0.25
    score += 0.15 if row[f"{key}close"] > row[f"{key}ema_20"] else -0.15
    score += 0.15 if row[f"{key}ema_20_slope"] > 0 else -0.15
    score += 0.10 if row[f"{key}macd_hist"] > 0 else -0.10
    return float(np.clip(score, -1, 1))


def entry_score(row: pd.Series, prefix: str = "") -> float:
    """Score entry momentum and fail closed when RSI is unavailable or invalid."""
    key = f"{prefix}_" if prefix else ""
    names = (
        f"{key}close",
        f"{key}ema_20",
        f"{key}macd_hist",
        f"{key}ema_20_slope",
        f"{key}rsi_14",
    )
    _finite(row, names)
    rsi = float(row[f"{key}rsi_14"])
    if not 0.0 <= rsi <= 100.0:
        raise ValueError(f"RSI is outside [0, 100]: {rsi}")
    score = 0.0
    score += 0.30 if row[f"{key}close"] > row[f"{key}ema_20"] else -0.30
    score += 0.25 if row[f"{key}macd_hist"] > 0 else -0.25
    score += 0.20 if row[f"{key}ema_20_slope"] > 0 else -0.20
    if 52 <= rsi <= 72:
        score += 0.25
    elif 28 <= rsi <= 48:
        score -= 0.25
    return float(np.clip(score, -1, 1))
