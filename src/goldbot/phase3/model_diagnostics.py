from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def calibration_table(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    *,
    bins: int = 10,
) -> list[dict[str, float | int | None]]:
    if len(outcomes) != len(probabilities):
        raise ValueError("calibration arrays must have equal length")
    rows: list[dict[str, float | int | None]] = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        mask = (probabilities >= lower) & (
            probabilities <= upper if index == bins - 1 else probabilities < upper
        )
        rows.append(
            {
                "lower": round(float(lower), 4),
                "upper": round(float(upper), 4),
                "count": int(mask.sum()),
                "mean_probability": (
                    round(float(probabilities[mask].mean()), 6) if mask.any() else None
                ),
                "observed_rate": (round(float(outcomes[mask].mean()), 6) if mask.any() else None),
            }
        )
    return rows


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    *,
    bins: int = 10,
) -> float | None:
    left = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    right = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if len(left) < bins * 2 or len(right) < bins * 2:
        return None
    edges = np.unique(np.quantile(left, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    left_counts = np.histogram(left, bins=edges)[0].astype(float)
    right_counts = np.histogram(right, bins=edges)[0].astype(float)
    left_share = np.clip(left_counts / left_counts.sum(), 1e-6, None)
    right_share = np.clip(right_counts / right_counts.sum(), 1e-6, None)
    return float(np.sum((right_share - left_share) * np.log(right_share / left_share)))


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    alert_threshold: float = 0.25,
) -> dict[str, Any]:
    scores = {
        column: population_stability_index(reference[column], current[column])
        for column in reference.columns.intersection(current.columns)
    }
    ranked = sorted(
        (
            {"feature": feature, "psi": round(score, 6)}
            for feature, score in scores.items()
            if score is not None
        ),
        key=lambda item: float(str(item["psi"])),
        reverse=True,
    )
    alerts = [item for item in ranked if float(str(item["psi"])) >= alert_threshold]
    return {
        "method": "population_stability_index",
        "alert_threshold": alert_threshold,
        "alert": bool(alerts),
        "alert_features": alerts,
        "highest_drift_features": ranked[:15],
    }


def normalized_feature_importance(model: Any, columns: list[str]) -> list[dict[str, Any]]:
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        method = "tree_native_gain_or_split_importance"
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float)).mean(axis=0)
        method = "absolute_logistic_coefficient_scale_dependent"
    else:
        return []
    total = float(values.sum())
    normalized = values / total if total > 0 else values
    ranked = sorted(
        (
            {"feature": column, "importance": round(float(value), 8), "method": method}
            for column, value in zip(columns, normalized, strict=True)
        ),
        key=lambda item: float(str(item["importance"])),
        reverse=True,
    )
    return ranked[:20]
