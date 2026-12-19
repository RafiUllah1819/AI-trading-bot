from __future__ import annotations

import numpy as np
import pandas as pd

from goldbot.phase3.candidate_quality import _non_overlapping_mask
from goldbot.phase3.model_diagnostics import (
    calibration_table,
    drift_report,
    population_stability_index,
)


def test_calibration_table_preserves_all_observations() -> None:
    outcomes = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 1.0])
    table = calibration_table(outcomes, probabilities, bins=5)
    assert sum(int(row["count"]) for row in table) == 4
    assert table[-1]["count"] == 2


def test_population_stability_detects_shift_without_future_use() -> None:
    generator = np.random.default_rng(42)
    reference = pd.Series(generator.normal(0, 1, 1_000))
    stable = pd.Series(generator.normal(0, 1, 1_000))
    shifted = pd.Series(generator.normal(3, 1, 1_000))
    stable_psi = population_stability_index(reference, stable)
    shifted_psi = population_stability_index(reference, shifted)
    assert stable_psi is not None and stable_psi < 0.25
    assert shifted_psi is not None and shifted_psi > 0.25


def test_drift_report_identifies_shifted_feature() -> None:
    reference = pd.DataFrame({"stable": np.arange(100), "shifted": np.arange(100)})
    current = pd.DataFrame({"stable": np.arange(100), "shifted": np.arange(100) + 1_000})
    report = drift_report(reference, current)
    assert report["alert"]
    assert report["alert_features"][0]["feature"] == "shifted"


def test_non_overlapping_selection_uses_highest_probability_then_waits_for_exit() -> None:
    samples = pd.Series(
        pd.to_datetime(
            ["2026-01-01T00:00Z", "2026-01-01T00:00Z", "2026-01-01T00:15Z", "2026-01-01T01:00Z"],
            utc=True,
        )
    )
    ends = pd.Series(
        pd.to_datetime(
            ["2026-01-01T00:45Z", "2026-01-01T00:30Z", "2026-01-01T00:30Z", "2026-01-01T01:30Z"],
            utc=True,
        )
    )
    selected = _non_overlapping_mask(
        np.array([True, True, True, True]),
        np.array([0.6, 0.8, 0.9, 0.7]),
        samples,
        ends,
    )
    assert selected.tolist() == [False, True, False, True]
