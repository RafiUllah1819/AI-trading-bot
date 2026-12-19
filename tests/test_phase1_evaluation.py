import numpy as np
import pytest

from goldbot.research.evaluation import moving_block_bootstrap_intervals
from goldbot.research.walk_forward import (
    assert_chronological_partitions,
    expanding_walk_forward,
)


def test_walk_forward_requires_purge_at_least_label_horizon() -> None:
    with pytest.raises(ValueError, match="forward label horizon"):
        expanding_walk_forward(1_000, 400, 100, 100, gap=9, label_horizon=10)

    folds = expanding_walk_forward(1_000, 400, 100, 100, gap=10, label_horizon=10)
    for fold in folds:
        assert_chronological_partitions(
            {"train": fold.train, "calibration": fold.calibration, "test": fold.test},
            minimum_gap=10,
        )


def test_partition_validation_rejects_overlap() -> None:
    with pytest.raises(ValueError, match="gap"):
        assert_chronological_partitions(
            {
                "train": np.arange(0, 10),
                "calibration": np.arange(10, 20),
                "test": np.arange(22, 30),
            },
            minimum_gap=2,
        )


def test_moving_block_bootstrap_is_reproducible_and_reports_intervals() -> None:
    values = np.asarray([1.5, -1.0, 1.5, -1.0, 1.5, -1.0, -1.0, 1.5])
    first = moving_block_bootstrap_intervals(values, samples=200, random_state=7)
    second = moving_block_bootstrap_intervals(values, samples=200, random_state=7)
    assert first == second
    assert set(first) == {
        "expectancy_r",
        "profit_factor",
        "win_rate",
        "maximum_drawdown_r",
    }
    assert first["expectancy_r"]["lower_95"] <= first["expectancy_r"]["upper_95"]
