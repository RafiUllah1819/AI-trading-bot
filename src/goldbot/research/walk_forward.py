from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    train: np.ndarray
    calibration: np.ndarray
    test: np.ndarray


def expanding_walk_forward(
    size: int,
    minimum_train: int,
    calibration_size: int,
    test_size: int,
    gap: int,
    label_horizon: int = 0,
) -> list[WalkForwardFold]:
    """Expanding time-ordered folds with embargoes around calibration and test."""
    if min(size, minimum_train, calibration_size, test_size) <= 0 or gap < 0:
        raise ValueError("walk-forward sizes must be positive and gap cannot be negative")
    if label_horizon < 0 or gap < label_horizon:
        raise ValueError("gap must be at least the forward label horizon")
    folds: list[WalkForwardFold] = []
    train_end = minimum_train
    while True:
        calibration_start = train_end + gap
        calibration_end = calibration_start + calibration_size
        test_start = calibration_end + gap
        test_end = test_start + test_size
        if test_end > size:
            break
        folds.append(
            WalkForwardFold(
                train=np.arange(0, train_end),
                calibration=np.arange(calibration_start, calibration_end),
                test=np.arange(test_start, test_end),
            )
        )
        train_end += test_size
    if not folds:
        raise ValueError("not enough rows for one walk-forward fold")
    return folds


def assert_chronological_partitions(
    partitions: dict[str, np.ndarray],
    *,
    minimum_gap: int,
) -> None:
    """Fail when any training/calibration/test partition overlaps or leaks labels."""
    ordered = list(partitions.items())
    for name, values in ordered:
        if not len(values) or not np.all(np.diff(values) == 1):
            raise ValueError(f"{name} partition must be non-empty and contiguous")
    for (left_name, left), (right_name, right) in zip(ordered[:-1], ordered[1:], strict=True):
        observed_gap = int(right[0]) - int(left[-1]) - 1
        if observed_gap < minimum_gap:
            raise ValueError(f"{left_name}/{right_name} gap {observed_gap} is below {minimum_gap}")


def purged_event_walk_forward(
    sample_times: pd.Series,
    event_end_times: pd.Series,
    *,
    minimum_train: int,
    calibration_size: int,
    test_size: int,
    embargo_size: int,
) -> list[WalkForwardFold]:
    """Repeated expanding folds purged by each observation's actual event end time."""
    if len(sample_times) != len(event_end_times):
        raise ValueError("sample and event-end arrays must have equal length")
    if min(minimum_train, calibration_size, test_size) <= 0 or embargo_size < 0:
        raise ValueError("fold sizes must be positive and embargo non-negative")
    samples = pd.to_datetime(sample_times, utc=True)
    events = pd.to_datetime(event_end_times, utc=True)
    if samples.isna().any() or not samples.is_monotonic_increasing:
        raise ValueError("sample times must be complete and chronological")

    folds: list[WalkForwardFold] = []
    train_end = minimum_train
    while True:
        calibration_start = train_end + embargo_size
        calibration_end = calibration_start + calibration_size
        test_start = calibration_end + embargo_size
        test_end = test_start + test_size
        if test_end > len(samples):
            break
        calibration_boundary = samples.iloc[calibration_start]
        test_boundary = samples.iloc[test_start]
        raw_train = np.arange(0, train_end)
        raw_calibration = np.arange(calibration_start, calibration_end)
        train = raw_train[
            events.iloc[raw_train].notna().to_numpy()
            & (events.iloc[raw_train] < calibration_boundary).to_numpy()
        ]
        calibration = raw_calibration[
            events.iloc[raw_calibration].notna().to_numpy()
            & (events.iloc[raw_calibration] < test_boundary).to_numpy()
        ]
        if not len(train) or not len(calibration):
            raise ValueError("event-time purging removed an entire partition")
        folds.append(
            WalkForwardFold(
                train=train,
                calibration=calibration,
                test=np.arange(test_start, test_end),
            )
        )
        train_end += test_size
    if not folds:
        raise ValueError("not enough rows for one event-purged walk-forward fold")
    return folds
