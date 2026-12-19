import pandas as pd

from goldbot.research.walk_forward import expanding_walk_forward, purged_event_walk_forward


def test_walk_forward_is_ordered_and_embargoed() -> None:
    folds = expanding_walk_forward(1000, 400, 100, 100, 10)
    assert folds
    for fold in folds:
        assert fold.train[-1] < fold.calibration[0]
        assert fold.calibration[-1] < fold.test[0]
        assert fold.calibration[0] - fold.train[-1] - 1 == 10
        assert fold.test[0] - fold.calibration[-1] - 1 == 10


def test_event_end_purge_removes_overlapping_observations() -> None:
    samples = pd.Series(pd.date_range("2025-01-01", periods=40, freq="1h", tz="UTC"))
    events = samples + pd.Timedelta(hours=2)
    events.iloc[8:10] = samples.iloc[15]
    folds = purged_event_walk_forward(
        samples,
        events,
        minimum_train=10,
        calibration_size=5,
        test_size=5,
        embargo_size=1,
    )
    first = folds[0]
    calibration_start = samples.iloc[first.calibration[0]]
    test_start = samples.iloc[first.test[0]]
    assert (events.iloc[first.train] < calibration_start).all()
    assert (events.iloc[first.calibration] < test_start).all()
    assert 8 not in first.train and 9 not in first.train
