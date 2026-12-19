import numpy as np

from goldbot.ml.candidate_quality import CandidateQualityTrainer


def test_threshold_stays_closed_when_no_positive_lower_bound() -> None:
    probabilities = np.linspace(0.5, 0.9, 100)
    results = np.full(100, -1.0)
    assert CandidateQualityTrainer._select_threshold(probabilities, results) > 1.0


def test_non_overlapping_events_respects_exit_rows() -> None:
    events = [
        {"signal_row": 10, "exit_row": 20},
        {"signal_row": 12, "exit_row": 14},
        {"signal_row": 20, "exit_row": 25},
    ]
    selected = CandidateQualityTrainer._non_overlapping(events)
    assert [event["signal_row"] for event in selected] == [10, 20]
