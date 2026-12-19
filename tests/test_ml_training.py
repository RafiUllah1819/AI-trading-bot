import numpy as np

from goldbot.ml.training import HybridTrainer


def test_temperature_scaled_probabilities_remain_normalized() -> None:
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    result = HybridTrainer._temperature_scale(probabilities, 1.5)
    assert np.allclose(result.sum(axis=1), 1.0)
    assert (result >= 0).all()


def test_training_partitions_are_disjoint_and_ordered() -> None:
    partitions = HybridTrainer._partitions(10_000, 24)
    assert partitions["train"][-1] < partitions["meta"][0]
    assert partitions["meta"][-1] < partitions["calibration"][0]
    assert partitions["calibration"][-1] < partitions["test"][0]
