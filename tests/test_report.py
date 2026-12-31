import numpy as np

from scripts.make_report import calibration_table


def test_calibration_table_compares_predicted_with_actual():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.02, 0.04, 0.9, 1.0])

    low, high = calibration_table(y, probabilities)

    assert (low["actual"], low["payments"]) == (0.0, 2)
    assert (high["actual"], high["payments"]) == (1.0, 2)
    assert round(high["predicted"], 2) == 0.95
