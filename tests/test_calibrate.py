import numpy as np
from sklearn.linear_model import LogisticRegression

from src.training.calibrate import calibrate


def test_calibration_lowers_inflated_probabilities():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 1))
    y = (rng.random(4000) < 1 / (1 + np.exp(-(2 * x[:, 0] - 3)))).astype(int)
    # class weights inflate the probabilities on purpose
    inflated = LogisticRegression(class_weight="balanced").fit(x, y)

    calibrated = calibrate(inflated, x, y, "sigmoid")

    before = inflated.predict_proba(x)[:, 1].mean()
    after = calibrated.predict_proba(x)[:, 1].mean()
    assert abs(after - y.mean()) < abs(before - y.mean())
    assert abs(after - y.mean()) < 0.01