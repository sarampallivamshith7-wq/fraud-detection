import numpy as np
import pandas as pd

from src.explain import explain
from src.training.boost import make_model
from src.training.calibrate import calibrate


def test_explain_names_the_feature_that_drives_the_score():
    rng = np.random.default_rng(0)
    features = pd.DataFrame({
        "noise": rng.random(500),
        "category": rng.choice(["a", "b"], 500),
        "amount": rng.random(500) * 100,
    })
    labels = (features["amount"] > 80).astype(int)
    model = calibrate(make_model().fit(features, labels), features, labels, "sigmoid")
    risky = pd.DataFrame({"noise": [0.5], "category": ["a"], "amount": [95.0]})

    reasons = explain(model, risky)

    assert reasons[0]["feature"] == "amount"
    assert reasons[0]["value"] == 95.0
    assert reasons[0]["impact"] > 0