import json

import joblib
import numpy as np

from src.features.build import build_features, load_transactions
from src.training.calibrate import MODEL_DIR
from src.training.split import DATA_DIR, THRESHOLD_START

REVIEW_COST = 5.0  # assumed dollars per alert
THRESHOLDS = np.concatenate([np.linspace(0.001, 0.099, 99), np.linspace(0.1, 0.99, 90)])


def total_cost(y, amounts, probabilities, threshold, review_cost) -> float:
    """Money lost to missed fraud plus the cost of reviewing every alert."""
    flagged = probabilities >= threshold
    missed = amounts[(y == 1) & ~flagged].sum()
    return float(missed + review_cost * flagged.sum())


def best_threshold(y, amounts, probabilities, review_cost) -> float:
    costs = [total_cost(y, amounts, probabilities, t, review_cost) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmin(costs))])


if __name__ == "__main__":
    data = load_transactions(DATA_DIR / "fraudTrain.csv")
    features = build_features(data)
    part = data["ts"] >= THRESHOLD_START

    model = joblib.load(MODEL_DIR / "calibrated.joblib")
    probabilities = model.predict_proba(features[part])[:, 1]
    y = data.loc[part, "is_fraud"].to_numpy()
    amounts = data.loc[part, "amount"].to_numpy()

    print(f"Cost with no model: ${amounts[y == 1].sum():,.0f}")
    for review_cost in (1.0, REVIEW_COST, 20.0):
        t = best_threshold(y, amounts, probabilities, review_cost)
        flagged = probabilities >= t
        print(f"review ${review_cost:g}: threshold={t:.3f}  alerts={flagged.sum():,}  "
              f"recall={y[flagged].sum() / y.sum():.3f}  precision={y[flagged].mean():.3f}  "
              f"cost=${total_cost(y, amounts, probabilities, t, review_cost):,.0f}")

    chosen = best_threshold(y, amounts, probabilities, REVIEW_COST)
    (MODEL_DIR / "threshold.json").write_text(
        json.dumps({"threshold": chosen, "review_cost": REVIEW_COST}))
    print(f"Saved threshold {chosen:.3f} to models/threshold.json")