import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features.build import build_features, load_transactions
from src.model_store import load_model
from src.training.split import DATA_DIR, THRESHOLD_START
from src.training.threshold import total_cost

REPORT = Path(__file__).resolve().parents[1] / "app" / "report.json"


def calibration_table(y, probabilities, bins: int = 10) -> list[dict]:
    """Per probability band: what the model predicted and what really happened."""
    band = np.minimum((probabilities * bins).astype(int), bins - 1)
    return [
        {"predicted": float(probabilities[band == b].mean()),
         "actual": float(y[band == b].mean()), "payments": int((band == b).sum())}
        for b in range(bins) if (band == b).any()
    ]


def trade_off(y, amounts, probabilities, review_cost, thresholds) -> list[dict]:
    rows = []
    for t in thresholds:
        flagged = probabilities >= t
        rows.append({
            "threshold": float(t), "alerts": int(flagged.sum()),
            "recall": float(y[flagged].sum() / y.sum()),
            "precision": float(y[flagged].mean()) if flagged.any() else 0.0,
            "cost": total_cost(y, amounts, probabilities, t, review_cost),
        })
    return rows


if __name__ == "__main__":
    model, info = load_model("v1")
    train = load_transactions(DATA_DIR / "fraudTrain.csv")
    test = load_transactions(DATA_DIR / "fraudTest.csv")
    data = pd.concat([train, test], ignore_index=True)
    features = build_features(data)

    def scored(rows):
        return (data.loc[rows, "is_fraud"].to_numpy(), data.loc[rows, "amount"].to_numpy(),
                model.predict_proba(features[rows])[:, 1])

    is_test = data.index >= len(train)
    # threshold trade-off uses April-June 2020; the test set is for reporting only
    y, amounts, p = scored((data["ts"] >= THRESHOLD_START) & ~is_test)
    thresholds = [0.001, 0.005, info["threshold"], 0.05, 0.1, 0.3, 0.5, 0.7, 0.9]
    report = {"threshold": info["threshold"],
              "trade_off": trade_off(y, amounts, p, info["review_cost"], sorted(thresholds))}

    y, _, p = scored(is_test)
    flagged = p >= info["threshold"]
    report["test"] = {"pr_auc": float(average_precision_score(y, p)),
                      "recall": float(y[flagged].sum() / y.sum()),
                      "precision": float(y[flagged].mean())}
    report["calibration"] = calibration_table(y, p)

    REPORT.write_text(json.dumps(report, indent=2))
    print(f"Saved {REPORT.name}: test {report['test']}")
