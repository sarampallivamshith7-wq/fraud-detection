import numpy as np
import pandas as pd

from src.features.build import build_features, load_transactions
from src.training.baseline import VALIDATION_START
from src.training.boost import make_model
from src.training.metrics import evaluate
from src.training.split import CALIBRATION_START, DATA_DIR

# the settings to try; change these and see what happens
SEARCH_SPACE = {
    "n_estimators": [200, 300, 500, 800],
    "learning_rate": [0.02, 0.05, 0.1, 0.2],
    "max_depth": [4, 6, 8],
    "min_child_weight": [1, 5, 10],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}
CURRENT = {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6,
           "min_child_weight": 1, "subsample": 1.0, "colsample_bytree": 1.0}


def sample_settings(number: int, seed: int = 42) -> list[dict]:
    """The current settings first, then random combinations."""
    rng = np.random.default_rng(seed)
    random = [{name: rng.choice(values).item() for name, values in SEARCH_SPACE.items()}
              for _ in range(number - 1)]
    return [CURRENT, *random]


if __name__ == "__main__":
    data = load_transactions(DATA_DIR / "fraudTrain.csv")
    features = build_features(data)
    fit = data["ts"] < VALIDATION_START
    valid = (data["ts"] >= VALIDATION_START) & (data["ts"] < CALIBRATION_START)
    y_fit, y_valid = data.loc[fit, "is_fraud"], data.loc[valid, "is_fraud"]

    results = []
    for number, settings in enumerate(sample_settings(20), start=1):
        model = make_model()
        model[-1].set_params(scale_pos_weight=(y_fit == 0).sum() / y_fit.sum(), **settings)
        model.fit(features[fit], y_fit)
        score = evaluate(y_valid, model.predict_proba(features[valid])[:, 1])["pr_auc"]
        results.append({"trial": number, "pr_auc": score, **settings})
        print(f"trial {number:2}: PR-AUC {score:.4f}")

    table = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
    table.to_csv(DATA_DIR.parent / "notebooks" / "tuning_results.csv", index=False)
    print(table.head(5).to_string(index=False))
