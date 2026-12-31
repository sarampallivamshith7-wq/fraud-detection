import json
from importlib.metadata import version

import joblib

from src.model_store import MODEL_DIR, save_model

model = joblib.load(MODEL_DIR / "calibrated.joblib")
info = json.loads((MODEL_DIR / "threshold.json").read_text())
info["features"] = list(model.feature_names_in_)
info["packages"] = {name: version(name) for name in ("scikit-learn", "xgboost")}
info["test_metrics"] = {"pr_auc": 0.952, "recall": 0.972, "precision": 0.485}

print(f"Saved {save_model(model, info, 'v1')}")