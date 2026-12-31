import json

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from src.features.build import build_features, load_transactions
from src.training.calibrate import MODEL_DIR
from src.training.split import DATA_DIR
from src.training.threshold import total_cost

train = load_transactions(DATA_DIR / "fraudTrain.csv")
test = load_transactions(DATA_DIR / "fraudTest.csv")
# test transactions need each card's earlier history from the training file
data = pd.concat([train, test], ignore_index=True)
features = build_features(data).iloc[len(train):]
test = data.iloc[len(train):]

model = joblib.load(MODEL_DIR / "calibrated.joblib")
saved = json.loads((MODEL_DIR / "threshold.json").read_text())

probabilities = model.predict_proba(features)[:, 1]
y, amounts = test["is_fraud"].to_numpy(), test["amount"].to_numpy()
flagged = probabilities >= saved["threshold"]
cost = total_cost(y, amounts, probabilities, saved["threshold"], saved["review_cost"])

print(f"Rows: {len(y):,}, frauds: {y.sum():,}")
print(f"PR-AUC: {average_precision_score(y, probabilities):.3f}")
print(f"Brier score: {brier_score_loss(y, probabilities):.6f}")
print(f"Alerts: {flagged.sum():,}")
print(f"Recall: {y[flagged].sum() / y.sum():.3f}")
print(f"Precision: {y[flagged].mean():.3f}")
print(f"Cost: ${cost:,.0f} (no model: ${amounts[y == 1].sum():,.0f})")