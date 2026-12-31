import joblib

from src.explain import explain
from src.features.build import build_features, load_transactions
from src.training.calibrate import MODEL_DIR
from src.training.split import DATA_DIR, THRESHOLD_START

data = load_transactions(DATA_DIR / "fraudTrain.csv")
features = build_features(data)
model = joblib.load(MODEL_DIR / "calibrated.joblib")

# the first real fraud in the threshold period
row = data.index[(data["ts"] >= THRESHOLD_START) & (data["is_fraud"] == 1)][:1]
print(f"Fraud probability: {model.predict_proba(features.loc[row])[0, 1]:.3f}")
for reason in explain(model, features.loc[row]):
    print(f"{reason['feature']} = {reason['value']}  (impact {reason['impact']:+.2f})")