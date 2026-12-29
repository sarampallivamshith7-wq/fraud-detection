from src.features.build import build_features, load_transactions
from src.training.split import CALIBRATION_START, DATA_DIR

data = load_transactions(DATA_DIR / "fraudTrain.csv")
features = build_features(data)

is_train = data["ts"] < CALIBRATION_START
data, features = data[is_train], features[is_train]

print("Shape:", features.shape)
print("\nMissing values:")
print(features.isna().sum()[lambda s: s > 0])
print("\nAverage by class (0 = genuine, 1 = fraud):")
print(features.groupby(data["is_fraud"]).mean(numeric_only=True).T.round(2))