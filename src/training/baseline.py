import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.build import build_features, load_transactions
from src.training.metrics import evaluate
from src.training.split import CALIBRATION_START, DATA_DIR

VALIDATION_START = pd.Timestamp("2019-10-01")
# hour and day go round a clock, so treat them as labels, not sizes
LABEL_COLUMNS = ["category", "hour", "day_of_week"]


def make_model(columns) -> Pipeline:
    numbers = [c for c in columns if c not in LABEL_COLUMNS]
    prepare = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        ("labels", OneHotEncoder(handle_unknown="ignore"), LABEL_COLUMNS),
    ])
    return make_pipeline(prepare, LogisticRegression(max_iter=1000))


if __name__ == "__main__":
    data = load_transactions(DATA_DIR / "fraudTrain.csv")
    features = build_features(data)

    fit = data["ts"] < VALIDATION_START
    valid = (data["ts"] >= VALIDATION_START) & (data["ts"] < CALIBRATION_START)
    print(f"Fit rows: {fit.sum():,}, validation rows: {valid.sum():,}")

    model = make_model(features.columns)
    model.fit(features[fit], data.loc[fit, "is_fraud"])
    scores = model.predict_proba(features[valid])[:, 1]

    result = evaluate(data.loc[valid, "is_fraud"], scores)
    for name, value in result.items():
        print(f"{name}: {value:.3f}")