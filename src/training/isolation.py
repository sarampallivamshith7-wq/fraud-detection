from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src.features.build import build_features, load_transactions
from src.training.baseline import VALIDATION_START
from src.training.boost import make_model
from src.training.metrics import evaluate
from src.training.split import CALIBRATION_START, DATA_DIR

if __name__ == "__main__":
    data = load_transactions(DATA_DIR / "fraudTrain.csv")
    features = build_features(data)

    fit = data["ts"] < VALIDATION_START
    valid = (data["ts"] >= VALIDATION_START) & (data["ts"] < CALIBRATION_START)
    y_fit, y_valid = data.loc[fit, "is_fraud"], data.loc[valid, "is_fraud"]

    # learns what is unusual from the fitting period only, without labels
    numbers = features.drop(columns="category")
    detector = make_pipeline(
        SimpleImputer(strategy="median"), IsolationForest(random_state=42, n_jobs=-1)
    ).fit(numbers[fit])
    features["unusualness"] = -detector.score_samples(numbers)

    model = make_model()
    model[-1].set_params(scale_pos_weight=(y_fit == 0).sum() / (y_fit == 1).sum())
    model.fit(features[fit], y_fit)
    result = evaluate(y_valid, model.predict_proba(features[valid])[:, 1])
    for name, value in result.items():
        print(f"{name}: {value:.3f}")