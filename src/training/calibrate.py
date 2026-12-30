import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss

from src.features.build import build_features, load_transactions
from src.training.boost import make_model
from src.training.split import CALIBRATION_START, DATA_DIR, THRESHOLD_START

MODEL_DIR = DATA_DIR.parent / "models"
METHODS = ("sigmoid", "isotonic")


def calibrate(model, features, labels, method: str) -> CalibratedClassifierCV:
    """Correct the probabilities of an already trained model."""
    return CalibratedClassifierCV(FrozenEstimator(model), method=method).fit(features, labels)


if __name__ == "__main__":
    data = load_transactions(DATA_DIR / "fraudTrain.csv")
    features = build_features(data)
    labels, ts = data["is_fraud"], data["ts"]

    train = ts < CALIBRATION_START
    calibration = (ts >= CALIBRATION_START) & (ts < THRESHOLD_START)
    march = calibration & (ts >= "2020-03-01")
    jan_feb = calibration & ~march

    model = make_model()
    model[-1].set_params(scale_pos_weight=(labels[train] == 0).sum() / labels[train].sum())
    model.fit(features[train], labels[train])

    # compare methods: fit on Jan-Feb, score on March
    scores = {"none": brier_score_loss(labels[march], model.predict_proba(features[march])[:, 1])}
    for method in METHODS:
        fitted = calibrate(model, features[jan_feb], labels[jan_feb], method)
        scores[method] = brier_score_loss(
            labels[march], fitted.predict_proba(features[march])[:, 1])
    for name, score in scores.items():
        print(f"{name:9} Brier score: {score:.6f}")

    best = min(METHODS, key=scores.get)
    final = calibrate(model, features[calibration], labels[calibration], best)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_DIR / "calibrated.joblib")
    print(f"Saved models/calibrated.joblib using {best}")