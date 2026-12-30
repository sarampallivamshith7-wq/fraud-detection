from sklearn.pipeline import Pipeline, make_pipeline
from xgboost import XGBClassifier

from src.features.build import build_features, load_transactions
from src.training.baseline import VALIDATION_START
from src.training.forest import make_model as make_forest
from src.training.metrics import evaluate
from src.training.split import CALIBRATION_START, DATA_DIR


def make_model() -> Pipeline:
    prepare = make_forest()[0]  # same category encoding as the forest
    booster = XGBClassifier(
        n_estimators=300, learning_rate=0.1, max_depth=6,
        eval_metric="aucpr", n_jobs=-1, random_state=42,
    )
    return make_pipeline(prepare, booster)


if __name__ == "__main__":
    data = load_transactions(DATA_DIR / "fraudTrain.csv")
    features = build_features(data)

    fit = data["ts"] < VALIDATION_START
    valid = (data["ts"] >= VALIDATION_START) & (data["ts"] < CALIBRATION_START)

    model = make_model()
    model.fit(features[fit], data.loc[fit, "is_fraud"])
    scores = model.predict_proba(features[valid])[:, 1]

    for name, value in evaluate(data.loc[valid, "is_fraud"], scores).items():
        print(f"{name}: {value:.3f}")