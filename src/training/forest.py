from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.features.build import build_features, load_transactions
from src.training.baseline import VALIDATION_START
from src.training.metrics import evaluate
from src.training.split import CALIBRATION_START, DATA_DIR


def make_model() -> Pipeline:
    # trees need numbers, but not scaling
    prepare = ColumnTransformer(
        [("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
          ["category"])],
        remainder="passthrough",
    )
    forest = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42
    )
    return make_pipeline(prepare, forest)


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