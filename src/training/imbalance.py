from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.features.build import build_features, load_transactions
from src.training.baseline import LABEL_COLUMNS, VALIDATION_START
from src.training.boost import make_model
from src.training.metrics import evaluate
from src.training.split import CALIBRATION_START, DATA_DIR


def add_smote(columns) -> Pipeline:
    prepare, booster = (step for _, step in make_model().steps)
    # the encoder puts category first, then the other columns in order
    order = ["category", *[c for c in columns if c != "category"]]
    labels = [order.index(c) for c in [*LABEL_COLUMNS, "new_merchant"]]
    return Pipeline([
        ("prepare", prepare),
        ("fill", SimpleImputer(strategy="median")),  # SMOTE can't handle gaps
        ("smote", SMOTENC(categorical_features=labels, sampling_strategy=0.1, random_state=42)),
        ("model", booster),
    ])


if __name__ == "__main__":
    data = load_transactions(DATA_DIR / "fraudTrain.csv")
    features = build_features(data)

    fit = data["ts"] < VALIDATION_START
    valid = (data["ts"] >= VALIDATION_START) & (data["ts"] < CALIBRATION_START)
    y_fit, y_valid = data.loc[fit, "is_fraud"], data.loc[valid, "is_fraud"]

    weighted = make_model()
    weighted[-1].set_params(scale_pos_weight=(y_fit == 0).sum() / (y_fit == 1).sum())

    models = {
        "no treatment": make_model(),
        "class weights": weighted,
        "SMOTE": add_smote(features.columns),
    }
    for name, model in models.items():
        model.fit(features[fit], y_fit)
        result = evaluate(y_valid, model.predict_proba(features[valid])[:, 1])
        print(f"{name:14}", "  ".join(f"{k}={v:.3f}" for k, v in result.items()))