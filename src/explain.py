import pandas as pd
import shap


def explain(model, features: pd.DataFrame, top: int = 3) -> list[dict]:
    """The features that pushed one transaction's score up the most."""
    # the calibrated model wraps the trained pipeline (encoder, then XGBoost)
    prepare, booster = (step for _, step in model.estimator.estimator.steps)
    values = shap.TreeExplainer(booster).shap_values(prepare.transform(features))[0]
    # the encoder moves category to the front
    names = ["category", *[c for c in features.columns if c != "category"]]
    ranked = sorted(zip(names, values), key=lambda pair: pair[1], reverse=True)
    return [
        {"feature": name, "value": features[name].iloc[0], "impact": float(impact)}
        for name, impact in ranked[:top]
        if impact > 0
    ]