import numpy as np
from sklearn.metrics import average_precision_score, roc_curve


def evaluate(y_true, scores, max_fpr: float = 0.01) -> dict[str, float]:
    """PR-AUC, plus recall and precision while flagging at most max_fpr of genuine."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    fpr, tpr, thresholds = roc_curve(y_true, scores, drop_intermediate=False)
    best = np.flatnonzero(fpr <= max_fpr)[-1]
    flagged = scores >= thresholds[best]
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "recall": float(tpr[best]),
        "precision": float(y_true[flagged].mean()) if flagged.any() else 0.0,
    }