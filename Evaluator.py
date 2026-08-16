"""
NEXORA AI - Evaluator
Standard evaluation metrics for classification and regression, plus
confusion matrix and ROC curve data for the dashboard.
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, mean_squared_error,
    mean_absolute_error, r2_score,
)


def classification_report(y_true, y_pred, y_probs=None, class_names=None):
    n_classes = len(np.unique(y_true))
    avg = "binary" if n_classes == 2 else "macro"

    report = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average=avg, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "class_names": class_names or [str(i) for i in sorted(np.unique(y_true))],
    }

    if y_probs is not None and n_classes == 2:
        fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
        report["roc"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(auc(fpr, tpr))}

    return report


def regression_report(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2_score": float(r2_score(y_true, y_pred)),
    }