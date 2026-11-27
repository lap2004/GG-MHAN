"""
Evaluation metrics for scientific DDI benchmark reporting.
Computes AUROC, AUPRC, Macro/Micro-F1, Precision, Recall, Accuracy, and Confusion Matrix.
"""

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from typing import Dict, Any


def compute_binary_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Computes standard binary interaction prediction metrics.
    """
    y_true = np.asarray(y_true).astype(int)
    y_scores = np.asarray(y_scores).astype(float)
    y_pred = (y_scores >= threshold).astype(int)

    # AUROC
    try:
        auroc = float(roc_auc_score(y_true, y_scores))
    except Exception:
        auroc = 0.5

    # AUPRC
    try:
        precision_arr, recall_arr, _ = precision_recall_curve(y_true, y_scores)
        auprc = float(auc(recall_arr, precision_arr))
    except Exception:
        auprc = float(np.mean(y_true))

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    return {
        "auroc": auroc,
        "auprc": auprc,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }

