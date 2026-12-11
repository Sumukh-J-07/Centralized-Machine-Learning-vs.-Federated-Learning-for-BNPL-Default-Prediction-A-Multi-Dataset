"""Evaluation metrics, threshold selection (validation-only), and calibration metrics."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def select_optimal_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    start: float = 0.10,
    end: float = 0.90,
    step: float = 0.01,
) -> float:
    """Select classification threshold maximizing F1-score strictly on validation predictions."""
    y_val = np.asarray(y_val, dtype=np.int64)
    p_val = np.asarray(p_val, dtype=np.float64)
    thresholds = np.round(np.arange(start, end + 1e-9, step), 4)
    best_t = 0.50
    best_f1 = -1.0
    for t in thresholds:
        preds = (p_val >= t).astype(np.int64)
        score = float(f1_score(y_val, preds, pos_label=1, zero_division=0))
        if score > best_f1 or (abs(score - best_f1) < 1e-12 and abs(t - 0.50) < abs(best_t - 0.50)):
            best_f1 = score
            best_t = float(t)
    return best_t


def compute_threshold_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50
) -> Dict[str, float]:
    """Compute threshold-dependent binary classification metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "specificity": specificity,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    val_threshold: float | None = None,
    ece_bins: int = 10,
) -> Dict[str, float]:
    """Compute threshold-free, standard-0.5, and validation-threshold evaluation metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    unique_classes = np.unique(y_true)
    if len(unique_classes) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob, n_bins=ece_bins)

    m05 = compute_threshold_metrics(y_true, y_prob, threshold=0.50)
    out: Dict[str, float] = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "ece": ece,
        "accuracy": m05["accuracy"],
        "precision": m05["precision"],
        "recall": m05["recall"],
        "f1": m05["f1"],
        "balanced_accuracy": m05["balanced_accuracy"],
        "specificity": m05["specificity"],
        "tn": m05["tn"],
        "fp": m05["fp"],
        "fn": m05["fn"],
        "tp": m05["tp"],
    }

    if val_threshold is not None:
        mval = compute_threshold_metrics(y_true, y_prob, threshold=float(val_threshold))
        out["val_opt_threshold"] = float(val_threshold)
        out["opt_accuracy"] = mval["accuracy"]
        out["opt_precision"] = mval["precision"]
        out["opt_recall"] = mval["recall"]
        out["opt_f1"] = mval["f1"]
        out["opt_balanced_accuracy"] = mval["balanced_accuracy"]
        out["opt_specificity"] = mval["specificity"]
        out["opt_tn"] = mval["tn"]
        out["opt_fp"] = mval["fp"]
        out["opt_fn"] = mval["fn"]
        out["opt_tp"] = mval["tp"]

    return out
