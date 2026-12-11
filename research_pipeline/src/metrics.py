"""
Evaluation Metrics Module for BNPL Credit Risk Prediction.
Evaluates ROC-AUC, PR-AUC, Precision, Recall, F1, Calibration, and Confusion Matrices.
Positive Class Semantics: Class 1 = Default.
"""

from typing import Dict, Any, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Computes Expected Calibration Error (ECE) partitioned into equal-width bins.
    ECE = sum_{m=1}^M (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = len(y_true)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        
        # Select samples within current bin
        if i == n_bins - 1:
            in_bin = (y_prob >= bin_lower) & (y_prob <= bin_upper)
        else:
            in_bin = (y_prob >= bin_lower) & (y_prob < bin_upper)

        bin_size = np.sum(in_bin)
        if bin_size > 0:
            bin_acc = np.mean(y_true[in_bin])
            bin_conf = np.mean(y_prob[in_bin])
            ece += (bin_size / total_samples) * np.abs(bin_acc - bin_conf)

    return float(ece)


def calculate_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Computes comprehensive binary classification and calibration metrics.
    Positive class is strictly defined as default_flag == 1.
    """
    y_true_flat = y_true.flatten().astype(int)
    y_prob_flat = y_prob.flatten().astype(float)
    y_pred_flat = (y_prob_flat >= threshold).astype(int)

    # Check for single class scenario
    has_both_classes = len(np.unique(y_true_flat)) > 1

    roc_auc = float(roc_auc_score(y_true_flat, y_prob_flat)) if has_both_classes else 0.5
    pr_auc = float(average_precision_score(y_true_flat, y_prob_flat)) if has_both_classes else 0.0

    prec = float(precision_score(y_true_flat, y_pred_flat, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true_flat, y_pred_flat, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true_flat, y_pred_flat, pos_label=1, zero_division=0))
    brier = float(brier_score_loss(y_true_flat, y_prob_flat))
    ece = compute_expected_calibration_error(y_true_flat, y_prob_flat, n_bins=n_bins)

    cm = confusion_matrix(y_true_flat, y_pred_flat, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "threshold": threshold,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module = None,
    device: str = "cpu",
    threshold: float = 0.5,
) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray]:
    """
    Evaluates PyTorch model over a DataLoader and computes metrics.
    Returns: (mean_loss, metrics_dict, y_true_array, y_prob_array)
    """
    model.eval()
    if criterion is None:
        criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    num_batches = 0
    y_true_list = []
    y_prob_list = []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            total_loss += loss.item()
            num_batches += 1

            probs = torch.sigmoid(logits)
            y_true_list.append(y_batch.cpu().numpy())
            y_prob_list.append(probs.cpu().numpy())

    mean_loss = total_loss / max(num_batches, 1)
    y_true_arr = np.vstack(y_true_list).flatten()
    y_prob_arr = np.vstack(y_prob_list).flatten()

    metrics = calculate_metrics(y_true_arr, y_prob_arr, threshold=threshold)
    return mean_loss, metrics, y_true_arr, y_prob_arr
