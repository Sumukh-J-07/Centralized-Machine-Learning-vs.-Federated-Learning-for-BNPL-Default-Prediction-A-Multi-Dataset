"""
Unit Tests for Evaluation Metrics (AUC, Calibration, Confusion Matrix, Positive-Class Semantics).
"""

import pytest
import numpy as np
from research_pipeline.src.metrics import (
    calculate_metrics,
    compute_expected_calibration_error,
)


def test_calculate_metrics_positive_class_semantics():
    """Verify that precision, recall, and F1 reflect positive class 1 (Default)."""
    # Ground truth: 4 non-defaults (0), 4 defaults (1)
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # Predictions: perfectly predicts class 1 with high confidence, class 0 with low confidence
    y_prob = np.array([0.1, 0.2, 0.1, 0.3, 0.9, 0.8, 0.95, 0.85])

    metrics = calculate_metrics(y_true, y_prob, threshold=0.5)

    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["confusion_matrix"]["tp"] == 4
    assert metrics["confusion_matrix"]["tn"] == 4
    assert metrics["confusion_matrix"]["fp"] == 0
    assert metrics["confusion_matrix"]["fn"] == 0


def test_brier_score_and_ece_calculation():
    """Verify calibration metrics (Brier score and ECE)."""
    # Perfect calibration: predicted 1.0 on 1s, 0.0 on 0s
    y_true = np.array([0, 1])
    y_prob = np.array([0.0, 1.0])
    ece = compute_expected_calibration_error(y_true, y_prob, n_bins=10)
    assert ece == 0.0

    metrics = calculate_metrics(y_true, y_prob, threshold=0.5)
    assert metrics["brier_score"] == 0.0
    assert metrics["ece"] == 0.0


def test_confusion_matrix_sum():
    """Verify confusion matrix elements sum to total number of samples."""
    rng = np.random.RandomState(42)
    y_true = rng.choice([0, 1], size=100)
    y_prob = rng.uniform(0.0, 1.0, size=100)

    metrics = calculate_metrics(y_true, y_prob, threshold=0.5)
    cm = metrics["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == 100
