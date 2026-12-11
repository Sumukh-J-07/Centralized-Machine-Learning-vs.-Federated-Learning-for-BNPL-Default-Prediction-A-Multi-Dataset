"""Unit tests for FedAvg mathematical weighting, reproducibility, metrics, and statistics."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch

from BNPL_FL_Research.src.centralized_models import TabularMLP, count_parameters
from BNPL_FL_Research.src.evaluation import compute_all_metrics, select_optimal_threshold
from BNPL_FL_Research.src.federated_models import fedavg_aggregate
from BNPL_FL_Research.src.statistics import _paired_wilcoxon


def test_fedavg_exact_sample_weighted_averaging():
    m1 = TabularMLP(input_dim=8, hidden_dims=[16, 8], dropout=0.2)
    m2 = TabularMLP(input_dim=8, hidden_dims=[16, 8], dropout=0.2)
    m3 = TabularMLP(input_dim=8, hidden_dims=[16, 8], dropout=0.2)

    # Set distinct constant weights per client across ALL Linear + LayerNorm parameters
    with torch.no_grad():
        for p in m1.parameters():
            p.fill_(1.0)
        for p in m2.parameters():
            p.fill_(2.0)
        for p in m3.parameters():
            p.fill_(5.0)

    counts = [100, 300, 600]  # weights: 0.1, 0.3, 0.6 -> expected = 0.1*1 + 0.3*2 + 0.6*5 = 3.7
    agg = fedavg_aggregate([m1.state_dict(), m2.state_dict(), m3.state_dict()], counts)

    assert len(agg) == len(m1.state_dict())
    for k, tensor in agg.items():
        assert torch.allclose(tensor, torch.full_like(tensor, 3.7), atol=1e-6), f"Mismatch in {k}"
    assert count_parameters(m1) > 0


def test_metrics_and_wilcoxon_edge_cases():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    t_opt = select_optimal_threshold(y_true, y_prob)
    m = compute_all_metrics(y_true, y_prob, val_threshold=t_opt)
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["accuracy"] == 1.0
    assert m["specificity"] == 1.0

    # Wilcoxon on identical vectors should return p=1.0 safely without crashing
    w_same = _paired_wilcoxon(np.ones(10), np.ones(10))
    assert w_same["p_value"] == 1.0
    assert w_same["mean_diff"] == 0.0

    # Wilcoxon on strictly positive diff across 10 pairs -> exact p = 2/1024 = 0.001953125
    w_pos = _paired_wilcoxon(np.arange(10) + 1.0, np.arange(10) * 1.0)
    assert abs(w_pos["p_value"] - (2.0 / 1024.0)) < 1e-9
    assert abs(w_pos["rank_biserial_r"] - 1.0) < 1e-9
