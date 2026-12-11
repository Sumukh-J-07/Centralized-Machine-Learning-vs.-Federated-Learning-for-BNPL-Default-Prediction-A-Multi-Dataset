"""
Unit Tests for Custom FedAvg Aggregation, Correctness, and Reproducibility.
"""

import copy
import pytest
import torch
import numpy as np
from research_pipeline.src.models import BNPLNet
from research_pipeline.src.fedavg import aggregate_parameters


def test_aggregate_parameters_mathematical_exactness():
    """Verify that sample-count-weighted parameter aggregation matches analytic formulation."""
    # Create two synthetic client state dicts
    dict1 = {
        "weight": torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.float32),
        "bias": torch.tensor([1.0, 3.0], dtype=torch.float32),
    }
    dict2 = {
        "weight": torch.tensor([[10.0, 12.0], [14.0, 16.0]], dtype=torch.float32),
        "bias": torch.tensor([5.0, 7.0], dtype=torch.float32),
    }

    # Samples: client 1 has 100, client 2 has 300 (total = 400)
    # Weights: w1 = 100/400 = 0.25, w2 = 300/400 = 0.75
    sample_counts = [100, 300]

    aggregated = aggregate_parameters([dict1, dict2], sample_counts)

    expected_weight = 0.25 * dict1["weight"] + 0.75 * dict2["weight"]
    expected_bias = 0.25 * dict1["bias"] + 0.75 * dict2["bias"]

    assert torch.allclose(aggregated["weight"], expected_weight)
    assert torch.allclose(aggregated["bias"], expected_bias)


def test_aggregate_parameters_single_client_identity():
    """Verify that single-client aggregation returns the exact state dict."""
    state_dict = {
        "layer.weight": torch.randn(5, 5),
        "layer.bias": torch.randn(5),
    }
    aggregated = aggregate_parameters([state_dict], [500])
    assert torch.allclose(aggregated["layer.weight"], state_dict["layer.weight"])
    assert torch.allclose(aggregated["layer.bias"], state_dict["layer.bias"])


def test_aggregate_parameters_validation_errors():
    """Verify input validation errors on empty lists or mismatched dimensions."""
    with pytest.raises(ValueError, match="Cannot aggregate empty"):
        aggregate_parameters([], [])

    state_dict = {"w": torch.tensor([1.0])}
    with pytest.raises(ValueError, match="Mismatch"):
        aggregate_parameters([state_dict], [10, 20])


def test_reproducibility_with_fixed_seed():
    """Verify that model initialization with identical seed yields identical parameters."""
    torch.manual_seed(42)
    model1 = BNPLNet(input_dim=10, hidden_dims=[32, 16], dropout=0.0)
    
    torch.manual_seed(42)
    model2 = BNPLNet(input_dim=10, hidden_dims=[32, 16], dropout=0.0)

    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)
