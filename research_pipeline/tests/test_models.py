"""
Unit Tests for Neural Network Architecture and Model Utilities.
"""

import pytest
import torch
from research_pipeline.src.models import (
    BNPLNet,
    count_parameters,
    calculate_round_communication_bytes,
)


def test_bnpl_net_forward_and_probabilities():
    """Verify input/output dimensionality and sigmoid probability bounds."""
    batch_size = 16
    input_dim = 22
    model = BNPLNet(input_dim=input_dim, hidden_dims=[64, 32], dropout=0.1)

    x = torch.randn(batch_size, input_dim)
    logits = model(x)
    assert logits.shape == (batch_size, 1)

    probs = model.predict_proba(x)
    assert probs.shape == (batch_size, 1)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()


def test_parameter_counting_and_communication_volume():
    """Verify parameter counting and communication calculation."""
    model = BNPLNet(input_dim=22, hidden_dims=[64, 32], dropout=0.0)
    # Expected params:
    # layer 1: 22 * 64 + 64 = 1472
    # layer 2: 64 * 32 + 32 = 2080
    # layer 3: 32 * 1 + 1 = 33
    # Total = 1472 + 2080 + 33 = 3585
    num_params = count_parameters(model)
    assert num_params == 3585

    active_clients = 6
    bytes_per_round = calculate_round_communication_bytes(num_params, active_clients)
    # 2 * 6 * 3585 * 4 = 172,080 bytes
    assert bytes_per_round == 172080
