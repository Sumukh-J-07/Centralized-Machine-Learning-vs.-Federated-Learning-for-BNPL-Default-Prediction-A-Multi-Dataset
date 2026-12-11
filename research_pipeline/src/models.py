"""
Neural Network Architectures for Centralized and Federated BNPL Default Prediction.
Provides identical model topology for fair algorithmic comparison.
"""

from typing import List, Dict, Any
import torch
import torch.nn as nn


class BNPLNet(nn.Module):
    """
    Multi-Layer Perceptron (MLP) for binary BNPL credit risk default prediction.
    Outputs raw logits for numerically stable integration with BCEWithLogitsLoss.
    """

    def __init__(
        self,
        input_dim: int = 22,
        hidden_dims: List[int] = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]

        layers: List[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            prev_dim = h_dim

        # Final linear projection to single logit
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logits with shape (batch_size, 1)."""
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns predicted probability of default (class 1) via sigmoid."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.sigmoid(logits)


def count_parameters(model: nn.Module) -> int:
    """Returns total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calculate_round_communication_bytes(num_params: int, active_clients: int) -> int:
    """
    Calculates communication volume in bytes for a single federated communication round.
    Assumes standard 32-bit floating-point weights (4 bytes per parameter).
    - Downlink: Server broadcasts global model to each active client (num_params * 4 * active_clients).
    - Uplink: Each active client transmits updated local model to server (num_params * 4 * active_clients).
    Total per round = 2 * active_clients * num_params * 4 bytes.
    """
    bytes_per_param = 4  # float32
    model_size_bytes = num_params * bytes_per_param
    return 2 * active_clients * model_size_bytes
