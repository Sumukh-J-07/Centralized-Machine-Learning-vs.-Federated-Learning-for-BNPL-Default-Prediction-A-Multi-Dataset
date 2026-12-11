"""
Centralized Neural Network Baseline Module.
Trains on pooled training dataset with identical architecture, loss, and optimizer
to serve as an algorithmic benchmark against federated models.
"""

import copy
import time
from typing import Dict, List, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from research_pipeline.src.models import BNPLNet, count_parameters
from research_pipeline.src.metrics import evaluate_model


def run_centralized_training(
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 90,
    lr: float = 0.005,
    weight_decay: float = 0.0001,
    input_dim: int = 22,
    hidden_dims: List[int] = None,
    dropout: float = 0.2,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Trains a centralized neural network baseline on the pooled training dataset.
    Checkpoints the best model strictly using validation performance.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    if hidden_dims is None:
        hidden_dims = [64, 32]

    model = BNPLNet(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    num_params = count_parameters(model)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()

    history: List[Dict[str, Any]] = []
    best_val_auc = -1.0
    best_model_weights = None
    best_epoch = -1

    cumulative_time = 0.0

    for epoch in range(1, epochs + 1):
        epoch_start_time = time.time()
        model.train()

        total_train_loss = 0.0
        num_batches = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            num_batches += 1

        mean_train_loss = total_train_loss / max(num_batches, 1)

        # Validation evaluation
        val_loss, val_metrics, _, _ = evaluate_model(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        epoch_duration = time.time() - epoch_start_time
        cumulative_time += epoch_duration

        if val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            best_model_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch

        history.append({
            "epoch": epoch,
            "train_loss": round(mean_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_f1": val_metrics["f1"],
            "val_brier_score": val_metrics["brier_score"],
            "epoch_duration_sec": round(epoch_duration, 4),
            "cumulative_duration_sec": round(cumulative_time, 4),
        })

    # Restore best validation checkpoint
    best_model = BNPLNet(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)
    best_model.load_state_dict(best_model_weights)

    return {
        "best_model": best_model,
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "history": history,
        "total_runtime_sec": round(cumulative_time, 4),
        "num_params": num_params,
    }
