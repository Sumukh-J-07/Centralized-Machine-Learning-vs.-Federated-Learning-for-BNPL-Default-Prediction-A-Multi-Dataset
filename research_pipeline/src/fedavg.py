"""
Transparent Custom Federated Averaging (FedAvg) Implementation.
Includes sample-count-weighted parameter aggregation, local client optimization,
and per-round tracking of loss, validation metrics, runtime, and communication volume.
"""

import copy
import time
from typing import Dict, List, Tuple, Any, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from research_pipeline.src.models import (
    BNPLNet,
    count_parameters,
    calculate_round_communication_bytes,
)
from research_pipeline.src.metrics import evaluate_model


def aggregate_parameters(
    client_state_dicts: List[Dict[str, torch.Tensor]],
    client_sample_counts: List[int],
) -> Dict[str, torch.Tensor]:
    """
    Computes sample-count-weighted parameter aggregation:
    theta_global = sum_{k=1}^K (n_k / N_total) * theta_k
    """
    if len(client_state_dicts) == 0:
        raise ValueError("Cannot aggregate empty list of client state dicts.")
    if len(client_state_dicts) != len(client_sample_counts):
        raise ValueError("Mismatch between count of client state dicts and sample counts.")

    total_samples = sum(client_sample_counts)
    if total_samples <= 0:
        raise ValueError(f"Total samples must be positive, got {total_samples}")

    # Initialize aggregated dict using keys from first client
    aggregated_dict = {}
    first_dict = client_state_dicts[0]

    for key, param in first_dict.items():
        if not torch.is_floating_point(param):
            # For non-floating point buffers (if any), take majority/first
            aggregated_dict[key] = copy.deepcopy(param)
            continue

        weighted_param = torch.zeros_like(param, dtype=torch.float32)
        for client_dict, n_k in zip(client_state_dicts, client_sample_counts):
            weight = float(n_k) / float(total_samples)
            weighted_param.add_(client_dict[key].to(param.device) * weight)

        aggregated_dict[key] = weighted_param

    return aggregated_dict


def train_client_local(
    model: nn.Module,
    client_loader: DataLoader,
    epochs: int = 3,
    lr: float = 0.005,
    weight_decay: float = 0.0001,
    device: str = "cpu",
) -> Tuple[Dict[str, torch.Tensor], float, int]:
    """
    Executes local training for a client over its assigned local dataset.
    Returns: (updated_state_dict, mean_train_loss, sample_count)
    """
    model.train()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    total_steps = 0
    total_samples = len(client_loader.dataset)

    for _ in range(epochs):
        for X_batch, y_batch in client_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_steps += 1

    mean_loss = total_loss / max(total_steps, 1)
    # Return CPU copy of state_dict
    cpu_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    return cpu_state_dict, mean_loss, total_samples


def run_federated_training(
    client_loaders: Dict[Union[int, str], DataLoader],
    val_loader: DataLoader,
    rounds: int = 30,
    local_epochs: int = 3,
    lr: float = 0.005,
    weight_decay: float = 0.0001,
    input_dim: int = 22,
    hidden_dims: List[int] = None,
    dropout: float = 0.2,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Coordinates multi-round Federated Averaging across simulated clients.
    Model selection/checkpointing is guided strictly by validation performance.
    """
    # Deterministic seeding
    torch.manual_seed(seed)
    np.random.seed(seed)

    if hidden_dims is None:
        hidden_dims = [64, 32]

    # Initialize Global Model
    global_model = BNPLNet(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    num_params = count_parameters(global_model)
    active_client_keys = list(client_loaders.keys())
    num_active_clients = len(active_client_keys)

    bytes_per_round = calculate_round_communication_bytes(num_params, num_active_clients)

    history: List[Dict[str, Any]] = []
    best_val_auc = -1.0
    best_model_weights = None
    best_round = -1

    cumulative_time = 0.0
    cumulative_bytes = 0

    criterion = nn.BCEWithLogitsLoss()

    for r in range(1, rounds + 1):
        round_start_time = time.time()

        client_state_dicts: List[Dict[str, torch.Tensor]] = []
        client_sample_counts: List[int] = []
        client_losses: List[float] = []

        # Client Local Training
        for client_id in active_client_keys:
            loader = client_loaders[client_id]
            # Instantiate local client model with exact copy of current global weights
            client_model = BNPLNet(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                dropout=dropout,
            ).to(device)
            client_model.load_state_dict(global_model.state_dict())

            updated_dict, c_loss, n_samples = train_client_local(
                model=client_model,
                client_loader=loader,
                epochs=local_epochs,
                lr=lr,
                weight_decay=weight_decay,
                device=device,
            )

            client_state_dicts.append(updated_dict)
            client_sample_counts.append(n_samples)
            client_losses.append(c_loss)

        # Server Sample-Count-Weighted Parameter Aggregation
        aggregated_weights = aggregate_parameters(client_state_dicts, client_sample_counts)
        global_model.load_state_dict(aggregated_weights)

        # Compute weighted training loss
        total_samples = sum(client_sample_counts)
        weighted_train_loss = sum(
            (n / total_samples) * l for n, l in zip(client_sample_counts, client_losses)
        )

        # Validation Evaluation (Server side on untouched validation set)
        val_loss, val_metrics, _, _ = evaluate_model(
            model=global_model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        round_duration = time.time() - round_start_time
        cumulative_time += round_duration
        cumulative_bytes += bytes_per_round

        # Checkpoint selection based strictly on validation ROC-AUC
        if val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            best_model_weights = copy.deepcopy(global_model.state_dict())
            best_round = r

        history.append({
            "round": r,
            "train_loss": round(weighted_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_f1": val_metrics["f1"],
            "val_brier_score": val_metrics["brier_score"],
            "round_duration_sec": round(round_duration, 4),
            "cumulative_duration_sec": round(cumulative_time, 4),
            "round_communication_bytes": bytes_per_round,
            "cumulative_communication_bytes": cumulative_bytes,
        })

    # Load best model from validation checkpoint
    best_model = BNPLNet(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)
    best_model.load_state_dict(best_model_weights)

    return {
        "best_model": best_model,
        "best_round": best_round,
        "best_val_auc": best_val_auc,
        "history": history,
        "total_runtime_sec": round(cumulative_time, 4),
        "total_communication_bytes": cumulative_bytes,
        "num_params": num_params,
        "num_clients": num_active_clients,
        "client_sample_counts": client_sample_counts,
    }
