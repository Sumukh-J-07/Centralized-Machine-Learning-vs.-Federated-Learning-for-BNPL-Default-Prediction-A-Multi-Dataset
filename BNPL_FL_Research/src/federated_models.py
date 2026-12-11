"""Stage 7: PyTorch FedAvg Federated Learning implementation."""

from __future__ import annotations

import copy
import time
from collections import OrderedDict
from typing import Any, Dict, List, OrderedDict as OrderedDictType, Tuple

import numpy as np
import torch
import torch.nn as nn

from .centralized_models import (
    LinearClassifier,
    TabularMLP,
    count_parameters,
    eval_torch_loss_and_auc,
    predict_torch_probs,
    set_torch_seed,
)
from .client_partitioning import PartitionResult
from .config import CHECKPOINTS_DIR, PREDICTIONS_DIR, ExperimentConfig
from .evaluation import compute_all_metrics, select_optimal_threshold
from .preprocessing import PreparedDataset


def fedavg_aggregate(
    client_states: List[OrderedDictType[str, torch.Tensor]],
    client_sample_counts: List[int],
) -> OrderedDictType[str, torch.Tensor]:
    """Exact sample-size-weighted Federated Averaging across all trainable parameters."""
    if len(client_states) == 0 or len(client_states) != len(client_sample_counts):
        raise ValueError("client_states and client_sample_counts must be non-empty and equal length.")

    total_samples = int(sum(client_sample_counts))
    if total_samples <= 0:
        raise ValueError("total_samples must be positive.")

    weights = [float(n) / float(total_samples) for n in client_sample_counts]
    assert abs(sum(weights) - 1.0) < 1e-12, f"Weights do not sum to 1: {sum(weights)}"

    aggregated: OrderedDictType[str, torch.Tensor] = OrderedDict()
    keys = list(client_states[0].keys())
    for k in keys:
        first_tensor = client_states[0][k]
        if torch.is_floating_point(first_tensor):
            acc = torch.zeros_like(first_tensor, dtype=torch.float64)
            for state, w in zip(client_states, weights):
                acc += state[k].detach().to(dtype=torch.float64) * w
            aggregated[k] = acc.to(dtype=first_tensor.dtype)
        else:
            # Non-floating buffers (none expected for Linear/LayerNorm)
            aggregated[k] = first_tensor.clone()
    return aggregated


def _build_federated_model(
    model_family: str, input_dim: int, cfg: ExperimentConfig
) -> Tuple[nn.Module, float]:
    """Instantiate an identical model architecture to centralized PyTorch baselines."""
    if model_family == "lr":
        return LinearClassifier(input_dim), cfg.lr_logistic
    if model_family == "mlp":
        return (
            TabularMLP(
                input_dim=input_dim,
                hidden_dims=cfg.mlp_hidden_dims,
                dropout=cfg.mlp_dropout,
            ),
            cfg.lr_mlp,
        )
    raise ValueError(f"Unknown federated model_family: {model_family}")


def _train_local_client(
    global_state: OrderedDictType[str, torch.Tensor],
    model_family: str,
    input_dim: int,
    X_client: np.ndarray,
    y_client: np.ndarray,
    lr: float,
    cfg: ExperimentConfig,
    local_seed: int,
) -> Tuple[OrderedDictType[str, torch.Tensor], float]:
    """Perform E local SGD epochs on a single federated client."""
    local_model, _ = _build_federated_model(model_family, input_dim, cfg)
    local_model.load_state_dict(copy.deepcopy(global_state))
    local_model.train()

    optimizer = torch.optim.SGD(
        local_model.parameters(), lr=lr, weight_decay=cfg.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss()

    tx = torch.from_numpy(X_client).float()
    ty = torch.from_numpy(y_client).float()
    n = len(tx)
    gen = torch.Generator().manual_seed(local_seed)

    loss_sum = 0.0
    total_steps_samples = 0
    for _ in range(cfg.local_epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = local_model(tx[idx])
            loss = criterion(logits, ty[idx])
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(idx)
            total_steps_samples += len(idx)

    mean_local_loss = loss_sum / max(1, total_steps_samples)
    return copy.deepcopy(local_model.state_dict()), float(mean_local_loss)


def run_federated_experiment(
    prepared: PreparedDataset,
    partition: PartitionResult,
    model_family: str,
    cfg: ExperimentConfig,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Run full FedAvg training, validation monitoring, communication accounting, and evaluation."""
    t0 = time.perf_counter()
    dataset = prepared.dataset_name
    seed = prepared.seed
    regime = partition.regime
    k = partition.num_clients
    model_name = f"fedavg_{model_family}"
    run_id = f"{dataset}__{model_name}__{regime}__k{k}__seed{seed}"

    set_torch_seed(seed)
    global_model, lr = _build_federated_model(model_family, prepared.X_train.shape[1], cfg)
    param_count = count_parameters(global_model)
    payload_bytes = param_count * 4  # uncompressed float32 parameters

    client_ids = list(partition.client_train_indices.keys())
    client_counts = [int(len(partition.client_train_indices[cid])) for cid in client_ids]
    assert sum(client_counts) == len(prepared.y_train)

    best_val_loss = float("inf")
    best_round = 1
    best_global_state = copy.deepcopy(global_model.state_dict())
    best_client_states: Dict[str, OrderedDictType[str, torch.Tensor]] = {}
    no_improve = 0

    round_rows: List[Dict[str, Any]] = []

    for r in range(1, cfg.max_rounds + 1):
        current_global = copy.deepcopy(global_model.state_dict())
        round_client_states: List[OrderedDictType[str, torch.Tensor]] = []
        round_client_losses: List[float] = []

        for c_idx, cid in enumerate(client_ids):
            idx = partition.client_train_indices[cid]
            local_state, local_loss = _train_local_client(
                global_state=current_global,
                model_family=model_family,
                input_dim=prepared.X_train.shape[1],
                X_client=prepared.X_train[idx],
                y_client=prepared.y_train[idx],
                lr=lr,
                cfg=cfg,
                local_seed=seed * 10000 + r * 100 + c_idx,
            )
            round_client_states.append(local_state)
            round_client_losses.append(local_loss)

        # Sample-size weighted FedAvg aggregation
        new_global = fedavg_aggregate(round_client_states, client_counts)
        global_model.load_state_dict(new_global)

        weighted_train_loss = float(
            sum(n_c * l_c for n_c, l_c in zip(client_counts, round_client_losses))
            / sum(client_counts)
        )
        val_loss, val_auc, p_val_r = eval_torch_loss_and_auc(
            global_model, prepared.X_val, prepared.y_val
        )
        val_metrics_r = compute_all_metrics(
            prepared.y_val, p_val_r, val_threshold=None, ece_bins=cfg.ece_num_bins
        )

        round_rows.append(
            {
                "run_id": run_id,
                "dataset": dataset,
                "seed": seed,
                "model_family": model_family,
                "model_name": model_name,
                "regime": regime,
                "partition_type": partition.partition_type,
                "num_clients": k,
                "round": r,
                "train_loss_weighted": weighted_train_loss,
                "val_loss": val_loss,
                "val_roc_auc": val_auc,
                "val_pr_auc": val_metrics_r["pr_auc"],
                "val_f1_05": val_metrics_r["f1"],
                "val_recall_05": val_metrics_r["recall"],
                "cumulative_bytes": int(2 * r * k * payload_bytes),
            }
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_round = r
            best_global_state = copy.deepcopy(new_global)
            best_client_states = {
                cid: copy.deepcopy(st) for cid, st in zip(client_ids, round_client_states)
            }
            no_improve = 0
        else:
            no_improve += 1

        if r >= cfg.fl_min_rounds and no_improve >= cfg.fl_patience:
            break

    rounds_executed = len(round_rows)
    global_model.load_state_dict(best_global_state)

    p_val = predict_torch_probs(global_model, prepared.X_val)
    p_test = predict_torch_probs(global_model, prepared.X_test)

    val_opt_t = select_optimal_threshold(
        prepared.y_val,
        p_val,
        start=cfg.threshold_grid_start,
        end=cfg.threshold_grid_end,
        step=cfg.threshold_grid_step,
    )
    val_metrics = compute_all_metrics(
        prepared.y_val, p_val, val_threshold=val_opt_t, ece_bins=cfg.ece_num_bins
    )
    test_metrics = compute_all_metrics(
        prepared.y_test, p_test, val_threshold=val_opt_t, ece_bins=cfg.ece_num_bins
    )

    wall_s = float(time.perf_counter() - t0)

    # Client-level evaluations (post-training only)
    client_metric_rows: List[Dict[str, Any]] = []
    local_model, _ = _build_federated_model(model_family, prepared.X_train.shape[1], cfg)

    for cid in client_ids:
        c_test_idx = partition.client_test_indices[cid]
        c_train_idx = partition.client_train_indices[cid]
        # 1) Global model evaluated on client's local test slice
        if len(c_test_idx) > 0:
            c_m = compute_all_metrics(
                prepared.y_test[c_test_idx],
                p_test[c_test_idx],
                val_threshold=val_opt_t,
                ece_bins=cfg.ece_num_bins,
            )
            client_metric_rows.append(
                {
                    "run_id": run_id,
                    "dataset": dataset,
                    "seed": seed,
                    "model_name": model_name,
                    "regime": regime,
                    "partition_type": partition.partition_type,
                    "num_clients": k,
                    "client_id": cid,
                    "eval_scope": "global_model_on_client_test",
                    "train_samples": int(len(c_train_idx)),
                    "train_default_rate": float(np.mean(prepared.y_train[c_train_idx])),
                    "eval_samples": int(len(c_test_idx)),
                    "eval_default_rate": float(np.mean(prepared.y_test[c_test_idx])),
                    "roc_auc": c_m["roc_auc"],
                    "pr_auc": c_m["pr_auc"],
                    "brier_score": c_m["brier_score"],
                    "accuracy": c_m["accuracy"],
                    "precision": c_m["precision"],
                    "recall": c_m["recall"],
                    "f1": c_m["f1"],
                    "balanced_accuracy": c_m["balanced_accuracy"],
                    "specificity": c_m["specificity"],
                }
            )

        # 2) Client's local model (at best round) evaluated on global test set
        if cid in best_client_states:
            local_model.load_state_dict(best_client_states[cid])
            p_loc_test = predict_torch_probs(local_model, prepared.X_test)
            l_m = compute_all_metrics(
                prepared.y_test,
                p_loc_test,
                val_threshold=val_opt_t,
                ece_bins=cfg.ece_num_bins,
            )
            client_metric_rows.append(
                {
                    "run_id": run_id,
                    "dataset": dataset,
                    "seed": seed,
                    "model_name": model_name,
                    "regime": regime,
                    "partition_type": partition.partition_type,
                    "num_clients": k,
                    "client_id": cid,
                    "eval_scope": "local_model_on_global_test",
                    "train_samples": int(len(c_train_idx)),
                    "train_default_rate": float(np.mean(prepared.y_train[c_train_idx])),
                    "eval_samples": int(len(prepared.y_test)),
                    "eval_default_rate": float(np.mean(prepared.y_test)),
                    "roc_auc": l_m["roc_auc"],
                    "pr_auc": l_m["pr_auc"],
                    "brier_score": l_m["brier_score"],
                    "accuracy": l_m["accuracy"],
                    "precision": l_m["precision"],
                    "recall": l_m["recall"],
                    "f1": l_m["f1"],
                    "balanced_accuracy": l_m["balanced_accuracy"],
                    "specificity": l_m["specificity"],
                }
            )

    downlink_bytes = int(rounds_executed * k * payload_bytes)
    uplink_bytes = int(rounds_executed * k * payload_bytes)
    total_bytes_executed = int(downlink_bytes + uplink_bytes)
    total_bytes_to_best = int(2 * best_round * k * payload_bytes)

    comm_record: Dict[str, Any] = {
        "run_id": run_id,
        "dataset": dataset,
        "seed": seed,
        "model_family": model_family,
        "model_name": model_name,
        "regime": regime,
        "partition_type": partition.partition_type,
        "num_clients": k,
        "param_count": param_count,
        "payload_bytes_float32": payload_bytes,
        "rounds_executed": rounds_executed,
        "rounds_to_best": best_round,
        "downlink_bytes": downlink_bytes,
        "uplink_bytes": uplink_bytes,
        "total_bytes_executed": total_bytes_executed,
        "total_bytes_to_best": total_bytes_to_best,
        "total_mb_executed": float(total_bytes_executed / (1024.0 * 1024.0)),
        "total_mb_to_best": float(total_bytes_to_best / (1024.0 * 1024.0)),
        "wall_clock_seconds": wall_s,
        "measurement_type": "theoretical_uncompressed_float32_payload",
    }

    if save_artifacts:
        CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            global_model.state_dict(),
            CHECKPOINTS_DIR / f"{dataset}_{model_name}_{regime}_seed{seed}.pt",
        )
        np.savez_compressed(
            PREDICTIONS_DIR / f"{dataset}_{model_name}_{regime}_seed{seed}.npz",
            y_test=prepared.y_test,
            p_test=p_test,
            y_val=prepared.y_val,
            p_val=p_val,
        )

    result_record: Dict[str, Any] = {
        "run_id": run_id,
        "dataset": dataset,
        "seed": seed,
        "paradigm": "federated",
        "model_family": model_family,
        "model_name": model_name,
        "regime": regime,
        "partition_type": partition.partition_type,
        "num_clients": k,
        "alpha": partition.alpha if partition.alpha is not None else np.nan,
        "param_count": param_count,
        "epochs_or_rounds_executed": rounds_executed,
        "best_epoch_or_round": best_round,
        "wall_clock_seconds": wall_s,
        "val_roc_auc": val_metrics["roc_auc"],
        "val_pr_auc": val_metrics["pr_auc"],
        "val_loss_brier": val_metrics["brier_score"],
        "hyperparameters_json": str(
            {
                "lr": lr,
                "weight_decay": cfg.weight_decay,
                "batch_size": cfg.batch_size,
                "local_epochs": cfg.local_epochs,
                "max_rounds": cfg.max_rounds,
                "best_round": best_round,
            }
        ),
    }
    result_record.update(test_metrics)

    return {
        "result": result_record,
        "rounds": round_rows,
        "client_metrics": client_metric_rows,
        "communication": comm_record,
    }
