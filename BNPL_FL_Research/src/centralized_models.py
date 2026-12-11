"""Stage 6: Centralized Machine Learning models (LR-sklearn, LR-PyTorch, RF, XGBoost, MLP)."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from .config import CHECKPOINTS_DIR, PREDICTIONS_DIR, ExperimentConfig
from .evaluation import compute_all_metrics, select_optimal_threshold
from .preprocessing import PreparedDataset


class LinearClassifier(nn.Module):
    """Single-layer PyTorch logistic regression model."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class TabularMLP(nn.Module):
    """Tabular Multilayer Perceptron with LayerNorm (safe for federated averaging)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] | None = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims if hidden_dims is not None else [64, 32]
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.LayerNorm(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch model."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def set_torch_seed(seed: int) -> None:
    """Set deterministic PyTorch and NumPy seeds."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_torch_probs(model: nn.Module, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Compute sigmoid probabilities from a PyTorch binary classifier."""
    model.eval()
    probs_list: List[np.ndarray] = []
    with torch.no_grad():
        tx = torch.from_numpy(X).float()
        for start in range(0, len(tx), batch_size):
            logits = model(tx[start : start + batch_size])
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_list.append(probs)
    return np.concatenate(probs_list, axis=0)


def eval_torch_loss_and_auc(
    model: nn.Module, X: np.ndarray, y: np.ndarray
) -> Tuple[float, float, np.ndarray]:
    """Evaluate BCEWithLogitsLoss and ROC-AUC on an array split."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        tx = torch.from_numpy(X).float()
        ty = torch.from_numpy(y).float()
        logits = model(tx)
        loss = float(criterion(logits, ty).item())
        probs = torch.sigmoid(logits).cpu().numpy()
    auc = float(roc_auc_score(y, probs)) if len(np.unique(y)) == 2 else float("nan")
    return loss, auc, probs


def _train_torch_centralized(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    lr: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    min_epochs: int,
    seed: int,
) -> Tuple[nn.Module, int, int, List[Dict[str, float]]]:
    """Train a centralized PyTorch model with SGD and validation early stopping."""
    set_torch_seed(seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    tx = torch.from_numpy(X_train).float()
    ty = torch.from_numpy(y_train).float()
    n = len(tx)
    gen = torch.Generator().manual_seed(seed)

    best_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        epoch_loss_sum = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(tx[idx])
            loss = criterion(logits, ty[idx])
            loss.backward()
            optimizer.step()
            epoch_loss_sum += float(loss.item()) * len(idx)

        train_loss = epoch_loss_sum / n
        val_loss, val_auc, _ = eval_torch_loss_and_auc(model, X_val, y_val)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_roc_auc": val_auc,
            }
        )

        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if epoch >= min_epochs and no_improve >= patience:
            break

    model.load_state_dict(best_state)
    return model, len(history), best_epoch, history


def run_centralized_model(
    prepared: PreparedDataset,
    model_name: str,
    cfg: ExperimentConfig,
    save_artifacts: bool = True,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Train, tune on validation set only, and evaluate a single centralized model."""
    t0 = time.perf_counter()
    dataset = prepared.dataset_name
    seed = prepared.seed
    X_tr, y_tr = prepared.X_train, prepared.y_train
    X_va, y_va = prepared.X_val, prepared.y_val
    X_te, y_te = prepared.X_test, prepared.y_test

    best_hparams: Dict[str, Any] = {}
    epochs_executed = 0
    best_epoch = 0
    param_count = 0
    ckpt_path = CHECKPOINTS_DIR / f"{dataset}_{model_name}_seed{seed}"

    if model_name == "centralized_lr_sklearn":
        best_auc = -1.0
        best_model = None
        for c_val in cfg.lr_sklearn_c_grid:
            clf = LogisticRegression(
                C=c_val, max_iter=1000, solver="lbfgs", random_state=seed
            )
            clf.fit(X_tr, y_tr)
            p_va = clf.predict_proba(X_va)[:, 1]
            auc = float(roc_auc_score(y_va, p_va))
            if auc > best_auc:
                best_auc = auc
                best_model = clf
                best_hparams = {"C": c_val, "solver": "lbfgs", "max_iter": 1000}
        assert best_model is not None
        p_val = best_model.predict_proba(X_va)[:, 1]
        p_test = best_model.predict_proba(X_te)[:, 1]
        param_count = int(best_model.coef_.size + best_model.intercept_.size)
        if save_artifacts:
            CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(best_model, str(ckpt_path) + ".joblib")

    elif model_name == "centralized_lr_pytorch":
        set_torch_seed(seed)
        model = LinearClassifier(X_tr.shape[1])
        param_count = count_parameters(model)
        model, epochs_executed, best_epoch, _ = _train_torch_centralized(
            model=model,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            lr=cfg.lr_logistic,
            weight_decay=cfg.weight_decay,
            batch_size=cfg.batch_size,
            max_epochs=cfg.centralized_max_epochs,
            patience=cfg.centralized_patience,
            min_epochs=cfg.centralized_min_epochs,
            seed=seed,
        )
        p_val = predict_torch_probs(model, X_va)
        p_test = predict_torch_probs(model, X_te)
        best_hparams = {
            "lr": cfg.lr_logistic,
            "weight_decay": cfg.weight_decay,
            "batch_size": cfg.batch_size,
            "best_epoch": best_epoch,
        }
        if save_artifacts:
            CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), str(ckpt_path) + ".pt")

    elif model_name == "centralized_rf":
        best_auc = -1.0
        best_model = None
        for n_est in cfg.rf_n_estimators_grid:
            for max_d in cfg.rf_max_depth_grid:
                for min_leaf in cfg.rf_min_samples_leaf_grid:
                    clf = RandomForestClassifier(
                        n_estimators=n_est,
                        max_depth=max_d,
                        min_samples_leaf=min_leaf,
                        random_state=seed,
                        n_jobs=1,
                    )
                    clf.fit(X_tr, y_tr)
                    p_va = clf.predict_proba(X_va)[:, 1]
                    auc = float(roc_auc_score(y_va, p_va))
                    if auc > best_auc:
                        best_auc = auc
                        best_model = clf
                        best_hparams = {
                            "n_estimators": n_est,
                            "max_depth": max_d,
                            "min_samples_leaf": min_leaf,
                        }
        assert best_model is not None
        p_val = best_model.predict_proba(X_va)[:, 1]
        p_test = best_model.predict_proba(X_te)[:, 1]
        if save_artifacts:
            CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(best_model, str(ckpt_path) + ".joblib")

    elif model_name == "centralized_xgb":
        best_auc = -1.0
        best_model = None
        for max_d in cfg.xgb_max_depth_grid:
            for lr_val in cfg.xgb_learning_rate_grid:
                clf = XGBClassifier(
                    n_estimators=cfg.xgb_n_estimators,
                    early_stopping_rounds=cfg.xgb_early_stopping_rounds,
                    max_depth=max_d,
                    learning_rate=lr_val,
                    subsample=cfg.xgb_subsample,
                    colsample_bytree=cfg.xgb_colsample_bytree,
                    tree_method="hist",
                    eval_metric="logloss",
                    random_state=seed,
                    n_jobs=1,
                )
                clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
                p_va = clf.predict_proba(X_va)[:, 1]
                auc = float(roc_auc_score(y_va, p_va))
                if auc > best_auc:
                    best_auc = auc
                    best_model = clf
                    best_hparams = {
                        "max_depth": max_d,
                        "learning_rate": lr_val,
                        "best_iteration": int(getattr(clf, "best_iteration", cfg.xgb_n_estimators)),
                    }
        assert best_model is not None
        p_val = best_model.predict_proba(X_va)[:, 1]
        p_test = best_model.predict_proba(X_te)[:, 1]
        if save_artifacts:
            CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(best_model, str(ckpt_path) + ".joblib")

    elif model_name == "centralized_mlp":
        set_torch_seed(seed)
        model = TabularMLP(
            input_dim=X_tr.shape[1],
            hidden_dims=cfg.mlp_hidden_dims,
            dropout=cfg.mlp_dropout,
        )
        param_count = count_parameters(model)
        model, epochs_executed, best_epoch, _ = _train_torch_centralized(
            model=model,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            lr=cfg.lr_mlp,
            weight_decay=cfg.weight_decay,
            batch_size=cfg.batch_size,
            max_epochs=cfg.centralized_max_epochs,
            patience=cfg.centralized_patience,
            min_epochs=cfg.centralized_min_epochs,
            seed=seed,
        )
        p_val = predict_torch_probs(model, X_va)
        p_test = predict_torch_probs(model, X_te)
        best_hparams = {
            "lr": cfg.lr_mlp,
            "weight_decay": cfg.weight_decay,
            "batch_size": cfg.batch_size,
            "hidden_dims": cfg.mlp_hidden_dims,
            "dropout": cfg.mlp_dropout,
            "best_epoch": best_epoch,
        }
        if save_artifacts:
            CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), str(ckpt_path) + ".pt")

    else:
        raise ValueError(f"Unknown centralized model: {model_name}")

    wall_s = float(time.perf_counter() - t0)
    val_opt_t = select_optimal_threshold(
        y_va,
        p_val,
        start=cfg.threshold_grid_start,
        end=cfg.threshold_grid_end,
        step=cfg.threshold_grid_step,
    )
    val_metrics = compute_all_metrics(y_va, p_val, val_threshold=val_opt_t, ece_bins=cfg.ece_num_bins)
    test_metrics = compute_all_metrics(y_te, p_test, val_threshold=val_opt_t, ece_bins=cfg.ece_num_bins)

    if save_artifacts:
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            PREDICTIONS_DIR / f"{dataset}_{model_name}_seed{seed}.npz",
            y_test=y_te,
            p_test=p_test,
            y_val=y_va,
            p_val=p_val,
        )

    record: Dict[str, Any] = {
        "run_id": f"{dataset}__{model_name}__centralized__k1__seed{seed}",
        "dataset": dataset,
        "seed": seed,
        "paradigm": "centralized",
        "model_family": model_name.replace("centralized_", ""),
        "model_name": model_name,
        "regime": "centralized",
        "partition_type": "centralized",
        "num_clients": 1,
        "alpha": np.nan,
        "param_count": param_count,
        "epochs_or_rounds_executed": epochs_executed,
        "best_epoch_or_round": best_epoch,
        "wall_clock_seconds": wall_s,
        "val_roc_auc": val_metrics["roc_auc"],
        "val_pr_auc": val_metrics["pr_auc"],
        "val_loss_brier": val_metrics["brier_score"],
        "hyperparameters_json": str(best_hparams),
    }
    record.update(test_metrics)
    return record, p_test
