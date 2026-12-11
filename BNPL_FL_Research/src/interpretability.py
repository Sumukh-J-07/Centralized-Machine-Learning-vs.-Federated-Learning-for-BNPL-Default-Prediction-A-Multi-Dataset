"""Model interpretability: SHAP (XGBoost), permutation importance (RF/XGB/MLP), and FL weight drift."""

from __future__ import annotations

from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.metrics import roc_auc_score

from .centralized_models import LinearClassifier, TabularMLP, predict_torch_probs
from .config import CHECKPOINTS_DIR, INTERP_DIR, ExperimentConfig
from .preprocessing import PreparedDataset, prepare_dataset_for_seed


def _permutation_importance_auc(
    predict_fn,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute ROC-AUC drop under feature permutation on held-out test data."""
    rng = np.random.default_rng(seed)
    base_probs = predict_fn(X_test)
    base_auc = float(roc_auc_score(y_test, base_probs))
    rows = []
    X_work = X_test.copy()
    for j, fname in enumerate(feature_names):
        orig_col = X_work[:, j].copy()
        drops = []
        for _ in range(n_repeats):
            X_work[:, j] = rng.permutation(orig_col)
            auc_perm = float(roc_auc_score(y_test, predict_fn(X_work)))
            drops.append(base_auc - auc_perm)
        X_work[:, j] = orig_col
        rows.append(
            {
                "feature": fname,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops, ddof=1)),
            }
        )
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def run_interpretability(
    seed: int = 42,
    cfg: ExperimentConfig | None = None,
) -> Dict[str, Any]:
    """Compute SHAP values (XGBoost), permutation importances, and LR/FedAvg coefficient alignment."""
    cfg = cfg or ExperimentConfig()
    INTERP_DIR.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    weight_alignment_rows: List[Dict[str, Any]] = []

    for dataset in ["bnpl", "uci"]:
        prepared: PreparedDataset = prepare_dataset_for_seed(
            dataset_name=dataset,
            seed=seed,
            train_ratio=cfg.train_ratio,
            val_ratio=cfg.val_ratio,
            test_ratio=cfg.test_ratio,
        )
        fnames = prepared.feature_names
        X_te = prepared.X_test
        y_te = prepared.y_test

        # 1. XGBoost TreeExplainer SHAP
        xgb_path = CHECKPOINTS_DIR / f"{dataset}_centralized_xgb_seed{seed}.joblib"
        xgb_model = joblib.load(xgb_path)
        explainer = shap.TreeExplainer(xgb_model)
        # Subsample UCI test set to 2,000 rows deterministically if large, or full BNPL (1,552)
        if len(X_te) > 2000:
            rng = np.random.default_rng(seed)
            sub_idx = np.sort(rng.choice(len(X_te), size=2000, replace=False))
            X_shap = X_te[sub_idx]
        else:
            X_shap = X_te
        shap_vals = explainer.shap_values(X_shap)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[-1]
        shap_df = pd.DataFrame(
            {
                "dataset": dataset,
                "feature": fnames,
                "mean_abs_shap": np.mean(np.abs(shap_vals), axis=0),
                "mean_signed_shap": np.mean(shap_vals, axis=0),
            }
        ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        shap_df.to_csv(INTERP_DIR / f"{dataset}_xgb_shap_summary.csv", index=False)
        np.savez_compressed(
            INTERP_DIR / f"{dataset}_xgb_shap_values.npz",
            shap_values=shap_vals,
            X_shap=X_shap,
            feature_names=np.array(fnames),
        )

        # 2. Permutation importance for XGB, RF, MLP
        rf_model = joblib.load(CHECKPOINTS_DIR / f"{dataset}_centralized_rf_seed{seed}.joblib")
        mlp_model = TabularMLP(
            input_dim=X_te.shape[1],
            hidden_dims=cfg.mlp_hidden_dims,
            dropout=cfg.mlp_dropout,
        )
        mlp_model.load_state_dict(
            torch.load(
                CHECKPOINTS_DIR / f"{dataset}_centralized_mlp_seed{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )

        pi_xgb = _permutation_importance_auc(
            lambda X: xgb_model.predict_proba(X)[:, 1], X_te, y_te, fnames, seed=seed
        )
        pi_xgb["model"] = "centralized_xgb"
        pi_rf = _permutation_importance_auc(
            lambda X: rf_model.predict_proba(X)[:, 1], X_te, y_te, fnames, seed=seed
        )
        pi_rf["model"] = "centralized_rf"
        pi_mlp = _permutation_importance_auc(
            lambda X: predict_torch_probs(mlp_model, X), X_te, y_te, fnames, seed=seed
        )
        pi_mlp["model"] = "centralized_mlp"
        pi_all = pd.concat([pi_xgb, pi_rf, pi_mlp], ignore_index=True)
        pi_all["dataset"] = dataset
        pi_all.to_csv(INTERP_DIR / f"{dataset}_permutation_importance.csv", index=False)

        # 3. Logistic Regression vs FedAvg-LR coefficient alignment across ALL 10 seeds
        regimes_to_check = ["iid_k5", "non_iid_a0.3_k5"] + (
            ["geo_k6"] if dataset == "bnpl" else []
        )
        coef_records: List[Dict[str, Any]] = []
        for s in cfg.seeds:
            sk_lr = joblib.load(
                CHECKPOINTS_DIR / f"{dataset}_centralized_lr_sklearn_seed{s}.joblib"
            )
            w_sk = sk_lr.coef_.ravel().astype(np.float64)

            pt_lr = LinearClassifier(X_te.shape[1])
            pt_lr.load_state_dict(
                torch.load(
                    CHECKPOINTS_DIR / f"{dataset}_centralized_lr_pytorch_seed{s}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            w_pt = pt_lr.linear.weight.detach().cpu().numpy().ravel().astype(np.float64)

            for fname, v_sk, v_pt in zip(fnames, w_sk, w_pt):
                coef_records.append(
                    {
                        "dataset": dataset,
                        "seed": s,
                        "model": "centralized_lr_sklearn",
                        "feature": fname,
                        "weight": float(v_sk),
                    }
                )
                coef_records.append(
                    {
                        "dataset": dataset,
                        "seed": s,
                        "model": "centralized_lr_pytorch",
                        "feature": fname,
                        "weight": float(v_pt),
                    }
                )

            for reg in regimes_to_check:
                fed_lr = LinearClassifier(X_te.shape[1])
                fed_lr.load_state_dict(
                    torch.load(
                        CHECKPOINTS_DIR / f"{dataset}_fedavg_lr_{reg}_seed{s}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                w_fed = fed_lr.linear.weight.detach().cpu().numpy().ravel().astype(np.float64)
                cos_sim = float(
                    np.dot(w_pt, w_fed)
                    / (np.linalg.norm(w_pt) * np.linalg.norm(w_fed) + 1e-12)
                )
                l2_diff = float(np.linalg.norm(w_pt - w_fed))
                weight_alignment_rows.append(
                    {
                        "dataset": dataset,
                        "seed": s,
                        "regime": reg,
                        "cosine_sim_vs_centralized_pt": cos_sim,
                        "l2_dist_vs_centralized_pt": l2_diff,
                    }
                )
                for fname, v_fed in zip(fnames, w_fed):
                    coef_records.append(
                        {
                            "dataset": dataset,
                            "seed": s,
                            "model": f"fedavg_lr_{reg}",
                            "feature": fname,
                            "weight": float(v_fed),
                        }
                    )

        pd.DataFrame(coef_records).to_csv(
            INTERP_DIR / f"{dataset}_lr_coefficients.csv", index=False
        )
        summary[dataset] = {
            "top_5_shap": shap_df.head(5)[["feature", "mean_abs_shap"]].to_dict(orient="records"),
            "top_5_xgb_perm": pi_xgb.head(5)[["feature", "importance_mean"]].to_dict(orient="records"),
        }

    align_df = pd.DataFrame(weight_alignment_rows)
    align_df.to_csv(INTERP_DIR / "lr_weight_alignment.csv", index=False)
    return summary
