"""Supplementary post-experiment validation matrices: Tier 1 (80 runs) & Tier 2 (40 runs).

Strictly preserves all original 360-run results by writing exclusively to
BNPL_FL_Research/experiments/supplementary/.
"""

from __future__ import annotations

import argparse
import copy
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, OrderedDict as OrderedDictType, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression

from .centralized_models import (
    count_parameters,
    eval_torch_loss_and_auc,
    set_torch_seed,
)
from .client_partitioning import (
    PartitionResult,
    build_client_test_slices,
    create_partition,
)
from .config import EXPERIMENTS_DIR, RESULTS_DIR, ExperimentConfig
from .evaluation import compute_all_metrics, select_optimal_threshold
from .federated_models import (
    _build_federated_model,
    _train_local_client,
    fedavg_aggregate,
)
from .preprocessing import PreparedDataset, prepare_dataset_for_seed

SUPP_DIR = EXPERIMENTS_DIR / "supplementary"
SUPP_SPLITS_DIR = SUPP_DIR / "splits"
SUPP_CKPTS_DIR = SUPP_DIR / "checkpoints"
SUPP_PREDS_DIR = SUPP_DIR / "predictions"


def _ensure_supp_dirs() -> None:
    for d in [SUPP_DIR, SUPP_SPLITS_DIR, SUPP_CKPTS_DIR, SUPP_PREDS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def _jsd_tv(p: np.ndarray, q: np.ndarray) -> Tuple[float, float]:
    js_dist = float(jensenshannon(np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64), base=2.0))
    return js_dist ** 2, 0.5 * float(np.sum(np.abs(p - q)))


def _gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    return float((2.0 * np.sum(np.arange(1, n + 1) * x) / (n * np.sum(x))) - (n + 1.0) / n)


def _bounded_integer_allocation(
    targets: np.ndarray, lowers: np.ndarray, uppers: np.ndarray, total: int
) -> np.ndarray:
    """Project fractional targets onto bounded integer counts summing to total."""
    counts = np.clip(np.round(targets).astype(int), lowers, uppers)
    diff = int(total - counts.sum())
    while diff != 0:
        if diff > 0:
            room = uppers - counts
            elig = np.where(room > 0)[0]
            # Add to client with largest positive residual (target - counts)
            best = elig[int(np.argmax(targets[elig] - counts[elig]))]
            counts[best] += 1
            diff -= 1
        else:
            room = counts - lowers
            elig = np.where(room > 0)[0]
            best = elig[int(np.argmax(counts[elig] - targets[elig]))]
            counts[best] -= 1
            diff += 1
    assert int(counts.sum()) == int(total)
    assert np.all(counts >= lowers) and np.all(counts <= uppers)
    return counts


def partition_label_skew_only(
    y_train: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    dataset_name: str,
    min_per_class: int = 5,
    min_mean_jsd: float = 0.06,
) -> Dict[str, np.ndarray]:
    """Equal client sizes (within 1 sample) with strong Dirichlet-like label skew."""
    n_tot = len(y_train)
    idx_0 = np.where(y_train == 0)[0]
    idx_1 = np.where(y_train == 1)[0]
    n1_tot = len(idx_1)
    global_p1 = n1_tot / n_tot
    global_dist = np.array([1.0 - global_p1, global_p1], dtype=np.float64)

    base = n_tot // num_clients
    rem = n_tot % num_clients
    n_k = np.array([base + (1 if k < rem else 0) for k in range(num_clients)], dtype=int)
    lowers = np.full(num_clients, min_per_class, dtype=int)
    uppers = n_k - min_per_class

    rng = np.random.default_rng(seed + 55555 + (0 if dataset_name == "bnpl" else 1000))
    chosen_c1 = None
    for _ in range(2000):
        w = rng.dirichlet(np.repeat(alpha, num_clients))
        c1 = _bounded_integer_allocation(w * n1_tot, lowers, uppers, n1_tot)
        rates = c1 / n_k
        jsds = [_jsd_tv(np.array([1.0 - r, r]), global_dist)[0] for r in rates]
        if float(np.mean(jsds)) >= min_mean_jsd:
            chosen_c1 = c1
            break

    if chosen_c1 is None:
        raise RuntimeError(f"Could not find label_skew_only partition with mean_jsd>={min_mean_jsd}")

    perm0 = rng.permutation(idx_0)
    perm1 = rng.permutation(idx_1)
    c0 = n_k - chosen_c1
    cuts0 = np.cumsum(c0)[:-1]
    cuts1 = np.cumsum(chosen_c1)[:-1]
    s0 = np.split(perm0, cuts0)
    s1 = np.split(perm1, cuts1)
    return {
        f"client_{k}": np.sort(np.concatenate([s0[k], s1[k]]))
        for k in range(num_clients)
    }


def partition_quantity_skew_only(
    y_train: np.ndarray,
    joint_partition: PartitionResult,
    seed: int,
    dataset_name: str,
) -> Dict[str, np.ndarray]:
    """Exact paired client sizes from joint non_iid_a0.3_k5 with uniform class proportions."""
    client_names = list(joint_partition.client_train_indices.keys())
    n_k = np.array([len(joint_partition.client_train_indices[c]) for c in client_names], dtype=int)
    n_tot = int(n_k.sum())
    idx_0 = np.where(y_train == 0)[0]
    idx_1 = np.where(y_train == 1)[0]
    n1_tot = len(idx_1)

    target_c1 = n_k * (n1_tot / n_tot)
    lowers = np.ones(len(n_k), dtype=int)
    uppers = n_k - 1
    c1 = _bounded_integer_allocation(target_c1, lowers, uppers, n1_tot)
    c0 = n_k - c1

    rng = np.random.default_rng(seed + 77777 + (0 if dataset_name == "bnpl" else 1000))
    perm0 = rng.permutation(idx_0)
    perm1 = rng.permutation(idx_1)
    cuts0 = np.cumsum(c0)[:-1]
    cuts1 = np.cumsum(c1)[:-1]
    s0 = np.split(perm0, cuts0)
    s1 = np.split(perm1, cuts1)
    return {
        cname: np.sort(np.concatenate([s0[k], s1[k]]))
        for k, cname in enumerate(client_names)
    }


def build_tier1_partition(
    dataset_name: str,
    control_regime: str,
    prepared: PreparedDataset,
    cfg: ExperimentConfig,
) -> PartitionResult:
    """Construct verified Tier 1 control partition (label_skew_only_k5 or quantity_skew_only_k5)."""
    joint_part = create_partition(
        dataset_name=dataset_name,
        regime="non_iid_a0.3_k5",
        y_train=prepared.y_train,
        y_test=prepared.y_test,
        seed=prepared.seed,
        train_df=prepared.train_df,
        test_df=prepared.test_df,
        dirichlet_alpha=cfg.dirichlet_alpha,
        min_samples_per_client=cfg.min_samples_per_client,
        min_per_class=cfg.min_per_class,
    )

    if control_regime == "label_skew_only_k5":
        client_train = partition_label_skew_only(
            y_train=prepared.y_train,
            num_clients=5,
            alpha=cfg.dirichlet_alpha,
            seed=prepared.seed,
            dataset_name=dataset_name,
            min_per_class=cfg.min_per_class,
        )
        ptype = "label_skew_only"
    elif control_regime == "quantity_skew_only_k5":
        client_train = partition_quantity_skew_only(
            y_train=prepared.y_train,
            joint_partition=joint_part,
            seed=prepared.seed,
            dataset_name=dataset_name,
        )
        ptype = "quantity_skew_only"
    else:
        raise ValueError(f"Unknown Tier 1 control_regime: {control_regime}")

    client_test = build_client_test_slices(
        y_test=prepared.y_test,
        client_train_indices=client_train,
        y_train=prepared.y_train,
        seed=prepared.seed,
        test_df=prepared.test_df,
        is_geographic=False,
    )

    # Disjointness & exhaustiveness checks
    all_tr = np.concatenate(list(client_train.values()))
    assert len(all_tr) == len(prepared.y_train) and len(np.unique(all_tr)) == len(prepared.y_train)

    global_p1 = float(np.mean(prepared.y_train))
    global_dist = np.array([1.0 - global_p1, global_p1], dtype=np.float64)
    summary_rows = []
    jsds, tvs, rates = [], [], []
    for cid, idx in client_train.items():
        yc = prepared.y_train[idx]
        n_k = int(len(yc))
        n_pos = int(np.sum(yc == 1))
        n_neg = n_k - n_pos
        rate = float(n_pos / n_k)
        jsd, tv = _jsd_tv(np.array([1.0 - rate, rate]), global_dist)
        jsds.append(jsd)
        tvs.append(tv)
        rates.append(rate)
        summary_rows.append(
            {
                "dataset": dataset_name,
                "seed": prepared.seed,
                "regime": control_regime,
                "partition_type": ptype,
                "num_clients": 5,
                "alpha": cfg.dirichlet_alpha,
                "client_id": cid,
                "train_samples": n_k,
                "train_share": float(n_k / len(prepared.y_train)),
                "train_neg": n_neg,
                "train_pos": n_pos,
                "train_default_rate": rate,
                "test_samples": int(len(client_test[cid])),
                "jsd_from_global": jsd,
                "tv_from_global": tv,
            }
        )

    # Save exact client assignments
    _ensure_supp_dirs()
    np.savez_compressed(
        SUPP_SPLITS_DIR / f"{dataset_name}_{control_regime}_seed{prepared.seed}_clients.npz",
        **{cid: idx for cid, idx in client_train.items()},
    )

    return PartitionResult(
        dataset_name=dataset_name,
        seed=prepared.seed,
        regime=control_regime,
        partition_type=ptype,
        num_clients=5,
        alpha=cfg.dirichlet_alpha,
        client_train_indices=client_train,
        client_test_indices=client_test,
        client_summary_rows=summary_rows,
        mean_jsd=float(np.mean(jsds)),
        mean_tv=float(np.mean(tvs)),
        min_default_rate=float(np.min(rates)),
        max_default_rate=float(np.max(rates)),
        std_default_rate=float(np.std(rates, ddof=1)),
    )


def preflight_verify_tier1_partitions(cfg: ExperimentConfig) -> pd.DataFrame:
    """Verify mathematical factor isolation across all 10 seeds before training."""
    _ensure_supp_dirs()
    orig_parts = pd.read_csv(RESULTS_DIR / "client_partitions_summary.csv")
    all_rows: List[Dict[str, Any]] = []

    for ds in ["bnpl", "uci"]:
        for seed in cfg.seeds:
            prep = prepare_dataset_for_seed(ds, seed, cfg.train_ratio, cfg.val_ratio, cfg.test_ratio)
            orig_joint = orig_parts[
                (orig_parts["dataset"] == ds)
                & (orig_parts["regime"] == "non_iid_a0.3_k5")
                & (orig_parts["seed"] == seed)
            ].sort_values("client_id")
            orig_nk = orig_joint["train_samples"].values
            orig_gini = _gini(orig_nk)

            p_lbl = build_tier1_partition(ds, "label_skew_only_k5", prep, cfg)
            lbl_nk = np.array([len(v) for v in p_lbl.client_train_indices.values()])
            assert lbl_nk.max() / lbl_nk.min() <= 1.001, f"Size imbalance in label_skew_only: {lbl_nk}"
            assert p_lbl.mean_jsd >= 0.06, f"Insufficient label skew in label_skew_only: {p_lbl.mean_jsd}"

            p_qty = build_tier1_partition(ds, "quantity_skew_only_k5", prep, cfg)
            qty_nk = np.array([len(p_qty.client_train_indices[c]) for c in orig_joint["client_id"]])
            assert np.array_equal(qty_nk, orig_nk), f"Quantity mismatch vs joint: {qty_nk} vs {orig_nk}"
            assert abs(_gini(qty_nk) - orig_gini) < 1e-12
            assert p_qty.mean_jsd < 1e-4, f"Residual label skew in quantity_skew_only: {p_qty.mean_jsd}"

            all_rows.extend(p_lbl.client_summary_rows)
            all_rows.extend(p_qty.client_summary_rows)

    df_parts = pd.DataFrame(all_rows)
    df_parts.to_csv(SUPP_DIR / "tier1_partitions_summary.csv", index=False)
    return df_parts


def _predict_logits(model: torch.nn.Module, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    logits_list = []
    with torch.no_grad():
        tx = torch.from_numpy(X).float()
        for start in range(0, len(tx), batch_size):
            logits_list.append(model(tx[start : start + batch_size]).cpu().numpy())
    return np.concatenate(logits_list, axis=0)


def _run_fedavg_custom(
    prepared: PreparedDataset,
    partition: PartitionResult,
    model_family: str,
    cfg: ExperimentConfig,
    ckpt_criterion: str,  # "val_loss" or "val_roc_auc"
    apply_platt: bool = False,
) -> Dict[str, Any]:
    """Run FedAvg preserving identical optimizer/schedule, saving strictly to supplementary/."""
    t0 = time.perf_counter()
    dataset = prepared.dataset_name
    seed = prepared.seed
    regime = partition.regime
    k = partition.num_clients
    model_name = f"fedavg_{model_family}"
    tag = f"{regime}_{ckpt_criterion}"
    run_id = f"{dataset}__{model_name}__{tag}__k{k}__seed{seed}"

    set_torch_seed(seed)
    global_model, lr = _build_federated_model(model_family, prepared.X_train.shape[1], cfg)
    param_count = count_parameters(global_model)
    payload_bytes = param_count * 4

    client_ids = list(partition.client_train_indices.keys())
    client_counts = [int(len(partition.client_train_indices[cid])) for cid in client_ids]
    assert sum(client_counts) == len(prepared.y_train)

    best_score = float("inf") if ckpt_criterion == "val_loss" else -float("inf")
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

        new_global = fedavg_aggregate(round_client_states, client_counts)
        global_model.load_state_dict(new_global)

        weighted_train_loss = float(
            sum(n_c * l_c for n_c, l_c in zip(client_counts, round_client_losses))
            / sum(client_counts)
        )
        val_loss, val_auc, p_val_r = eval_torch_loss_and_auc(
            global_model, prepared.X_val, prepared.y_val
        )
        val_m_r = compute_all_metrics(prepared.y_val, p_val_r, val_threshold=None, ece_bins=cfg.ece_num_bins)

        round_rows.append(
            {
                "run_id": run_id,
                "dataset": dataset,
                "seed": seed,
                "model_family": model_family,
                "model_name": model_name,
                "regime": regime,
                "ckpt_criterion": ckpt_criterion,
                "partition_type": partition.partition_type,
                "num_clients": k,
                "round": r,
                "train_loss_weighted": weighted_train_loss,
                "val_loss": val_loss,
                "val_roc_auc": val_auc,
                "val_pr_auc": val_m_r["pr_auc"],
                "val_f1_05": val_m_r["f1"],
                "val_recall_05": val_m_r["recall"],
                "cumulative_bytes": int(2 * r * k * payload_bytes),
            }
        )

        improved = (
            (val_loss < best_score - 1e-6)
            if ckpt_criterion == "val_loss"
            else (val_auc > best_score + 1e-6)
        )
        if improved:
            best_score = val_loss if ckpt_criterion == "val_loss" else val_auc
            best_round = r
            best_global_state = copy.deepcopy(new_global)
            best_client_states = {cid: copy.deepcopy(st) for cid, st in zip(client_ids, round_client_states)}
            no_improve = 0
        else:
            no_improve += 1

        if r >= cfg.fl_min_rounds and no_improve >= cfg.fl_patience:
            break

    rounds_executed = len(round_rows)
    global_model.load_state_dict(best_global_state)

    z_val = _predict_logits(global_model, prepared.X_val)
    z_test = _predict_logits(global_model, prepared.X_test)
    p_val_uncal = 1.0 / (1.0 + np.exp(-np.clip(z_val, -40.0, 40.0)))
    p_test_uncal = 1.0 / (1.0 + np.exp(-np.clip(z_test, -40.0, 40.0)))

    t_uncal = select_optimal_threshold(
        prepared.y_val, p_val_uncal, cfg.threshold_grid_start, cfg.threshold_grid_end, cfg.threshold_grid_step
    )
    val_m_uncal = compute_all_metrics(prepared.y_val, p_val_uncal, val_threshold=t_uncal, ece_bins=cfg.ece_num_bins)
    test_m_uncal = compute_all_metrics(prepared.y_test, p_test_uncal, val_threshold=t_uncal, ece_bins=cfg.ece_num_bins)

    wall_s = float(time.perf_counter() - t0)
    downlink_bytes = int(rounds_executed * k * payload_bytes)
    total_bytes_executed = int(2 * downlink_bytes)
    total_bytes_to_best = int(2 * best_round * k * payload_bytes)

    _ensure_supp_dirs()
    torch.save(global_model.state_dict(), SUPP_CKPTS_DIR / f"{dataset}_{model_name}_{tag}_seed{seed}.pt")
    np.savez_compressed(
        SUPP_PREDS_DIR / f"{dataset}_{model_name}_{tag}_seed{seed}.npz",
        y_test=prepared.y_test,
        z_test=z_test,
        p_test_uncal=p_test_uncal,
        y_val=prepared.y_val,
        z_val=z_val,
        p_val_uncal=p_val_uncal,
    )

    comm_rec = {
        "run_id": run_id,
        "dataset": dataset,
        "seed": seed,
        "model_family": model_family,
        "model_name": model_name,
        "regime": regime,
        "ckpt_criterion": ckpt_criterion,
        "partition_type": partition.partition_type,
        "num_clients": k,
        "param_count": param_count,
        "payload_bytes_float32": payload_bytes,
        "rounds_executed": rounds_executed,
        "rounds_to_best": best_round,
        "downlink_bytes": downlink_bytes,
        "uplink_bytes": downlink_bytes,
        "total_bytes_executed": total_bytes_executed,
        "total_bytes_to_best": total_bytes_to_best,
        "total_mib_executed": float(total_bytes_executed / (1024.0 * 1024.0)),
        "total_mib_to_best": float(total_bytes_to_best / (1024.0 * 1024.0)),
        "wall_clock_seconds": wall_s,
        "measurement_type": "theoretical_uncompressed_float32_payload",
    }

    base_rec: Dict[str, Any] = {
        "run_id": run_id,
        "dataset": dataset,
        "seed": seed,
        "paradigm": "federated_supplementary",
        "model_family": model_family,
        "model_name": model_name,
        "regime": regime,
        "ckpt_criterion": ckpt_criterion,
        "calibration": "uncalibrated",
        "partition_type": partition.partition_type,
        "num_clients": k,
        "alpha": partition.alpha if partition.alpha is not None else np.nan,
        "param_count": param_count,
        "epochs_or_rounds_executed": rounds_executed,
        "best_epoch_or_round": best_round,
        "wall_clock_seconds": wall_s,
        "val_roc_auc": val_m_uncal["roc_auc"],
        "val_pr_auc": val_m_uncal["pr_auc"],
        "val_loss_brier": val_m_uncal["brier_score"],
        **test_m_uncal,
    }

    platt_rec: Dict[str, Any] | None = None
    if apply_platt:
        # Fit 1D Platt scaling STRICTLY on validation logits (never touching test!)
        platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        platt.fit(z_val.reshape(-1, 1), prepared.y_val)
        p_val_cal = platt.predict_proba(z_val.reshape(-1, 1))[:, 1]
        p_test_cal = platt.predict_proba(z_test.reshape(-1, 1))[:, 1]
        a_coef = float(platt.coef_.ravel()[0])
        b_int = float(platt.intercept_.ravel()[0])
        t_cal = select_optimal_threshold(
            prepared.y_val, p_val_cal, cfg.threshold_grid_start, cfg.threshold_grid_end, cfg.threshold_grid_step
        )
        val_m_cal = compute_all_metrics(prepared.y_val, p_val_cal, val_threshold=t_cal, ece_bins=cfg.ece_num_bins)
        test_m_cal = compute_all_metrics(prepared.y_test, p_test_cal, val_threshold=t_cal, ece_bins=cfg.ece_num_bins)

        if a_coef > 0:
            # Small float64/clipping-tie differences (~1e-6) can occur at extreme logits
            assert abs(test_m_cal["roc_auc"] - test_m_uncal["roc_auc"]) < 1e-4, (
                f"Unexpected ROC-AUC shift under positive Platt slope a={a_coef}: "
                f"{test_m_uncal['roc_auc']} vs {test_m_cal['roc_auc']}"
            )

        np.savez_compressed(
            SUPP_PREDS_DIR / f"{dataset}_{model_name}_{tag}_seed{seed}.npz",
            y_test=prepared.y_test,
            z_test=z_test,
            p_test_uncal=p_test_uncal,
            p_test_platt=p_test_cal,
            y_val=prepared.y_val,
            z_val=z_val,
            p_val_uncal=p_val_uncal,
            p_val_platt=p_val_cal,
        )

        platt_rec = {
            **base_rec,
            "run_id": run_id + "__platt",
            "calibration": "val_platt",
            "platt_coef_a": a_coef,
            "platt_intercept_b": b_int,
            "val_roc_auc": val_m_cal["roc_auc"],
            "val_pr_auc": val_m_cal["pr_auc"],
            "val_loss_brier": val_m_cal["brier_score"],
            **test_m_cal,
        }
        base_rec["platt_coef_a"] = a_coef
        base_rec["platt_intercept_b"] = b_int

    # Client-level post-training eval for Tier 1
    client_rows: List[Dict[str, Any]] = []
    if not apply_platt:
        local_model, _ = _build_federated_model(model_family, prepared.X_train.shape[1], cfg)
        for cid in client_ids:
            c_te = partition.client_test_indices[cid]
            c_tr = partition.client_train_indices[cid]
            if len(c_te) > 0:
                cm_g = compute_all_metrics(prepared.y_test[c_te], p_test_uncal[c_te], val_threshold=t_uncal, ece_bins=cfg.ece_num_bins)
                client_rows.append(
                    {
                        "run_id": run_id,
                        "dataset": dataset,
                        "seed": seed,
                        "model_name": model_name,
                        "regime": regime,
                        "client_id": cid,
                        "eval_scope": "global_model_on_client_test",
                        "train_samples": int(len(c_tr)),
                        "train_default_rate": float(np.mean(prepared.y_train[c_tr])),
                        "eval_samples": int(len(c_te)),
                        "roc_auc": cm_g["roc_auc"],
                        "recall": cm_g["recall"],
                        "f1": cm_g["f1"],
                        "brier_score": cm_g["brier_score"],
                    }
                )
            if cid in best_client_states:
                local_model.load_state_dict(best_client_states[cid])
                p_loc = 1.0 / (1.0 + np.exp(-np.clip(_predict_logits(local_model, prepared.X_test), -40.0, 40.0)))
                cm_l = compute_all_metrics(prepared.y_test, p_loc, val_threshold=t_uncal, ece_bins=cfg.ece_num_bins)
                client_rows.append(
                    {
                        "run_id": run_id,
                        "dataset": dataset,
                        "seed": seed,
                        "model_name": model_name,
                        "regime": regime,
                        "client_id": cid,
                        "eval_scope": "local_model_on_global_test",
                        "train_samples": int(len(c_tr)),
                        "train_default_rate": float(np.mean(prepared.y_train[c_tr])),
                        "eval_samples": int(len(prepared.y_test)),
                        "roc_auc": cm_l["roc_auc"],
                        "recall": cm_l["recall"],
                        "f1": cm_l["f1"],
                        "brier_score": cm_l["brier_score"],
                    }
                )

    return {
        "uncal": base_rec,
        "platt": platt_rec,
        "rounds": round_rows,
        "comm": comm_rec,
        "client_rows": client_rows,
    }


def _worker_seed_bundle(dataset: str, seed: int, cfg: ExperimentConfig) -> Dict[str, Any]:
    torch.set_num_threads(1)
    prep = prepare_dataset_for_seed(dataset, seed, cfg.train_ratio, cfg.val_ratio, cfg.test_ratio)

    t1_results, t1_rounds, t1_comms, t1_clients = [], [], [], []
    for reg in ["label_skew_only_k5", "quantity_skew_only_k5"]:
        part = build_tier1_partition(dataset, reg, prep, cfg)
        for fam in ["lr", "mlp"]:
            out = _run_fedavg_custom(prep, part, fam, cfg, ckpt_criterion="val_loss", apply_platt=False)
            t1_results.append(out["uncal"])
            t1_rounds.extend(out["rounds"])
            t1_comms.append(out["comm"])
            t1_clients.extend(out["client_rows"])

    # Tier 2: exact non_iid_a0.3_k5 partition, val_roc_auc checkpointing + val-only Platt scaling
    part_joint = create_partition(
        dataset_name=dataset,
        regime="non_iid_a0.3_k5",
        y_train=prep.y_train,
        y_test=prep.y_test,
        seed=seed,
        train_df=prep.train_df,
        test_df=prep.test_df,
        dirichlet_alpha=cfg.dirichlet_alpha,
        min_samples_per_client=cfg.min_samples_per_client,
        min_per_class=cfg.min_per_class,
    )
    t2_long, t2_wide, t2_rounds, t2_comms = [], [], [], []
    for fam in ["lr", "mlp"]:
        out = _run_fedavg_custom(prep, part_joint, fam, cfg, ckpt_criterion="val_roc_auc", apply_platt=True)
        u, p = out["uncal"], out["platt"]
        assert p is not None
        t2_long.extend([u, p])
        wide_row = {
            "dataset": dataset,
            "seed": seed,
            "model_name": f"fedavg_{fam}",
            "regime": "non_iid_a0.3_k5",
            "rounds_executed": u["epochs_or_rounds_executed"],
            "best_round": u["best_epoch_or_round"],
            "platt_coef_a": u["platt_coef_a"],
            "platt_intercept_b": u["platt_intercept_b"],
            "roc_auc_uncal": u["roc_auc"],
            "pr_auc_uncal": u["pr_auc"],
            "recall_uncal": u["recall"],
            "precision_uncal": u["precision"],
            "f1_uncal": u["f1"],
            "brier_uncal": u["brier_score"],
            "ece_uncal": u["ece"],
            "roc_auc_platt": p["roc_auc"],
            "pr_auc_platt": p["pr_auc"],
            "recall_platt": p["recall"],
            "precision_platt": p["precision"],
            "f1_platt": p["f1"],
            "brier_platt": p["brier_score"],
            "ece_platt": p["ece"],
            "opt_f1_uncal": u["opt_f1"],
            "opt_f1_platt": p["opt_f1"],
            "wall_clock_seconds": u["wall_clock_seconds"],
        }
        t2_wide.append(wide_row)
        t2_rounds.extend(out["rounds"])
        t2_comms.append(out["comm"])

    return {
        "dataset": dataset,
        "seed": seed,
        "t1_results": t1_results,
        "t1_rounds": t1_rounds,
        "t1_comms": t1_comms,
        "t1_clients": t1_clients,
        "t2_long": t2_long,
        "t2_wide": t2_wide,
        "t2_rounds": t2_rounds,
        "t2_comms": t2_comms,
    }


def run_supplementary_matrices(max_workers: int = 4) -> None:
    """Execute pre-flight verification, Tier 1 (80 runs), and Tier 2 (40 runs)."""
    cfg = ExperimentConfig()
    _ensure_supp_dirs()

    print("=== Pre-Flight Verification of Tier 1 Partitions ===")
    parts_df = preflight_verify_tier1_partitions(cfg)
    print(f"Verified {len(parts_df)} Tier 1 client rows across 10 seeds & 2 datasets.")

    tasks = [(ds, s) for ds in ["bnpl", "uci"] for s in cfg.seeds]
    t1_res, t1_rnd, t1_cm, t1_cli = [], [], [], []
    t2_lng, t2_wid, t2_rnd, t2_cm = [], [], [], []

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_worker_seed_bundle, ds, s, cfg): (ds, s) for ds, s in tasks}
        for fut in as_completed(futs):
            ds, s = futs[fut]
            b = fut.result()
            t1_res.extend(b["t1_results"])
            t1_rnd.extend(b["t1_rounds"])
            t1_cm.extend(b["t1_comms"])
            t1_cli.extend(b["t1_clients"])
            t2_lng.extend(b["t2_long"])
            t2_wid.extend(b["t2_wide"])
            t2_rnd.extend(b["t2_rounds"])
            t2_cm.extend(b["t2_comms"])
            print(f"[SUPP DONE] dataset={ds} seed={s} (Tier1=4, Tier2=2)")

    t1_df = pd.DataFrame(t1_res).sort_values(["dataset", "model_name", "regime", "seed"]).reset_index(drop=True)
    t1_rnd_df = pd.DataFrame(t1_rnd).sort_values(["dataset", "model_name", "regime", "seed", "round"]).reset_index(drop=True)
    t1_cm_df = pd.DataFrame(t1_cm).sort_values(["dataset", "model_name", "regime", "seed"]).reset_index(drop=True)
    t1_cli_df = pd.DataFrame(t1_cli).sort_values(["dataset", "model_name", "regime", "seed", "eval_scope", "client_id"]).reset_index(drop=True)

    t2_wid_df = pd.DataFrame(t2_wid).sort_values(["dataset", "model_name", "seed"]).reset_index(drop=True)
    t2_lng_df = pd.DataFrame(t2_lng).sort_values(["dataset", "model_name", "calibration", "seed"]).reset_index(drop=True)
    t2_rnd_df = pd.DataFrame(t2_rnd).sort_values(["dataset", "model_name", "seed", "round"]).reset_index(drop=True)
    t2_cm_df = pd.DataFrame(t2_cm).sort_values(["dataset", "model_name", "seed"]).reset_index(drop=True)

    t1_df.to_csv(SUPP_DIR / "tier1_factor_isolation_results.csv", index=False)
    t1_rnd_df.to_csv(SUPP_DIR / "tier1_round_history.csv", index=False)
    t1_cm_df.to_csv(SUPP_DIR / "tier1_communication_metrics.csv", index=False)
    t1_cli_df.to_csv(SUPP_DIR / "tier1_client_metrics.csv", index=False)
    t1_df[["run_id", "dataset", "seed", "model_name", "regime"]].assign(status="COMPLETED").to_csv(
        SUPP_DIR / "tier1_registry.csv", index=False
    )

    t2_wid_df.to_csv(SUPP_DIR / "tier2_checkpointing_results.csv", index=False)
    t2_lng_df.to_csv(SUPP_DIR / "tier2_checkpointing_long.csv", index=False)
    t2_rnd_df.to_csv(SUPP_DIR / "tier2_round_history.csv", index=False)
    t2_cm_df.to_csv(SUPP_DIR / "tier2_communication_metrics.csv", index=False)
    t2_cm_df[["run_id", "dataset", "seed", "model_name", "regime", "ckpt_criterion"]].assign(status="COMPLETED").to_csv(
        SUPP_DIR / "tier2_registry.csv", index=False
    )
    print(f"Saved Tier 1 ({len(t1_df)} runs) and Tier 2 ({len(t2_wid_df)} runs) to {SUPP_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.preflight_only:
        df_p = preflight_verify_tier1_partitions(ExperimentConfig())
        for (ds, reg), g in df_p.groupby(["dataset", "regime"]):
            nk = g["train_samples"]
            print(
                f"{ds.upper()} {reg:22s}: nk=[{nk.min()}, {nk.max()}], "
                f"rate=[{g['train_default_rate'].min():.4f}, {g['train_default_rate'].max():.4f}], "
                f"mean_JSD={g['jsd_from_global'].mean():.5f}"
            )
    else:
        run_supplementary_matrices(max_workers=args.workers)
