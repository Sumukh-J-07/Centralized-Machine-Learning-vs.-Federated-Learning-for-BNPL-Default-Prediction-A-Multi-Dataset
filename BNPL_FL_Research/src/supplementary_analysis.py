"""Post-experiment supplementary statistics (Wilcoxon, Holm, Nadeau-Bengio), tables, and figures."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests

from .config import CACHE_DIR, EXPERIMENTS_DIR, FIGURES_DIR, RESULTS_DIR, TABLES_DIR, ExperimentConfig
from .statistics import _paired_wilcoxon
from .tables import _escape_caption, _escape_tex, _fmt_ms, _write_csv_and_tex
from .visualization import PALETTE, _configure_style, _save_fig

os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))

SUPP_DIR = EXPERIMENTS_DIR / "supplementary"


def _nadeau_bengio_stats(
    x: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    test_ratio: float = 0.15,
) -> Dict[str, float]:
    """Compute Nadeau & Bengio (2003) variance-corrected resampled paired t-test."""
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n = len(diff)
    m = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_naive = sd / np.sqrt(n)
    se_nb = sd * np.sqrt((1.0 / n) + (test_ratio / train_ratio))
    if se_nb > 1e-12:
        t_nb = m / se_nb
        p_nb = float(2.0 * (1.0 - student_t.cdf(abs(t_nb), df=n - 1)))
    else:
        t_nb = 0.0
        p_nb = 1.0
    return {
        "nb_se": float(se_nb),
        "naive_se": float(se_naive),
        "nb_t_stat": float(t_nb),
        "nb_p_value": float(p_nb),
    }


def _gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    return float((2.0 * np.sum(np.arange(1, n + 1) * x) / (n * np.sum(x))) - (n + 1.0) / n)


def _compute_paired_row(
    dataset: str,
    group: str,
    label: str,
    metric: str,
    xa: np.ndarray,
    xb: np.ndarray,
    cfg: ExperimentConfig,
) -> Dict[str, Any]:
    w_res = _paired_wilcoxon(xa, xb, n_resamples=cfg.bootstrap_resamples, seed=42)
    nb_res = _nadeau_bengio_stats(xa, xb, cfg.train_ratio, cfg.test_ratio)
    return {
        "dataset": dataset,
        "comparison_group": group,
        "comparison_label": label,
        "metric": metric,
        **w_res,
        **nb_res,
    }


def run_supplementary_statistics_and_artifacts(cfg: ExperimentConfig | None = None) -> Dict[str, pd.DataFrame]:
    """Compute Tier 1, Tier 2, and Nadeau-Bengio statistics plus supplementary tables and figures."""
    cfg = cfg or ExperimentConfig()
    orig_res = pd.read_csv(RESULTS_DIR / "all_experiment_results.csv")
    orig_comm = pd.read_csv(RESULTS_DIR / "communication_metrics.csv")
    orig_parts = pd.read_csv(RESULTS_DIR / "client_partitions_summary.csv")
    orig_stats = pd.read_csv(RESULTS_DIR / "statistical_tests.csv")

    t1_res = pd.read_csv(SUPP_DIR / "tier1_factor_isolation_results.csv")
    t1_comm = pd.read_csv(SUPP_DIR / "tier1_communication_metrics.csv")
    t1_parts = pd.read_csv(SUPP_DIR / "tier1_partitions_summary.csv")

    t2_wide = pd.read_csv(SUPP_DIR / "tier2_checkpointing_results.csv")

    # 1. Nadeau-Bengio sensitivity on key primary 360-run ROC-AUC & Recall pairs
    key_pairs = [
        ("bnpl", "centralized_xgb vs centralized_mlp", "roc_auc"),
        ("bnpl", "centralized_mlp vs fedavg_mlp (iid_k3)", "roc_auc"),
        ("bnpl", "centralized_mlp vs fedavg_mlp (iid_k5)", "roc_auc"),
        ("bnpl", "centralized_mlp vs fedavg_mlp (iid_k10)", "roc_auc"),
        ("bnpl", "centralized_mlp vs fedavg_mlp (geo_k6)", "roc_auc"),
        ("bnpl", "fedavg_mlp: IID vs Non-IID (K=3)", "roc_auc"),
        ("bnpl", "fedavg_mlp: IID vs Non-IID (K=5)", "roc_auc"),
        ("bnpl", "fedavg_mlp: IID vs Non-IID (K=5)", "recall"),
        ("bnpl", "fedavg_lr: IID vs Non-IID (K=5)", "recall"),
        ("uci", "centralized_xgb vs centralized_mlp", "roc_auc"),
        ("uci", "centralized_mlp vs fedavg_mlp (iid_k3)", "roc_auc"),
        ("uci", "centralized_mlp vs fedavg_mlp (iid_k5)", "roc_auc"),
        ("uci", "centralized_mlp vs fedavg_mlp (iid_k10)", "roc_auc"),
        ("uci", "fedavg_mlp: IID vs Non-IID (K=3)", "roc_auc"),
        ("uci", "fedavg_mlp: IID vs Non-IID (K=5)", "roc_auc"),
        ("uci", "fedavg_mlp: IID vs Non-IID (K=10)", "roc_auc"),
        ("uci", "fedavg_mlp: IID vs Non-IID (K=5)", "recall"),
        ("uci", "fedavg_lr: IID vs Non-IID (K=5)", "recall"),
    ]
    nb_rows = []
    for ds, lbl, met in key_pairs:
        r = orig_stats[(orig_stats["dataset"] == ds) & (orig_stats["comparison_label"] == lbl) & (orig_stats["metric"] == met)].iloc[0]
        se_nb = float(r["sd_diff"]) * np.sqrt(1.0 / 10.0 + cfg.test_ratio / cfg.train_ratio)
        t_nb = float(r["mean_diff"]) / se_nb if se_nb > 1e-12 else 0.0
        p_nb = float(2.0 * (1.0 - student_t.cdf(abs(t_nb), df=9)))
        nb_rows.append(
            {
                "dataset": ds,
                "comparison_label": lbl,
                "metric": met,
                "mean_diff": r["mean_diff"],
                "sd_diff": r["sd_diff"],
                "wilcoxon_p": r["p_value"],
                "grp_holm_p": r["p_adjusted_holm_group"],
                "nb_t_stat": t_nb,
                "nb_p_value": p_nb,
                "sig_grp_holm": bool(r["significant_holm_group_05"]),
                "sig_nb_05": bool(p_nb < 0.05),
            }
        )
    nb_df = pd.DataFrame(nb_rows)
    nb_df.to_csv(SUPP_DIR / "nadeau_bengio_primary.csv", index=False)

    # 2. Tier 1: 2x2 Factorial Statistical Comparisons (at K=5)
    orig_k5 = orig_res[(orig_res["paradigm"] == "federated") & (orig_res["regime"].isin(["iid_k5", "non_iid_a0.3_k5"]))].copy()
    orig_k5_comm = orig_comm[orig_comm["regime"].isin(["iid_k5", "non_iid_a0.3_k5"])][["run_id", "rounds_to_best", "rounds_executed"]]
    orig_k5 = orig_k5.merge(orig_k5_comm, on="run_id", how="left")
    t1_merged = t1_res.merge(t1_comm[["run_id", "rounds_to_best", "rounds_executed"]], on="run_id", how="left")
    k5_all = pd.concat([orig_k5, t1_merged], ignore_index=True)

    t1_stat_rows = []
    metrics_t1 = ["roc_auc", "pr_auc", "recall", "f1", "brier_score", "ece"]
    for ds in ["bnpl", "uci"]:
        for mname in ["fedavg_lr", "fedavg_mlp"]:
            sub = k5_all[(k5_all["dataset"] == ds) & (k5_all["model_name"] == mname)]
            def _vec(reg: str, met: str) -> np.ndarray:
                return sub[sub["regime"] == reg].sort_values("seed")[met].values

            for met in metrics_t1:
                v_iid = _vec("iid_k5", met)
                v_qty = _vec("quantity_skew_only_k5", met)
                v_lbl = _vec("label_skew_only_k5", met)
                v_jnt = _vec("non_iid_a0.3_k5", met)

                t1_stat_rows.append(_compute_paired_row(ds, "T1_qty_effect", f"{mname}: qty_only - iid", met, v_qty, v_iid, cfg))
                t1_stat_rows.append(_compute_paired_row(ds, "T1_label_effect", f"{mname}: label_only - iid", met, v_lbl, v_iid, cfg))
                t1_stat_rows.append(_compute_paired_row(ds, "T1_joint_effect", f"{mname}: joint_non_iid - iid", met, v_jnt, v_iid, cfg))
                t1_stat_rows.append(_compute_paired_row(ds, "T1_joint_vs_label", f"{mname}: joint - label_only", met, v_jnt, v_lbl, cfg))
                t1_stat_rows.append(_compute_paired_row(ds, "T1_joint_vs_qty", f"{mname}: joint - qty_only", met, v_jnt, v_qty, cfg))
                # 2x2 interaction contrast: (joint - iid) - [(label - iid) + (qty - iid)] = joint - label - qty + iid
                inter_lhs = v_jnt + v_iid
                inter_rhs = v_lbl + v_qty
                t1_stat_rows.append(_compute_paired_row(ds, "T1_interaction", f"{mname}: 2x2_interaction", met, inter_lhs, inter_rhs, cfg))

    t1_stats_df = pd.DataFrame(t1_stat_rows)
    t1_stats_df["p_adjusted_holm"] = np.nan
    for _, idx in t1_stats_df.groupby(["dataset", "metric"]).groups.items():
        _, p_adj, _, _ = multipletests(t1_stats_df.loc[idx, "p_value"].values, alpha=0.05, method="holm")
        t1_stats_df.loc[idx, "p_adjusted_holm"] = p_adj
    t1_stats_df["significant_holm_05"] = t1_stats_df["p_adjusted_holm"] < 0.05
    t1_stats_df.to_csv(SUPP_DIR / "tier1_statistical_tests.csv", index=False)

    # 3. Tier 2: Checkpointing Sensitivity Paired Comparisons
    t2_stat_rows = []
    for ds in ["bnpl", "uci"]:
        for mname in ["fedavg_lr", "fedavg_mlp"]:
            orig_sub = orig_k5[(orig_k5["dataset"] == ds) & (orig_k5["model_name"] == mname) & (orig_k5["regime"] == "non_iid_a0.3_k5")].sort_values("seed")
            iid_sub = orig_k5[(orig_k5["dataset"] == ds) & (orig_k5["model_name"] == mname) & (orig_k5["regime"] == "iid_k5")].sort_values("seed")
            t2_sub = t2_wide[(t2_wide["dataset"] == ds) & (t2_wide["model_name"] == mname)].sort_values("seed")
            assert np.array_equal(orig_sub["seed"].values, t2_sub["seed"].values)

            pairs_t2 = [
                ("roc_auc", t2_sub["roc_auc_uncal"].values, orig_sub["roc_auc"].values, "T2_auc_vs_bce", f"{mname}: auc_ckpt_uncal - orig_bce"),
                ("pr_auc", t2_sub["pr_auc_uncal"].values, orig_sub["pr_auc"].values, "T2_auc_vs_bce", f"{mname}: auc_ckpt_uncal - orig_bce"),
                ("recall", t2_sub["recall_uncal"].values, orig_sub["recall"].values, "T2_auc_vs_bce", f"{mname}: auc_ckpt_uncal - orig_bce"),
                ("f1", t2_sub["f1_uncal"].values, orig_sub["f1"].values, "T2_auc_vs_bce", f"{mname}: auc_ckpt_uncal - orig_bce"),
                ("brier_score", t2_sub["brier_uncal"].values, orig_sub["brier_score"].values, "T2_auc_vs_bce", f"{mname}: auc_ckpt_uncal - orig_bce"),
                ("ece", t2_sub["ece_uncal"].values, orig_sub["ece"].values, "T2_auc_vs_bce", f"{mname}: auc_ckpt_uncal - orig_bce"),
                ("recall", t2_sub["recall_platt"].values, orig_sub["recall"].values, "T2_platt_vs_bce", f"{mname}: auc_ckpt_platt - orig_bce"),
                ("f1", t2_sub["f1_platt"].values, orig_sub["f1"].values, "T2_platt_vs_bce", f"{mname}: auc_ckpt_platt - orig_bce"),
                ("brier_score", t2_sub["brier_platt"].values, orig_sub["brier_score"].values, "T2_platt_vs_bce", f"{mname}: auc_ckpt_platt - orig_bce"),
                ("ece", t2_sub["ece_platt"].values, orig_sub["ece"].values, "T2_platt_vs_bce", f"{mname}: auc_ckpt_platt - orig_bce"),
                ("brier_score", t2_sub["brier_platt"].values, t2_sub["brier_uncal"].values, "T2_platt_vs_uncal", f"{mname}: platt - uncal"),
                ("ece", t2_sub["ece_platt"].values, t2_sub["ece_uncal"].values, "T2_platt_vs_uncal", f"{mname}: platt - uncal"),
                ("recall", t2_sub["recall_platt"].values, t2_sub["recall_uncal"].values, "T2_platt_vs_uncal", f"{mname}: platt - uncal"),
                ("roc_auc", t2_sub["roc_auc_platt"].values, iid_sub["roc_auc"].values, "T2_platt_vs_iid", f"{mname}: auc_ckpt_platt - iid_k5"),
                ("recall", t2_sub["recall_platt"].values, iid_sub["recall"].values, "T2_platt_vs_iid", f"{mname}: auc_ckpt_platt - iid_k5"),
            ]
            for met, xa, xb, grp, lbl in pairs_t2:
                t2_stat_rows.append(_compute_paired_row(ds, grp, lbl, met, xa, xb, cfg))

    t2_stats_df = pd.DataFrame(t2_stat_rows)
    t2_stats_df["p_adjusted_holm"] = np.nan
    for _, idx in t2_stats_df.groupby(["dataset", "metric"]).groups.items():
        _, p_adj, _, _ = multipletests(t2_stats_df.loc[idx, "p_value"].values, alpha=0.05, method="holm")
        t2_stats_df.loc[idx, "p_adjusted_holm"] = p_adj
    t2_stats_df["significant_holm_05"] = t2_stats_df["p_adjusted_holm"] < 0.05
    t2_stats_df.to_csv(SUPP_DIR / "tier2_statistical_tests.csv", index=False)

    # 4. Generate Supplementary Tables (tab12..tab15)
    _generate_supp_tables(orig_parts, t1_parts, k5_all, orig_k5, t2_wide, nb_df)

    # 5. Generate Supplementary Figures (fig16, fig17)
    _generate_supp_figures(k5_all, orig_k5, t2_wide)

    return {
        "nb": nb_df,
        "t1_stats": t1_stats_df,
        "t2_stats": t2_stats_df,
        "k5_all": k5_all,
    }


def _generate_supp_tables(
    orig_parts: pd.DataFrame,
    t1_parts: pd.DataFrame,
    k5_all: pd.DataFrame,
    orig_k5: pd.DataFrame,
    t2_wide: pd.DataFrame,
    nb_df: pd.DataFrame,
) -> None:
    # Table 12: Factor-isolation partition properties across the 4 K=5 cells
    p_all = pd.concat(
        [orig_parts[orig_parts["regime"].isin(["iid_k5", "non_iid_a0.3_k5"])], t1_parts],
        ignore_index=True,
    )
    part_rows = []
    for ds in ["bnpl", "uci"]:
        for reg, label in [
            ("iid_k5", "IID (Control)"),
            ("quantity_skew_only_k5", "Quantity-Skew Only"),
            ("label_skew_only_k5", "Label-Skew Only"),
            ("non_iid_a0.3_k5", "Joint Non-IID (alpha=0.3)"),
        ]:
            sub = p_all[(p_all["dataset"] == ds) & (p_all["regime"] == reg)]
            ginis = [_gini(g["train_samples"].values) for _, g in sub.groupby("seed")]
            part_rows.append(
                {
                    "Dataset": ds.upper(),
                    "Condition": label,
                    "Min n_k": int(sub["train_samples"].min()),
                    "Max n_k": int(sub["train_samples"].max()),
                    "Mean Gini": f"{np.mean(ginis):.4f}",
                    "Min Rate": f"{100*sub['train_default_rate'].min():.2f}%",
                    "Max Rate": f"{100*sub['train_default_rate'].max():.2f}%",
                    "Mean JSD": f"{sub['jsd_from_global'].mean():.5f}",
                }
            )
    _write_csv_and_tex(
        pd.DataFrame(part_rows),
        "tab12_factor_isolation_partitions",
        "Tier 1 factor-isolation partition diagnostics at K = 5 across 10 paired seeds.",
        "tab:factor_isolation_partitions",
        col_align="llrrrrrr",
    )

    # Table 13: 2x2 Factorial Results at K=5
    res_rows = []
    for ds in ["bnpl", "uci"]:
        for mname in ["fedavg_lr", "fedavg_mlp"]:
            for reg, label in [
                ("iid_k5", "IID"),
                ("quantity_skew_only_k5", "Qty-Skew Only"),
                ("label_skew_only_k5", "Label-Skew Only"),
                ("non_iid_a0.3_k5", "Joint Non-IID"),
            ]:
                sub = k5_all[(k5_all["dataset"] == ds) & (k5_all["model_name"] == mname) & (k5_all["regime"] == reg)]
                r1 = int((sub["best_epoch_or_round"] == 1).sum())
                res_rows.append(
                    {
                        "Dataset": ds.upper(),
                        "Model": mname,
                        "Condition": label,
                        "ROC-AUC": _fmt_ms(sub["roc_auc"].mean(), sub["roc_auc"].std(ddof=1)),
                        "PR-AUC": _fmt_ms(sub["pr_auc"].mean(), sub["pr_auc"].std(ddof=1)),
                        "Recall (0.5)": _fmt_ms(sub["recall"].mean(), sub["recall"].std(ddof=1)),
                        "F1 (0.5)": _fmt_ms(sub["f1"].mean(), sub["f1"].std(ddof=1)),
                        "Brier": _fmt_ms(sub["brier_score"].mean(), sub["brier_score"].std(ddof=1)),
                        "ECE": _fmt_ms(sub["ece"].mean(), sub["ece"].std(ddof=1)),
                        "R1 Collapses": f"{r1}/10",
                    }
                )
    _write_csv_and_tex(
        pd.DataFrame(res_rows),
        "tab13_factor_isolation_results",
        "Tier 1 2x2 factorial isolation results at K = 5 (mean ± SD across 10 paired seeds, threshold t = 0.50).",
        "tab:factor_isolation_results",
        col_align="lllrrrrrrc",
    )

    # Table 14: Tier 2 Checkpointing Sensitivity
    t2_rows = []
    for ds in ["bnpl", "uci"]:
        for mname in ["fedavg_lr", "fedavg_mlp"]:
            orig = orig_k5[(orig_k5["dataset"] == ds) & (orig_k5["model_name"] == mname) & (orig_k5["regime"] == "non_iid_a0.3_k5")]
            t2 = t2_wide[(t2_wide["dataset"] == ds) & (t2_wide["model_name"] == mname)]
            r1_orig = int((orig["best_epoch_or_round"] == 1).sum())
            r1_auc = int((t2["best_round"] == 1).sum())
            t2_rows.append(
                {
                    "Dataset": ds.upper(),
                    "Model": mname,
                    "Criterion": "Val BCE (Original)",
                    "Best Rd": f"{orig['best_epoch_or_round'].mean():.1f}",
                    "R1 Coll": f"{r1_orig}/10",
                    "ROC-AUC": _fmt_ms(orig["roc_auc"].mean(), orig["roc_auc"].std(ddof=1)),
                    "Recall (0.5)": _fmt_ms(orig["recall"].mean(), orig["recall"].std(ddof=1)),
                    "F1 (0.5)": _fmt_ms(orig["f1"].mean(), orig["f1"].std(ddof=1)),
                    "Brier": _fmt_ms(orig["brier_score"].mean(), orig["brier_score"].std(ddof=1)),
                    "ECE": _fmt_ms(orig["ece"].mean(), orig["ece"].std(ddof=1)),
                }
            )
            t2_rows.append(
                {
                    "Dataset": ds.upper(),
                    "Model": mname,
                    "Criterion": "Val AUC (Uncal.)",
                    "Best Rd": f"{t2['best_round'].mean():.1f}",
                    "R1 Coll": f"{r1_auc}/10",
                    "ROC-AUC": _fmt_ms(t2["roc_auc_uncal"].mean(), t2["roc_auc_uncal"].std(ddof=1)),
                    "Recall (0.5)": _fmt_ms(t2["recall_uncal"].mean(), t2["recall_uncal"].std(ddof=1)),
                    "F1 (0.5)": _fmt_ms(t2["f1_uncal"].mean(), t2["f1_uncal"].std(ddof=1)),
                    "Brier": _fmt_ms(t2["brier_uncal"].mean(), t2["brier_uncal"].std(ddof=1)),
                    "ECE": _fmt_ms(t2["ece_uncal"].mean(), t2["ece_uncal"].std(ddof=1)),
                }
            )
            t2_rows.append(
                {
                    "Dataset": ds.upper(),
                    "Model": mname,
                    "Criterion": "Val AUC + Platt",
                    "Best Rd": f"{t2['best_round'].mean():.1f}",
                    "R1 Coll": f"{r1_auc}/10",
                    "ROC-AUC": _fmt_ms(t2["roc_auc_platt"].mean(), t2["roc_auc_platt"].std(ddof=1)),
                    "Recall (0.5)": _fmt_ms(t2["recall_platt"].mean(), t2["recall_platt"].std(ddof=1)),
                    "F1 (0.5)": _fmt_ms(t2["f1_platt"].mean(), t2["f1_platt"].std(ddof=1)),
                    "Brier": _fmt_ms(t2["brier_platt"].mean(), t2["brier_platt"].std(ddof=1)),
                    "ECE": _fmt_ms(t2["ece_platt"].mean(), t2["ece_platt"].std(ddof=1)),
                }
            )
    _write_csv_and_tex(
        pd.DataFrame(t2_rows),
        "tab14_checkpointing_sensitivity",
        "Tier 2 checkpointing sensitivity on Non-IID K = 5 comparing original validation BCE loss vs. validation ROC-AUC checkpointing (uncalibrated and validation-only Platt calibrated, mean ± SD over 10 seeds).",
        "tab:checkpointing_sensitivity",
        col_align="lllrcrrrrr",
    )

    # Table 15: Nadeau-Bengio Sensitivity Analysis
    t15 = pd.DataFrame(
        {
            "Dataset": nb_df["dataset"].str.upper(),
            "Comparison": nb_df["comparison_label"],
            "Metric": nb_df["metric"],
            "Mean Diff": nb_df["mean_diff"].map(lambda v: f"{v:+.4f}"),
            "Wilcoxon p": nb_df["wilcoxon_p"].map(lambda v: f"{v:.4f}"),
            "Grp Holm p": nb_df["grp_holm_p"].map(lambda v: f"{v:.4f}"),
            "NB t": nb_df["nb_t_stat"].map(lambda v: f"{v:+.2f}"),
            "NB p": nb_df["nb_p_value"].map(lambda v: f"{v:.4f}"),
            "Both Sig?": np.where(nb_df["sig_grp_holm"] & nb_df["sig_nb_05"], "Yes", "No"),
        }
    )
    _write_csv_and_tex(
        t15,
        "tab15_nadeau_bengio_sensitivity",
        "Sensitivity of primary paired Wilcoxon tests to overlapping 70/15/15 split correlation via the Nadeau and Bengio (2003) variance-corrected resampled t-test.",
        "tab:nadeau_bengio",
        col_align="lllrrrrrc",
    )


def _generate_supp_figures(k5_all: pd.DataFrame, orig_k5: pd.DataFrame, t2_wide: pd.DataFrame) -> None:
    _configure_style()

    # Fig 16: 2x2 Factor Isolation (ROC-AUC & Recall@0.50 across IID, Qty-Only, Label-Only, Joint)
    regs = ["iid_k5", "quantity_skew_only_k5", "label_skew_only_k5", "non_iid_a0.3_k5"]
    rlabels = ["IID", "Qty-Skew\nOnly", "Label-Skew\nOnly", "Joint\nNon-IID"]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), sharex=True)
    x = np.arange(len(regs))
    w = 0.36
    for col_idx, (ds, dtitle) in enumerate([("bnpl", "BNPL Dataset (K=5)"), ("uci", "UCI Credit Card Dataset (K=5)")]):
        for row_idx, (met, mlabel) in enumerate([("roc_auc", "Test ROC-AUC"), ("recall", "Default Recall (t = 0.50)")]):
            ax = axes[row_idx, col_idx]
            for offset, mname, lbl, clr in [
                (-w / 2, "fedavg_lr", "FedAvg-LR", PALETTE["orange"]),
                (w / 2, "fedavg_mlp", "FedAvg-MLP", PALETTE["blue"]),
            ]:
                means, stds = [], []
                for reg in regs:
                    vals = k5_all[(k5_all["dataset"] == ds) & (k5_all["model_name"] == mname) & (k5_all["regime"] == reg)][met]
                    means.append(vals.mean())
                    stds.append(vals.std(ddof=1))
                ax.bar(x + offset, means, yerr=stds, width=w, capsize=3, color=clr, label=lbl, alpha=0.92)
            ax.set_ylabel(mlabel)
            ax.set_title(f"{dtitle} — {mlabel}")
            ax.grid(axis="y", alpha=0.25)
            if row_idx == 1:
                ax.set_xticks(x)
                ax.set_xticklabels(rlabels)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Tier 1 Factor Isolation at K = 5: Label Skew vs. Quantity Skew vs. Joint Non-IID (Mean ± SD, 10 Seeds)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig16_factor_isolation")

    # Fig 17: Tier 2 Checkpointing Sensitivity (Val BCE vs Val AUC Uncal vs Val AUC + Platt)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), sharex=True)
    cats = ["Val BCE\n(Orig.)", "Val AUC\n(Uncal.)", "Val AUC\n+ Platt"]
    xc = np.arange(len(cats))
    for col_idx, (ds, dtitle) in enumerate([("bnpl", "BNPL Non-IID K=5"), ("uci", "UCI Non-IID K=5")]):
        for row_idx, (met_pair, mlabel) in enumerate([
            (("recall", "recall_uncal", "recall_platt"), "Default Recall (t = 0.50)"),
            (("ece", "ece_uncal", "ece_platt"), "10-Bin ECE (Lower is Better)"),
        ]):
            ax = axes[row_idx, col_idx]
            for offset, mname, lbl, clr in [
                (-w / 2, "fedavg_lr", "FedAvg-LR", PALETTE["orange"]),
                (w / 2, "fedavg_mlp", "FedAvg-MLP", PALETTE["blue"]),
            ]:
                orig = orig_k5[(orig_k5["dataset"] == ds) & (orig_k5["model_name"] == mname) & (orig_k5["regime"] == "non_iid_a0.3_k5")]
                t2 = t2_wide[(t2_wide["dataset"] == ds) & (t2_wide["model_name"] == mname)]
                v0 = orig[met_pair[0]]
                v1 = t2[met_pair[1]]
                v2 = t2[met_pair[2]]
                means = [v0.mean(), v1.mean(), v2.mean()]
                stds = [v0.std(ddof=1), v1.std(ddof=1), v2.std(ddof=1)]
                ax.bar(xc + offset, means, yerr=stds, width=w, capsize=3, color=clr, label=lbl, alpha=0.92)
            ax.set_ylabel(mlabel)
            ax.set_title(f"{dtitle} — {mlabel}")
            ax.grid(axis="y", alpha=0.25)
            if row_idx == 1:
                ax.set_xticks(xc)
                ax.set_xticklabels(cats)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Tier 2 Checkpointing Sensitivity on Non-IID K = 5: Val BCE vs. Val ROC-AUC + Validation-Only Platt Scaling", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig17_checkpointing_sensitivity")


if __name__ == "__main__":
    out = run_supplementary_statistics_and_artifacts()
    print("Supplementary analysis complete:", {k: len(v) for k, v in out.items()})
