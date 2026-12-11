"""Stage 10: Paired non-parametric statistical tests, Holm-Bonferroni correction, and narrative report."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, t as student_t, wilcoxon
from statsmodels.stats.multitest import multipletests

from .config import REPORTS_DIR, RESULTS_DIR, ExperimentConfig


def _bootstrap_ci(
    arr: np.ndarray, n_resamples: int = 10000, seed: int = 42, alpha: float = 0.05
) -> Tuple[float, float]:
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 2:
        val = float(arr[0]) if len(arr) == 1 else float("nan")
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


def _t_ci(arr: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n < 2:
        val = float(arr[0]) if n == 1 else float("nan")
        return val, val
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(n))
    crit = float(student_t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return m - crit * se, m + crit * se


def _paired_wilcoxon(
    x: np.ndarray, y: np.ndarray, n_resamples: int = 10000, seed: int = 42
) -> Dict[str, Any]:
    """Paired two-sided Wilcoxon signed-rank test (x - y) with rank-biserial and Cohen's d_z."""
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n_pairs = int(len(diff))
    mean_x = float(np.mean(x))
    mean_y = float(np.mean(y))
    mean_diff = float(np.mean(diff))
    median_diff = float(np.median(diff))
    sd_diff = float(np.std(diff, ddof=1)) if n_pairs > 1 else 0.0
    cohens_dz = float(mean_diff / sd_diff) if sd_diff > 1e-12 else 0.0
    ci_lo, ci_hi = _bootstrap_ci(diff, n_resamples=n_resamples, seed=seed)

    nz = diff[np.abs(diff) > 1e-15]
    n_nz = int(len(nz))
    if n_nz == 0:
        return {
            "n_pairs": n_pairs,
            "n_nonzero": 0,
            "mean_a": mean_x,
            "mean_b": mean_y,
            "mean_diff": mean_diff,
            "median_diff": median_diff,
            "sd_diff": sd_diff,
            "diff_ci95_low": ci_lo,
            "diff_ci95_high": ci_hi,
            "wilcoxon_stat": 0.0,
            "p_value": 1.0,
            "rank_biserial_r": 0.0,
            "cohens_dz": cohens_dz,
        }

    # Exact method when no ties and n_nz <= 25, otherwise asymptotic/auto
    has_ties = len(np.unique(np.abs(nz))) < n_nz
    method = "auto" if has_ties else "exact"
    res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method=method)

    ranks = rankdata(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    r_rb = float((w_plus - w_minus) / (w_plus + w_minus))

    return {
        "n_pairs": n_pairs,
        "n_nonzero": n_nz,
        "mean_a": mean_x,
        "mean_b": mean_y,
        "mean_diff": mean_diff,
        "median_diff": median_diff,
        "sd_diff": sd_diff,
        "diff_ci95_low": ci_lo,
        "diff_ci95_high": ci_hi,
        "wilcoxon_stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "rank_biserial_r": r_rb,
        "cohens_dz": cohens_dz,
    }


def compute_aggregated_summary(
    all_df: pd.DataFrame, cfg: ExperimentConfig
) -> pd.DataFrame:
    """Compute per-configuration summary (mean, std, median, IQR, 95% t-CI, bootstrap CI)."""
    metrics = [
        "roc_auc",
        "pr_auc",
        "brier_score",
        "ece",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "specificity",
        "val_opt_threshold",
        "opt_precision",
        "opt_recall",
        "opt_f1",
        "opt_specificity",
        "wall_clock_seconds",
        "epochs_or_rounds_executed",
        "best_epoch_or_round",
    ]
    group_cols = [
        "dataset",
        "paradigm",
        "model_family",
        "model_name",
        "regime",
        "partition_type",
        "num_clients",
    ]
    rows: List[Dict[str, Any]] = []
    for keys, g in all_df.groupby(group_cols, dropna=False):
        base = dict(zip(group_cols, keys))
        base["n_seeds"] = int(len(g))
        for m in metrics:
            vals = g[m].dropna().values.astype(np.float64)
            if len(vals) == 0:
                continue
            t_lo, t_hi = _t_ci(vals, alpha=cfg.alpha_level)
            b_lo, b_hi = _bootstrap_ci(vals, n_resamples=cfg.bootstrap_resamples, seed=42)
            base[f"{m}_mean"] = float(np.mean(vals))
            base[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            base[f"{m}_median"] = float(np.median(vals))
            base[f"{m}_iqr"] = float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25))
            base[f"{m}_tci_low"] = t_lo
            base[f"{m}_tci_high"] = t_hi
            base[f"{m}_bci_low"] = b_lo
            base[f"{m}_bci_high"] = b_hi
        rows.append(base)
    return pd.DataFrame(rows).sort_values(
        ["dataset", "paradigm", "model_name", "partition_type", "num_clients"]
    ).reset_index(drop=True)


def run_statistical_analysis(
    all_df: pd.DataFrame | None = None,
    cfg: ExperimentConfig | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all pre-registered paired Wilcoxon, Holm, and Friedman statistical tests."""
    cfg = cfg or ExperimentConfig()
    if all_df is None:
        all_df = pd.read_csv(RESULTS_DIR / "all_experiment_results.csv")

    agg_df = compute_aggregated_summary(all_df, cfg)
    agg_df.to_csv(RESULTS_DIR / "aggregated_summary.csv", index=False)

    primary_metrics = ["roc_auc", "pr_auc", "f1", "recall", "brier_score"]
    test_rows: List[Dict[str, Any]] = []

    def _get_paired_series(
        dataset: str, model_a: str, regime_a: str, model_b: str, regime_b: str, metric: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        da = all_df[
            (all_df["dataset"] == dataset)
            & (all_df["model_name"] == model_a)
            & (all_df["regime"] == regime_a)
        ][["seed", metric]].rename(columns={metric: "a"})
        db = all_df[
            (all_df["dataset"] == dataset)
            & (all_df["model_name"] == model_b)
            & (all_df["regime"] == regime_b)
        ][["seed", metric]].rename(columns={metric: "b"})
        merged = pd.merge(da, db, on="seed", how="inner").sort_values("seed")
        return merged["a"].values, merged["b"].values

    for dataset in sorted(all_df["dataset"].unique()):
        regimes = sorted(
            all_df[(all_df["dataset"] == dataset) & (all_df["paradigm"] == "federated")][
                "regime"
            ].unique()
        )
        # Family A (RQ1): Centralized vs Federated
        for regime in regimes:
            for m_cent, m_fed, fam_label in [
                ("centralized_lr_sklearn", "fedavg_lr", "RQ1_cent_sklearn_vs_fed_lr"),
                ("centralized_lr_pytorch", "fedavg_lr", "RQ1_cent_pytorch_vs_fed_lr"),
                ("centralized_mlp", "fedavg_mlp", "RQ1_cent_mlp_vs_fed_mlp"),
            ]:
                for metric in primary_metrics:
                    xa, xb = _get_paired_series(
                        dataset, m_cent, "centralized", m_fed, regime, metric
                    )
                    if len(xa) == 0:
                        continue
                    stats_res = _paired_wilcoxon(xa, xb, cfg.bootstrap_resamples, seed=42)
                    test_rows.append(
                        {
                            "dataset": dataset,
                            "family": f"{dataset}_{fam_label}_{metric}",
                            "comparison_group": "RQ1_Centralized_vs_Federated",
                            "comparison_label": f"{m_cent} vs {m_fed} ({regime})",
                            "model_a": f"{m_cent} (centralized)",
                            "model_b": f"{m_fed} ({regime})",
                            "metric": metric,
                            **stats_res,
                        }
                    )

        # Family B (RQ2): IID vs Non-IID (alpha=0.3) at matched K
        for k in [3, 5, 10]:
            r_iid = f"iid_k{k}"
            r_non = f"non_iid_a0.3_k{k}"
            if r_iid in regimes and r_non in regimes:
                for m_fed in ["fedavg_lr", "fedavg_mlp"]:
                    for metric in primary_metrics:
                        xa, xb = _get_paired_series(
                            dataset, m_fed, r_iid, m_fed, r_non, metric
                        )
                        if len(xa) == 0:
                            continue
                        stats_res = _paired_wilcoxon(xa, xb, cfg.bootstrap_resamples, seed=42)
                        test_rows.append(
                            {
                                "dataset": dataset,
                                "family": f"{dataset}_RQ2_iid_vs_noniid_{m_fed}_{metric}",
                                "comparison_group": "RQ2_IID_vs_NonIID",
                                "comparison_label": f"{m_fed}: IID vs Non-IID (K={k})",
                                "model_a": f"{m_fed} ({r_iid})",
                                "model_b": f"{m_fed} ({r_non})",
                                "metric": metric,
                                **stats_res,
                            }
                        )

        # Family C (RQ3): Client-count pairwise comparisons (3 vs 5, 5 vs 10, 3 vs 10)
        for ptype, prefix in [("iid", "iid"), ("non_iid", "non_iid_a0.3")]:
            for m_fed in ["fedavg_lr", "fedavg_mlp"]:
                for k1, k2 in [(3, 5), (5, 10), (3, 10)]:
                    r1, r2 = f"{prefix}_k{k1}", f"{prefix}_k{k2}"
                    if r1 in regimes and r2 in regimes:
                        for metric in primary_metrics:
                            xa, xb = _get_paired_series(
                                dataset, m_fed, r1, m_fed, r2, metric
                            )
                            if len(xa) == 0:
                                continue
                            stats_res = _paired_wilcoxon(
                                xa, xb, cfg.bootstrap_resamples, seed=42
                            )
                            test_rows.append(
                                {
                                    "dataset": dataset,
                                    "family": f"{dataset}_RQ3_K_{ptype}_{m_fed}_{metric}",
                                    "comparison_group": "RQ3_Client_Count",
                                    "comparison_label": f"{m_fed} ({ptype}): K={k1} vs K={k2}",
                                    "model_a": f"{m_fed} ({r1})",
                                    "model_b": f"{m_fed} ({r2})",
                                    "metric": metric,
                                    **stats_res,
                                }
                            )

        # Family D: Centralized model comparisons vs XGBoost
        for other_m in ["centralized_mlp", "centralized_rf", "centralized_lr_sklearn"]:
            for metric in primary_metrics:
                xa, xb = _get_paired_series(
                    dataset, "centralized_xgb", "centralized", other_m, "centralized", metric
                )
                if len(xa) == 0:
                    continue
                stats_res = _paired_wilcoxon(xa, xb, cfg.bootstrap_resamples, seed=42)
                test_rows.append(
                    {
                        "dataset": dataset,
                        "family": f"{dataset}_Centralized_vs_XGB_{metric}",
                        "comparison_group": "Centralized_Baselines",
                        "comparison_label": f"centralized_xgb vs {other_m}",
                        "model_a": "centralized_xgb",
                        "model_b": other_m,
                        "metric": metric,
                        **stats_res,
                    }
                )

    stats_df = pd.DataFrame(test_rows)
    # Apply Holm-Bonferroni correction within micro-families AND across broader dataset x comparison_group x metric families
    stats_df["p_adjusted_holm"] = np.nan
    stats_df["significant_holm_05"] = False
    for fam, idx in stats_df.groupby("family").groups.items():
        pvals = stats_df.loc[idx, "p_value"].values
        reject, p_adj, _, _ = multipletests(pvals, alpha=cfg.alpha_level, method="holm")
        stats_df.loc[idx, "p_adjusted_holm"] = p_adj
        stats_df.loc[idx, "significant_holm_05"] = reject

    stats_df["p_adjusted_holm_group"] = np.nan
    stats_df["significant_holm_group_05"] = False
    for _, idx in stats_df.groupby(["dataset", "comparison_group", "metric"]).groups.items():
        pvals = stats_df.loc[idx, "p_value"].values
        reject, p_adj, _, _ = multipletests(pvals, alpha=cfg.alpha_level, method="holm")
        stats_df.loc[idx, "p_adjusted_holm_group"] = p_adj
        stats_df.loc[idx, "significant_holm_group_05"] = reject

    stats_df.to_csv(RESULTS_DIR / "statistical_tests.csv", index=False)

    # Friedman tests for K in {3, 5, 10}
    friedman_rows: List[Dict[str, Any]] = []
    for dataset in sorted(all_df["dataset"].unique()):
        for ptype, prefix in [("iid", "iid"), ("non_iid", "non_iid_a0.3")]:
            for m_fed in ["fedavg_lr", "fedavg_mlp"]:
                for metric in primary_metrics:
                    s3 = all_df[
                        (all_df["dataset"] == dataset)
                        & (all_df["model_name"] == m_fed)
                        & (all_df["regime"] == f"{prefix}_k3")
                    ].sort_values("seed")[metric].values
                    s5 = all_df[
                        (all_df["dataset"] == dataset)
                        & (all_df["model_name"] == m_fed)
                        & (all_df["regime"] == f"{prefix}_k5")
                    ].sort_values("seed")[metric].values
                    s10 = all_df[
                        (all_df["dataset"] == dataset)
                        & (all_df["model_name"] == m_fed)
                        & (all_df["regime"] == f"{prefix}_k10")
                    ].sort_values("seed")[metric].values
                    if len(s3) == len(s5) == len(s10) and len(s3) >= 3:
                        if np.allclose(s3, s5) and np.allclose(s5, s10):
                            stat, p_val = 0.0, 1.0
                        else:
                            stat, p_val = friedmanchisquare(s3, s5, s10)
                        friedman_rows.append(
                            {
                                "dataset": dataset,
                                "partition_type": ptype,
                                "model_name": m_fed,
                                "metric": metric,
                                "n_seeds": int(len(s3)),
                                "mean_k3": float(np.mean(s3)),
                                "mean_k5": float(np.mean(s5)),
                                "mean_k10": float(np.mean(s10)),
                                "friedman_chi2": float(stat),
                                "p_value": float(p_val),
                                "significant_05": bool(p_val < cfg.alpha_level),
                            }
                        )
    friedman_df = pd.DataFrame(friedman_rows)
    if len(friedman_df) > 0:
        reject_f, p_adj_f, _, _ = multipletests(
            friedman_df["p_value"].values, alpha=cfg.alpha_level, method="holm"
        )
        friedman_df["p_adjusted_holm"] = p_adj_f
        friedman_df["significant_holm_05"] = reject_f
    friedman_df.to_csv(RESULTS_DIR / "friedman_tests.csv", index=False)

    _write_statistical_report(agg_df, stats_df, friedman_df, cfg)
    return agg_df, stats_df, friedman_df


def _write_statistical_report(
    agg_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    friedman_df: pd.DataFrame,
    cfg: ExperimentConfig,
) -> None:
    sig_count = int(stats_df["significant_holm_05"].sum())
    sig_group_count = int(stats_df["significant_holm_group_05"].sum())
    total_tests = int(len(stats_df))
    roc_lines = []
    for _, r in stats_df[stats_df["metric"] == "roc_auc"].iterrows():
        sig_mark = "YES" if r["significant_holm_05"] else "NO"
        sig_grp_mark = "YES" if r["significant_holm_group_05"] else "NO"
        roc_lines.append(
            f"| {r['dataset'].upper()} | {r['comparison_label']} | {r['mean_a']:.4f} | {r['mean_b']:.4f} | "
            f"{r['mean_diff']:+.4f} | {r['median_diff']:+.4f} | [{r['diff_ci95_low']:+.4f}, {r['diff_ci95_high']:+.4f}] | "
            f"{r['wilcoxon_stat']:.1f} | {r['p_value']:.4f} | {r['p_adjusted_holm']:.4f} ({sig_mark}) | "
            f"{r['p_adjusted_holm_group']:.4f} ({sig_grp_mark}) | {r['rank_biserial_r']:+.3f} |"
        )
    roc_table = "\n".join(roc_lines)

    friedman_lines = "\n".join(
        f"| {r['dataset'].upper()} | {r['partition_type']} | {r['model_name']} | {r['metric']} | "
        f"{r['mean_k3']:.4f} | {r['mean_k5']:.4f} | {r['mean_k10']:.4f} | "
        f"{r['friedman_chi2']:.3f} | {r['p_value']:.4f} | {r['p_adjusted_holm']:.4f} | {'YES' if r['significant_holm_05'] else 'NO'} |"
        for _, r in friedman_df[friedman_df["metric"].isin(["roc_auc", "pr_auc", "f1"])].iterrows()
    )

    md = f"""# Statistical Comparison Report

## 1. Statistical Methodology & Power Caution
- **Statistical Unit of Comparison:** Each paired observation corresponds to an independent random seed ($n = {len(cfg.seeds)}$ paired splits sharing identical train/val/test observations across models). Individual test-set borrowers are NOT treated as independent repetitions. Because the 10 stratified `70/15/15` splits are resampled from the same finite dataset, they share overlapping observations; reported $p$-values therefore quantify seed-resampling consistency conditional on the fixed dataset rather than independent population draws.
- **Test Procedure:** Two-sided exact Wilcoxon signed-rank test, adjusted via **Holm–Bonferroni** step-down ($\\alpha = {cfg.alpha_level}$) at two levels: (i) per hypothesis sub-family (sizes 3–7 comparisons) and (ii) across each broader `dataset x comparison_group x metric` family (sizes 3–21 comparisons). Friedman tests across $K \\in \\{{3, 5, 10\\}}$ are also Holm-adjusted across all {len(friedman_df)} tests.
- **Effect Sizes & Uncertainty:** Both mean paired difference $\\Delta_{{\\text{{mean}}}}$ and median paired difference $\\Delta_{{\\text{{med}}}}$ are reported alongside rank-biserial correlation $r_{{\\text{{rb}}}}$ (range $[-1, +1]$), paired Cohen's $d_z$, and 95% bootstrap confidence intervals ({cfg.bootstrap_resamples:,} resamples). Note that skewed differences across $n=10$ seeds can occasionally produce opposite signs between $\\Delta_{{\\text{{mean}}}}$ and signed-rank $r_{{\\text{{rb}}}}$.
- **Interpretation Safeguard:** With $n = 10$ paired seeds, the minimum achievable two-sided exact Wilcoxon $p$-value is $2 / 2^{{10}} = 0.00195$. Moderate numerical gaps may remain statistically non-significant after Holm–Bonferroni correction, and non-significance must NOT be misconstrued as proof of exact equivalence.
- **Overall Summary:** Across {total_tests} pre-registered paired tests (5 metrics across RQ1, RQ2, RQ3, and centralized baselines), **{sig_count}** tests remained significant at $\\alpha = 0.05$ under micro-family Holm correction, and **{sig_group_count}** remained significant under broader group-level Holm correction.

## 2. Primary ROC-AUC Paired Comparisons (Holm-Adjusted)
| Dataset | Comparison | Mean A | Mean B | $\\Delta_{{\\text{{mean}}}}$ | $\\Delta_{{\\text{{med}}}}$ | 95% Boot CI ($\\Delta$) | $W$ | Raw $p$ | Micro Holm $p$ | Group Holm $p$ | $r_{{\\text{{rb}}}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{roc_table}

## 3. Friedman Tests for Client-Count Sensitivity ($K \\in \\{{3, 5, 10\\}}$)
| Dataset | Partition | Model | Metric | $K=3$ | $K=5$ | $K=10$ | $\\chi^2_F$ | Raw $p$ | Holm $p$ | Sig? |
|---|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
{friedman_lines}
"""
    (REPORTS_DIR / "statistical_analysis.md").write_text(md, encoding="utf-8")
