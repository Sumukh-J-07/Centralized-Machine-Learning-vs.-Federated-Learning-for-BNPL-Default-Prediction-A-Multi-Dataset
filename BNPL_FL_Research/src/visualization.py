"""Stage 11: Publication-quality visualization suite (300 DPI PNG + vector PDF)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import (
    BNPL_NUMERIC_FEATURES,
    BNPL_RAW_PATH,
    BNPL_TARGET,
    CACHE_DIR,
    FIGURES_DIR,
    INTERP_DIR,
    PREDICTIONS_DIR,
    RESULTS_DIR,
    UCI_AUDITED_PATH,
    UCI_TARGET,
    ExperimentConfig,
)

os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#666666",
    "black": "#111111",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.titlesize": 12,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_target_distributions(bnpl_raw: pd.DataFrame, uci_df: pd.DataFrame) -> None:
    # Fig 01: BNPL Target Distribution + Country breakdown
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    vc = bnpl_raw[BNPL_TARGET].value_counts().sort_index()
    bars = axes[0].bar(
        ["Non-Default (0)", "Default (1)"],
        [vc[0], vc[1]],
        color=[PALETTE["blue"], PALETTE["vermillion"]],
        width=0.55,
    )
    for b, cnt in zip(bars, [vc[0], vc[1]]):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            cnt + 140,
            f"{cnt:,}\n({100*cnt/len(bnpl_raw):.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_ylim(0, max(vc.values) * 1.18)
    axes[0].set_ylabel("Number of Observations")
    axes[0].set_title("Overall BNPL Target Class Balance (N = 10,345)")

    ct = bnpl_raw.groupby("location")[BNPL_TARGET].agg(["count", "mean"]).reset_index()
    ct = ct.sort_values("location")
    axes[1].bar(ct["location"], ct["mean"] * 100, color=PALETTE["sky"], edgecolor=PALETTE["blue"])
    axes[1].axhline(bnpl_raw[BNPL_TARGET].mean() * 100, color=PALETTE["vermillion"], linestyle="--", lw=1.3, label=f"Global Mean ({100*bnpl_raw[BNPL_TARGET].mean():.2f}%)")
    for i, r in enumerate(ct.itertuples()):
        axes[1].text(i, r.mean * 100 + 0.8, f"{r.mean*100:.1f}%\n(n={r.count})", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylim(0, 52)
    axes[1].set_ylabel("Default Rate (%)")
    axes[1].set_title("BNPL Default Rate Across Geographic Cohorts")
    axes[1].legend(frameon=False)
    fig.suptitle("Figure 1: BNPL Credit Risk Dataset Target Distribution", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig01_bnpl_target_distribution")

    # Fig 02: UCI Target Distribution + PAY_0 delinquency stratification
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    vc_u = uci_df[UCI_TARGET].value_counts().sort_index()
    bars = axes[0].bar(
        ["Non-Default (0)", "Default (1)"],
        [vc_u[0], vc_u[1]],
        color=[PALETTE["blue"], PALETTE["vermillion"]],
        width=0.55,
    )
    for b, cnt in zip(bars, [vc_u[0], vc_u[1]]):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            cnt + 500,
            f"{cnt:,}\n({100*cnt/len(uci_df):.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_ylim(0, max(vc_u.values) * 1.18)
    axes[0].set_ylabel("Number of Observations")
    axes[0].set_title("Overall UCI Target Class Balance (N = 30,000)")

    pay0 = uci_df.groupby("PAY_0")[UCI_TARGET].agg(["count", "mean"]).reset_index()
    axes[1].bar(pay0["PAY_0"].astype(str), pay0["mean"] * 100, color=PALETTE["orange"], edgecolor=PALETTE["black"], linewidth=0.5)
    axes[1].axhline(uci_df[UCI_TARGET].mean() * 100, color=PALETTE["blue"], linestyle="--", lw=1.3, label=f"Global Mean ({100*uci_df[UCI_TARGET].mean():.2f}%)")
    axes[1].set_xlabel("September 2005 Repayment Status (PAY_0)")
    axes[1].set_ylabel("Next-Month Default Rate (%)")
    axes[1].set_title("UCI Default Rate by Prior Repayment Status (PAY_0)")
    axes[1].legend(frameon=False)
    fig.suptitle("Figure 2: UCI Default of Credit Card Clients Target Distribution", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig02_uci_target_distribution")


def plot_feature_distributions(bnpl_raw: pd.DataFrame, uci_df: pd.DataFrame) -> None:
    # Fig 03a: BNPL Feature Distributions by class
    cols = ["credit_score", "monthly_income", "purchase_amount", "debt_to_income_ratio", "age", "bnpl_installments"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    for ax, col in zip(axes.flat, cols):
        for cls, label, clr in [(0, "Non-Default (0)", PALETTE["blue"]), (1, "Default (1)", PALETTE["vermillion"])]:
            vals = bnpl_raw.loc[bnpl_raw[BNPL_TARGET] == cls, col]
            ax.hist(vals, bins=25, density=True, alpha=0.48, color=clr, label=label, edgecolor="none")
        ax.set_title(col.replace("_", " ").title())
        ax.set_ylabel("Density")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("BNPL Audited Key Feature Distributions by Default Status", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig03a_bnpl_feature_distributions")

    # Fig 03b: UCI Feature Distributions by class
    ucols = ["LIMIT_BAL", "AGE", "PAY_0", "BILL_AMT1", "PAY_AMT1", "PAY_2"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    for ax, col in zip(axes.flat, ucols):
        for cls, label, clr in [(0, "Non-Default (0)", PALETTE["blue"]), (1, "Default (1)", PALETTE["vermillion"])]:
            vals = uci_df.loc[uci_df[UCI_TARGET] == cls, col]
            if col in ["BILL_AMT1", "PAY_AMT1"]:
                q99 = uci_df[col].quantile(0.98)
                q01 = uci_df[col].quantile(0.01)
                vals = vals.clip(q01, q99)
            ax.hist(vals, bins=25, density=True, alpha=0.48, color=clr, label=label, edgecolor="none")
        ax.set_title(col)
        ax.set_ylabel("Density")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("UCI Key Feature Distributions by Next-Month Default Status (98% clipped for heavy tails)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig03b_uci_feature_distributions")


def plot_correlation_heatmaps(bnpl_raw: pd.DataFrame, uci_df: pd.DataFrame) -> None:
    # Fig 04a: BNPL correlation heatmap separating audited vs excluded leaky features
    cols_bnpl = BNPL_NUMERIC_FEATURES + ["repayment_delay_days", "missed_payments", "risk_score", BNPL_TARGET]
    corr_b = bnpl_raw[cols_bnpl].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    sns.heatmap(
        corr_b,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    # Draw divider box highlighting excluded leaky block (indices 7,8,9)
    ax.axvline(7, color="black", lw=2.0, linestyle="--")
    ax.axhline(7, color="black", lw=2.0, linestyle="--")
    ax.set_title("BNPL Numeric Correlation Matrix (Dashed Line Separates Excluded Leaky Features)")
    fig.tight_layout()
    _save_fig(fig, "fig04a_bnpl_correlation_heatmap")

    # Fig 04b: UCI correlation heatmap (selected key features + target)
    u_cols = ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "PAY_3", "BILL_AMT1", "BILL_AMT2", "PAY_AMT1", "PAY_AMT2", UCI_TARGET]
    corr_u = uci_df[u_cols].corr()
    fig, ax = plt.subplots(figsize=(9.0, 7.4))
    sns.heatmap(
        corr_u,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("UCI Credit-Card Key Numeric Correlation Matrix")
    fig.tight_layout()
    _save_fig(fig, "fig04b_uci_correlation_heatmap")


def plot_centralized_performance(agg_df: pd.DataFrame) -> None:
    # Fig 05: Centralized models across BNPL & UCI
    cent = agg_df[agg_df["paradigm"] == "centralized"].copy()
    order = ["centralized_lr_sklearn", "centralized_lr_pytorch", "centralized_rf", "centralized_xgb", "centralized_mlp"]
    labels = ["LR (sklearn)", "LR (PyTorch)", "Random Forest", "XGBoost", "MLP (PyTorch)"]
    metrics = [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("f1", "F1-Score (t=0.5)"), ("recall", "Default Recall (t=0.5)")]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    x = np.arange(len(order))
    w = 0.36
    for ax, (m, mtitle) in zip(axes.flat, metrics):
        for offset, ds, dlabel, clr in [(-w / 2, "bnpl", "BNPL (Synthetic)", PALETTE["blue"]), (w / 2, "uci", "UCI Credit Card", PALETTE["orange"])]:
            sub = cent[cent["dataset"] == ds].set_index("model_name").reindex(order)
            means = sub[f"{m}_mean"].values
            stds = sub[f"{m}_std"].values
            ax.bar(x + offset, means, yerr=stds, width=w, capsize=3, color=clr, label=dlabel, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_title(mtitle)
        ax.set_ylim(0, 0.88)
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Centralized Machine Learning Performance Across Datasets (Mean ± SD, 10 Seeds)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig05_centralized_performance")


def plot_centralized_vs_federated(agg_df: pd.DataFrame) -> None:
    # Fig 06: Centralized vs Federated (matched LR and MLP) across BNPL & UCI
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    configs = [
        ("bnpl", "lr", "BNPL — Logistic Regression"),
        ("bnpl", "mlp", "BNPL — Multilayer Perceptron"),
        ("uci", "lr", "UCI — Logistic Regression"),
        ("uci", "mlp", "UCI — Multilayer Perceptron"),
    ]
    for ax, (ds, fam, title) in zip(axes.flat, configs):
        cent_m = "centralized_lr_pytorch" if fam == "lr" else "centralized_mlp"
        fed_m = f"fedavg_{fam}"
        regimes = ["centralized", "iid_k3", "iid_k5", "iid_k10", "non_iid_a0.3_k3", "non_iid_a0.3_k5", "non_iid_a0.3_k10"]
        rlabels = ["Centralized", "IID K=3", "IID K=5", "IID K=10", "Non-IID K=3", "Non-IID K=5", "Non-IID K=10"]
        if ds == "bnpl":
            regimes.append("geo_k6")
            rlabels.append("Geo K=6")

        sub = agg_df[(agg_df["dataset"] == ds) & (agg_df["model_name"].isin([cent_m, fed_m]))].set_index("regime").reindex(regimes)
        x = np.arange(len(regimes))
        w = 0.36
        ax.bar(x - w / 2, sub["roc_auc_mean"], yerr=sub["roc_auc_std"], width=w, capsize=3, color=PALETTE["blue"], label="ROC-AUC")
        ax.bar(x + w / 2, sub["pr_auc_mean"], yerr=sub["pr_auc_std"], width=w, capsize=3, color=PALETTE["green"], label="PR-AUC")
        ax.axhline(sub.loc["centralized", "roc_auc_mean"], color=PALETTE["blue"], ls=":", lw=1.0, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(rlabels, rotation=22, ha="right")
        ax.set_ylim(0.30, 0.85)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.suptitle("Centralized vs. Federated (FedAvg) Predictive Performance (Mean ± SD, 10 Seeds)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig06_centralized_vs_federated")


def plot_iid_vs_noniid(agg_df: pd.DataFrame, parts_df: pd.DataFrame) -> None:
    # Fig 07: Left: Partition JSD heterogeneity; Right: IID vs Non-IID delta on ROC-AUC & Recall
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    # Panel A: Client heterogeneity (JSD)
    p_agg = parts_df.groupby(["dataset", "regime"])["jsd_from_global"].mean().reset_index()
    regs = ["iid_k5", "non_iid_a0.3_k3", "non_iid_a0.3_k5", "non_iid_a0.3_k10", "geo_k6"]
    rlabels = ["IID (K=5)", "Dir α=0.3 (K=3)", "Dir α=0.3 (K=5)", "Dir α=0.3 (K=10)", "BNPL Geo (K=6)"]
    x = np.arange(len(regs))
    w = 0.36
    b_vals = [p_agg[(p_agg["dataset"] == "bnpl") & (p_agg["regime"] == r)]["jsd_from_global"].mean() for r in regs]
    u_vals = [p_agg[(p_agg["dataset"] == "uci") & (p_agg["regime"] == r)]["jsd_from_global"].mean() if r != "geo_k6" else 0.0 for r in regs]
    axes[0].bar(x - w / 2, b_vals, width=w, color=PALETTE["blue"], label="BNPL")
    axes[0].bar(x[:-1] + w / 2, u_vals[:-1], width=w, color=PALETTE["orange"], label="UCI")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(rlabels, rotation=22, ha="right")
    axes[0].set_ylabel("Mean Client JSD (bits)")
    axes[0].set_title("A. Client Label Heterogeneity (JSD)")
    axes[0].legend(frameon=False)

    # Panel B & C: IID vs Non-IID for ROC-AUC and Recall across K=3,5,10
    for ax, metric, title in [
        (axes[1], "roc_auc", "B. IID vs. Non-IID ROC-AUC"),
        (axes[2], "recall", "C. IID vs. Non-IID Default Recall (t=0.5)"),
    ]:
        ks = [3, 5, 10]
        for ds, clr, marker in [("bnpl", PALETTE["blue"], "o"), ("uci", PALETTE["orange"], "s")]:
            for fam, ls in [("mlp", "-"), ("lr", "--")]:
                iid_y = [
                    agg_df[(agg_df["dataset"] == ds) & (agg_df["model_name"] == f"fedavg_{fam}") & (agg_df["regime"] == f"iid_k{k}")][f"{metric}_mean"].values[0]
                    for k in ks
                ]
                non_y = [
                    agg_df[(agg_df["dataset"] == ds) & (agg_df["model_name"] == f"fedavg_{fam}") & (agg_df["regime"] == f"non_iid_a0.3_k{k}")][f"{metric}_mean"].values[0]
                    for k in ks
                ]
                ax.plot(ks, iid_y, color=clr, linestyle=ls, marker=marker, label=f"{ds.upper()} {fam.upper()} IID")
                ax.plot(ks, non_y, color=clr, linestyle=ls, marker=marker, alpha=0.45, label=f"{ds.upper()} {fam.upper()} Non-IID")
        ax.set_xticks(ks)
        ax.set_xlabel("Number of Clients (K)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[2].legend(frameon=False, fontsize=7.5, ncol=2)
    fig.suptitle("Impact of Dirichlet Non-IID Label Skew (α = 0.3) vs. IID Partitioning", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig07_iid_vs_noniid")


def plot_client_count_comparison(agg_df: pd.DataFrame) -> None:
    # Fig 08: Client-count sensitivity K = 3, 5, 10
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    ks = [3, 5, 10]
    for ax, ds, dtitle in [(axes[0], "bnpl", "BNPL Dataset"), (axes[1], "uci", "UCI Credit Card Dataset")]:
        for fam, clr in [("mlp", PALETTE["blue"]), ("lr", PALETTE["vermillion"])]:
            for ptype, prefix, ls, mk in [("IID", "iid", "-", "o"), ("Non-IID (α=0.3)", "non_iid_a0.3", "--", "^")]:
                sub = agg_df[(agg_df["dataset"] == ds) & (agg_df["model_name"] == f"fedavg_{fam}") & (agg_df["regime"].isin([f"{prefix}_k{k}" for k in ks]))]
                sub = sub.sort_values("num_clients")
                ax.errorbar(
                    sub["num_clients"],
                    sub["roc_auc_mean"],
                    yerr=sub["roc_auc_std"],
                    color=clr,
                    linestyle=ls,
                    marker=mk,
                    capsize=3,
                    label=f"FedAvg-{fam.upper()} ({ptype})",
                )
        ax.set_xticks(ks)
        ax.set_xlabel("Number of Clients (K)")
        ax.set_title(dtitle)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Test ROC-AUC (Mean ± SD)")
    axes[1].legend(frameon=False, loc="lower left")
    fig.suptitle("Federated Client-Count Sensitivity Across K ∈ {3, 5, 10}", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig08_client_count_comparison")


def _compute_mean_curve(
    dataset: str, model_key: str, seeds: List[int], curve_type: str = "roc"
):
    grid = np.linspace(0.0, 1.0, 201)
    ys = []
    for s in seeds:
        npz_path = PREDICTIONS_DIR / f"{dataset}_{model_key}_seed{s}.npz"
        d = np.load(npz_path)
        y_t, p_t = d["y_test"], d["p_test"]
        if curve_type == "roc":
            fpr, tpr, _ = roc_curve(y_t, p_t)
            interp_y = np.interp(grid, fpr, tpr)
            interp_y[0] = 0.0
            ys.append(interp_y)
        else:
            prec, rec, _ = precision_recall_curve(y_t, p_t)
            # rec is descending -> reverse for np.interp
            interp_p = np.interp(grid, rec[::-1], prec[::-1])
            ys.append(interp_p)
    arr = np.vstack(ys)
    return grid, np.mean(arr, axis=0), np.std(arr, axis=0)


def plot_roc_and_pr_curves(all_df: pd.DataFrame, cfg: ExperimentConfig) -> None:
    models_to_plot = [
        ("centralized_xgb", "Centralized XGBoost", PALETTE["black"], "-"),
        ("centralized_mlp", "Centralized MLP", PALETTE["blue"], "-"),
        ("fedavg_mlp_iid_k5", "FedAvg-MLP (IID, K=5)", PALETTE["green"], "--"),
        ("fedavg_mlp_non_iid_a0.3_k5", "FedAvg-MLP (Non-IID α=0.3, K=5)", PALETTE["vermillion"], "-."),
        ("fedavg_lr_iid_k5", "FedAvg-LR (IID, K=5)", PALETTE["orange"], ":"),
    ]
    # Fig 09: ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, ds, title in [(axes[0], "bnpl", "BNPL Dataset"), (axes[1], "uci", "UCI Credit Card Dataset")]:
        for key, label, clr, ls in models_to_plot:
            gx, mean_y, std_y = _compute_mean_curve(ds, key, cfg.seeds, "roc")
            ax.plot(gx, mean_y, color=clr, linestyle=ls, lw=1.8, label=label)
            ax.fill_between(gx, np.clip(mean_y - std_y, 0, 1), np.clip(mean_y + std_y, 0, 1), color=clr, alpha=0.10)
        if ds == "bnpl":
            gx, mean_y, _ = _compute_mean_curve(ds, "fedavg_mlp_geo_k6", cfg.seeds, "roc")
            ax.plot(gx, mean_y, color=PALETTE["purple"], linestyle="--", lw=1.6, label="FedAvg-MLP (Geo, K=6)")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, lw=1.0)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(title)
        ax.legend(frameon=False, loc="lower right", fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle("Mean ROC Curves (±1 SD Across 10 Seeds)", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig09_roc_curves")

    # Fig 10: PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, ds, title, prev in [(axes[0], "bnpl", "BNPL Dataset", 0.3905), (axes[1], "uci", "UCI Credit Card Dataset", 0.2212)]:
        for key, label, clr, ls in models_to_plot:
            gx, mean_y, std_y = _compute_mean_curve(ds, key, cfg.seeds, "pr")
            ax.plot(gx, mean_y, color=clr, linestyle=ls, lw=1.8, label=label)
            ax.fill_between(gx, np.clip(mean_y - std_y, 0, 1), np.clip(mean_y + std_y, 0, 1), color=clr, alpha=0.10)
        if ds == "bnpl":
            gx, mean_y, _ = _compute_mean_curve(ds, "fedavg_mlp_geo_k6", cfg.seeds, "pr")
            ax.plot(gx, mean_y, color=PALETTE["purple"], linestyle="--", lw=1.6, label="FedAvg-MLP (Geo, K=6)")
        ax.axhline(prev, color="k", linestyle="--", alpha=0.45, lw=1.0, label=f"No-Skill Baseline ({prev:.2f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(title)
        ax.set_ylim(0, 1.0)
        ax.legend(frameon=False, loc="upper right", fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle("Mean Precision-Recall Curves (±1 SD Across 10 Seeds)", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig10_pr_curves")


def plot_confusion_matrices(all_df: pd.DataFrame) -> None:
    # Fig 11: Mean normalized confusion matrices at threshold=0.5 (2x4 grid: BNPL top, UCI bottom)
    panels = [
        ("bnpl", "centralized_xgb", "centralized", "BNPL: Cent. XGBoost"),
        ("bnpl", "centralized_mlp", "centralized", "BNPL: Cent. MLP"),
        ("bnpl", "fedavg_mlp", "iid_k5", "BNPL: FedAvg-MLP (IID K=5)"),
        ("bnpl", "fedavg_mlp", "non_iid_a0.3_k5", "BNPL: FedAvg-MLP (Non-IID K=5)"),
        ("uci", "centralized_xgb", "centralized", "UCI: Cent. XGBoost"),
        ("uci", "centralized_mlp", "centralized", "UCI: Cent. MLP"),
        ("uci", "fedavg_mlp", "iid_k5", "UCI: FedAvg-MLP (IID K=5)"),
        ("uci", "fedavg_mlp", "non_iid_a0.3_k5", "UCI: FedAvg-MLP (Non-IID K=5)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.4))
    for ax, (ds, mname, reg, title) in zip(axes.flat, panels):
        sub = all_df[(all_df["dataset"] == ds) & (all_df["model_name"] == mname) & (all_df["regime"] == reg)]
        cm = np.array([[sub["tn"].mean(), sub["fp"].mean()], [sub["fn"].mean(), sub["tp"].mean()]])
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        ann = np.empty_like(cm, dtype=object)
        for i in range(2):
            for j in range(2):
                ann[i, j] = f"{cm[i,j]:.0f}\n({100*cm_norm[i,j]:.1f}%)"
        sns.heatmap(cm_norm, annot=ann, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
        ax.set_title(title, fontsize=9.5)
    fig.suptitle("Mean Confusion Matrices at Decision Threshold t = 0.50 (Averaged Across 10 Seeds)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig11_confusion_matrices")


def plot_federated_convergence(rounds_df: pd.DataFrame) -> None:
    # Fig 12: Convergence trajectories (Val Loss and Val ROC-AUC vs Round)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
    reg_styles = [
        ("iid_k5", "IID (K=5)", PALETTE["blue"], "-"),
        ("non_iid_a0.3_k5", "Non-IID α=0.3 (K=5)", PALETTE["vermillion"], "--"),
        ("iid_k10", "IID (K=10)", PALETTE["green"], ":"),
        ("non_iid_a0.3_k10", "Non-IID α=0.3 (K=10)", PALETTE["orange"], "-."),
    ]
    for col_idx, (ds, dtitle) in enumerate([("bnpl", "BNPL"), ("uci", "UCI")]):
        for reg, rlabel, clr, ls in reg_styles + ([("geo_k6", "Geographic (K=6)", PALETTE["purple"], "-")] if ds == "bnpl" else []):
            sub = rounds_df[(rounds_df["dataset"] == ds) & (rounds_df["model_name"] == "fedavg_mlp") & (rounds_df["regime"] == reg)]
            grp = sub.groupby("round").agg(
                loss_m=("val_loss", "mean"),
                loss_s=("val_loss", "std"),
                auc_m=("val_roc_auc", "mean"),
                auc_s=("val_roc_auc", "std"),
            ).reset_index()
            axes[0, col_idx].plot(grp["round"], grp["loss_m"], color=clr, ls=ls, lw=1.6, label=rlabel)
            axes[0, col_idx].fill_between(grp["round"], grp["loss_m"] - grp["loss_s"].fillna(0), grp["loss_m"] + grp["loss_s"].fillna(0), color=clr, alpha=0.1)
            axes[1, col_idx].plot(grp["round"], grp["auc_m"], color=clr, ls=ls, lw=1.6, label=rlabel)
            axes[1, col_idx].fill_between(grp["round"], grp["auc_m"] - grp["auc_s"].fillna(0), grp["auc_m"] + grp["auc_s"].fillna(0), color=clr, alpha=0.1)
        axes[0, col_idx].set_title(f"{dtitle} — FedAvg-MLP Validation Loss")
        axes[1, col_idx].set_title(f"{dtitle} — FedAvg-MLP Validation ROC-AUC")
        axes[1, col_idx].set_xlabel("Communication Round")
        axes[0, col_idx].grid(alpha=0.25)
        axes[1, col_idx].grid(alpha=0.25)
    axes[0, 0].set_ylabel("Validation BCE Loss")
    axes[1, 0].set_ylabel("Validation ROC-AUC")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Federated Averaging Convergence Trajectories Across Communication Rounds (Mean ± SD)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig12_federated_convergence")


def plot_communication_overhead(comm_df: pd.DataFrame, agg_df: pd.DataFrame) -> None:
    # Fig 13: Transmitted MB across K & Model + ROC-AUC vs Communication Trade-off
    merged = pd.merge(
        comm_df.groupby(["dataset", "model_name", "regime", "partition_type", "num_clients"])["total_mb_executed"].agg(["mean", "std"]).reset_index(),
        agg_df[agg_df["paradigm"] == "federated"][["dataset", "model_name", "regime", "roc_auc_mean"]],
        on=["dataset", "model_name", "regime"],
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    for ds, clr, mk in [("bnpl", PALETTE["blue"], "o"), ("uci", PALETTE["orange"], "s")]:
        sub_mlp = merged[(merged["dataset"] == ds) & (merged["model_name"] == "fedavg_mlp") & (merged["partition_type"] == "iid")].sort_values("num_clients")
        sub_lr = merged[(merged["dataset"] == ds) & (merged["model_name"] == "fedavg_lr") & (merged["partition_type"] == "iid")].sort_values("num_clients")
        axes[0].plot(sub_mlp["num_clients"], sub_mlp["mean"], color=clr, marker=mk, ls="-", label=f"{ds.upper()} FedAvg-MLP")
        axes[0].plot(sub_lr["num_clients"], sub_lr["mean"], color=clr, marker=mk, ls="--", label=f"{ds.upper()} FedAvg-LR")
    axes[0].set_xticks([3, 5, 10])
    axes[0].set_xlabel("Number of Clients (K)")
    axes[0].set_ylabel("Total Estimated Transmitted Payload (MiB)")
    axes[0].set_title("A. Uncompressed Float32 Payload vs. Client Count (IID)")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(alpha=0.25)

    for ds, clr in [("bnpl", PALETTE["blue"]), ("uci", PALETTE["orange"])]:
        s_lr = merged[(merged["dataset"] == ds) & (merged["model_name"] == "fedavg_lr")]
        s_mlp = merged[(merged["dataset"] == ds) & (merged["model_name"] == "fedavg_mlp")]
        axes[1].scatter(s_lr["mean"], s_lr["roc_auc_mean"], color=clr, marker="^", s=65, alpha=0.85, label=f"{ds.upper()} FedAvg-LR")
        axes[1].scatter(s_mlp["mean"], s_mlp["roc_auc_mean"], color=clr, marker="o", s=65, alpha=0.85, label=f"{ds.upper()} FedAvg-MLP")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Total Estimated Communication Payload (MiB, log scale)")
    axes[1].set_ylabel("Mean Test ROC-AUC")
    axes[1].set_title("B. Predictive Performance vs. Communication Budget")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(alpha=0.25)
    fig.suptitle("Theoretical Communication Overhead Analysis (Uncompressed Float32 Payloads)", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig13_communication_overhead")


def plot_client_level_performance(client_df: pd.DataFrame) -> None:
    # Fig 14: Client-level distribution of global FedAvg-MLP on local test slices + local models on global test
    sub = client_df[
        (client_df["model_name"] == "fedavg_mlp")
        & (client_df["regime"].isin(["iid_k5", "non_iid_a0.3_k5", "geo_k6"]))
    ].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, scope, title in [
        (axes[0], "global_model_on_client_test", "A. Global FedAvg-MLP on Local Client Test Slices"),
        (axes[1], "local_model_on_global_test", "B. Client Local Models on Global Held-Out Test Set"),
    ]:
        s2 = sub[sub["eval_scope"] == scope]
        sns.boxplot(
            data=s2,
            x="regime",
            y="roc_auc",
            hue="dataset",
            palette={"bnpl": PALETTE["blue"], "uci": PALETTE["orange"]},
            ax=ax,
        )
        ax.set_xlabel("Partition Regime")
        ax.set_ylabel("Client-Level ROC-AUC")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, title="Dataset")
    fig.suptitle("Client-Level Performance Dispersion Across Clients & Seeds (FedAvg-MLP)", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig14_client_level_performance")


def plot_interpretability() -> None:
    # Fig 15a & 15b: Top-10 XGBoost mean |SHAP| + Centralized vs FedAvg LR coefficient comparison
    for ds, stem, title in [
        ("bnpl", "fig15a_bnpl_interpretability", "BNPL Interpretability: XGBoost SHAP & FedAvg Weight Alignment"),
        ("uci", "fig15b_uci_interpretability", "UCI Interpretability: XGBoost SHAP & FedAvg Weight Alignment"),
    ]:
        shap_df = pd.read_csv(INTERP_DIR / f"{ds}_xgb_shap_summary.csv").head(10).iloc[::-1]
        coef_df = pd.read_csv(INTERP_DIR / f"{ds}_lr_coefficients.csv")

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        axes[0].barh(shap_df["feature"], shap_df["mean_abs_shap"], color=PALETTE["blue"])
        axes[0].set_xlabel("Mean |SHAP Value| (log-odds impact)")
        axes[0].set_title("A. Top-10 Features by XGBoost SHAP (Seed 42)")
        axes[0].grid(axis="x", alpha=0.25)

        top_feats = shap_df["feature"].tolist()[::-1][:8]
        c_grp = coef_df[coef_df["feature"].isin(top_feats)].groupby(["feature", "model"])["weight"].mean().reset_index()
        models_show = ["centralized_lr_pytorch", "fedavg_lr_iid_k5", "fedavg_lr_non_iid_a0.3_k5"]
        if ds == "bnpl":
            models_show.append("fedavg_lr_geo_k6")
        y_pos = np.arange(len(top_feats))
        bar_h = 0.20
        clrs = [PALETTE["black"], PALETTE["green"], PALETTE["vermillion"], PALETTE["purple"]]
        for idx_m, (m, clr) in enumerate(zip(models_show, clrs)):
            vals = [
                c_grp[(c_grp["feature"] == f) & (c_grp["model"] == m)]["weight"].values[0]
                for f in top_feats
            ]
            axes[1].barh(y_pos + (idx_m - 1.0) * bar_h, vals, height=bar_h, color=clr, label=m.replace("fedavg_lr_", "FedAvg ").replace("centralized_lr_pytorch", "Centralized PT"))
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(top_feats)
        axes[1].axvline(0, color="k", lw=0.8)
        axes[1].set_xlabel("Mean Standardized Coefficient (10 Seeds)")
        axes[1].set_title("B. LR vs. FedAvg Weight Alignment")
        axes[1].legend(frameon=False, fontsize=7.8)
        axes[1].grid(axis="x", alpha=0.25)

        fig.suptitle(title, y=1.02)
        fig.tight_layout()
        _save_fig(fig, stem)


def generate_all_figures(cfg: ExperimentConfig | None = None) -> List[Path]:
    """Generate all 15+ publication-quality PNG and PDF figures from saved artifacts."""
    cfg = cfg or ExperimentConfig()
    _configure_style()

    bnpl_raw = pd.read_excel(BNPL_RAW_PATH)
    uci_df = pd.read_csv(UCI_AUDITED_PATH)
    all_df = pd.read_csv(RESULTS_DIR / "all_experiment_results.csv")
    agg_df = pd.read_csv(RESULTS_DIR / "aggregated_summary.csv")
    rounds_df = pd.read_csv(RESULTS_DIR / "round_history.csv")
    comm_df = pd.read_csv(RESULTS_DIR / "communication_metrics.csv")
    client_df = pd.read_csv(RESULTS_DIR / "client_metrics.csv")
    parts_df = pd.read_csv(RESULTS_DIR / "client_partitions_summary.csv")

    plot_target_distributions(bnpl_raw, uci_df)
    plot_feature_distributions(bnpl_raw, uci_df)
    plot_correlation_heatmaps(bnpl_raw, uci_df)
    plot_centralized_performance(agg_df)
    plot_centralized_vs_federated(agg_df)
    plot_iid_vs_noniid(agg_df, parts_df)
    plot_client_count_comparison(agg_df)
    plot_roc_and_pr_curves(all_df, cfg)
    plot_confusion_matrices(all_df)
    plot_federated_convergence(rounds_df)
    plot_communication_overhead(comm_df, agg_df)
    plot_client_level_performance(client_df)
    plot_interpretability()

    return sorted(FIGURES_DIR.glob("*.png"))
