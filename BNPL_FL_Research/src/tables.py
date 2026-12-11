"""Stage 11: Programmatic generation of publication-quality CSV and LaTeX booktabs tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from .config import METADATA_DIR, RESULTS_DIR, TABLES_DIR


def _escape_tex(val: object) -> str:
    s = str(val)
    for old, new in [
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
    ]:
        s = s.replace(old, new)
    for u_sym, tex_sym in [
        ("±", "$\\pm$"),
        ("α", "$\\alpha$"),
        ("Δ", "$\\Delta$"),
    ]:
        s = s.replace(u_sym, tex_sym)
    return s


def _escape_caption(val: object) -> str:
    """Sanitize caption strings for LaTeX text mode without corrupting intentional symbols."""
    s = str(val)
    s = s.replace("1024^2", "$1024^2$")
    s = s.replace("±", "$\\pm$")
    s = s.replace("α", "$\\alpha$")
    s = s.replace("Δ", "$\\Delta$")
    s = s.replace("%", "\\%")
    s = s.replace("&", "\\&")
    s = s.replace("_", "\\_")
    return s


def _write_csv_and_tex(
    df: pd.DataFrame,
    stem: str,
    caption: str,
    label: str,
    col_align: str | None = None,
    resize: bool = True,
) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES_DIR / f"{stem}.csv", index=False)

    if col_align is None:
        col_align = "l" + "r" * (len(df.columns) - 1)

    headers = " & ".join(_escape_tex(c) for c in df.columns) + " \\\\"
    body_lines = []
    for _, row in df.iterrows():
        cells = [_escape_tex(row[c]) for c in df.columns]
        body_lines.append(" & ".join(cells) + " \\\\")
    body = "\n".join(body_lines)

    inner = f"""\\begin{{tabular}}{{{col_align}}}
\\toprule
{headers}
\\midrule
{body}
\\bottomrule
\\end{{tabular}}"""
    if resize:
        inner = f"\\resizebox{{\\textwidth}}{{!}}{{\n{inner}\n}}"

    safe_caption = _escape_caption(caption)
    tex = f"""\\begin{{table}}[H]
\\centering
\\caption{{{safe_caption}}}
\\label{{{label}}}
{inner}
\\end{{table}}
"""
    (TABLES_DIR / f"{stem}.tex").write_text(tex, encoding="utf-8")


def _fmt_ms(mean: float, std: float, decimals: int = 4) -> str:
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def generate_all_tables() -> List[Path]:
    """Generate all 11 publication-quality CSV and LaTeX tables from saved results."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    audit = json.loads((METADATA_DIR / "audit_summary.json").read_text(encoding="utf-8"))
    agg = pd.read_csv(RESULTS_DIR / "aggregated_summary.csv")
    stats = pd.read_csv(RESULTS_DIR / "statistical_tests.csv")
    comm = pd.read_csv(RESULTS_DIR / "communication_metrics.csv")
    parts = pd.read_csv(RESULTS_DIR / "client_partitions_summary.csv")

    # Table 1: Dataset Summary
    t1 = pd.DataFrame(
        [
            {
                "Dataset": "BNPL Credit Risk (Primary)",
                "Origin": "Kaggle (Synthetic)",
                "Records": f"{audit['bnpl']['rows']:,}",
                "Raw Cols": audit["bnpl"]["columns"],
                "Audited Features": "10 (22 encoded)",
                "Default Rate": f"{100*audit['bnpl']['target_rate']:.2f}%",
                "Missing": 0,
            },
            {
                "Dataset": "UCI Credit Card Default (Secondary)",
                "Origin": "Taiwan Bank (Real, 2005)",
                "Records": f"{audit['uci']['rows']:,}",
                "Raw Cols": audit["uci"]["columns"],
                "Audited Features": "23 (33 encoded)",
                "Default Rate": f"{100*audit['uci']['target_rate']:.2f}%",
                "Missing": 0,
            },
        ]
    )
    _write_csv_and_tex(
        t1,
        "tab01_dataset_summary",
        "Summary of primary synthetic BNPL and secondary historical UCI benchmark datasets.",
        "tab:dataset_summary",
        col_align="llrrrrr",
    )

    # Table 2: BNPL Leakage Audit Summary
    feat_dict = pd.read_csv(METADATA_DIR / "feature_dictionary.csv")
    bnpl_fd = feat_dict[feat_dict["dataset"] == "bnpl"][
        ["feature_name", "category", "available_at_prediction_time", "leakage_or_fairness_risk", "modeling_status"]
    ].rename(
        columns={
            "feature_name": "Feature",
            "category": "Type",
            "available_at_prediction_time": "Checkout Avail.",
            "leakage_or_fairness_risk": "Leakage Risk",
            "modeling_status": "Decision",
        }
    )
    _write_csv_and_tex(
        bnpl_fd,
        "tab02_bnpl_leakage_audit",
        "Feature-by-feature checkout availability and leakage audit for the BNPL dataset.",
        "tab:bnpl_leakage_audit",
        col_align="lllll",
    )

    # Table 3: Client Partition Heterogeneity
    p_grp = (
        parts.groupby(["dataset", "regime", "partition_type", "num_clients"])
        .agg(
            min_n=("train_samples", "min"),
            mean_n=("train_samples", "mean"),
            max_n=("train_samples", "max"),
            min_rate=("train_default_rate", "min"),
            max_rate=("train_default_rate", "max"),
            mean_jsd=("jsd_from_global", "mean"),
            mean_tv=("tv_from_global", "mean"),
        )
        .reset_index()
    )
    t3 = pd.DataFrame(
        {
            "Dataset": p_grp["dataset"].str.upper(),
            "Regime": p_grp["regime"],
            "K": p_grp["num_clients"],
            "Min n_k": p_grp["min_n"],
            "Mean n_k": p_grp["mean_n"].map(lambda v: f"{v:.1f}"),
            "Max n_k": p_grp["max_n"],
            "Min Def. Rate": p_grp["min_rate"].map(lambda v: f"{100*v:.2f}%"),
            "Max Def. Rate": p_grp["max_rate"].map(lambda v: f"{100*v:.2f}%"),
            "Mean JSD": p_grp["mean_jsd"].map(lambda v: f"{v:.5f}"),
            "Mean TV": p_grp["mean_tv"].map(lambda v: f"{v:.4f}"),
        }
    )
    _write_csv_and_tex(
        t3,
        "tab03_client_partition_heterogeneity",
        "Training client partition sizes (min/mean/max across 10 seeds), default-rate ranges, and label-skew heterogeneity.",
        "tab:client_heterogeneity",
        col_align="llrrrrrrrr",
    )

    def _perf_table(sub: pd.DataFrame, label_col_name: str, label_fn) -> pd.DataFrame:
        return pd.DataFrame(
            {
                label_col_name: [label_fn(r) for _, r in sub.iterrows()],
                "ROC-AUC": [_fmt_ms(r["roc_auc_mean"], r["roc_auc_std"]) for _, r in sub.iterrows()],
                "PR-AUC": [_fmt_ms(r["pr_auc_mean"], r["pr_auc_std"]) for _, r in sub.iterrows()],
                "Accuracy": [_fmt_ms(r["accuracy_mean"], r["accuracy_std"]) for _, r in sub.iterrows()],
                "Precision": [_fmt_ms(r["precision_mean"], r["precision_std"]) for _, r in sub.iterrows()],
                "Recall": [_fmt_ms(r["recall_mean"], r["recall_std"]) for _, r in sub.iterrows()],
                "F1-Score": [_fmt_ms(r["f1_mean"], r["f1_std"]) for _, r in sub.iterrows()],
                "Bal. Acc.": [_fmt_ms(r["balanced_accuracy_mean"], r["balanced_accuracy_std"]) for _, r in sub.iterrows()],
                "Specificity": [_fmt_ms(r["specificity_mean"], r["specificity_std"]) for _, r in sub.iterrows()],
                "Brier": [_fmt_ms(r["brier_score_mean"], r["brier_score_std"]) for _, r in sub.iterrows()],
                "ECE": [_fmt_ms(r["ece_mean"], r["ece_std"]) for _, r in sub.iterrows()],
            }
        )

    # Tables 4 & 6: Centralized Results
    cent_order = ["centralized_lr_sklearn", "centralized_lr_pytorch", "centralized_rf", "centralized_xgb", "centralized_mlp"]
    for ds, stem, tab_label, title in [
        ("bnpl", "tab04_bnpl_centralized_results", "tab:bnpl_centralized", "BNPL centralized baseline performance (mean ± SD across 10 seeds, threshold t = 0.50)."),
        ("uci", "tab06_uci_centralized_results", "tab:uci_centralized", "UCI credit-card centralized baseline performance (mean ± SD across 10 seeds, threshold t = 0.50)."),
    ]:
        sub = agg[(agg["dataset"] == ds) & (agg["paradigm"] == "centralized")].set_index("model_name").reindex(cent_order).reset_index()
        t_df = _perf_table(sub, "Model", lambda r: r["model_name"].replace("centralized_", "").upper())
        _write_csv_and_tex(t_df, stem, title, tab_label, col_align="lrrrrrrrrrr")

    # Tables 5 & 7: Federated Results
    for ds, stem, tab_label, title in [
        ("bnpl", "tab05_bnpl_federated_results", "tab:bnpl_federated", "BNPL FedAvg performance across client distributions and counts (mean ± SD across 10 seeds, t = 0.50)."),
        ("uci", "tab07_uci_federated_results", "tab:uci_federated", "UCI credit-card FedAvg performance across client distributions and counts (mean ± SD across 10 seeds, t = 0.50)."),
    ]:
        sub = agg[(agg["dataset"] == ds) & (agg["paradigm"] == "federated")].copy()
        t_df = _perf_table(sub, "Model / Regime", lambda r: f"{r['model_name']} ({r['regime']})")
        _write_csv_and_tex(t_df, stem, title, tab_label, col_align="lrrrrrrrrrr")

    # Table 8: Statistical Tests (Primary ROC-AUC)
    st_sub = stats[stats["metric"] == "roc_auc"].copy()
    t8 = pd.DataFrame(
        {
            "Dataset": st_sub["dataset"].str.upper(),
            "Group": st_sub["comparison_group"],
            "Comparison": st_sub["comparison_label"],
            "Mean Diff": st_sub["mean_diff"].map(lambda v: f"{v:+.4f}"),
            "Med Diff": st_sub["median_diff"].map(lambda v: f"{v:+.4f}"),
            "W": st_sub["wilcoxon_stat"].map(lambda v: f"{v:.1f}"),
            "Raw p": st_sub["p_value"].map(lambda v: f"{v:.4f}"),
            "Micro Holm p": st_sub["p_adjusted_holm"].map(lambda v: f"{v:.4f}"),
            "Grp Holm p": st_sub["p_adjusted_holm_group"].map(lambda v: f"{v:.4f}"),
            "r_rb": st_sub["rank_biserial_r"].map(lambda v: f"{v:+.3f}"),
            "Sig (Grp)": np.where(st_sub["significant_holm_group_05"], "Yes", "No"),
        }
    )
    _write_csv_and_tex(
        t8,
        "tab08_statistical_tests",
        "Paired two-sided Wilcoxon signed-rank tests on ROC-AUC (n = 10 seeds) with micro-family and broader group-level Holm-Bonferroni corrections and rank-biserial effect size.",
        "tab:statistical_tests",
        col_align="lllrrrrrrrc",
    )

    # Table 9: Communication Overhead
    c_grp = (
        comm.groupby(["dataset", "model_name", "regime", "num_clients", "param_count", "payload_bytes_float32"])
        .agg(
            rounds_m=("rounds_executed", "mean"),
            rounds_s=("rounds_executed", "std"),
            best_r_m=("rounds_to_best", "mean"),
            mb_m=("total_mb_executed", "mean"),
            mb_s=("total_mb_executed", "std"),
            time_m=("wall_clock_seconds", "mean"),
        )
        .reset_index()
    )
    t9 = pd.DataFrame(
        {
            "Dataset": c_grp["dataset"].str.upper(),
            "Model": c_grp["model_name"],
            "Regime": c_grp["regime"],
            "Params": c_grp["param_count"],
            "Msg KiB": (c_grp["payload_bytes_float32"] / 1024.0).map(lambda v: f"{v:.2f}"),
            "Rounds": [f"{r['rounds_m']:.1f} ± {r['rounds_s']:.1f}" for _, r in c_grp.iterrows()],
            "Best Rd": c_grp["best_r_m"].map(lambda v: f"{v:.1f}"),
            "Total MiB": [f"{r['mb_m']:.3f} ± {r['mb_s']:.3f}" for _, r in c_grp.iterrows()],
            "Sim Time (s)": c_grp["time_m"].map(lambda v: f"{v:.2f}"),
        }
    )
    _write_csv_and_tex(
        t9,
        "tab09_communication_overhead",
        "Theoretical uncompressed float32 communication overhead (binary KiB/MiB, 1 MiB = 1024^2 bytes) and sequential workstation simulation time across federated configurations (mean ± SD, 10 seeds).",
        "tab:communication_overhead",
        col_align="lllrrrrrr",
    )

    # Table 10: Cross-Domain Synthesis (Cent MLP vs FedAvg MLP IID K=5 vs Non-IID K=5)
    synth_rows = []
    for ds in ["bnpl", "uci"]:
        c_mlp = agg[(agg["dataset"] == ds) & (agg["model_name"] == "centralized_mlp")].iloc[0]
        f_iid = agg[(agg["dataset"] == ds) & (agg["model_name"] == "fedavg_mlp") & (agg["regime"] == "iid_k5")].iloc[0]
        f_non = agg[(agg["dataset"] == ds) & (agg["model_name"] == "fedavg_mlp") & (agg["regime"] == "non_iid_a0.3_k5")].iloc[0]
        synth_rows.append(
            {
                "Dataset": ds.upper(),
                "Cent. MLP AUC": f"{c_mlp['roc_auc_mean']:.4f}",
                "FedAvg IID K=5 AUC": f"{f_iid['roc_auc_mean']:.4f}",
                "FedAvg Non-IID K=5 AUC": f"{f_non['roc_auc_mean']:.4f}",
                "Delta (Non-IID - Cent)": f"{f_non['roc_auc_mean'] - c_mlp['roc_auc_mean']:+.4f}",
                "Cent. Recall": f"{c_mlp['recall_mean']:.4f}",
                "Non-IID Recall": f"{f_non['recall_mean']:.4f}",
            }
        )
    t10 = pd.DataFrame(synth_rows)
    _write_csv_and_tex(
        t10,
        "tab10_cross_domain_synthesis",
        "Cross-domain trend synthesis comparing Centralized MLP against FedAvg-MLP (IID and Non-IID K = 5) on BNPL and UCI.",
        "tab:cross_domain_synthesis",
        col_align="lrrrrrr",
    )

    # Table 11: Threshold 0.50 vs Validation-Selected F1-Optimal Threshold Comparison
    key_models = [
        ("bnpl", "centralized_xgb", "centralized"),
        ("bnpl", "centralized_mlp", "centralized"),
        ("bnpl", "fedavg_mlp", "iid_k5"),
        ("bnpl", "fedavg_mlp", "non_iid_a0.3_k5"),
        ("bnpl", "fedavg_mlp", "geo_k6"),
        ("uci", "centralized_xgb", "centralized"),
        ("uci", "centralized_mlp", "centralized"),
        ("uci", "fedavg_mlp", "iid_k5"),
        ("uci", "fedavg_mlp", "non_iid_a0.3_k5"),
    ]
    t11_rows = []
    for ds, mname, reg in key_models:
        r = agg[(agg["dataset"] == ds) & (agg["model_name"] == mname) & (agg["regime"] == reg)].iloc[0]
        t11_rows.append(
            {
                "Dataset": ds.upper(),
                "Model / Regime": f"{mname} ({reg})",
                "F1 (t=0.50)": _fmt_ms(r["f1_mean"], r["f1_std"]),
                "Prec (t=0.50)": _fmt_ms(r["precision_mean"], r["precision_std"]),
                "Rec (t=0.50)": _fmt_ms(r["recall_mean"], r["recall_std"]),
                "Mean t*": f"{r['val_opt_threshold_mean']:.2f}",
                "F1 (Val-Opt)": _fmt_ms(r["opt_f1_mean"], r["opt_f1_std"]),
                "Prec (Val-Opt)": _fmt_ms(r["opt_precision_mean"], r["opt_precision_std"]),
                "Rec (Val-Opt)": _fmt_ms(r["opt_recall_mean"], r["opt_recall_std"]),
            }
        )
    t11 = pd.DataFrame(t11_rows)
    _write_csv_and_tex(
        t11,
        "tab11_threshold_comparison",
        "Comparison of F1-score, precision, and recall at standard threshold t = 0.50 versus validation-selected F1-optimal thresholds t*.",
        "tab:threshold_comparison",
        col_align="llrrrrrrr",
    )

    return sorted(TABLES_DIR.glob("*.tex"))
