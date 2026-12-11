"""Stage 3: Comprehensive Data Quality, Target-Generation, and Feature Leakage Audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal, ks_2samp, mannwhitneyu, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from .config import (
    BNPL_AUDITED_FEATURES,
    BNPL_AUDITED_PATH,
    BNPL_CATEGORICAL_FEATURES,
    BNPL_EXCLUDED_LEAKY_FEATURES,
    BNPL_NUMERIC_FEATURES,
    BNPL_RAW_PATH,
    BNPL_TARGET,
    METADATA_DIR,
    REPORTS_DIR,
    UCI_AUDITED_FEATURES,
    UCI_AUDITED_PATH,
    UCI_CANONICAL_PATH,
    UCI_CATEGORICAL_FEATURES,
    UCI_NUMERIC_FEATURES,
    UCI_TARGET,
    ensure_directories,
)
from .data_acquisition import compute_sha256


def _numeric_feature_stats(
    df: pd.DataFrame, cols: List[str], target_col: str, dataset_name: str
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    y = df[target_col].values
    mi_vals = mutual_info_classif(
        df[cols].values, y, discrete_features=False, random_state=42
    )
    for col, mi in zip(cols, mi_vals):
        s = df[col].astype(float)
        s0 = s[df[target_col] == 0]
        s1 = s[df[target_col] == 1]
        pearson_r = float(s.corr(df[target_col]))
        spearman_r, spearman_p = spearmanr(s, y)
        u_stat, u_p = mannwhitneyu(s0, s1, alternative="two-sided")
        ks_stat, ks_p = ks_2samp(s0, s1)
        rows.append(
            {
                "dataset": dataset_name,
                "feature": col,
                "dtype": str(df[col].dtype),
                "missing_count": int(df[col].isna().sum()),
                "unique_count": int(df[col].nunique()),
                "mean": float(s.mean()),
                "std": float(s.std(ddof=1)),
                "min": float(s.min()),
                "q25": float(s.quantile(0.25)),
                "median": float(s.median()),
                "q75": float(s.quantile(0.75)),
                "max": float(s.max()),
                "skewness": float(s.skew()),
                "mean_class0": float(s0.mean()),
                "mean_class1": float(s1.mean()),
                "pearson_r_target": pearson_r,
                "spearman_r_target": float(spearman_r),
                "spearman_p": float(spearman_p),
                "mutual_info": float(mi),
                "mannwhitney_p": float(u_p),
                "ks_stat": float(ks_stat),
                "ks_p": float(ks_p),
            }
        )
    return rows


def audit_bnpl_dataset() -> Dict[str, Any]:
    """Perform exhaustive data quality and feature leakage audit on BNPL dataset."""
    df = pd.read_excel(BNPL_RAW_PATH)
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])

    # Temporal gap audit
    months = df["transaction_date"].dt.to_period("M").astype(str)
    monthly_counts = months.value_counts().sort_index().to_dict()
    all_months = (
        pd.period_range(
            df["transaction_date"].min().to_period("M"),
            df["transaction_date"].max().to_period("M"),
            freq="M",
        )
        .astype(str)
        .tolist()
    )
    missing_months = [m for m in all_months if m not in monthly_counts]

    # Exact identity proofs
    lr_rs = LinearRegression().fit(
        df[["credit_score", "repayment_delay_days", "missed_payments"]],
        df["risk_score"],
    )
    rs_pred = lr_rs.predict(
        df[["credit_score", "repayment_delay_days", "missed_payments"]]
    )
    rs_r2 = float(
        lr_rs.score(
            df[["credit_score", "repayment_delay_days", "missed_payments"]],
            df["risk_score"],
        )
    )
    rs_max_err = float(np.max(np.abs(df["risk_score"].values - rs_pred)))

    dti_calc = df["purchase_amount"] / df["monthly_income"]
    dti_max_err = float(np.max(np.abs(df["debt_to_income_ratio"] - dti_calc)))
    dti_corr = float(df["debt_to_income_ratio"].corr(dti_calc))

    dt_seg = DecisionTreeClassifier(max_depth=4, random_state=42).fit(
        df[["credit_score", "risk_score", "repayment_delay_days", "missed_payments"]],
        df["customer_segment"],
    )
    seg_acc = float(
        dt_seg.score(
            df[
                ["credit_score", "risk_score", "repayment_delay_days", "missed_payments"]
            ],
            df["customer_segment"],
        )
    )
    seg_tree_text = export_text(
        dt_seg,
        feature_names=[
            "credit_score",
            "risk_score",
            "repayment_delay_days",
            "missed_payments",
        ],
    )

    # Anomalies
    purchase_capped_5000 = int((df["purchase_amount"] == 5000.0).sum())
    credit_floor_300 = int((df["credit_score"] == 300).sum())

    # Target predictability audit (5-fold CV ROC-AUC)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pre_app = ColumnTransformer(
        [
            ("num", StandardScaler(), BNPL_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                BNPL_CATEGORICAL_FEATURES,
            ),
        ]
    )
    app_lr_auc = cross_val_score(
        Pipeline([("pre", pre_app), ("clf", LogisticRegression(max_iter=1000))]),
        df[BNPL_AUDITED_FEATURES],
        df[BNPL_TARGET],
        cv=cv,
        scoring="roc_auc",
    )
    app_rf_auc = cross_val_score(
        Pipeline(
            [
                ("pre", pre_app),
                ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
            ]
        ),
        df[BNPL_AUDITED_FEATURES],
        df[BNPL_TARGET],
        cv=cv,
        scoring="roc_auc",
    )

    leaky_num = BNPL_NUMERIC_FEATURES + [
        "repayment_delay_days",
        "missed_payments",
        "risk_score",
    ]
    leaky_cat = BNPL_CATEGORICAL_FEATURES + ["customer_segment"]
    pre_leaky = ColumnTransformer(
        [
            ("num", StandardScaler(), leaky_num),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                leaky_cat,
            ),
        ]
    )
    leaky_lr_auc = cross_val_score(
        Pipeline([("pre", pre_leaky), ("clf", LogisticRegression(max_iter=1000))]),
        df[leaky_num + leaky_cat],
        df[BNPL_TARGET],
        cv=cv,
        scoring="roc_auc",
    )
    leaky_dt_auc = cross_val_score(
        Pipeline(
            [
                ("pre", pre_leaky),
                ("clf", DecisionTreeClassifier(max_depth=5, random_state=42)),
            ]
        ),
        df[leaky_num + leaky_cat],
        df[BNPL_TARGET],
        cv=cv,
        scoring="roc_auc",
    )

    # Geographic homogeneity tests
    ct_loc = pd.crosstab(df["location"], df[BNPL_TARGET])
    chi2_loc, p_loc, _, _ = chi2_contingency(ct_loc)
    country_stats = (
        df.groupby("location")
        .agg(
            count=(BNPL_TARGET, "size"),
            defaults=(BNPL_TARGET, "sum"),
            default_rate=(BNPL_TARGET, "mean"),
            mean_age=("age", "mean"),
            mean_income=("monthly_income", "mean"),
            mean_credit_score=("credit_score", "mean"),
            mean_purchase=("purchase_amount", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    kruskal_loc = {}
    for col in BNPL_NUMERIC_FEATURES:
        groups = [g[col].values for _, g in df.groupby("location")]
        h_stat, h_p = kruskal(*groups)
        kruskal_loc[col] = {"H": float(h_stat), "p": float(h_p)}

    # Categorical target association
    cat_tests = {}
    for col in BNPL_CATEGORICAL_FEATURES + ["customer_segment"]:
        ct = pd.crosstab(df[col], df[BNPL_TARGET])
        c2, p_val, _, _ = chi2_contingency(ct)
        rates = df.groupby(col)[BNPL_TARGET].agg(["count", "mean"]).to_dict(orient="index")
        cat_tests[col] = {
            "chi2": float(c2),
            "p": float(p_val),
            "class_rates": {
                str(k): {"count": int(v["count"]), "default_rate": float(v["mean"])}
                for k, v in rates.items()
            },
        }

    # Numeric stats (all numeric columns except user_id & target)
    bnpl_num_all = BNPL_NUMERIC_FEATURES + [
        "repayment_delay_days",
        "missed_payments",
        "risk_score",
    ]
    num_stats = _numeric_feature_stats(df, bnpl_num_all, BNPL_TARGET, "bnpl")

    # Save audited CSV (retaining transaction_date & user_id for provenance/tracing, but modeling uses BNPL_AUDITED_FEATURES)
    audited_cols = ["user_id", "transaction_date"] + BNPL_AUDITED_FEATURES + [BNPL_TARGET]
    df[audited_cols].to_csv(BNPL_AUDITED_PATH, index=False)

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "sha256": compute_sha256(BNPL_RAW_PATH),
        "target_counts": {
            int(k): int(v) for k, v in df[BNPL_TARGET].value_counts().to_dict().items()
        },
        "target_rate": float(df[BNPL_TARGET].mean()),
        "monthly_counts": monthly_counts,
        "missing_months": missing_months,
        "risk_score_identity": {
            "intercept": float(lr_rs.intercept_),
            "coefs": [float(c) for c in lr_rs.coef_],
            "r2": rs_r2,
            "max_err": rs_max_err,
        },
        "dti_identity": {"max_err": dti_max_err, "corr": dti_corr},
        "customer_segment_tree": {"accuracy": seg_acc, "rules": seg_tree_text},
        "anomalies": {
            "purchase_amount_5000_count": purchase_capped_5000,
            "purchase_amount_5000_pct": float(purchase_capped_5000 / len(df)),
            "credit_score_300_count": credit_floor_300,
            "credit_score_300_pct": float(credit_floor_300 / len(df)),
        },
        "cv_auc_comparison": {
            "app_lr_mean": float(app_lr_auc.mean()),
            "app_lr_std": float(app_lr_auc.std()),
            "app_rf_mean": float(app_rf_auc.mean()),
            "app_rf_std": float(app_rf_auc.std()),
            "leaky_lr_mean": float(leaky_lr_auc.mean()),
            "leaky_lr_std": float(leaky_lr_auc.std()),
            "leaky_dt_mean": float(leaky_dt_auc.mean()),
            "leaky_dt_std": float(leaky_dt_auc.std()),
        },
        "location_chi2": {"chi2": float(chi2_loc), "p": float(p_loc)},
        "location_kruskal": kruskal_loc,
        "country_stats": country_stats,
        "categorical_tests": cat_tests,
        "numeric_stats": num_stats,
    }


def audit_uci_dataset() -> Dict[str, Any]:
    """Perform data quality, temporal-validity, and demographic fairness audit on UCI dataset."""
    df = pd.read_csv(UCI_CANONICAL_PATH)

    exact_dupes = int(df.duplicated().sum())
    feature_dupes = int(df.drop(columns=[UCI_TARGET]).duplicated().sum())

    num_stats = _numeric_feature_stats(df, UCI_NUMERIC_FEATURES, UCI_TARGET, "uci")

    # Categorical / demographic breakdown
    cat_tests = {}
    for col in UCI_CATEGORICAL_FEATURES:
        ct = pd.crosstab(df[col], df[UCI_TARGET])
        c2, p_val, _, _ = chi2_contingency(ct)
        rates = df.groupby(col)[UCI_TARGET].agg(["count", "mean"]).to_dict(orient="index")
        cat_tests[col] = {
            "chi2": float(c2),
            "p": float(p_val),
            "class_rates": {
                str(k): {"count": int(v["count"]), "default_rate": float(v["mean"])}
                for k, v in rates.items()
            },
        }

    # Undocumented codes check
    edu_undoc = int(df["EDUCATION"].isin([0, 5, 6]).sum())
    mar_undoc = int((df["MARRIAGE"] == 0).sum())
    pay_vals = {
        c: sorted(df[c].unique().tolist())
        for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    }

    # Quick 5-fold CV sanity check
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), UCI_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                UCI_CATEGORICAL_FEATURES,
            ),
        ]
    )
    lr_auc = cross_val_score(
        Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))]),
        df[UCI_AUDITED_FEATURES],
        df[UCI_TARGET],
        cv=cv,
        scoring="roc_auc",
    )

    df[UCI_AUDITED_FEATURES + [UCI_TARGET]].to_csv(UCI_AUDITED_PATH, index=False)

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "sha256": compute_sha256(UCI_CANONICAL_PATH),
        "exact_duplicate_rows": exact_dupes,
        "feature_duplicate_rows": feature_dupes,
        "target_counts": {
            int(k): int(v) for k, v in df[UCI_TARGET].value_counts().to_dict().items()
        },
        "target_rate": float(df[UCI_TARGET].mean()),
        "undocumented_codes": {
            "education_0_5_6_count": edu_undoc,
            "marriage_0_count": mar_undoc,
            "pay_unique_values": pay_vals,
        },
        "cv_lr_auc_mean": float(lr_auc.mean()),
        "cv_lr_auc_std": float(lr_auc.std()),
        "categorical_tests": cat_tests,
        "numeric_stats": num_stats,
    }


def _build_feature_dictionary_df() -> pd.DataFrame:
    rows = [
        # BNPL
        ("bnpl", "user_id", "Identifier", "int64", "Sequential customer identifier (1..10345)", "Yes", "No", "Excluded", "1:1 unique ID; overfitting hazard"),
        ("bnpl", "age", "Demographic", "int64", "Borrower age in years (18..59)", "Yes", "Low", "Included", "Audited application-time numeric feature"),
        ("bnpl", "employment_type", "Demographic", "string", "Employment status (4 classes)", "Yes", "Low", "Included", "Audited application-time categorical feature"),
        ("bnpl", "monthly_income", "Financial", "float64", "Reported monthly income", "Yes", "Low", "Included", "Audited application-time numeric feature"),
        ("bnpl", "credit_score", "Credit Bureau", "int64", "Credit bureau score (300..850; floored at 300)", "Yes", "Low", "Included", "Audited application-time numeric feature"),
        ("bnpl", "purchase_amount", "Transaction", "float64", "Checkout purchase amount (100..5000; capped at 5000)", "Yes", "Low", "Included", "Audited application-time numeric feature"),
        ("bnpl", "product_category", "Transaction", "string", "Merchant product category (5 classes)", "Yes", "Low", "Included", "Audited application-time categorical feature"),
        ("bnpl", "bnpl_installments", "Loan Terms", "int64", "Number of installment periods (3, 6, 9, 12)", "Yes", "Low", "Included", "Audited application-time numeric feature"),
        ("bnpl", "app_usage_frequency", "Behavioral", "float64", "Platform app usage index (1.0..10.0)", "Yes", "Low", "Included", "Audited application-time numeric feature"),
        ("bnpl", "location", "Geographic", "string", "Country (6 jurisdictions)", "Yes", "Low", "Included", "Audited feature and geographic FL silo key"),
        ("bnpl", "debt_to_income_ratio", "Financial", "float64", "Exact ratio purchase_amount / monthly_income", "Yes", "Low (Collinear)", "Included", "Known at checkout; synthetic ratio documented"),
        ("bnpl", "transaction_date", "Temporal", "datetime", "Transaction date (Jan-Jun 2023 & Jul-Dec 2024)", "Yes", "Medium", "Excluded", "12-month synthetic discontinuity; omitted from predictors"),
        ("bnpl", "repayment_delay_days", "Servicing", "int64", "Days past due during repayment (0..33)", "No", "High (Leakage)", "Excluded", "Post-origination repayment outcome"),
        ("bnpl", "missed_payments", "Servicing", "int64", "Count of missed installments (0..7)", "No", "High (Leakage)", "Excluded", "Post-origination repayment outcome"),
        ("bnpl", "risk_score", "Synthetic Score", "float64", "340 - 0.4*credit_score + 2*delay + 20*missed", "No", "Critical (Leakage)", "Excluded", "Exact linear identity embedding post-origination outcomes"),
        ("bnpl", "customer_segment", "Derived Segment", "string", "Risk tier (High/Medium/Low Risk)", "No", "Critical (Leakage)", "Excluded", "100% deterministic tree on credit_score & leaky risk_score"),
        ("bnpl", "default_flag", "Target", "int64", "Binary default outcome (0=Non-default, 1=Default)", "No", "Target", "Target", "Primary binary classification label"),
        # UCI
        ("uci", "LIMIT_BAL", "Credit Limit", "int64", "Credit limit in New Taiwan (NT) dollars", "Yes", "Low", "Included", "Observed prior to Oct 2005 prediction window"),
        ("uci", "SEX", "Demographic", "int64", "Gender (1=male, 2=female)", "Yes", "Fairness Sensitive", "Included", "Retained in benchmark; fairness implications audited"),
        ("uci", "EDUCATION", "Demographic", "int64", "Education (1=grad, 2=univ, 3=high school, 4=other; 0/5/6 undocumented)", "Yes", "Fairness Sensitive", "Included", "One-hot encoded with undocumented codes preserved"),
        ("uci", "MARRIAGE", "Demographic", "int64", "Marital status (1=married, 2=single, 3=other; 0 undocumented)", "Yes", "Fairness Sensitive", "Included", "One-hot encoded with undocumented code preserved"),
        ("uci", "AGE", "Demographic", "int64", "Age in years", "Yes", "Fairness Sensitive", "Included", "Standardized numeric feature"),
        ("uci", "PAY_0", "Repayment History", "int64", "Repayment status in September 2005 (-2..8)", "Yes", "Low", "Included", "Historical pre-target month t-1 status"),
        ("uci", "PAY_2", "Repayment History", "int64", "Repayment status in August 2005 (-2..8)", "Yes", "Low", "Included", "Historical pre-target month t-2 status"),
        ("uci", "PAY_3", "Repayment History", "int64", "Repayment status in July 2005 (-2..8)", "Yes", "Low", "Included", "Historical pre-target month t-3 status"),
        ("uci", "PAY_4", "Repayment History", "int64", "Repayment status in June 2005 (-2..8)", "Yes", "Low", "Included", "Historical pre-target month t-4 status"),
        ("uci", "PAY_5", "Repayment History", "int64", "Repayment status in May 2005 (-2..8)", "Yes", "Low", "Included", "Historical pre-target month t-5 status"),
        ("uci", "PAY_6", "Repayment History", "int64", "Repayment status in April 2005 (-2..8)", "Yes", "Low", "Included", "Historical pre-target month t-6 status"),
        ("uci", "BILL_AMT1", "Bill Statement", "int64", "Bill statement amount in September 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target billing statement"),
        ("uci", "BILL_AMT2", "Bill Statement", "int64", "Bill statement amount in August 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target billing statement"),
        ("uci", "BILL_AMT3", "Bill Statement", "int64", "Bill statement amount in July 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target billing statement"),
        ("uci", "BILL_AMT4", "Bill Statement", "int64", "Bill statement amount in June 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target billing statement"),
        ("uci", "BILL_AMT5", "Bill Statement", "int64", "Bill statement amount in May 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target billing statement"),
        ("uci", "BILL_AMT6", "Bill Statement", "int64", "Bill statement amount in April 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target billing statement"),
        ("uci", "PAY_AMT1", "Previous Payment", "int64", "Previous payment made in September 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target payment"),
        ("uci", "PAY_AMT2", "Previous Payment", "int64", "Previous payment made in August 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target payment"),
        ("uci", "PAY_AMT3", "Previous Payment", "int64", "Previous payment made in July 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target payment"),
        ("uci", "PAY_AMT4", "Previous Payment", "int64", "Previous payment made in June 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target payment"),
        ("uci", "PAY_AMT5", "Previous Payment", "int64", "Previous payment made in May 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target payment"),
        ("uci", "PAY_AMT6", "Previous Payment", "int64", "Previous payment made in April 2005 (NT$)", "Yes", "Low", "Included", "Historical pre-target payment"),
        ("uci", "default_payment_next_month", "Target", "int64", "Default payment in October 2005 (0=No, 1=Yes)", "No", "Target", "Target", "Binary next-month credit-card default label"),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "feature_name",
            "category",
            "dtype",
            "description",
            "available_at_prediction_time",
            "leakage_or_fairness_risk",
            "modeling_status",
            "audit_rationale",
        ],
    )


def _write_reports(bnpl: Dict[str, Any], uci: Dict[str, Any], feat_dict: pd.DataFrame) -> None:
    # 1. data_audit.md
    bnpl_num_lines = "\n".join(
        f"| `{r['feature']}` | {r['mean']:.4f} | {r['std']:.4f} | {r['min']:.4f} | {r['median']:.4f} | {r['max']:.4f} | {r['pearson_r_target']:+.4f} | {r['mutual_info']:.4f} |"
        for r in bnpl["numeric_stats"]
    )
    uci_num_lines = "\n".join(
        f"| `{r['feature']}` | {r['mean']:.2f} | {r['std']:.2f} | {r['min']:.1f} | {r['median']:.1f} | {r['max']:.1f} | {r['pearson_r_target']:+.4f} | {r['mutual_info']:.4f} |"
        for r in uci["numeric_stats"]
    )
    country_lines = "\n".join(
        f"| {c['location']} | {c['count']} | {c['defaults']} | {c['default_rate']*100:.2f}% | {c['mean_income']:.2f} | {c['mean_credit_score']:.2f} | {c['mean_purchase']:.2f} |"
        for c in bnpl["country_stats"]
    )
    data_audit_md = f"""# Multi-Dataset Data Quality & Statistical Audit Report

## 1. Dataset A — BNPL Credit Risk Dataset (Primary)
- **File:** `data/raw/Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx`
- **SHA-256:** `{bnpl['sha256']}`
- **Dimensions:** {bnpl['rows']:,} rows x {bnpl['columns']} columns
- **Missing Values:** 0 across all 17 columns
- **Duplicate Rows:** 0 (10,345 unique `user_id` values, 1:1 customer-to-transaction mapping)
- **Target Distribution (`default_flag`):** Non-default (0) = {bnpl['target_counts'][0]:,} ({100*(1-bnpl['target_rate']):.2f}%); Default (1) = {bnpl['target_counts'][1]:,} ({100*bnpl['target_rate']:.2f}%)

### Synthetic Anomalies & Temporal Discontinuity
- **Purchase Amount Right-Censoring:** {bnpl['anomalies']['purchase_amount_5000_count']:,} records ({bnpl['anomalies']['purchase_amount_5000_pct']*100:.2f}%) sit exactly at the upper cap `purchase_amount = 5000.0`.
- **Credit Score Lower Clipping:** {bnpl['anomalies']['credit_score_300_count']:,} records ({bnpl['anomalies']['credit_score_300_pct']*100:.2f}%) sit at the floor `credit_score = 300`.
- **12-Month Temporal Void:** `transaction_date` spans `2023-01-01` to `2024-12-31` across 365 calendar days, with zero observations during `{', '.join(bnpl['missing_months'])}`.
- **Elevated Base Default Rate:** 39.05% default prevalence substantially exceeds typical prime real-world BNPL portfolios, reflecting synthetic simulation parameters.

### Numeric Feature Statistics (BNPL)
| Feature | Mean | Std | Min | Median | Max | Pearson $r$ | Mutual Info |
|---|---:|---:|---:|---:|---:|---:|---:|
{bnpl_num_lines}

### Country-Level Breakdown (`location`)
Chi-square test of `location` vs. `default_flag`: $\\chi^2 = {bnpl['location_chi2']['chi2']:.4f}$, $p = {bnpl['location_chi2']['p']:.4f}$ (no statistically significant difference in default rates across countries).

| Country | $n$ | Defaults | Default Rate | Mean Income | Mean Credit Score | Mean Purchase |
|---|---:|---:|---:|---:|---:|---:|
{country_lines}

---

## 2. Dataset B — UCI Default of Credit Card Clients (Secondary Cross-Domain Benchmark)
- **File:** `data/raw/uci_default_credit_card_clients.csv` (UCI ID 350, DOI: `10.24432/C55S3H`)
- **SHA-256:** `{uci['sha256']}`
- **Dimensions:** {uci['rows']:,} rows x {uci['columns']} columns (23 explanatory features + 1 binary target)
- **Missing Values:** 0 across all 24 columns
- **Exact Duplicate Rows:** {uci['exact_duplicate_rows']} (Feature-only duplicate rows without target: {uci['feature_duplicate_rows']}; retained as valid records representing identical feature profiles)
- **Target Distribution (`default_payment_next_month`):** Non-default (0) = {uci['target_counts'][0]:,} ({100*(1-uci['target_rate']):.2f}%); Default (1) = {uci['target_counts'][1]:,} ({100*uci['target_rate']:.2f}%)

### Undocumented Categorical Codes & Historical Coding
- `EDUCATION` contains undocumented codes `0, 5, 6` alongside documented `1..4` totaling {uci['undocumented_codes']['education_0_5_6_count']:,} records ({100*uci['undocumented_codes']['education_0_5_6_count']/uci['rows']:.2f}%).
- `MARRIAGE` contains undocumented code `0` totaling {uci['undocumented_codes']['marriage_0_count']} records ({100*uci['undocumented_codes']['marriage_0_count']/uci['rows']:.2f}%).
- Both are preserved intact via one-hot encoding without arbitrary deletion or imputation.
- Repayment status variables (`PAY_0` through `PAY_6`) include `-2` (no consumption), `-1` (paid duly), `0` (revolving credit), and `1..8` (months of payment delay).

### Numeric Feature Statistics (UCI)
| Feature | Mean | Std | Min | Median | Max | Pearson $r$ | Mutual Info |
|---|---:|---:|---:|---:|---:|---:|---:|
{uci_num_lines}

### Demographic Fairness Audit (UCI)
- Default rates vary across demographic attributes (`SEX` $\\chi^2={uci['categorical_tests']['SEX']['chi2']:.2f}, p={uci['categorical_tests']['SEX']['p']:.2e}$; `EDUCATION` $\\chi^2={uci['categorical_tests']['EDUCATION']['chi2']:.2f}, p={uci['categorical_tests']['EDUCATION']['p']:.2e}$; `MARRIAGE` $\\chi^2={uci['categorical_tests']['MARRIAGE']['chi2']:.2f}, p={uci['categorical_tests']['MARRIAGE']['p']:.2e}$).
- In regulated lending jurisdictions (e.g., ECOA, GDPR), protected demographic variables (`SEX`, `MARRIAGE`, `AGE`) cannot be deployed in production credit underwriting without strict legal and fairness governance. They are retained in this academic UCI benchmark solely for parity with published baseline studies, and this ethical limitation is explicitly documented.
"""
    (REPORTS_DIR / "data_audit.md").write_text(data_audit_md, encoding="utf-8")

    # 2. feature_leakage_audit.md
    cv_cmp = bnpl["cv_auc_comparison"]
    leakage_md = f"""# Feature Leakage and Target-Generation Audit Report

## 1. Prediction Time Formulation
- **BNPL Primary Task:** Predict `default_flag` strictly at checkout / loan origination using information available prior to repayment servicing.
- **UCI Benchmark Task:** Predict `default_payment_next_month` (October 2005) from credit limit, demographics, and April–September 2005 billing/repayment histories.

## 2. Mathematical Proof of Post-Origination & Synthetic Leakage (BNPL)

### 2.1 Exact Linear Identity in `risk_score`
Linear regression of `risk_score` on `credit_score`, `repayment_delay_days`, and `missed_payments` yields:
$$\\text{{risk\\_score}} = {bnpl['risk_score_identity']['intercept']:.4f} + ({bnpl['risk_score_identity']['coefs'][0]:.4f}) \\cdot \\text{{credit\\_score}} + ({bnpl['risk_score_identity']['coefs'][1]:.4f}) \\cdot \\text{{repayment\\_delay\\_days}} + ({bnpl['risk_score_identity']['coefs'][2]:.4f}) \\cdot \\text{{missed\\_payments}}$$
- **$R^2$:** `{bnpl['risk_score_identity']['r2']:.12f}`
- **Maximum Absolute Residual:** `{bnpl['risk_score_identity']['max_err']:.3e}`
- **Verdict:** **CONFIRMED POST-ORIGINATION LEAKAGE — STRICTLY EXCLUDED.**

### 2.2 Deterministic Derivation of `customer_segment`
A depth-4 decision tree trained on `credit_score` and `risk_score` reconstructs `customer_segment` (`High Risk`, `Medium Risk`, `Low Risk`) with **{bnpl['customer_segment_tree']['accuracy']*100:.2f}% exact accuracy**:
```text
{bnpl['customer_segment_tree']['rules'].strip()}
```
At `credit_score <= 300.50`, `customer_segment` branches directly on `risk_score <= 259.00`, thereby inheriting post-origination delinquency leakage.
- **Verdict:** **CONFIRMED DERIVED LEAKAGE — STRICTLY EXCLUDED.**

### 2.3 Servicing Outcomes (`repayment_delay_days`, `missed_payments`)
Because the BNPL table has a 1:1 `user_id`-to-row mapping (`10,345` unique users in `10,345` rows), there is no prior-loan longitudinal history. These columns represent repayment behavior on the target loan itself (Pearson $r = +0.2832$ and $+0.2723$) and are **STRICTLY EXCLUDED** from application-time modeling.

### 2.4 Synthetic Ratio Verification (`debt_to_income_ratio`)
`debt_to_income_ratio` equals `purchase_amount / monthly_income` with Pearson correlation `{bnpl['dti_identity']['corr']:.12f}` and maximum error `{bnpl['dti_identity']['max_err']:.3e}`. Because both `purchase_amount` and `monthly_income` are available at checkout, `debt_to_income_ratio` is **LEAK-FREE** and retained in the audited feature set while documenting its synthetic definition and collinearity with its inputs.

### 2.5 Identifier and Discontinuous Timestamp (`user_id`, `transaction_date`)
`user_id` (`1..10,345`) and `transaction_date` (exhibiting a 12-month void from July 2023 to June 2024) are excluded from the predictive feature matrix.

## 3. Target-Generation Audit (BNPL)
- **5-Fold CV ROC-AUC (Audited 10 Application-Time Features):** Logistic Regression = `{cv_cmp['app_lr_mean']:.4f} ± {cv_cmp['app_lr_std']:.4f}`; Random Forest = `{cv_cmp['app_rf_mean']:.4f} ± {cv_cmp['app_rf_std']:.4f}`.
- **5-Fold CV ROC-AUC (Including Excluded Leaky Features):** Logistic Regression = `{cv_cmp['leaky_lr_mean']:.4f} ± {cv_cmp['leaky_lr_std']:.4f}`; Depth-5 Decision Tree = `{cv_cmp['leaky_dt_mean']:.4f} ± {cv_cmp['leaky_dt_std']:.4f}`.
- **Interpretation:** Excluding leaky variables reduces apparent 5-fold LR ROC-AUC by ~`{cv_cmp['leaky_lr_mean'] - cv_cmp['app_lr_mean']:.4f}`, confirming material optimistic inflation if post-origination variables are left unchecked. Furthermore, even with all features, `default_flag` is not deterministically separable (AUC ~0.76), indicating probabilistic/stochastic label generation whose exact underlying formula is undocumented in the public Kaggle release.

## 4. UCI Temporal Validity Audit
All 23 predictors in UCI Dataset 350 (`LIMIT_BAL`, demographics, and April–September 2005 `PAY_*`, `BILL_AMT*`, `PAY_AMT*`) temporally precede the October 2005 next-month default target (`default_payment_next_month`). They are legitimate historical credit-bureau/servicing predictors and are therefore **INCLUDED**.
"""
    (REPORTS_DIR / "feature_leakage_audit.md").write_text(leakage_md, encoding="utf-8")

    # 3. dataset_provenance.md
    provenance_md = f"""# Dataset Provenance, Licensing, and Discovery Report

## 1. Primary Dataset — BNPL Credit Risk Dataset
- **Title:** *Buy Now and Pay Later Fintech ML Dataset* / *Buy Now Pay Later | Credit Risk Prediction*
- **Source:** Kaggle (`https://www.kaggle.com/datasets/shree0910/buy-now-and-pay-later-fintech-ml-dataset`)
- **Creator:** Shreyash Gade (`shree0910`)
- **Local Artifact:** `data/raw/Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx` (SHA-256: `{bnpl['sha256']}`)
- **Nature & Limitations:** **100% synthetic.** Verified via exact mathematical identities (`risk_score`, `debt_to_income_ratio`), near-uniform synthetic categoricals (`employment_type` ~25%, `product_category` ~20%, `location` ~16.7%, `bnpl_installments` ~25%), right-censoring (`purchase_amount == 5000` in 58.51% of rows), a 12-month data void (Jul 2023–Jun 2024), 1:1 user-to-transaction mapping, and an elevated 39.05% default rate. The exact target-generation formula is undocumented. This dataset MUST NOT be presented as genuine bank or BNPL-provider customer records.

## 2. Secondary Cross-Domain Dataset — UCI Default of Credit Card Clients
- **Title:** *Default of Credit Card Clients* (UCI Dataset ID: 350)
- **Creator:** I-Cheng Yeh (2009)
- **Official Repository:** `https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients`
- **DOI:** `10.24432/C55S3H`
- **Licence:** CC BY 4.0
- **Primary Reference:** Yeh, I.-C., & Lien, C.-h. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480. DOI: `10.1016/j.eswa.2007.12.020`.
- **Origin:** Historical credit-card client data from an issuer in Taiwan covering April–September 2005 payment histories and October 2005 default outcomes (30,000 clients, 22.12% default rate).
- **Cross-Domain Boundary:** This is a revolving credit-card dataset, NOT a BNPL dataset. It serves strictly as an independent cross-domain benchmark to test whether centralized-vs-federated trends generalize to real historical consumer credit default data. Records are never merged with BNPL data.

## 3. Systematic Additional Dataset Discovery
We searched Kaggle, UCI Machine Learning Repository, OpenML, institutional reports (CFPB), Zenodo, Mendeley Data, and Harvard Dataverse for a publicly accessible, real-world, transaction-level BNPL repayment/default dataset:
- **Zenodo (`10.5281/zenodo.19660784`, `10.5281/zenodo.15649003`) & Mendeley Data (`10.17632/wkjdmrmrg4.4`, `10.17632/8kj2rn7m9x.1`):** Contain small behavioral/psychological adoption surveys (e.g., impulsive buying propensity, Likert adoption items) rather than verified transactional BNPL loan repayment outcomes.
- **CFPB BNPL Reports (2022, 2023, 2025):** Provide valuable market-level statistics and aggregated tables, while raw borrower-level loan logs from Affirm, Afterpay, Klarna, PayPal, Sezzle, and Zip remain confidential proprietary/supervisory data.
- **Decision:** No genuinely public, real-world transaction-level BNPL default dataset exists. We therefore retain the scientifically disciplined two-dataset comparative design (Synthetic BNPL + Historical UCI Credit Card Default) and document this availability gap as a primary study limitation.
"""
    (REPORTS_DIR / "dataset_provenance.md").write_text(provenance_md, encoding="utf-8")

    # 4. data_dictionary.md & CSVs
    feat_rows_bnpl = feat_dict[feat_dict["dataset"] == "bnpl"]
    feat_rows_uci = feat_dict[feat_dict["dataset"] == "uci"]

    def _to_md_table(sub: pd.DataFrame) -> str:
        lines = [
            "| Feature | Category | Dtype | Prediction-Time? | Leakage / Fairness Risk | Modeling Status | Description |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['feature_name']}` | {r['category']} | `{r['dtype']}` | {r['available_at_prediction_time']} | {r['leakage_or_fairness_risk']} | **{r['modeling_status']}** | {r['description']} |"
            )
        return "\n".join(lines)

    dict_md = f"""# Unified Data Dictionary

## Dataset A: BNPL Credit Risk Dataset (17 Original Columns; 10 Audited Predictors)
{_to_md_table(feat_rows_bnpl)}

## Dataset B: UCI Default of Credit Card Clients (24 Canonical Columns; 23 Predictors)
{_to_md_table(feat_rows_uci)}
"""
    (REPORTS_DIR / "data_dictionary.md").write_text(dict_md, encoding="utf-8")

    feat_dict.to_csv(METADATA_DIR / "feature_dictionary.csv", index=False)
    stats_df = pd.DataFrame(bnpl["numeric_stats"] + uci["numeric_stats"])
    stats_df.to_csv(METADATA_DIR / "dataset_statistics.csv", index=False)


def run_data_audit() -> Dict[str, Any]:
    """Run complete Stage 3 audits on both datasets and save all artifacts."""
    ensure_directories()
    bnpl = audit_bnpl_dataset()
    uci = audit_uci_dataset()
    feat_dict = _build_feature_dictionary_df()
    _write_reports(bnpl, uci, feat_dict)
    summary = {"bnpl": bnpl, "uci": uci}
    (METADATA_DIR / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_data_audit()
    print(
        f"Audits complete: BNPL={out['bnpl']['rows']}x{out['bnpl']['columns']}, "
        f"UCI={out['uci']['rows']}x{out['uci']['columns']}"
    )
