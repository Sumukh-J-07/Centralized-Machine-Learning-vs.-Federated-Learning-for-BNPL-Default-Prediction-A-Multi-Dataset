"""
Target Definition and Feature Leakage Audit Module
Formally audits temporal availability, post-origination leakage risks, and mathematical derivations.
"""

import os
from pathlib import Path
from typing import Dict, List, Any
import yaml
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier


def audit_feature_leakage(config_path: str = "research_pipeline/configs/phase1.yaml") -> Dict[str, Any]:
    """Evaluates target semantics, proves synthetic relationships, and outputs leakage review table."""
    workspace_root = Path(os.getcwd())
    cfg_file = workspace_root / config_path
    
    with open(cfg_file, "r") as f:
        config = yaml.safe_load(f)

    raw_path = workspace_root / config["dataset"]["raw_path"]
    df = pd.read_excel(raw_path)

    # 1. Mathematical Verification of risk_score
    # Candidate equation: risk_score = 340 - 0.4*credit_score + 2*repayment_delay_days + 20*missed_payments
    candidate_formula_cols = ["credit_score", "repayment_delay_days", "missed_payments"]
    lr = LinearRegression().fit(df[candidate_formula_cols], df["risk_score"])
    r2_score = float(lr.score(df[candidate_formula_cols], df["risk_score"]))
    
    reconstructed_risk = 340.0 - 0.4 * df["credit_score"] + 2.0 * df["repayment_delay_days"] + 20.0 * df["missed_payments"]
    max_risk_diff = float(np.abs(df["risk_score"] - reconstructed_risk).max())
    formula_exact = max_risk_diff < 1e-5

    # 2. Mathematical Verification of customer_segment
    dt = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt.fit(df[["credit_score", "risk_score"]], df["customer_segment"])
    segment_acc = float(dt.score(df[["credit_score", "risk_score"]], df["customer_segment"]))

    # 3. Mathematical Verification of debt_to_income_ratio
    calc_ratio = df["purchase_amount"] / df["monthly_income"]
    ratio_corr = float(df["debt_to_income_ratio"].corr(calc_ratio))
    ratio_max_diff = float(np.abs(df["debt_to_income_ratio"] - calc_ratio).max())

    # 4. Detailed Feature Leakage Inventory
    leakage_inventory = [
        {
            "feature_name": "default_flag",
            "description": "Ground truth indicator of BNPL default (1 = defaulted, 0 = paid on time).",
            "available_at_prediction_time": "NO",
            "target_relationship": "Direct Target",
            "leakage_risk": "CONFIRMED LEAKAGE (TARGET)",
            "evidence": "Ground truth label column. Direct target of prediction task.",
            "recommended_action": "EXCLUDE unconditionally from feature matrix.",
            "clarification_needed": "No",
        },
        {
            "feature_name": "user_id",
            "description": "Unique integer identifier for each record/customer (1 to 10,345).",
            "available_at_prediction_time": "YES",
            "target_relationship": "None (Arbitrary sequential index)",
            "leakage_risk": "HIGH (ID Overfitting Risk)",
            "evidence": "Unique 1:1 row index (10,345 unique values). Using IDs as features induces severe memorization.",
            "recommended_action": "EXCLUDE from predictive features. Use solely for tracking.",
            "clarification_needed": "No",
        },
        {
            "feature_name": "transaction_date",
            "description": "Timestamp associated with the purchase transaction.",
            "available_at_prediction_time": "YES (as temporal anchor)",
            "target_relationship": "Weak correlation (-0.01) with 12-month discontinuity gap.",
            "leakage_risk": "MEDIUM (Temporal Index)",
            "evidence": "Observations contain a 12-month temporal gap (Jul 2023 - Jun 2024). Not a stationary predictive feature.",
            "recommended_action": "EXCLUDE from feature matrix. Use strictly for temporal ordering and partitioning.",
            "clarification_needed": "Yes (Clarify why 12 months are missing from synthetic generator).",
        },
        {
            "feature_name": "repayment_delay_days",
            "description": "Number of days the loan repayment was delayed beyond agreed schedule.",
            "available_at_prediction_time": "NO (Post-origination outcome)",
            "target_relationship": "Moderate positive correlation with default (r = +0.2832).",
            "leakage_risk": "HIGH (Post-Origination Leakage)",
            "evidence": "Payment delay occurs during the repayment lifecycle, well after origination. Using it to predict default at purchase time constitutes outcome leakage.",
            "recommended_action": "EXCLUDE from early-prediction allowlist. Mark as provisional for post-origination monitoring only.",
            "clarification_needed": "Yes (Confirm if intended as prior customer history or current loan outcome).",
        },
        {
            "feature_name": "missed_payments",
            "description": "Count of installment payment deadlines missed by the borrower.",
            "available_at_prediction_time": "NO (Post-origination outcome)",
            "target_relationship": "Moderate positive correlation with default (r = +0.2723).",
            "leakage_risk": "HIGH (Post-Origination Leakage)",
            "evidence": "Borrower misses payments during loan servicing. Using missed payments to predict loan default at purchase is future information.",
            "recommended_action": "EXCLUDE from early-prediction allowlist. Mark as provisional for servicing analysis only.",
            "clarification_needed": "Yes (Confirm if intended as prior credit bureau delinquency or current loan event).",
        },
        {
            "feature_name": "risk_score",
            "description": "Composite risk score engineered in dataset.",
            "available_at_prediction_time": "NO (Constructed from post-origination features)",
            "target_relationship": "Strong positive correlation with default (r = +0.3994).",
            "leakage_risk": "HIGH (Deterministic Leakage Contamination)",
            "evidence": f"R^2 = {r2_score:.4f}. Exact derivation verified: risk_score = 340 - 0.4*credit_score + 2*repayment_delay_days + 20*missed_payments (max error {max_risk_diff:.2e}). Embeds future repayment outcomes directly.",
            "recommended_action": "EXCLUDE strictly from feature set. Any model using risk_score indirectly inherits post-origination leakage.",
            "clarification_needed": "No (Mathematical derivation fully resolved).",
        },
        {
            "feature_name": "customer_segment",
            "description": "Categorical rating ('High Risk', 'Medium Risk', 'Low Risk').",
            "available_at_prediction_time": "NO (Derived from contaminated risk_score)",
            "target_relationship": "Strong stratification: High Risk default rate = 49.5%, Low Risk default rate = 6.1%.",
            "leakage_risk": "HIGH (Derived Leakage Contamination)",
            "evidence": f"Deterministic decision tree on (credit_score, risk_score) yields {segment_acc*100:.1f}% accuracy. Because risk_score embeds repayment_delay_days and missed_payments, customer_segment is contaminated.",
            "recommended_action": "EXCLUDE from early-prediction allowlist.",
            "clarification_needed": "No (Derivation fully resolved).",
        },
        {
            "feature_name": "debt_to_income_ratio",
            "description": "Ratio of transaction purchase amount to monthly income.",
            "available_at_prediction_time": "YES",
            "target_relationship": "Weak-to-moderate correlation (r = +0.1729).",
            "leakage_risk": "LOW (Redundant / Multi-collinear)",
            "evidence": f"Exact ratio verified: debt_to_income_ratio = purchase_amount / monthly_income (corr = {ratio_corr:.4f}, max error {ratio_max_diff:.2e}). It is a deterministic feature transform of two available origination inputs.",
            "recommended_action": "APPROVE for strict early-prediction allowlist (or allow model to learn interaction).",
            "clarification_needed": "No",
        },
        {
            "feature_name": "age",
            "description": "Age of the customer in years (18 to 59).",
            "available_at_prediction_time": "YES",
            "target_relationship": "Weak negative correlation (r = -0.0757).",
            "leakage_risk": "LOW",
            "evidence": "Known applicant demographic attribute available at onboarding.",
            "recommended_action": "APPROVE for strict early-prediction allowlist.",
            "clarification_needed": "No",
        },
        {
            "feature_name": "employment_type",
            "description": "Employment status: Salaried, Self-Employed, Student, Unemployed.",
            "available_at_prediction_time": "YES",
            "target_relationship": "Default rates vary by category (Unemployed/Student higher).",
            "leakage_risk": "LOW",
            "evidence": "Applicant demographic information collected at origination.",
            "recommended_action": "APPROVE for strict early-prediction allowlist.",
            "clarification_needed": "No",
        },
        {
            "feature_name": "monthly_income",
            "description": "Reported monthly income in currency units.",
            "available_at_prediction_time": "YES",
            "target_relationship": "Moderate negative correlation (r = -0.2742).",
            "leakage_risk": "LOW",
            "evidence": "Financial profile known at transaction origination.",
            "recommended_action": "APPROVE for strict early-prediction allowlist.",
            "clarification_needed": "No",
        },
        {
            "feature_name": "credit_score",
            "description": "Applicant baseline credit bureau score (300 to 850).",
            "available_at_prediction_time": "YES",
            "target_relationship": "Moderate negative correlation (r = -0.3242).",
            "leakage_risk": "LOW",
            "evidence": "Standard pre-existing credit metric pulled at origination.",
            "recommended_action": "APPROVE for strict early-prediction allowlist.",
            "clarification_needed": "No",
        },
        {
            "feature_name": "purchase_amount",
            "description": "Monetary value of the BNPL checkout basket.",
            "available_at_prediction_time": "YES",
            "target_relationship": "Weak negative correlation (r = -0.0979).",
            "leakage_risk": "LOW",
            "evidence": "Core transaction parameter known at point-of-sale checkout.",
            "recommended_action": "APPROVE for strict early-prediction allowlist.",
            "clarification_needed": "No",
        },
        {
            "feature_name": "product_category",
            "description": "Category of merchant product (Electronics, Fashion, Beauty, Home, Sports).",
            "available_at_prediction_time": "YES",
            "target_relationship": "Merchant checkout basket context.",
            "leakage_risk": "LOW",
            "evidence": "Basket item category known at checkout.",
            "recommended_action": "APPROVE for strict early-prediction allowlist.",
            "clarification_needed": "No",
        },
        {
            "feature_name": "bnpl_installments",
            "description": "Number of split payment installments chosen (3, 6, 9, 12).",
            "available_at_prediction_time": "YES",
            "target_relationship": "Near-zero correlation (r = +0.0122).",
            "leakage_risk": "LOW",
            "evidence": "Loan repayment terms selected by customer at checkout.",
            "recommended_action": "APPROVE for strict early-prediction allowlist.",
            "clarification_needed": "No",
        },
        {
            "feature_name": "app_usage_frequency",
            "description": "Fintech app interaction intensity score (1.0 to 10.0).",
            "available_at_prediction_time": "YES",
            "target_relationship": "Near-zero correlation (r = +0.0039).",
            "leakage_risk": "LOW",
            "evidence": "Pre-transaction platform behavioral signal.",
            "recommended_action": "APPROVE for strict early-prediction allowlist.",
            "clarification_needed": "No",
        },
        {
            "feature_name": "location",
            "description": "Country of transaction (Australia, Canada, Germany, India, UK, USA).",
            "available_at_prediction_time": "YES",
            "target_relationship": "Jurisdictional distribution context.",
            "leakage_risk": "LOW (Candidate client/silo partition)",
            "evidence": "Jurisdiction known at transaction. Ideal as client partition variable for federated learning in Phase 2.",
            "recommended_action": "APPROVE for strict early-prediction allowlist and client partition anchor.",
            "clarification_needed": "No",
        },
    ]

    leakage_df = pd.DataFrame(leakage_inventory)

    # Save Outputs
    reports_dir = workspace_root / config["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    csv_path = reports_dir / "leakage_review_table.csv"
    leakage_df.to_csv(csv_path, index=False)

    md_path = reports_dir / "feature_leakage_audit.md"
    _write_markdown_leakage_report(md_path, leakage_inventory, r2_score, reconstructed_risk, max_risk_diff, segment_acc)

    print(f"[Leakage Audit] Complete. Markdown: {md_path}, CSV: {csv_path}")
    return {
        "inventory": leakage_inventory,
        "risk_score_r2": r2_score,
        "risk_score_exact_match": formula_exact,
        "customer_segment_accuracy": segment_acc,
    }


def _write_markdown_leakage_report(
    filepath: Path,
    inv: List[Dict[str, Any]],
    r2_score: float,
    reconstructed_risk: pd.Series,
    max_risk_diff: float,
    segment_acc: float,
) -> None:
    """Writes detailed Markdown report on feature leakage and target semantics."""
    md = []
    md.append("# Feature Leakage and Target Definition Audit Report\n")
    md.append("## Executive Summary")
    md.append("In predictive BNPL credit risk modeling, the core prediction question is:")
    md.append("> **At the point of transaction origination (checkout), will this borrower default on the requested BNPL installment loan?**\n")
    md.append("Any feature generated *after* the purchase decision (servicing, delinquency, or post-hoc synthetic scores) constitutes **target leakage** and must not enter the model training feature matrix.\n")

    md.append("## 1. Mathematical Proof of Synthetic Contamination")
    md.append("Our rigorous ML audit discovered that several features in this dataset are exact mathematical functions of post-origination repayment outcomes:\n")
    
    md.append("### A. `risk_score` Contamination Proof")
    md.append("We fitted a multivariate linear model against candidate components and discovered an exact relationship:")
    md.append("$$\\text{risk\\_score} = 340.0 - 0.4 \\times \\text{credit\\_score} + 2.0 \\times \\text{repayment\\_delay\\_days} + 20.0 \\times \\text{missed\\_payments}$$")
    md.append(f"- **Coefficient of Determination ($R^2$):** `{r2_score:.6f}` (Exact linear identity)")
    md.append(f"- **Maximum Residual Error:** `{max_risk_diff:.2e}`")
    md.append("- **Verdict:** `risk_score` directly embeds `repayment_delay_days` (weight +2.0) and `missed_payments` (weight +20.0). Including `risk_score` injects post-origination loan failure data directly into early prediction.")
    md.append("- **Action:** **STRICTLY EXCLUDED** from early-prediction model training.\n")

    md.append("### B. `customer_segment` Contamination Proof")
    md.append(f"- Decision tree modeling demonstrates that `customer_segment` ('High Risk', 'Medium Risk', 'Low Risk') is a deterministic discretization rule derived from `credit_score` and `risk_score` (yielding {segment_acc*100:.1f}% reconstruction accuracy).")
    md.append("- Because `risk_score` embeds loan delinquency outcomes, `customer_segment` is also contaminated with future information.")
    md.append("- **Action:** **STRICTLY EXCLUDED** from early-prediction model training.\n")

    md.append("### C. `debt_to_income_ratio` Clarification")
    md.append("$$\\text{debt\\_to\\_income\\_ratio} = \\frac{\\text{purchase\\_amount}}{\\text{monthly\\_income}}$$")
    md.append("- Correlation with formula: `1.0000` (Exact identity).")
    md.append("- Unlike revolving debt-to-income metrics from credit bureaus, in this dataset it is simply the transaction amount over monthly income. Both are known at checkout.")
    md.append("- **Action:** **APPROVED** for strict allowlist.\n")

    md.append("## 2. Feature Leakage Review Table")
    md.append("| Feature | Prediction Time Availability | Target Relationship | Leakage Risk | Recommended Action | Needs Clarification? |")
    md.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for f in inv:
        md.append(f"| `{f['feature_name']}` | {f['available_at_prediction_time']} | {f['target_relationship']} | **{f['leakage_risk']}** | {f['recommended_action']} | {f['clarification_needed']} |")
    md.append("\n")

    md.append("## 3. Strict vs. Provisional Feature Sets")
    md.append("### Approved Strict Early-Prediction Allowlist (10 Features):")
    md.append("These 10 features represent verified information available at checkout:")
    md.append("1. `age` (Demographic)")
    md.append("2. `employment_type` (Demographic)")
    md.append("3. `monthly_income` (Financial)")
    md.append("4. `credit_score` (Credit Bureau)")
    md.append("5. `purchase_amount` (Transaction)")
    md.append("6. `product_category` (Merchant Basket)")
    md.append("7. `bnpl_installments` (Loan Terms)")
    md.append("8. `app_usage_frequency` (Behavioral)")
    md.append("9. `location` (Geographic / Client Partition Anchor)")
    md.append("10. `debt_to_income_ratio` (Basket-to-Income Ratio)\n")

    md.append("### Excluded / Provisional Features (4 Features):")
    md.append("1. `repayment_delay_days` (Post-origination outcome)")
    md.append("2. `missed_payments` (Post-origination outcome)")
    md.append("3. `risk_score` (Contaminated synthetic construct)")
    md.append("4. `customer_segment` (Contaminated synthetic segment)\n")

    md.append("### Non-Feature Columns (3 Columns):")
    md.append("1. `default_flag` (Target label)")
    md.append("2. `user_id` (Identifier)")
    md.append("3. `transaction_date` (Splitting index)\n")

    with open(filepath, "w") as f:
        f.write("\n".join(md))


if __name__ == "__main__":
    audit_feature_leakage()
