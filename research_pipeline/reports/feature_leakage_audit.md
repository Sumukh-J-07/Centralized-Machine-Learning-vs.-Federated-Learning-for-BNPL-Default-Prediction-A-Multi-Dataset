# Feature Leakage and Target Definition Audit Report

## Executive Summary
In predictive BNPL credit risk modeling, the core prediction question is:
> **At the point of transaction origination (checkout), will this borrower default on the requested BNPL installment loan?**

Any feature generated *after* the purchase decision (servicing, delinquency, or post-hoc synthetic scores) constitutes **target leakage** and must not enter the model training feature matrix.

## 1. Mathematical Proof of Synthetic Contamination
Our rigorous ML audit discovered that several features in this dataset are exact mathematical functions of post-origination repayment outcomes:

### A. `risk_score` Contamination Proof
We fitted a multivariate linear model against candidate components and discovered an exact relationship:
$$\text{risk\_score} = 340.0 - 0.4 \times \text{credit\_score} + 2.0 \times \text{repayment\_delay\_days} + 20.0 \times \text{missed\_payments}$$
- **Coefficient of Determination ($R^2$):** `1.000000` (Exact linear identity)
- **Maximum Residual Error:** `5.68e-14`
- **Verdict:** `risk_score` directly embeds `repayment_delay_days` (weight +2.0) and `missed_payments` (weight +20.0). Including `risk_score` injects post-origination loan failure data directly into early prediction.
- **Action:** **STRICTLY EXCLUDED** from early-prediction model training.

### B. `customer_segment` Contamination Proof
- Decision tree modeling demonstrates that `customer_segment` ('High Risk', 'Medium Risk', 'Low Risk') is a deterministic discretization rule derived from `credit_score` and `risk_score` (yielding 100.0% reconstruction accuracy).
- Because `risk_score` embeds loan delinquency outcomes, `customer_segment` is also contaminated with future information.
- **Action:** **STRICTLY EXCLUDED** from early-prediction model training.

### C. `debt_to_income_ratio` Clarification
$$\text{debt\_to\_income\_ratio} = \frac{\text{purchase\_amount}}{\text{monthly\_income}}$$
- Correlation with formula: `1.0000` (Exact identity).
- Unlike revolving debt-to-income metrics from credit bureaus, in this dataset it is simply the transaction amount over monthly income. Both are known at checkout.
- **Action:** **APPROVED** for strict allowlist.

## 2. Feature Leakage Review Table
| Feature | Prediction Time Availability | Target Relationship | Leakage Risk | Recommended Action | Needs Clarification? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `default_flag` | NO | Direct Target | **CONFIRMED LEAKAGE (TARGET)** | EXCLUDE unconditionally from feature matrix. | No |
| `user_id` | YES | None (Arbitrary sequential index) | **HIGH (ID Overfitting Risk)** | EXCLUDE from predictive features. Use solely for tracking. | No |
| `transaction_date` | YES (as temporal anchor) | Weak correlation (-0.01) with 12-month discontinuity gap. | **MEDIUM (Temporal Index)** | EXCLUDE from feature matrix. Use strictly for temporal ordering and partitioning. | Yes (Clarify why 12 months are missing from synthetic generator). |
| `repayment_delay_days` | NO (Post-origination outcome) | Moderate positive correlation with default (r = +0.2832). | **HIGH (Post-Origination Leakage)** | EXCLUDE from early-prediction allowlist. Mark as provisional for post-origination monitoring only. | Yes (Confirm if intended as prior customer history or current loan outcome). |
| `missed_payments` | NO (Post-origination outcome) | Moderate positive correlation with default (r = +0.2723). | **HIGH (Post-Origination Leakage)** | EXCLUDE from early-prediction allowlist. Mark as provisional for servicing analysis only. | Yes (Confirm if intended as prior credit bureau delinquency or current loan event). |
| `risk_score` | NO (Constructed from post-origination features) | Strong positive correlation with default (r = +0.3994). | **HIGH (Deterministic Leakage Contamination)** | EXCLUDE strictly from feature set. Any model using risk_score indirectly inherits post-origination leakage. | No (Mathematical derivation fully resolved). |
| `customer_segment` | NO (Derived from contaminated risk_score) | Strong stratification: High Risk default rate = 49.5%, Low Risk default rate = 6.1%. | **HIGH (Derived Leakage Contamination)** | EXCLUDE from early-prediction allowlist. | No (Derivation fully resolved). |
| `debt_to_income_ratio` | YES | Weak-to-moderate correlation (r = +0.1729). | **LOW (Redundant / Multi-collinear)** | APPROVE for strict early-prediction allowlist (or allow model to learn interaction). | No |
| `age` | YES | Weak negative correlation (r = -0.0757). | **LOW** | APPROVE for strict early-prediction allowlist. | No |
| `employment_type` | YES | Default rates vary by category (Unemployed/Student higher). | **LOW** | APPROVE for strict early-prediction allowlist. | No |
| `monthly_income` | YES | Moderate negative correlation (r = -0.2742). | **LOW** | APPROVE for strict early-prediction allowlist. | No |
| `credit_score` | YES | Moderate negative correlation (r = -0.3242). | **LOW** | APPROVE for strict early-prediction allowlist. | No |
| `purchase_amount` | YES | Weak negative correlation (r = -0.0979). | **LOW** | APPROVE for strict early-prediction allowlist. | No |
| `product_category` | YES | Merchant checkout basket context. | **LOW** | APPROVE for strict early-prediction allowlist. | No |
| `bnpl_installments` | YES | Near-zero correlation (r = +0.0122). | **LOW** | APPROVE for strict early-prediction allowlist. | No |
| `app_usage_frequency` | YES | Near-zero correlation (r = +0.0039). | **LOW** | APPROVE for strict early-prediction allowlist. | No |
| `location` | YES | Jurisdictional distribution context. | **LOW (Candidate client/silo partition)** | APPROVE for strict early-prediction allowlist and client partition anchor. | No |


## 3. Strict vs. Provisional Feature Sets
### Approved Strict Early-Prediction Allowlist (10 Features):
These 10 features represent verified information available at checkout:
1. `age` (Demographic)
2. `employment_type` (Demographic)
3. `monthly_income` (Financial)
4. `credit_score` (Credit Bureau)
5. `purchase_amount` (Transaction)
6. `product_category` (Merchant Basket)
7. `bnpl_installments` (Loan Terms)
8. `app_usage_frequency` (Behavioral)
9. `location` (Geographic / Client Partition Anchor)
10. `debt_to_income_ratio` (Basket-to-Income Ratio)

### Excluded / Provisional Features (4 Features):
1. `repayment_delay_days` (Post-origination outcome)
2. `missed_payments` (Post-origination outcome)
3. `risk_score` (Contaminated synthetic construct)
4. `customer_segment` (Contaminated synthetic segment)

### Non-Feature Columns (3 Columns):
1. `default_flag` (Target label)
2. `user_id` (Identifier)
3. `transaction_date` (Splitting index)
