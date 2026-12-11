# Feature Leakage and Target-Generation Audit Report

## 1. Prediction Time Formulation
- **BNPL Primary Task:** Predict `default_flag` strictly at checkout / loan origination using information available prior to repayment servicing.
- **UCI Benchmark Task:** Predict `default_payment_next_month` (October 2005) from credit limit, demographics, and April–September 2005 billing/repayment histories.

## 2. Mathematical Proof of Post-Origination & Synthetic Leakage (BNPL)

### 2.1 Exact Linear Identity in `risk_score`
Linear regression of `risk_score` on `credit_score`, `repayment_delay_days`, and `missed_payments` yields:
$$\text{risk\_score} = 340.0000 + (-0.4000) \cdot \text{credit\_score} + (2.0000) \cdot \text{repayment\_delay\_days} + (20.0000) \cdot \text{missed\_payments}$$
- **$R^2$:** `1.000000000000`
- **Maximum Absolute Residual:** `1.606e-12`
- **Verdict:** **CONFIRMED POST-ORIGINATION LEAKAGE — STRICTLY EXCLUDED.**

### 2.2 Deterministic Derivation of `customer_segment`
A depth-4 decision tree trained on `credit_score`, `risk_score`, `repayment_delay_days`, and `missed_payments` reconstructs `customer_segment` (`High Risk`, `Medium Risk`, `Low Risk`) with **100.00% exact accuracy**, with all fitted splits relying solely on `credit_score` and `risk_score`:
```text
|--- credit_score <= 550.50
|   |--- credit_score <= 300.50
|   |   |--- risk_score <= 259.00
|   |   |   |--- class: Medium Risk
|   |   |--- risk_score >  259.00
|   |   |   |--- class: High Risk
|   |--- credit_score >  300.50
|   |   |--- class: High Risk
|--- credit_score >  550.50
|   |--- credit_score <= 700.50
|   |   |--- class: Medium Risk
|   |--- credit_score >  700.50
|   |   |--- class: Low Risk
```
At `credit_score <= 300.50`, `customer_segment` branches directly on `risk_score <= 259.00`, thereby inheriting post-origination delinquency leakage.
- **Verdict:** **CONFIRMED DERIVED LEAKAGE — STRICTLY EXCLUDED.**

### 2.3 Servicing Outcomes (`repayment_delay_days`, `missed_payments`)
Because the BNPL table has a 1:1 `user_id`-to-row mapping (`10,345` unique users in `10,345` rows), there is no prior-loan longitudinal history. These columns represent repayment behavior on the target loan itself (Pearson $r = +0.2832$ and $+0.2723$) and are **STRICTLY EXCLUDED** from application-time modeling.

### 2.4 Synthetic Ratio Verification (`debt_to_income_ratio`)
`debt_to_income_ratio` equals `purchase_amount / monthly_income` with Pearson correlation `1.000000000000` and maximum error `9.975e-17`. Because both `purchase_amount` and `monthly_income` are available at checkout, `debt_to_income_ratio` is **LEAK-FREE** and retained in the audited feature set while documenting its synthetic definition and collinearity with its inputs.

### 2.5 Identifier and Discontinuous Timestamp (`user_id`, `transaction_date`)
`user_id` (`1..10,345`) and `transaction_date` (exhibiting a 12-month void from July 2023 to June 2024) are excluded from the predictive feature matrix.

## 3. Target-Generation Audit (BNPL)
- **5-Fold CV ROC-AUC (Audited 10 Application-Time Features):** Logistic Regression = `0.6999 ± 0.0058`; Random Forest = `0.6952 ± 0.0049`.
- **5-Fold CV ROC-AUC (Including Excluded Leaky Features):** Logistic Regression = `0.7523 ± 0.0057`; Depth-5 Decision Tree = `0.7651 ± 0.0031`.
- **Interpretation:** Excluding leaky variables reduces apparent 5-fold LR ROC-AUC by ~`0.0524`, confirming material optimistic inflation if post-origination variables are left unchecked. Furthermore, even with all features, `default_flag` is not deterministically separable (AUC ~0.76), indicating probabilistic/stochastic label generation whose exact underlying formula is undocumented in the public Kaggle release.

## 4. UCI Temporal Validity Audit
All 23 predictors in UCI Dataset 350 (`LIMIT_BAL`, demographics, and April–September 2005 `PAY_*`, `BILL_AMT*`, `PAY_AMT*`) temporally precede the October 2005 next-month default target (`default_payment_next_month`). They are legitimate historical credit-bureau/servicing predictors and are therefore **INCLUDED**.
