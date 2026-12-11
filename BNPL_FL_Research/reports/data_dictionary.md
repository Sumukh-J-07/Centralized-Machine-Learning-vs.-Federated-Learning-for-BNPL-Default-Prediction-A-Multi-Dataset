# Unified Data Dictionary

## Dataset A: BNPL Credit Risk Dataset (17 Original Columns; 10 Audited Predictors)
| Feature | Category | Dtype | Prediction-Time? | Leakage / Fairness Risk | Modeling Status | Description |
|---|---|---|---|---|---|---|
| `user_id` | Identifier | `int64` | Yes | No | **Excluded** | Sequential customer identifier (1..10345) |
| `age` | Demographic | `int64` | Yes | Low | **Included** | Borrower age in years (18..59) |
| `employment_type` | Demographic | `string` | Yes | Low | **Included** | Employment status (4 classes) |
| `monthly_income` | Financial | `float64` | Yes | Low | **Included** | Reported monthly income |
| `credit_score` | Credit Bureau | `int64` | Yes | Low | **Included** | Credit bureau score (300..850; floored at 300) |
| `purchase_amount` | Transaction | `float64` | Yes | Low | **Included** | Checkout purchase amount (100..5000; capped at 5000) |
| `product_category` | Transaction | `string` | Yes | Low | **Included** | Merchant product category (5 classes) |
| `bnpl_installments` | Loan Terms | `int64` | Yes | Low | **Included** | Number of installment periods (3, 6, 9, 12) |
| `app_usage_frequency` | Behavioral | `float64` | Yes | Low | **Included** | Platform app usage index (1.0..10.0) |
| `location` | Geographic | `string` | Yes | Low | **Included** | Country (6 jurisdictions) |
| `debt_to_income_ratio` | Financial | `float64` | Yes | Low (Collinear) | **Included** | Exact ratio purchase_amount / monthly_income |
| `transaction_date` | Temporal | `datetime` | Yes | Medium | **Excluded** | Transaction date (Jan-Jun 2023 & Jul-Dec 2024) |
| `repayment_delay_days` | Servicing | `int64` | No | High (Leakage) | **Excluded** | Days past due during repayment (0..33) |
| `missed_payments` | Servicing | `int64` | No | High (Leakage) | **Excluded** | Count of missed installments (0..7) |
| `risk_score` | Synthetic Score | `float64` | No | Critical (Leakage) | **Excluded** | 340 - 0.4*credit_score + 2*delay + 20*missed |
| `customer_segment` | Derived Segment | `string` | No | Critical (Leakage) | **Excluded** | Risk tier (High/Medium/Low Risk) |
| `default_flag` | Target | `int64` | No | Target | **Target** | Binary default outcome (0=Non-default, 1=Default) |

## Dataset B: UCI Default of Credit Card Clients (24 Canonical Columns; 23 Predictors)
| Feature | Category | Dtype | Prediction-Time? | Leakage / Fairness Risk | Modeling Status | Description |
|---|---|---|---|---|---|---|
| `LIMIT_BAL` | Credit Limit | `int64` | Yes | Low | **Included** | Credit limit in New Taiwan (NT) dollars |
| `SEX` | Demographic | `int64` | Yes | Fairness Sensitive | **Included** | Gender (1=male, 2=female) |
| `EDUCATION` | Demographic | `int64` | Yes | Fairness Sensitive | **Included** | Education (1=grad, 2=univ, 3=high school, 4=other; 0/5/6 undocumented) |
| `MARRIAGE` | Demographic | `int64` | Yes | Fairness Sensitive | **Included** | Marital status (1=married, 2=single, 3=other; 0 undocumented) |
| `AGE` | Demographic | `int64` | Yes | Fairness Sensitive | **Included** | Age in years |
| `PAY_0` | Repayment History | `int64` | Yes | Low | **Included** | Repayment status in September 2005 (-2..8) |
| `PAY_2` | Repayment History | `int64` | Yes | Low | **Included** | Repayment status in August 2005 (-2..8) |
| `PAY_3` | Repayment History | `int64` | Yes | Low | **Included** | Repayment status in July 2005 (-2..8) |
| `PAY_4` | Repayment History | `int64` | Yes | Low | **Included** | Repayment status in June 2005 (-2..8) |
| `PAY_5` | Repayment History | `int64` | Yes | Low | **Included** | Repayment status in May 2005 (-2..8) |
| `PAY_6` | Repayment History | `int64` | Yes | Low | **Included** | Repayment status in April 2005 (-2..8) |
| `BILL_AMT1` | Bill Statement | `int64` | Yes | Low | **Included** | Bill statement amount in September 2005 (NT$) |
| `BILL_AMT2` | Bill Statement | `int64` | Yes | Low | **Included** | Bill statement amount in August 2005 (NT$) |
| `BILL_AMT3` | Bill Statement | `int64` | Yes | Low | **Included** | Bill statement amount in July 2005 (NT$) |
| `BILL_AMT4` | Bill Statement | `int64` | Yes | Low | **Included** | Bill statement amount in June 2005 (NT$) |
| `BILL_AMT5` | Bill Statement | `int64` | Yes | Low | **Included** | Bill statement amount in May 2005 (NT$) |
| `BILL_AMT6` | Bill Statement | `int64` | Yes | Low | **Included** | Bill statement amount in April 2005 (NT$) |
| `PAY_AMT1` | Previous Payment | `int64` | Yes | Low | **Included** | Previous payment made in September 2005 (NT$) |
| `PAY_AMT2` | Previous Payment | `int64` | Yes | Low | **Included** | Previous payment made in August 2005 (NT$) |
| `PAY_AMT3` | Previous Payment | `int64` | Yes | Low | **Included** | Previous payment made in July 2005 (NT$) |
| `PAY_AMT4` | Previous Payment | `int64` | Yes | Low | **Included** | Previous payment made in June 2005 (NT$) |
| `PAY_AMT5` | Previous Payment | `int64` | Yes | Low | **Included** | Previous payment made in May 2005 (NT$) |
| `PAY_AMT6` | Previous Payment | `int64` | Yes | Low | **Included** | Previous payment made in April 2005 (NT$) |
| `default_payment_next_month` | Target | `int64` | No | Target | **Target** | Default payment in October 2005 (0=No, 1=Yes) |
