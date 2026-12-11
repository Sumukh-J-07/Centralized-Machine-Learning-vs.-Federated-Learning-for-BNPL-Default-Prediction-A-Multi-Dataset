# Multi-Dataset Data Quality & Statistical Audit Report

## 1. Dataset A — BNPL Credit Risk Dataset (Primary)
- **File:** `data/raw/Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx`
- **SHA-256:** `e846fadf82549e17b27ec34e4fc26334abb665732b819a228ed01cb82ea0ee3a`
- **Dimensions:** 10,345 rows x 17 columns
- **Missing Values:** 0 across all 17 columns
- **Duplicate Rows:** 0 (10,345 unique `user_id` values, 1:1 customer-to-transaction mapping)
- **Target Distribution (`default_flag`):** Non-default (0) = 6,305 (60.95%); Default (1) = 4,040 (39.05%)

### Synthetic Anomalies & Temporal Discontinuity
- **Purchase Amount Right-Censoring:** 6,053 records (58.51%) sit exactly at the upper cap `purchase_amount = 5000.0`.
- **Credit Score Lower Clipping:** 1,373 records (13.27%) sit at the floor `credit_score = 300`.
- **12-Month Temporal Void:** `transaction_date` spans `2023-01-01` to `2024-12-31` across 365 calendar days, with zero observations during `2023-07, 2023-08, 2023-09, 2023-10, 2023-11, 2023-12, 2024-01, 2024-02, 2024-03, 2024-04, 2024-05, 2024-06`.
- **Elevated Base Default Rate:** 39.05% default prevalence substantially exceeds typical prime real-world BNPL portfolios, reflecting synthetic simulation parameters.

### Numeric Feature Statistics (BNPL)
| Feature | Mean | Std | Min | Median | Max | Pearson $r$ | Mutual Info |
|---|---:|---:|---:|---:|---:|---:|---:|
| `age` | 38.5599 | 12.1318 | 18.0000 | 39.0000 | 59.0000 | -0.0757 | 0.0000 |
| `monthly_income` | 35053.3819 | 27084.5173 | 5000.0000 | 23800.5200 | 145767.1200 | -0.2742 | 0.0468 |
| `credit_score` | 448.1761 | 136.5183 | 300.0000 | 403.0000 | 850.0000 | -0.3242 | 0.0788 |
| `purchase_amount` | 3979.4027 | 1500.8285 | 100.0000 | 5000.0000 | 5000.0000 | -0.0979 | 0.0041 |
| `bnpl_installments` | 7.4775 | 3.3629 | 3.0000 | 9.0000 | 12.0000 | +0.0122 | 0.0000 |
| `app_usage_frequency` | 5.5241 | 2.5904 | 1.0000 | 5.5500 | 10.0000 | +0.0039 | 0.0062 |
| `debt_to_income_ratio` | 0.1811 | 0.1249 | 0.0008 | 0.1383 | 0.7235 | +0.1729 | 0.0460 |
| `repayment_delay_days` | 8.7428 | 6.7818 | 0.0000 | 9.0000 | 33.0000 | +0.2832 | 0.0493 |
| `missed_payments` | 1.0159 | 0.9967 | 0.0000 | 1.0000 | 7.0000 | +0.2723 | 0.0504 |
| `risk_score` | 198.5341 | 67.5414 | 0.0000 | 202.8000 | 398.0000 | +0.3994 | 0.1077 |

### Country-Level Breakdown (`location`)
Chi-square test of `location` vs. `default_flag`: $\chi^2 = 2.1343$, $p = 0.8303$ (no statistically significant difference in default rates across countries).

| Country | $n$ | Defaults | Default Rate | Mean Income | Mean Credit Score | Mean Purchase |
|---|---:|---:|---:|---:|---:|---:|
| Australia | 1722 | 670 | 38.91% | 35732.33 | 451.30 | 3982.16 |
| Canada | 1740 | 675 | 38.79% | 34116.20 | 444.90 | 3964.91 |
| Germany | 1760 | 709 | 40.28% | 34692.68 | 445.66 | 3989.06 |
| India | 1723 | 656 | 38.07% | 35090.42 | 447.13 | 4004.58 |
| UK | 1664 | 658 | 39.54% | 35673.60 | 451.43 | 3975.59 |
| USA | 1736 | 672 | 38.71% | 35053.67 | 448.84 | 3960.06 |

---

## 2. Dataset B — UCI Default of Credit Card Clients (Secondary Cross-Domain Benchmark)
- **File:** `data/raw/uci_default_credit_card_clients.csv` (UCI ID 350, DOI: `10.24432/C55S3H`)
- **SHA-256:** `dfb1570f223efb65c0084027570369bdff6cc291b8238b9adce17ab60da4ca83`
- **Dimensions:** 30,000 rows x 24 columns (23 explanatory features + 1 binary target)
- **Missing Values:** 0 across all 24 columns
- **Exact Duplicate Rows:** 35 (Feature-only duplicate rows without target: 56; retained as valid records representing identical feature profiles)
- **Target Distribution (`default_payment_next_month`):** Non-default (0) = 23,364 (77.88%); Default (1) = 6,636 (22.12%)

### Undocumented Categorical Codes & Historical Coding
- `EDUCATION` contains undocumented codes `0, 5, 6` alongside documented `1..4` totaling 345 records (1.15%).
- `MARRIAGE` contains undocumented code `0` totaling 54 records (0.18%).
- Both are preserved intact via one-hot encoding without arbitrary deletion or imputation.
- Repayment status variables (`PAY_0` through `PAY_6`) include `-2` (no consumption), `-1` (paid duly), `0` (revolving credit), and `1..8` (months of payment delay).

### Numeric Feature Statistics (UCI)
| Feature | Mean | Std | Min | Median | Max | Pearson $r$ | Mutual Info |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LIMIT_BAL` | 167484.32 | 129747.66 | 10000.0 | 140000.0 | 1000000.0 | -0.1535 | 0.0171 |
| `AGE` | 35.49 | 9.22 | 21.0 | 34.0 | 79.0 | +0.0139 | 0.0022 |
| `PAY_0` | -0.02 | 1.12 | -2.0 | 0.0 | 8.0 | +0.3248 | 0.0769 |
| `PAY_2` | -0.13 | 1.20 | -2.0 | 0.0 | 8.0 | +0.2636 | 0.0489 |
| `PAY_3` | -0.17 | 1.20 | -2.0 | 0.0 | 8.0 | +0.2353 | 0.0349 |
| `PAY_4` | -0.22 | 1.17 | -2.0 | 0.0 | 8.0 | +0.2166 | 0.0341 |
| `PAY_5` | -0.27 | 1.13 | -2.0 | 0.0 | 8.0 | +0.2041 | 0.0288 |
| `PAY_6` | -0.29 | 1.15 | -2.0 | 0.0 | 8.0 | +0.1869 | 0.0271 |
| `BILL_AMT1` | 51223.33 | 73635.86 | -165580.0 | 22381.5 | 964511.0 | -0.0196 | 0.0100 |
| `BILL_AMT2` | 49179.08 | 71173.77 | -69777.0 | 21200.0 | 983931.0 | -0.0142 | 0.0058 |
| `BILL_AMT3` | 47013.15 | 69349.39 | -157264.0 | 20088.5 | 1664089.0 | -0.0141 | 0.0073 |
| `BILL_AMT4` | 43262.95 | 64332.86 | -170000.0 | 19052.0 | 891586.0 | -0.0102 | 0.0037 |
| `BILL_AMT5` | 40311.40 | 60797.16 | -81334.0 | 18104.5 | 927171.0 | -0.0068 | 0.0070 |
| `BILL_AMT6` | 38871.76 | 59554.11 | -339603.0 | 17071.0 | 961664.0 | -0.0054 | 0.0049 |
| `PAY_AMT1` | 5663.58 | 16563.28 | 0.0 | 2100.0 | 873552.0 | -0.0729 | 0.0209 |
| `PAY_AMT2` | 5921.16 | 23040.87 | 0.0 | 2009.0 | 1684259.0 | -0.0586 | 0.0174 |
| `PAY_AMT3` | 5225.68 | 17606.96 | 0.0 | 1800.0 | 896040.0 | -0.0563 | 0.0192 |
| `PAY_AMT4` | 4826.08 | 15666.16 | 0.0 | 1500.0 | 621000.0 | -0.0568 | 0.0139 |
| `PAY_AMT5` | 4799.39 | 15278.31 | 0.0 | 1500.0 | 426529.0 | -0.0551 | 0.0106 |
| `PAY_AMT6` | 5215.50 | 17777.47 | 0.0 | 1500.0 | 528666.0 | -0.0532 | 0.0113 |

### Demographic Fairness Audit (UCI)
- Default rates vary across demographic attributes (`SEX` $\chi^2=47.71, p=4.94e-12$; `EDUCATION` $\chi^2=163.22, p=1.23e-32$; `MARRIAGE` $\chi^2=35.66, p=8.83e-08$).
- In regulated lending jurisdictions (e.g., ECOA, GDPR), protected demographic variables (`SEX`, `MARRIAGE`, `AGE`) cannot be deployed in production credit underwriting without strict legal and fairness governance. They are retained in this academic UCI benchmark solely for parity with published baseline studies, and this ethical limitation is explicitly documented.
