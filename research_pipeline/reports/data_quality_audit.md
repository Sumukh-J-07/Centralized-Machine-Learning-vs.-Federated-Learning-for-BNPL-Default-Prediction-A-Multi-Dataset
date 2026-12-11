# BNPL Data Quality and Statistical Audit Report

**Dataset File:** `Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx`  
**Rows:** 10,345 | **Columns:** 17  
**Duplicate Records:** 0  
**Unique Customer IDs:** 10345

## 1. Target Variable Distribution (`default_flag`)
| Class | Label Meaning | Count | Proportion |
| :--- | :--- | :--- | :--- |
| `0` | Paid on time / Non-default | 6,305 | 60.95% |
| `1` | Defaulted | 4,040 | 39.05% |
| **Total** | | **10,345** | **100.0%** |

## 2. Temporal Structure and Timestamps
- **Date Column:** `transaction_date`
- **Date Range:** `2023-01-01` to `2024-12-31`
- **Invalid / Missing Timestamps:** 0
- **Distinct Calendar Days:** 365
- **Temporal Gap Detected:** **YES - CRITICAL DISCONTINUITY**
  - **Missing Months in Interval:** `2023-07, 2023-08, 2023-09, 2023-10, 2023-11, 2023-12, 2024-01, 2024-02, 2024-03, 2024-04, 2024-05, 2024-06`
  - **Impact:** The dataset skips a full 12-month period between June 2023 and July 2024. Observations are partitioned into two distinct 6-month windows: Jan–Jun 2023 (181 days) and Jul–Dec 2024 (184 days). Any chronological split must acknowledge this discontinuity.

## 3. Schema, Missing Values & Identifiers
| Column Name | Dtype | Missing Count | Missing % | Unique Values | Role / Note |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `user_id` | `int64` | 0 | 0.00% | 10,345 | Unique ID (1:1 with rows) |
| `age` | `int64` | 0 | 0.00% | 42 | Feature / Target |
| `employment_type` | `str` | 0 | 0.00% | 4 | Feature / Target |
| `monthly_income` | `float64` | 0 | 0.00% | 9,984 | Feature / Target |
| `credit_score` | `int64` | 0 | 0.00% | 534 | Feature / Target |
| `purchase_amount` | `float64` | 0 | 0.00% | 4,011 | Feature / Target |
| `product_category` | `str` | 0 | 0.00% | 5 | Feature / Target |
| `bnpl_installments` | `int64` | 0 | 0.00% | 4 | Feature / Target |
| `repayment_delay_days` | `int64` | 0 | 0.00% | 33 | Feature / Target |
| `missed_payments` | `int64` | 0 | 0.00% | 8 | Feature / Target |
| `default_flag` | `int64` | 0 | 0.00% | 2 | Feature / Target |
| `app_usage_frequency` | `float64` | 0 | 0.00% | 901 | Feature / Target |
| `location` | `str` | 0 | 0.00% | 6 | Feature / Target |
| `transaction_date` | `datetime64[us]` | 0 | 0.00% | 365 | Feature / Target |
| `debt_to_income_ratio` | `float64` | 0 | 0.00% | 10,327 | Feature / Target |
| `risk_score` | `float64` | 0 | 0.00% | 876 | Feature / Target |
| `customer_segment` | `str` | 0 | 0.00% | 3 | Feature / Target |

## 4. Numeric Features Summary Statistics
| Feature | Mean | Std | Min | Median (Q50) | Max | Skewness | Target Correlation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `user_id` | 5173.0 | 2986.4886 | 1.0 | 5173.0 | 10345.0 | 0.0 | 0.0192 |
| `age` | 38.5599 | 12.1318 | 18.0 | 39.0 | 59.0 | -0.0074 | -0.0757 |
| `monthly_income` | 35053.3819 | 27084.5173 | 5000.0 | 23800.52 | 145767.12 | 0.8147 | -0.2742 |
| `credit_score` | 448.1761 | 136.5183 | 300.0 | 403.0 | 850.0 | 0.7992 | -0.3242 |
| `purchase_amount` | 3979.4027 | 1500.8285 | 100.0 | 5000.0 | 5000.0 | -1.208 | -0.0979 |
| `bnpl_installments` | 7.4775 | 3.3629 | 3.0 | 9.0 | 12.0 | 0.0006 | 0.0122 |
| `repayment_delay_days` | 8.7428 | 6.7818 | 0.0 | 9.0 | 33.0 | 0.3508 | 0.2832 |
| `missed_payments` | 1.0159 | 0.9967 | 0.0 | 1.0 | 7.0 | 0.97 | 0.2723 |
| `default_flag` | 0.3905 | 0.4879 | 0.0 | 0.0 | 1.0 | 0.4488 | N/A |
| `app_usage_frequency` | 5.5241 | 2.5904 | 1.0 | 5.55 | 10.0 | -0.0276 | 0.0039 |
| `debt_to_income_ratio` | 0.1811 | 0.1249 | 0.0008 | 0.1383 | 0.7235 | 0.8802 | 0.1729 |
| `risk_score` | 198.5341 | 67.5414 | 0.0 | 202.8 | 398.0 | -0.3679 | 0.3994 |

## 5. Categorical Distributions
### `employment_type` (Cardinality: 4)
| Category | Count | Frequency Share |
| :--- | :--- | :--- |
| `Salaried` | 2,632 | 25.44% |
| `Unemployed` | 2,632 | 25.44% |
| `Self-Employed` | 2,550 | 24.65% |
| `Student` | 2,531 | 24.47% |

### `product_category` (Cardinality: 5)
| Category | Count | Frequency Share |
| :--- | :--- | :--- |
| `Fashion` | 2,166 | 20.94% |
| `Electronics` | 2,085 | 20.15% |
| `Beauty` | 2,072 | 20.03% |
| `Home` | 2,052 | 19.84% |
| `Sports` | 1,970 | 19.04% |

### `location` (Cardinality: 6)
| Category | Count | Frequency Share |
| :--- | :--- | :--- |
| `Germany` | 1,760 | 17.01% |
| `Canada` | 1,740 | 16.82% |
| `USA` | 1,736 | 16.78% |
| `India` | 1,723 | 16.66% |
| `Australia` | 1,722 | 16.65% |
| `UK` | 1,664 | 16.09% |

### `customer_segment` (Cardinality: 3)
| Category | Count | Frequency Share |
| :--- | :--- | :--- |
| `High Risk` | 7,569 | 73.17% |
| `Medium Risk` | 2,200 | 21.27% |
| `Low Risk` | 576 | 5.57% |

## 6. High Target Association & Leakage Red Flags
| Feature | Correlation with Target | Audit Note |
| :--- | :--- | :--- |
| `risk_score` | **0.3994** | Exceeds absolute correlation threshold of 0.35 (Potential outcome leakage or synthetic construct) |

## 7. Constant and Near-Constant Features
- **Strictly Constant Features:** None
- **Near-Constant Features (>95% dominant class):** None

## 8. Data Integrity & Domain Violations
- No out-of-bounds FICO scores, negative monetary values, or impossible ages were observed.
- Note: Synthetically generated uniform distributions are apparent in categorical frequencies (e.g., employment type ~25% each, location ~16.6% each).