# Phase 1 Implementation & Research Audit Completion Report

**Project Title:** Federated Learning vs. Centralized Machine Learning for BNPL Default Prediction: A Comparative Analysis of Predictive Performance and Model Behavior  
**Date of Audit:** October 25, 2026  
**Auditor / Engineer:** Antigravity Senior ML Auditor & Research Scientist  
**Environment:** macOS (Darwin 24.6.0 arm64), Python 3.14.6  
**Primary Artifact:** `Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx` (SHA-256: `e846fadf82549e17b27ec34e4fc26334abb665732b819a228ed01cb82ea0ee3a`)  

---

## 1. Status Breakdown

### A. Implemented
1. **Workspace Inspection System (`inspect_workspace.py`):** Automatically inventories directory structure, checks Git repository status, verifies SHA-256 file integrity, and audits presence of legacy notebooks or archives.
2. **Data Provenance & Lineage Framework (`data_provenance_report.md`):** Traces dataset origin to Kaggle (Shreyash Gade), identifies synthetic uniform generation patterns, analyzes lack of provider IDs, and establishes formal academic citation and disclaimer boundaries.
3. **Data Quality Audit Engine (`data_audit.py`):** Evaluates dimensions (10,345 × 17), missingness (0%), duplicate counts (0 across rows and IDs), target balance (60.95% non-default, 39.05% default), numeric distribution metrics, categorical frequencies, and safe numeric-only target correlations. Outputs JSON, CSV, and Markdown audit reports.
4. **Target & Feature Leakage Audit (`leakage_audit.py`):** 
   - Mathematically proved that $\text{risk\_score} = 340.0 - 0.4 \times \text{credit\_score} + 2.0 \times \text{repayment\_delay\_days} + 20.0 \times \text{missed\_payments}$ ($R^2 = 1.0000$).
   - Mathematically proved that $\text{customer\_segment}$ is a deterministic decision tree on $(\text{credit\_score}, \text{risk\_score})$.
   - Proved that $\text{debt\_to\_income\_ratio} = \frac{\text{purchase\_amount}}{\text{monthly\_income}}$.
   - Enforced exclusion of target, ID, and post-origination columns (`repayment_delay_days`, `missed_payments`, `risk_score`, `customer_segment`).
   - Produced full 17-column leakage review table in CSV and Markdown.
5. **Configurable Chronological Splitting (`split_data.py`):**
   - Implemented strict temporal ordering on `transaction_date`.
   - Partitioned into 64% Train (6,621 rows), 16% Validation (1,655 rows), and 20% Test (2,069 rows).
   - Audited customer overlap: verified 0 cross-set customer leakage (1:1 customer-transaction mapping).
   - Exported splits in both `.csv` and `.parquet` formats with complete JSON metadata.
6. **Leakage-Safe Preprocessing Pipeline (`preprocess.py`):**
   - Configured scikit-learn `ColumnTransformer` with median imputation, standard scaling, and one-hot encoding with `handle_unknown='ignore'`.
   - Fitted **strictly** on the training split only; transformed validation and test sets without refitting.
   - Preserved target labels and serialized preprocessor to `preprocessor.joblib`.
7. **Automated Verification Test Suite (`research_pipeline/tests/`):** 12 comprehensive unit tests validating target isolation, leakage exclusion rules, mathematical formula reconstruction, chronological boundary enforcement, and unseen categorical handling.

---

### B. Tested Successfully (100% Pass)
- `test_data_audit.py::test_target_extraction` - PASSED
- `test_data_audit.py::test_duplicate_detection` - PASSED
- `test_data_audit.py::test_missing_and_unexpected_columns` - PASSED
- `test_data_audit.py::test_numeric_correlations_safeguard` - PASSED
- `test_leakage_rules.py::test_target_excluded_from_strict_allowlist` - PASSED
- `test_leakage_rules.py::test_leakage_prone_columns_excluded_by_default` - PASSED
- `test_leakage_rules.py::test_mathematical_risk_score_reconstruction` - PASSED
- `test_preprocessing.py::test_fit_only_on_train_and_handle_unseen_categories` - PASSED
- `test_preprocessing.py::test_target_label_preservation` - PASSED
- `test_temporal_split.py::test_reproducible_temporal_boundaries` - PASSED
- `test_temporal_split.py::test_customer_overlap_detection` - PASSED
- `test_temporal_split.py::test_failure_on_missing_date_column` - PASSED

### C. Tested but Failed
- **None.** All 12 unit tests passed cleanly on the first run.

### D. Not Implemented (Preserved for Phase 2 as Instructed)
- Federated Learning client orchestration and simulation (FedAvg, FedProx).
- Centralized baseline model training (Logistic Regression, Random Forest, XGBoost, MLP).
- Final predictive evaluation metrics (AUC-ROC, PR-AUC, F1-Score, Brier score).
- SMOTE or training-time rebalancing techniques.

### E. Scientifically Unresolved (Requiring Research Alignment)
1. **12-Month Temporal Discontinuity:** The dataset contains a complete void between June 30, 2023, and July 1, 2024. The chronological split effectively evaluates performance across this one-year gap.
2. **Interpretation of Delinquency Features:** If `repayment_delay_days` and `missed_payments` are intended to be historical credit bureau data from previous loans, an ablation study could be justified; however, in Phase 1 strict early prediction, they are classified as post-origination leakage and excluded.
3. **Elevated Default Rate (39.05%):** Significantly higher than industry-standard prime BNPL portfolios (~2–8%), reflecting a synthetic subprime or stress-scenario distribution.

---

## 2. Final Binary Decision

### **DECISION: READY FOR PHASE 2** (With Precautionary Controls)

**Scientific Evidence & Justification:**
1. **Zero Data Leakage in Preprocessed Artifacts:** The training feature matrix (`train_features.csv`, 6,621 rows × 22 encoded features) contains strictly verified checkout-time variables. Target column and contaminated synthetic risk scores are completely quarantined.
2. **Strict Chronological Separation:** Train (Jan 2023 – Aug 2024), Validation (Aug 2024 – Oct 2024), and Test (Oct 2024 – Dec 2024) have verified disjoint temporal bounds without future data leakage.
3. **Natural Federated Client Anchor:** The `location` variable provides 6 natural, balanced jurisdictions (~1,700 rows each) that are ideally suited for Phase 2 cross-silo federated learning experiments.
4. **Audited & Tested Infrastructure:** A modular, reproducible, and fully automated pipeline is established with 100% test passing rate and zero dependencies on ad-hoc scripts.
