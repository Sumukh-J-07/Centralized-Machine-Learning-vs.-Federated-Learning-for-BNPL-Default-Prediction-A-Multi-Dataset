# Dataset Provenance, Lineage, and Limitations Report

**Project:** Federated Learning vs. Centralized Machine Learning for BNPL Default Prediction  
**Dataset Artifact:** `Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx`  
**SHA-256:** `e846fadf82549e17b27ec34e4fc26334abb665732b819a228ed01cb82ea0ee3a`  
**Phase:** Phase 1 ML Quality and Integrity Audit  

---

## 1. Origin and Lineage

- **Primary Source:** Kaggle Community Dataset  
- **Dataset Title:** *Buy Now Pay Later | Credit Risk Prediction*  
- **Author / Publisher:** Shreyash Gade (`shreyashgade`)  
- **Canonical Repository:** [Kaggle Dataset: Buy Now Pay Later Credit Risk Prediction](https://www.kaggle.com/datasets/shreyashgade/buy-now-pay-later-credit-risk-prediction)  
- **Corroborating Community Implementations:** [`amy165/Buy-Now-Pay-Later-Credit-Risk-Prediction`](https://github.com/amy165/Buy-Now-Pay-Later-Credit-Risk-Prediction)  
- **Licensing:** Provided under standard Kaggle Community Terms of Use for public research datasets. No OSI-approved open source license (such as MIT or Apache-2.0) is officially affixed to the raw data files. Permitted for academic, educational, and experimental research evaluation.

---

## 2. Synthetic Nature and Evidence

The observations in this dataset are **100% synthetic**. This finding is corroborated by four definitive empirical lines of evidence discovered during our Phase 1 audit:

1. **Exact Mathematical Identities:**
   - $\text{risk\_score} = 340.0 - 0.4 \times \text{credit\_score} + 2.0 \times \text{repayment\_delay\_days} + 20.0 \times \text{missed\_payments}$ with $R^2 = 1.000000$ and zero residual error ($< 5.68 \times 10^{-14}$). Real financial credit bureaus never generate credit risk scores via an unweighted un-normalized linear formula summing days and count of missed payments.
   - $\text{debt\_to\_income\_ratio} = \frac{\text{purchase\_amount}}{\text{monthly\_income}}$ with correlation $r = 1.0000$. Real DTI metrics encompass revolving credit balances, mortgages, and aggregate obligations, not just the single point-of-sale checkout basket.
2. **Artificial Uniform Distributions:**
   - Categorical columns exhibit near-perfect artificial balance:
     - `employment_type`: Exactly 4 classes, each having between 2,531 and 2,632 records (~24.5% to 25.4%).
     - `product_category`: Exactly 5 classes, each having between 1,970 and 2,166 records (~19.0% to 20.9%).
     - `location`: Exactly 6 countries, each having between 1,664 and 1,760 records (~16.1% to 17.0%).
     - `bnpl_installments`: Exactly 4 choices (3, 6, 9, 12 months), each having between 2,515 and 2,647 records (~24.3% to 25.6%).
3. **Severe Temporal Discontinuity:**
   - The dates cover exactly 365 calendar days across 2023 and 2024.
   - All records are confined to Jan 1 – Jun 30, 2023 (181 days, ~850 records/month) and Jul 1 – Dec 31, 2024 (184 days, ~860 records/month).
   - An exact 12-month void (Jul 1, 2023 – Jun 30, 2024) exists in the data generator where zero transactions were generated.
4. **1:1 Customer-to-Transaction Mapping:**
   - There are 10,345 records and exactly 10,345 unique `user_id` values (from 1 to 10,345). No user ever returns for a second BNPL purchase.

---

## 3. Label-Generation Mechanism

- **Status:** **Formally Unknown / Probabilistic Simulation**  
- **Investigation:** Unlike `risk_score` (which is a deterministic linear formula), `default_flag` is not perfectly separable by simple decision rules. A depth-5 decision tree trained on all numerical features achieves 72.9% accuracy, and regularized logistic regression achieves ~67.2%.
- **Conclusion:** The author appears to have generated `default_flag` through a probabilistic logistic or latent score simulation with added stochastic noise. We explicitly do **not** claim to know the exact formula, maintaining rigorous scientific integrity.

---

## 4. Multi-Tenant and Provider Identifiers

- **Lending Institution Identifiers:** **None exist**. The dataset does not identify specific BNPL providers (e.g., Klarna, Afterpay, Affirm).
- **Federated Silo Anchors:** The `location` feature contains 6 distinct jurisdictions (`Germany`, `Canada`, `USA`, `India`, `Australia`, `UK`), each with approximately 1,700 records. For Phase 2 federated learning experiments, these geographic jurisdictions serve as natural, well-balanced client partitions (simulating cross-silo federated learning across international lending subsidiaries).

---

## 5. Mandatory Academic Disclaimers

For paper writing and research reporting:

1. **No Real-World Generalization Claims:** Authors must explicitly state in the paper methodology that this benchmark uses a synthetic dataset. Results cannot be claimed to represent true empirical default rates of real-world BNPL consumers.
2. **Methodological Validity:** The comparative analysis between Centralized ML and Federated Learning remains scientifically valid as an algorithmic and structural benchmark (evaluating convergence, communication efficiency, non-IID data robustness, and privacy trade-offs).
3. **No Inherent Privacy Guarantee:** Federated learning on client partitions prevents raw data sharing, but local data residence alone does not guarantee formal differential privacy without DP mechanisms.
