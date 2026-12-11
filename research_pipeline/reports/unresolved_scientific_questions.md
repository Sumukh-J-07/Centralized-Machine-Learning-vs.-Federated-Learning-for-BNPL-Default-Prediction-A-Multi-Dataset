# Unresolved Scientific Questions & Data Owner Clarifications

The following questions have been identified through our Phase 1 ML audit. They require explicit scientific clarification from the research supervisor or dataset creator before concluding Phase 2 modeling:

---

### Question 1: Nature of Delinquency Features (`repayment_delay_days`, `missed_payments`)
- **Audit Finding:** Each row has a unique `user_id` (1 row per borrower). If `repayment_delay_days` and `missed_payments` represent events during the repayment lifecycle of *this* specific loan, they are **future leakage** for early checkout-time default prediction.
- **Clarification Needed:** Did the data generator intend these columns as:
  1. *Historical credit history* from prior BNPL borrowing (available at checkout)? OR
  2. *Loan servicing outcomes* for the current loan (unavailable at checkout)?
- **Phase 1 Resolution:** We have safely excluded them from the **strict allowlist**, placing them in a provisional feature set for ablation studies only.

---

### Question 2: Origin of the 12-Month Temporal Discontinuity
- **Audit Finding:** Transactions exist strictly in `2023-01` to `2023-06` (6 months) and `2024-07` to `2024-12` (6 months). The entire year in between (`2023-07` to `2024-06`) contains 0 transactions.
- **Clarification Needed:** Is this gap an intentional synthetic shift designed to test domain adaptation / temporal drift across years, or is it an artifact of how the generator script was executed?
- **Phase 1 Resolution:** The chronological split assigns the test set entirely to late 2024 (the latest 20% of data), effectively benchmarking model performance across this temporal gap.

---

### Question 3: Formal Definition of the Target (`default_flag`)
- **Audit Finding:** `default_flag` has an overall base rate of 39.05% (4,040 defaults out of 10,345 records). In real-world BNPL prime portfolios, default rates typically range from 2% to 8%, whereas subprime portfolios can reach 15-20%. A ~39% default rate is unusually elevated.
- **Clarification Needed:** Does `default_flag` represent a standard regulatory definition (such as 90+ days past due / charge-off) or a looser definition (e.g., late payment fee triggered or 15+ DPD)?

---

### Question 4: Client Partitioning Formulation for Federated Learning (Phase 2 Design)
- **Audit Finding:** The dataset contains 6 countries (`Germany`, `Canada`, `USA`, `India`, `Australia`, `UK`), each with ~1,700 rows and identical schema.
- **Clarification Needed:** Should the federated learning simulation in Phase 2 define clients strictly along:
  1. **Geographic Jurisdictions (Cross-silo FL):** 6 clients representing regional BNPL subsidiaries with naturally non-IID demographic distributions? OR
  2. **Synthetic Dirichlet ($\text{Dir}(\alpha)$) Non-IID Partitions:** Parametrically varied degree of non-IID skew across $K$ synthetic clients (e.g., $K=10$ or $K=50$)?
- **Recommendation:** Implement both in Phase 2: a natural 6-country cross-silo benchmark and a parametric Dirichlet non-IID benchmark.
