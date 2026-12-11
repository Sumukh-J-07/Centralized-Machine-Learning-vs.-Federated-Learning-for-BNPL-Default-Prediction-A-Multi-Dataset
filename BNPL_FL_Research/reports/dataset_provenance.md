# Dataset Provenance, Licensing, and Discovery Report

## 1. Primary Dataset — BNPL Credit Risk Dataset
- **Title:** *Buy Now and Pay Later Fintech ML Dataset* / *Buy Now Pay Later | Credit Risk Prediction*
- **Source:** Kaggle (`https://www.kaggle.com/datasets/shree0910/buy-now-and-pay-later-fintech-ml-dataset`)
- **Creator:** Shreyash Gade (`shree0910`)
- **Local Artifact:** `data/raw/Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx` (SHA-256: `e846fadf82549e17b27ec34e4fc26334abb665732b819a228ed01cb82ea0ee3a`)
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
