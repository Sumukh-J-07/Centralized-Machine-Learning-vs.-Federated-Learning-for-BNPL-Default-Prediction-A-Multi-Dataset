# Project Completion Report

**Title:** Centralized Machine Learning vs. Federated Learning for BNPL Default Prediction: A Multi-Dataset Comparative Study  
**Workspace:** `/Users/sumukhj/Documents/Honours Research/BNPL_FL_Research`  
**Status:** Complete & Independently Validated

---

## 1. Datasets Acquired & Actual Provenance
1. **Dataset A — Primary BNPL Credit Risk Dataset:**
   - **File:** `data/raw/Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx` (verbatim copy; SHA-256: `e846fadf82549e17b27ec34e4fc26334abb665732b819a228ed01cb82ea0ee3a`).
   - **Source & Provenance:** Synthetic Kaggle dataset (*Buy Now and Pay Later Fintech ML Dataset* / *Buy Now Pay Later | Credit Risk Prediction*, creator Shreyash Gade `shree0910`, `https://www.kaggle.com/datasets/shree0910/buy-now-and-pay-later-fintech-ml-dataset`).
   - **Dimensions & Target:** `10,345` rows × `17` columns, `10,345` unique `user_id`, `0` nulls, `0` duplicates; `default_flag`: `6,305` non-default (`60.95%`), `4,040` default (`39.05%`); `6` countries (`Australia`, `Canada`, `Germany`, `India`, `UK`, `USA`).
   - **Leakage Controls Applied:** Excluded `repayment_delay_days`, `missed_payments`, `risk_score` ($R^2 = 1.000000$ linear identity of `credit_score`, `repayment_delay_days`, `missed_payments`), `customer_segment` (`100%` deterministic tree inheriting `risk_score`), `user_id`, and `transaction_date` (12-month synthetic void). Retained `10` audited checkout-time predictors (`22` dimensions after one-hot encoding).
2. **Dataset B — Secondary Cross-Domain Benchmark (UCI Credit Card Default):**
   - **File:** `data/raw/uci_default_credit_card_clients.csv` (acquired from official UCI Machine Learning Repository archive URL `https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip`, Dataset ID 350, DOI: `10.24432/C55S3H`, CC BY 4.0, creator I-Cheng Yeh, 2009).
   - **Dimensions & Target:** `30,000` rows × `24` columns (`23` predictors covering demographics, credit limit, and Apr–Sep 2005 payment/billing histories preceding the Oct 2005 target; `33` dimensions after one-hot encoding); `default_payment_next_month`: `23,364` non-default (`77.88%`), `6,636` default (`22.12%`). Never merged with BNPL data.
3. **Additional Dataset Discovery:** Searched Kaggle, UCI, OpenML, CFPB reports, Zenodo, Mendeley Data, and Harvard Dataverse. Public non-Kaggle BNPL datasets consist of small behavioral/adoption surveys rather than loan-level repayment outcomes, while real lender logs remain proprietary. Retained the two-dataset design and documented this limitation explicitly.

---

## 2. Models Implemented & Experiments Completed
- **Centralized Models (`src/centralized_models.py`):**
  1. `centralized_lr_sklearn` (scikit-learn `LogisticRegression`, $L_2$, `lbfgs`, val-tuned $C$)
  2. `centralized_lr_pytorch` (PyTorch `Linear(d,1)`, stateless SGD `lr=0.05`, `weight_decay=1e-4`)
  3. `centralized_rf` (scikit-learn `RandomForestClassifier`, val-tuned grid)
  4. `centralized_xgb` (`XGBClassifier`, `hist`, val early stopping & grid tuning)
  5. `centralized_mlp` (PyTorch `Linear(d,64)->LayerNorm->ReLU->Dropout(0.2)->Linear(64,32)->LayerNorm->ReLU->Dropout(0.2)->Linear(32,1)`, SGD `lr=0.02`)
- **Federated Models (`src/federated_models.py`):** Exact sample-size-weighted FedAvg (`fedavg_lr`, `fedavg_mlp`) over all trainable parameters (`E=2` local epochs, `R=50` max rounds, `patience=10`, `min_rounds=15`).
- **Experiments Completed:** **360 / 360 runs COMPLETED** across 10 paired random seeds (`42, 101, 202, 303, 404, 505, 606, 707, 808, 909`): `100` centralized + `140` BNPL federated + `120` UCI federated.
- **Experiments Failed:** **0** execution failures (`experiment_registry.csv` shows `360 COMPLETED, 0 FAILED, 0 MISSING`). However, `25 / 120` non-IID FL runs (`17/30` UCI `fedavg_lr`, `4/30` UCI `fedavg_mlp`, `3/30` BNPL `fedavg_lr`, `1/30` BNPL `fedavg_mlp`) collapsed to `rounds_to_best = 1` under stateless SGD + strict validation-loss early stopping, and `7` non-IID runs exhibited zero default recall at $t=0.50$ (`6` strictly all-negative `TP=0, FP=0`: `4` UCI `fedavg_mlp` collapses plus `1` BNPL `fedavg_mlp` `K=3` seed `101` and `1` UCI `fedavg_lr` `K=3` seed `101`; plus `1` UCI `fedavg_lr` `K=3` seed `202` with `TP=0, FP=1`).
- **Post-Experiment Supplementary Matrices (`experiments/supplementary/`):** **120 / 120 supplementary runs COMPLETED** (`80` Tier 1 factor-isolation runs across `label_skew_only_k5` and `quantity_skew_only_k5`; `40` Tier 2 `val_roc_auc` checkpointing-sensitivity runs on `non_iid_a0.3_k5` with validation-only Platt calibration), stored strictly separate from original `360`-run CSVs tracked by `experiments/results/original_360_sha256_manifest.json`.

---

## 3. Actual Empirical Performance Summary (Mean ± SD Across 10 Seeds, $t = 0.50$)

### BNPL (Primary, Synthetic)
| Model / Regime | ROC-AUC | PR-AUC | Recall ($t=0.50$) | F1 ($t=0.50$) | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Centralized XGBoost | 0.7113 ± 0.0080 | 0.5595 ± 0.0168 | 0.4228 ± 0.0416 | 0.4843 ± 0.0268 | 0.2013 | 0.0233 |
| Centralized LR (sklearn) | 0.7014 ± 0.0050 | 0.5461 ± 0.0104 | 0.4455 ± 0.0126 | 0.4929 ± 0.0089 | 0.2088 | 0.0443 |
| Centralized MLP (PyTorch) | 0.7004 ± 0.0104 | 0.5481 ± 0.0155 | 0.4244 ± 0.0620 | 0.4749 ± 0.0376 | 0.2046 | 0.0190 |
| FedAvg-MLP (IID, $K=3$) | 0.6985 ± 0.0086 | 0.5440 ± 0.0153 | 0.5165 ± 0.0521 | 0.5247 ± 0.0249 | 0.2048 | 0.0213 |
| FedAvg-MLP (IID, $K=5$) | 0.6925 ± 0.0108 | 0.5351 ± 0.0171 | 0.4959 ± 0.0625 | 0.5095 ± 0.0332 | 0.2058 | 0.0185 |
| FedAvg-MLP (IID, $K=10$) | 0.6821 ± 0.0143 | 0.5203 ± 0.0198 | 0.4521 ± 0.0655 | 0.4811 ± 0.0412 | 0.2083 | 0.0190 |
| FedAvg-MLP (Non-IID $\alpha=0.3, K=5$) | 0.6900 ± 0.0116 | 0.5307 ± 0.0178 | 0.3789 ± 0.0846 | 0.4382 ± 0.0595 | 0.2096 | 0.0374 |
| FedAvg-MLP (Geographic, $K=6$) | 0.6904 ± 0.0125 | 0.5315 ± 0.0189 | 0.4771 ± 0.0535 | 0.5005 ± 0.0299 | 0.2063 | 0.0197 |

### UCI Credit Card Default (Secondary Cross-Domain)
| Model / Regime | ROC-AUC | PR-AUC | Recall ($t=0.50$) | F1 ($t=0.50$) | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Centralized XGBoost | 0.7821 ± 0.0080 | 0.5585 ± 0.0169 | 0.3682 ± 0.0141 | 0.4763 ± 0.0138 | 0.1343 | 0.0135 |
| Centralized Random Forest | 0.7805 ± 0.0075 | 0.5567 ± 0.0161 | 0.3618 ± 0.0129 | 0.4701 ± 0.0134 | 0.1347 | 0.0155 |
| Centralized MLP (PyTorch) | 0.7779 ± 0.0070 | 0.5540 ± 0.0145 | 0.3711 ± 0.0173 | 0.4775 ± 0.0147 | 0.1349 | 0.0124 |
| Centralized LR (sklearn) | 0.7231 ± 0.0068 | 0.5058 ± 0.0163 | 0.2426 ± 0.0140 | 0.3613 ± 0.0178 | 0.1450 | 0.0506 |
| FedAvg-MLP (IID, $K=3$) | 0.7771 ± 0.0067 | 0.5528 ± 0.0137 | 0.3742 ± 0.0155 | 0.4802 ± 0.0156 | 0.1350 | 0.0130 |
| FedAvg-MLP (IID, $K=5$) | 0.7745 ± 0.0062 | 0.5491 ± 0.0136 | 0.3788 ± 0.0135 | 0.4821 ± 0.0123 | 0.1354 | 0.0136 |
| FedAvg-MLP (IID, $K=10$) | 0.7699 ± 0.0060 | 0.5445 ± 0.0149 | 0.3797 ± 0.0130 | 0.4817 ± 0.0114 | 0.1362 | 0.0154 |
| FedAvg-MLP (Non-IID $\alpha=0.3, K=5$) | 0.7504 ± 0.0405 | 0.5127 ± 0.0564 | 0.2270 ± 0.1466 | 0.3130 ± 0.1907 | 0.1545 | 0.0846 |

---

## 4. Key Findings & Statistical Significance
- **Centralized vs. Federated:** Under IID $K=3$, FedAvg-MLP matches centralized MLP within statistical noise on both BNPL (micro Holm $p = 0.4316$, group Holm $p = 0.8633$) and UCI (micro Holm $p = 0.1934$, group Holm $p = 0.7734$). At $K=10$ IID, FedAvg-MLP lags significantly on both BNPL ($p_{\text{grp}} = 0.0410$) and UCI ($p_{\text{grp}} = 0.0469$). Centralized XGBoost leads all neural and linear models on both datasets ($p_{\text{grp}} \le 0.0195$).
- **IID vs. Non-IID ($\alpha=0.3$):** Dirichlet partitioning introduces severe combined label skew and sample-count skew (`51–6,032` BNPL; `59–20,684` UCI). Default-class Recall@$0.50$ and F1@$0.50$ drop sharply and significantly across both datasets (e.g., BNPL FedAvg-MLP $K=5$ Recall $0.4959 \to 0.3789$, $p_{\text{micro}} = 0.0176$; UCI FedAvg-MLP $K=5$ Recall $0.3788 \to 0.2270$, $p_{\text{micro}} = 0.0059$), accompanied by substantial ECE calibration degradation and LR weight drift (cosine similarity dropping to $0.7693$ on UCI).
- **BNPL Geographic Cohorts ($K=6$):** Near-IID across countries ($\chi^2 = 2.1343, p = 0.8303$; $\text{JSD} = 0.00007$ bits); `FedAvg-MLP` achieves `0.6904` ROC-AUC ($p_{\text{grp}} = 0.0977$ vs. Centralized MLP).
- **Statistical Totals:** Across `405` paired Wilcoxon tests ($n=10$ seeds), `211` are significant at $\alpha = 0.05$ under micro-family Holm correction and `176` under broader group-level Holm correction; `11/40` Friedman client-count sensitivity tests remain significant after Holm correction (`p_Holm = 0.0018` for IID ROC-AUC across $K \in \{3, 5, 10\}$).
- **Communication Overhead:** Uncompressed `float32` payloads are compact: `0.015–0.108 MiB` total for FedAvg-LR (`23`/`34` params) and `2.800–17.094 MiB` total for FedAvg-MLP (`3,777`/`4,481` params).

---

## 5. Key Findings & Supplementary Sensitivity Analyses (120 Runs + Nadeau–Bengio Check)
- **Tier 1 Factor Isolation (`80` runs at $K=5$):** Orthogonal controls on identical splits show `quantity_skew_only_k5` (`Gini = 0.3843` BNPL / `0.3855` UCI, `JSD = 0.00000`) causes **`0/40` Round-1 collapses and zero significant predictive degradation** vs. `iid_k5` (all Holm $p \ge 0.0645$, $p_{\text{NB}} \ge 0.1348$). Conversely, `label_skew_only_k5` (equal client sizes, `mean JSD = 0.12024` / `0.10551`) reproduces significant Recall@$0.50$ and ECE degradation (`UCI fedavg_mlp` Recall $0.3788 \to 0.1866$, $p_{\text{Holm}} = 0.0234$; ECE $0.0136 \to 0.1078$, $p_{\text{Holm}} = 0.0234$), while joint non-IID ($\alpha=0.3$) amplifies Round-1 collapses (`1/40 -> 8/40`) and cross-seed variance.
- **Tier 2 Checkpointing Sensitivity (`40` runs at $K=5$, Non-IID):** Switching early stopping/checkpoint selection from `min(val_loss)` to `max(val_roc_auc)` eliminates Round-1 lock-in (`8/40 -> 0/40`) and improves UCI ROC-AUC (`fedavg_lr`: $0.7073 \to 0.7190$, $p_{\text{Holm}} = 0.0195$; `fedavg_mlp`: $0.7504 \to 0.7656$, $p_{\text{Holm}} = 0.0156$). Uncalibrated ROC-AUC checkpointing still leaves Recall@$0.50$ and ECE degraded (`0.2243` / `0.0908` UCI MLP); validation-only 1D Platt scaling restores `BNPL fedavg_lr` Recall ($0.4201$) and lowers `UCI fedavg_mlp` ECE to $0.0122$ ($p_{\text{Holm}} = 0.0117$).
- **Nadeau–Bengio (2003) Correlated-Split Sensitivity:** Resampling correction ($\text{SE} \times 1.773$) confirms structural gaps (`Cent MLP vs. FedAvg-MLP IID K=10`, `UCI XGB vs. MLP`, `K=5` non-IID Recall drops) remain significant ($p_{\text{NB}} < 0.05$), whereas smaller or high-variance effects attenuate.

---

## 6. Key Limitations, Independent Review & Reproduction
- **Limitations:** Synthetic BNPL corpus with undocumented target generation, 1:1 user-to-transaction structure, 12-month temporal gap, simulated local FL environment with pooled validation monitoring (plus pooled validation dependency for post-hoc Platt scaling), absence of formal differential privacy/secure aggregation, combined label+quantity skew in Dirichlet splits, and cross-domain gap to 2005 credit-card data.
- **Independent Review & Preservation:** Audited in `reports/independent_review.md` and `reports/POST_EXPERIMENT_RESEARCH_AUDIT.md`. Original `45` core files are preserved with SHA-256 verification (`experiments/results/original_360_sha256_manifest.json`) and full project backup (`BNPL_FL_Research_v1_original_backup/`).
- **Reproduction Commands:**
  - Tests (including SHA-256 preservation & LaTeX verification): `BNPL_FL_Research/.venv/bin/pytest BNPL_FL_Research/tests -v`
  - Original Pipeline (`360` runs): `BNPL_FL_Research/.venv/bin/python BNPL_FL_Research/run_all.py --workers 4`
  - Supplementary Matrices (`120` runs) & Statistics/Figures: `BNPL_FL_Research/.venv/bin/python -m BNPL_FL_Research.src.supplementary_experiments --workers 4 && BNPL_FL_Research/.venv/bin/python -m BNPL_FL_Research.src.supplementary_analysis`
  - Clean Manuscript PDF: `cd BNPL_FL_Research/manuscript && rm -f main.aux main.bbl main.blg main.log main.out main.pdf && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex`
