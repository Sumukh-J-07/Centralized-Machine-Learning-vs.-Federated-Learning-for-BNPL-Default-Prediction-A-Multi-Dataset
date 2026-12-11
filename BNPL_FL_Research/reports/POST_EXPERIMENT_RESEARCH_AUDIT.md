# Post-Experiment Research Validation Audit

**Scope:** Read-only forensic audit of the completed 360-run empirical study (`BNPL_FL_Research/`) covering: (1) non-IID partitioning confounding, (2) all 25 Round-1 stateless-SGD collapses, (3) independent statistical recalculation, (4) FedAvg implementation and communication accounting, (5) dataset integrity and leakage controls, (6) line-by-line manuscript-vs-CSV/LaTeX consistency, (7) minimum supplementary controls, and (8) submission readiness.  
**Audit Policy:** No experiments were re-run, no saved results or checkpoints were overwritten, and no manuscript `.tex`/`.bib` files were modified during this audit.

---

## 1. Confirmed Strengths

1. **Raw Data Integrity & Cross-Dataset Separation:**
   - The raw BNPL workbook (`data/raw/Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx`) is bit-for-bit identical to the original workspace file (SHA-256 `e846fadf82549e17b27ec34e4fc26334abb665732b819a228ed01cb82ea0ee3a`; `10,345` rows × `17` columns, `0` nulls, `0` duplicates).
   - The secondary benchmark (`data/raw/uci_default_credit_card_clients.csv`, UCI ID 350, DOI `10.24432/C55S3H`, CC BY 4.0) contains `30,000` rows × `24` columns matching `data/processed/uci_audited.csv` (`uci_raw[uci_aud.columns].equals(uci_aud) == True`). Both corpora are strictly segregated in splits, preprocessing, modeling, and reporting.
2. **Verified Mathematical Leakage Controls (Distinguished from Undocumented Target Assumptions):**
   - *Mathematically proven relationships:*
     - `risk_score = 340.0 - 0.4 * credit_score + 2.0 * repayment_delay_days + 20.0 * missed_payments` ($R^2 = 1.000000$, max residual `1.606e-12`).
     - `debt_to_income_ratio = purchase_amount / monthly_income` ($r = 1.000000$, max error `9.975e-17`).
     - `customer_segment` reconstructed with `100.00%` accuracy by a depth-4 decision tree whose fitted splits use solely `credit_score` and `risk_score` (branching on `risk_score <= 259.0` at `credit_score <= 300.5`).
   - *Documented domain/generation assumptions (explicitly separated from mathematical proofs):* `default_flag` generation formula is undocumented (stochastic/probabilistic; depth-5 DT 5-fold CV AUC `0.7651`); `repayment_delay_days` and `missed_payments` are excluded as post-origination servicing outcomes because the 1:1 unique `user_id` mapping prevents verifying prior-loan history. Removing the 4 leaky columns eliminates a `+0.0524` 5-fold CV LR ROC-AUC inflation (`0.7523 -> 0.6999`).
   - *UCI temporal horizon verified:* All 23 predictors cover static demographics/credit limits and Apr–Sep 2005 histories preceding the October 2005 next-month default target.
3. **Train/Validation/Test & Preprocessing Isolation:**
   - Across all `10` seeds on both datasets (`bnpl`: `7241 / 1552 / 1552`; `uci`: `21000 / 4500 / 4500`), saved split arrays (`experiments/results/splits/*.npz`) are strictly disjoint and exhaustive.
   - `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) is fitted strictly on `train_df` (`src/preprocessing.py`); `bnpl_audited.csv` retains `user_id` and `transaction_date` solely for provenance tracing while `BNPL_AUDITED_FEATURES` restricts modeling to the `10` audited predictors (`22` encoded features).
4. **Exact FedAvg Aggregation & Theoretical Communication Accounting:**
   - `fedavg_aggregate` (`src/federated_models.py`) aggregates all trainable tensors in `torch.float64` using exact sample-size weights (`sum(n_k * w_k) / sum(n_k)`) across matched architectures (`2` tensors / `23` or `34` params for LR; `10` tensors / `3,777` or `4,481` params for MLP with `LayerNorm`, avoiding `BatchNorm` running-stat drift).
   - Byte accounting across all `260` FL runs matches `downlink_bytes = uplink_bytes = rounds_executed * K * 4 * param_count`, `total_bytes_executed = 2 * downlink_bytes`, and `total_mb_executed = total_bytes_executed / 1024^2` to `1e-12`, explicitly tagged `measurement_type = "theoretical_uncompressed_float32_payload"`.
5. **Exact Statistical Reproducibility:**
   - Independent recalculation reproduced all `405` paired Wilcoxon tests (`p`, `W`, `mean_diff`, `median_diff`, `r_rb`, `cohens_dz`), micro-family and group-level Holm adjustments, all `40` Friedman tests, and all `36` `aggregated_summary` rows with `max_err = 0.00e+00`.
   - All `360 / 360` pre-registered runs (`100` centralized + `140` BNPL FL + `120` UCI FL) completed (`status == COMPLETED`) with `0` NaNs across all evaluation metrics (`client_metrics.csv` also has `0` NaNs across `3,120` rows).

---

## 2. Methodological Weaknesses

1. **Confounded Label Skew and Sample-Quantity Skew in Dirichlet Partitioning:**
   - `partition_dirichlet_non_iid` (`src/client_partitioning.py`) draws two independent class-wise vectors $p_0, p_1 \sim \text{Dirichlet}(\alpha = 0.3)$. This simultaneously induces extreme **label skew** and extreme **sample-quantity skew**:

| Dataset | Regime | Mean `nk_min` | Mean `nk_max` | Mean `nk_ratio` (`max/min`) | Mean `nk_gini` | Mean `max_share` | Mean Local Steps Ratio | Mean `weighted_jsd` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BNPL | `non_iid_a0.3_k3` | 761.1 | 4270.7 | 15.76x | 0.3231 | 58.98% | 11.14x | 0.1313 |
| BNPL | `non_iid_a0.3_k5` | 379.5 | 3324.4 | 17.67x | 0.3843 | 45.91% | 14.17x | 0.0785 |
| BNPL | `non_iid_a0.3_k10` | 91.7 | 2112.0 | 28.91x | 0.4536 | 29.17% | 25.37x | 0.0886 |
| UCI | `non_iid_a0.3_k3` | 1089.2 | 14767.5 | 53.85x | 0.4342 | 70.32% | 45.12x | 0.1022 |
| UCI | `non_iid_a0.3_k5` | 1210.0 | 9590.4 | 17.53x | 0.3855 | 45.67% | 14.79x | 0.0724 |
| UCI | `non_iid_a0.3_k10` | 180.4 | 7363.6 | 62.82x | 0.4871 | 35.06% | 51.24x | 0.0869 |

   - **Forensic attribution across the 120 non-IID runs (Spearman $\rho$):** Pure quantity-skew metrics (`nk_ratio`, `nk_gini`) alone do not predict degradation (`|rho| <= 0.176, p >= 0.18`). In contrast, `weighted_jsd` correlates strongly with degradation (UCI `auc_drop`: $\rho = +0.805, p < 0.001$; `rec_drop`: $\rho = +0.788, p < 0.001$; BNPL `auc_drop`: $\rho = +0.538, p < 0.001$), and the **joint interaction metric `dom_client_rate`** (default prevalence of the largest client) correlates strongly across both datasets (UCI `auc_drop` $\rho = -0.747$, `rec_drop` $\rho = -0.822$, `r1_collapse` $\rho = -0.587$, all $p < 0.001$; BNPL `auc_drop` $\rho = -0.448$, `rec_drop` $\rho = -0.575$, `r1_collapse` $\rho = -0.347$, $p \le 0.007$). Thus, observed degradation arises from **label skew amplified by quantity-skew weighting and uneven local SGD step counts** under fixed `E = 2, B = 64` (FedNova objective inconsistency), which cannot be cleanly disentangled without factorial controls.
2. **BCE-Loss Early-Stopping Lock-In Under Stateless SGD:**
   - Monitoring pooled validation `BCEWithLogitsLoss` (`min_rounds = 15, patience = 10`) without LR decay or momentum discards models whose rank ordering (`val_roc_auc`) is actively improving whenever negative bias shift raises validation BCE loss past Round 1.
3. **Pooled Validation Convenience & Asymmetric Hyperparameter Tuning:**
   - FL checkpointing and `val_opt_threshold` rely on the pooled centralized validation split rather than decentralized client validation. Classical baselines (`sklearn` LR, RF, XGBoost) tune hyperparameter grids per seed on validation, whereas PyTorch centralized and FL models share fixed SGD schedules.
4. **Naming, Feature, and Interpretability Scope Minor Issues:**
   - `communication_metrics.csv` columns remain named `total_mb_executed` / `total_mb_to_best` while storing binary MiB (`bytes / 1024^2`).
   - BNPL `geo_k6` retains `location_*` one-hot columns (verified benign on LR weights `-0.073` to `+0.011`, tracking `iid_k5`, though locally constant per silo).
   - `TreeSHAP` and 10-repeat permutation importance cover seed `42` centralized models only; federated `fedavg_mlp` feature attributions were not evaluated.

---

## 3. Incorrect or Unsupported Conclusions & Manuscript Consistency Defects

Line-by-line cross-checking of `manuscript/main.tex`, `manuscript/main.log`, `manuscript/main.aux`, `manuscript/sections/*.tex`, `manuscript/references.bib`, and `tables/*.tex` against the saved CSVs identified **six concrete defects**:

1. **[CRITICAL — BLOCKING] Table 8 (`tab08_statistical_tests`) Missing From Compiled PDF & Broken Cross-Reference:**
   - `sec04_results.tex` L131 cites `Table~\ref{tab:statistical_tests}`, but `\input{../tables/tab08_statistical_tests}` is completely absent from `sec04_results.tex`. Consequently, `tab:statistical_tests` is undefined in `main.aux` (rendering `Table ??` in the PDF), and `main.log` L1012 warns `Label(s) may have changed. Rerun to get cross-references right.`
2. **[CRITICAL — BLOCKING] Four LaTeX Math-Mode Errors in `tables/tab09_communication_overhead.tex`:**
   - `src/tables.py` writes table captions without passing them through `_escape_tex`, leaving unescaped `1024^2` and literal Unicode `±` inside `\caption{...}` of `tab09_communication_overhead.tex` L3. `main.log` records 4 `! Missing $ inserted.` errors (L867, 881, 889, 903) and 4 `Command \textpm invalid in math mode` warnings (L876, 879, 898, 901). `tests/test_end_to_end_artifacts.py` failed to catch these because it asserted only against `"Undefined control sequence"`.
3. **[MODERATE — NUMERICAL ERROR] Wrong Median Difference in `sec04_results.tex` L131:**
   - Prose states `\Delta_{\text{med}} = -0.0029` for `BNPL FedAvg-LR IID vs. Non-IID at K=10`; the actual value in `statistical_tests.csv` and `tab08_statistical_tests.csv` is **`-0.0024`** (`-0.002429`).
4. **[MODERATE — INCOMPLETE REPORTING] Incomplete Zero-Recall Count in `sec04_results.tex` L53:**
   - Prose mentions only *"2 UCI K=5 seeds degenerating to all-negative t=0.50 predictions"*, omitting **5 other zero-recall runs** (`bnpl__fedavg_mlp__non_iid_a0.3_k3__k3__seed101`, `uci__fedavg_mlp__non_iid_a0.3_k3__k3__seed101`, `uci__fedavg_mlp__non_iid_a0.3_k10__k10__seed303`, `uci__fedavg_lr__non_iid_a0.3_k3__k3__seed101` — all strictly all-negative `tp=0, fp=0` — plus `uci__fedavg_lr__non_iid_a0.3_k3__k3__seed202` with `tp=0, fp=1`). Across all `360` runs, there are **7 zero-recall runs** (`6` strictly all-negative).
5. **[MODERATE — OVERSTATED CONCLUSION] Unsupported "Statistically Indistinguishable" Claim for BNPL `geo_k6` (`sec05_discussion_conclusion.tex` L31):**
   - Prose states FedAvg-MLP across six BNPL country silos achieves performance *"statistically indistinguishable from centralized MLP"*. In reality, raw Wilcoxon $p = 0.0195$, $\Delta_{\text{mean}} = +0.0100$, $r_{\text{rb}} = +0.818$, and 95% bootstrap CI `[+0.0041, +0.0157]` excludes zero; only after Holm adjustment ($p_{\text{micro}} = 0.0586$, $p_{\text{grp}} = 0.0977$) does it exceed $0.05$. This phrasing contradicts `sec04` L137's explicit warning not to treat non-significant small-sample Holm $p$-values as proof of zero difference.
6. **[MINOR] Uncited BibTeX Entry, Metric Scope, and Front-Matter Placeholders:**
   - `lundberg2017shap` exists in `references.bib` (`29` entries) but is uncited in `sections/*.tex` (`28` cited keys) despite `sec04` L114 discussing TreeSHAP.
   - `sec03` L58 states that `tab11` reports only F1 and Recall at the validation-selected threshold, whereas `tab11` now also reports Precision and `Mean t*`.
   - `main.tex` L36–37 retains placeholder `\author{Honours Research Study}` and `\date{\today}`.

---

## 4. Training Instability Findings (All 25 Round-1 Stateless-SGD Collapses)

Across all `260` federated runs, **`0 / 140`** IID/geographic runs collapsed to Round 1 (minimum `rounds_to_best`: `33–45` on BNPL, `43` on UCI `fedavg_mlp`, `3` on UCI `fedavg_lr` IID without Round-1 lock-in). In contrast, **`25 / 120` (`20.8%`)** non-IID runs restored Round-1 checkpoints (`rounds_executed = 15, rounds_to_best = 1`): **BNPL LR `3/30`, BNPL MLP `1/30`, UCI LR `17/30`, UCI MLP `4/30`**.

### Complete Forensic Inventory of All 25 Collapsed Runs

| `run_id` | `vl1` | `vl2` | `vl_end` | `auc1` | `max_auc(2..15)` | `dom_n / N` | `dom_rate` | Test AUC | Test Rec | `TP / FP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bnpl__fedavg_lr__non_iid_a0.3_k10__k10__seed707` | 0.6349 | 0.6415 | 0.6640 | 0.6601 | 0.6801 | 2892/7241 (40%) | 0.029 | 0.6550 | 0.0660 | 40 / 33 |
| `bnpl__fedavg_lr__non_iid_a0.3_k3__k3__seed505` | 0.6588 | 0.6750 | 0.6702 | 0.6304 | 0.6881 | 4350/7241 (60%) | 0.010 | 0.6377 | 0.0116 | 7 / 2 |
| `bnpl__fedavg_lr__non_iid_a0.3_k5__k5__seed909` | 0.6386 | 0.6479 | 0.6502 | 0.6615 | 0.6952 | 4147/7241 (57%) | 0.033 | 0.6783 | 0.0165 | 10 / 9 |
| `bnpl__fedavg_mlp__non_iid_a0.3_k3__k3__seed101` | 0.7215 | 0.7512 | 0.8817 | 0.6228 | 0.6701 | 3783/7241 (52%) | 0.001 | 0.6296 | 0.0000 | 0 / 0 |
| `uci__fedavg_lr__non_iid_a0.3_k10__k10__seed42` | 0.5181 | 0.5449 | 0.5566 | 0.6714 | 0.7042 | 10764/21000 (51%) | 0.009 | 0.6830 | 0.0120 | 12 / 4 |
| `uci__fedavg_lr__non_iid_a0.3_k10__k10__seed202` | 0.4769 | 0.4828 | 0.4869 | 0.7104 | 0.7201 | 8503/21000 (40%) | 0.047 | 0.6992 | 0.0532 | 53 / 18 |
| `uci__fedavg_lr__non_iid_a0.3_k10__k10__seed303` | 0.5172 | 0.5510 | 0.5736 | 0.6765 | 0.7060 | 7267/21000 (35%) | 0.006 | 0.6776 | 0.0050 | 5 / 4 |
| `uci__fedavg_lr__non_iid_a0.3_k10__k10__seed404` | 0.4806 | 0.4890 | 0.4924 | 0.7106 | 0.7279 | 7349/21000 (35%) | 0.026 | 0.7085 | 0.0161 | 16 / 9 |
| `uci__fedavg_lr__non_iid_a0.3_k10__k10__seed505` | 0.4836 | 0.4926 | 0.4982 | 0.7144 | 0.7401 | 5070/21000 (24%) | 0.007 | 0.7014 | 0.0341 | 34 / 7 |
| `uci__fedavg_lr__non_iid_a0.3_k10__k10__seed606` | 0.4829 | 0.4947 | 0.4958 | 0.7067 | 0.7290 | 9936/21000 (47%) | 0.041 | 0.7094 | 0.0241 | 24 / 12 |
| `uci__fedavg_lr__non_iid_a0.3_k10__k10__seed707` | 0.4941 | 0.4977 | 0.4971 | 0.6675 | 0.7009 | 7528/21000 (36%) | 0.033 | 0.7080 | 0.0321 | 32 / 13 |
| `uci__fedavg_lr__non_iid_a0.3_k3__k3__seed101` | 0.5697 | 0.5958 | 0.5902 | 0.6832 | 0.7214 | 14013/21000 (67%) | 0.001 | 0.6888 | 0.0000 | 0 / 0 |
| `uci__fedavg_lr__non_iid_a0.3_k3__k3__seed202` | 0.5582 | 0.5769 | 0.5757 | 0.7075 | 0.7199 | 16296/21000 (78%) | 0.014 | 0.6970 | 0.0000 | 0 / 1 |
| `uci__fedavg_lr__non_iid_a0.3_k3__k3__seed606` | 0.5260 | 0.5394 | 0.5400 | 0.7066 | 0.7248 | 13402/21000 (64%) | 0.014 | 0.7091 | 0.0020 | 2 / 3 |
| `uci__fedavg_lr__non_iid_a0.3_k3__k3__seed707` | 0.5225 | 0.5314 | 0.5286 | 0.6810 | 0.6997 | 11306/21000 (54%) | 0.006 | 0.7170 | 0.0020 | 2 / 2 |
| `uci__fedavg_lr__non_iid_a0.3_k3__k3__seed808` | 0.5112 | 0.5212 | 0.5202 | 0.7084 | 0.7297 | 15901/21000 (76%) | 0.031 | 0.7000 | 0.0151 | 15 / 9 |
| `uci__fedavg_lr__non_iid_a0.3_k5__k5__seed42` | 0.4894 | 0.4940 | 0.4946 | 0.6834 | 0.7022 | 8055/21000 (38%) | 0.145 | 0.6964 | 0.0512 | 51 / 16 |
| `uci__fedavg_lr__non_iid_a0.3_k5__k5__seed101` | 0.5198 | 0.5402 | 0.5391 | 0.6740 | 0.7204 | 8001/21000 (38%) | 0.004 | 0.6801 | 0.0010 | 1 / 0 |
| `uci__fedavg_lr__non_iid_a0.3_k5__k5__seed606` | 0.5237 | 0.5398 | 0.5411 | 0.7086 | 0.7284 | 12503/21000 (60%) | 0.009 | 0.7102 | 0.0030 | 3 / 4 |
| `uci__fedavg_lr__non_iid_a0.3_k5__k5__seed707` | 0.5279 | 0.5471 | 0.5483 | 0.6765 | 0.6997 | 10764/21000 (51%) | 0.001 | 0.7127 | 0.0020 | 2 / 0 |
| `uci__fedavg_lr__non_iid_a0.3_k5__k5__seed909` | 0.5738 | 0.6105 | 0.6175 | 0.6784 | 0.7123 | 15253/21000 (73%) | 0.011 | 0.6897 | 0.0030 | 3 / 0 |
| `uci__fedavg_mlp__non_iid_a0.3_k10__k10__seed303` | 0.6693 | 0.6935 | 0.6902 | 0.6031 | 0.7430 | 7267/21000 (35%) | 0.006 | 0.5725 | 0.0000 | 0 / 0 |
| `uci__fedavg_mlp__non_iid_a0.3_k3__k3__seed101` | 0.8039 | 0.8654 | 0.9684 | 0.6523 | 0.7412 | 14013/21000 (67%) | 0.001 | 0.6626 | 0.0000 | 0 / 0 |
| `uci__fedavg_mlp__non_iid_a0.3_k5__k5__seed101` | 0.6917 | 0.7418 | 0.8411 | 0.6340 | 0.7386 | 8001/21000 (38%) | 0.004 | 0.6439 | 0.0000 | 0 / 0 |
| `uci__fedavg_mlp__non_iid_a0.3_k5__k5__seed707` | 0.6431 | 0.6556 | 0.7364 | 0.6988 | 0.7335 | 10764/21000 (51%) | 0.001 | 0.7288 | 0.0000 | 0 / 0 |

- **Numerical Stability & Reproducibility:** Zero (`0/25`) runs exhibited `NaN` or `Inf` gradients/losses; saved checkpoint biases remain finite (`-0.1915`, `-1.0592`, `-0.0854`). In-memory re-execution (`save_artifacts=False`) of three collapsed runs (`bnpl_mlp_k3_s101`, `uci_lr_k3_s101`, `uci_mlp_k5_s101`) reproduced `rounds_to_best = 1`, `rounds_executed = 15`, `roc_auc`, and `brier_score` to `0.00e+00`.
- **Root-Cause Diagnosis (Genuine Optimization + Early-Stopping-Metric Instability, NOT a Code Bug):**
  1. In `24/25` collapses, the largest client (`24%–78%` of training samples) has near-zero defaults (`0.1%–4.7%`; `14.5%` in the 25th). Under FedAvg + fixed `E=2, B=64`, this client runs up to `50x` more local updates toward negative logits and receives `24%–78%` of aggregation weight, causing severe global calibration shift (`vl2 > vl1`).
  2. **Critical observation:** In **`25 / 25` (`100%`)** of collapsed runs, `val_roc_auc` actually **improved** during rounds `2..15` (mean missed `val_roc_auc` gain `+0.0379`; **`+0.0920`** on UCI `fedavg_mlp`, reaching `+0.1399` on `uci_mlp_k10_s303`: `0.6031 -> 0.7430`). Early stopping on `val_loss` mistook calibration drift for divergence and locked in untrained Round-1 checkpoints.

---

## 5. Statistical Issues

1. **Exact Arithmetic Integrity:** All `405` Wilcoxon tests, micro-family (`211/405` sig.) and group-level (`176/405` sig.) Holm adjustments, `40` Friedman tests (`12/40` raw, `11/40` Holm sig.), and `36` aggregated summaries match independent recalculation (`max_err = 0.00e+00`). Global 405-test Holm yields `0/405` (mathematically unreachable at $n=10$ because $0.001953 \times 405 = 0.791$), whereas global Benjamini–Hochberg FDR yields `224/405`.
2. **Correlated Resampling Bias (Nadeau & Bengio, 2003):** Because the 10 `70/15/15` splits overlap within each finite dataset ($n_{\text{test}}/n_{\text{train}} = 0.15/0.70 = 0.2143$), uncorrected variance understates sampling uncertainty by a factor of $(0.10 + 0.2143)/0.10 = 3.143\times$ ($\text{SE} \times 1.773$). Comparing paired Wilcoxon (`grp_holm`) against Nadeau–Bengio corrected $t$-tests (`NB_p`) on key ROC-AUC pairs reveals clear sensitivity:

| Dataset | Comparison | Mean $\Delta$ | Wilcoxon $p$ | Grp Holm $p$ | Nadeau–Bengio $t$ | Nadeau–Bengio $p$ |
|---|---|---:|---:|---:|---:|---:|
| BNPL | `centralized_xgb` vs `centralized_mlp` | +0.0109 | 0.0137 | **0.0137** | +1.84 | 0.0986 |
| BNPL | `centralized_mlp` vs `fedavg_mlp (iid_k3)` | +0.0019 | 0.4316 | 0.8633 | +0.59 | 0.5703 |
| BNPL | `centralized_mlp` vs `fedavg_mlp (iid_k5)` | +0.0079 | 0.0195 | 0.0977 | +1.69 | 0.1256 |
| BNPL | `centralized_mlp` vs `fedavg_mlp (iid_k10)` | +0.0183 | 0.0020 | **0.0410** | +2.44 | **0.0376** |
| BNPL | `centralized_mlp` vs `fedavg_mlp (geo_k6)` | +0.0100 | 0.0195 | 0.0977 | +1.80 | 0.1046 |
| BNPL | `fedavg_mlp`: IID vs Non-IID ($K=3$) | +0.0166 | 0.0020 | **0.0117** | +1.39 | 0.1976 |
| UCI | `centralized_xgb` vs `centralized_mlp` | +0.0042 | 0.0098 | **0.0195** | +2.66 | **0.0261** |
| UCI | `centralized_mlp` vs `fedavg_mlp (iid_k3)` | +0.0008 | 0.1934 | 0.7734 | +0.88 | 0.4016 |
| UCI | `centralized_mlp` vs `fedavg_mlp (iid_k5)` | +0.0034 | 0.0039 | **0.0469** | +2.18 | 0.0573 |
| UCI | `centralized_mlp` vs `fedavg_mlp (iid_k10)` | +0.0079 | 0.0039 | **0.0469** | +3.33 | **0.0089** |
| UCI | `fedavg_mlp`: IID vs Non-IID ($K=3$) | +0.0254 | 0.0039 | **0.0195** | +1.25 | 0.2444 |
| UCI | `fedavg_mlp`: IID vs Non-IID ($K=5$) | +0.0240 | 0.0273 | 0.0586 | +0.99 | 0.3464 |
| UCI | `fedavg_mlp`: IID vs Non-IID ($K=10$) | +0.0237 | 0.0020 | **0.0117** | +0.73 | 0.4819 |

3. **Conclusion Calibration:** Several non-IID ROC-AUC differences lose parametric significance under Nadeau–Bengio correction due to high cross-seed variance from collapsed runs, whereas `Cent MLP vs FedAvg-MLP (IID K=10)` and `UCI XGB vs MLP` remain robust across both tests.

---

## 6. Recommended Supplementary Experiments

To isolate the confounded factors identified in Sections 2 and 4 without discarding or overwriting the existing 360-run results:

1. **Control A — Label-Skew-Only (`label_skew_only_k5`):**
   - **Design:** Equal client sample sizes ($n_k = \lfloor N_{\text{train}}/5 \rfloor$: `1,448–1,449` BNPL; `4,200` UCI), guaranteeing identical local SGD gradient-step counts and uniform $1/5$ FedAvg weights, while allocating class-1 and class-0 samples across clients to match the heterogeneous label proportions of `non_iid_a0.3_k5` (matching `weighted_jsd` with `min_per_class >= 5` and fixed $\sum_k n_{k,1} = N_1$).
   - **Isolates:** Pure class-conditional gradient drift without FedNova step-count asymmetry.
2. **Control B — Quantity-Skew-Only (`quantity_skew_only_k5`):**
   - **Design:** Client sample sizes drawn from $\text{Dirichlet}(\alpha = 0.3)$ matching the `nk_gini` / `nk_ratio` disparity of `non_iid_a0.3_k5` (`min_samples_per_client >= 50`), populated via stratified sampling so every client preserves the exact global training default prevalence (`39.05%` BNPL; `22.12%` UCI; `JSD ≈ 0.0000`).
   - **Isolates:** Pure unequal local step-count and sample-size weighting effects without label skew.
3. **Optional Optimization/Checkpointing Diagnostic (`non_iid_a0.3_k5_auc_ckpt`):**
   - **Design:** Re-run `non_iid_a0.3_k5` under the exact same SGD hyperparameters (`lr`, `E=2`, `B=64`) while selecting the best checkpoint via validation `ROC-AUC` (paired with post-hoc validation Platt/temperature scaling) instead of raw `val_loss`.
   - **Isolates:** Whether Round-1 collapses are primarily an early-stopping metric artifact rather than an inability of FedAvg to learn discriminative features.

---

## 7. Exact Minimum Additional Experiment Matrix

Using the existing `K = 5` anchor and all `10` saved `splits/*.npz` files (`42..909`) for exact seed-paired comparisons against existing `iid_k5` and `non_iid_a0.3_k5`:

### Tier 1 — Mandatory Minimum Factor-Isolation Matrix (**80 Runs**, ~2.5–3.5 min on 4 workers)
- **Factors:** `2 datasets (BNPL, UCI)` × `2 FL models (fedavg_lr, fedavg_mlp)` × `2 new controls (label_skew_only_k5, quantity_skew_only_k5)` × `10 seeds` = **`80 runs`**.
- **2×2 Factorial Interpretation (paired with 80 existing $K=5$ FL runs):**
  - Low Label / Low Quantity = Existing `iid_k5` (`40` runs)
  - Low Label / High Quantity = New `quantity_skew_only_k5` (`40` runs)
  - High Label / Low Quantity = New `label_skew_only_k5` (`40` runs)
  - High Label / High Quantity = Existing `non_iid_a0.3_k5` (`40` runs)

### Tier 2 — Strongly Recommended Checkpointing Sensitivity Add-On (**40 Runs**, ~1.5 min on 4 workers)
- **Factors:** `2 datasets (BNPL, UCI)` × `2 FL models (fedavg_lr, fedavg_mlp)` × `1 checkpointing control (non_iid_a0.3_k5_auc_ckpt)` × `10 seeds` = **`40 runs`**.
- **Combined Minimum Recommended Total:** **80 runs** (Tier 1 only) or **120 runs** (Tier 1 + Tier 2). *(No supplementary experiments have been executed yet.)*

---

## 8. Academic Review Readiness Verdict

**Verdict: NOT READY FOR ACADEMIC REVIEW AS-IS.**

### Blocking Fixes Required Before Any Submission (No New Training Needed)
1. Restore `\input{../tables/tab08_statistical_tests}` in `sec04_results.tex` so Table 8 renders and `\ref{tab:statistical_tests}` resolves.
2. Escape `1024^2` and `±` in `src/tables.py` captions (or pass captions through `_escape_tex`), regenerate `tables/tab09_communication_overhead.tex`, and confirm zero `! Missing $ inserted.` errors and zero `Label(s) may have changed` warnings in `main.log`.
3. Fix `-0.0029` $\to$ `-0.0024` in `sec04_results.tex` L131.
4. Report all `7` zero-recall runs (`6` strictly all-negative) in `sec04_results.tex` L53 instead of mentioning only `2`.
5. Revise `sec05_discussion_conclusion.tex` L31 to remove the overstated *"statistically indistinguishable"* characterization of BNPL `geo_k6` (`p_raw = 0.0195`, $r_{\text{rb}} = +0.818$).
6. Cite `lundberg2017shap` where TreeSHAP is introduced (`sec04` L114), update `sec03` L58 to reflect Precision and `Mean t*` in `tab11`, replace `main.tex` author/date placeholders, and tighten `tests/test_end_to_end_artifacts.py` to fail on `"! "` and `"Label(s) may have changed"` in `main.log`.

### Scientific Upgrades Strongly Recommended for Honours / Conference Submission
1. Execute the **80-run Tier 1 factorial controls** (`label_skew_only_k5`, `quantity_skew_only_k5`)—and ideally the **40-run Tier 2 `val_roc_auc` checkpointing check**—appending them cleanly to supplementary result files without overwriting the original 360-run matrix.
2. Report Nadeau–Bengio variance-corrected $p$-values alongside paired Wilcoxon tests in the statistical robustness subsection.
