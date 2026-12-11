# Methodology Clarifications for Independent IEEE Paper Review

This document answers the 12 methodological verification questions strictly from the preserved source code (`BNPL_FL_Research/src/*.py`), configuration (`BNPL_FL_Research/src/config.py`), audited metadata (`BNPL_FL_Research/data/metadata/audit_summary.json`), and documentation (`BNPL_FL_Research/reports/*.md`, `BNPL_FL_Research/manuscript/sections/sec03_methodology.tex`). Where an empirical definition or synthetic mechanism cannot be established from repository artifacts or source documentation, that gap is stated explicitly.

---

## 1. Is `StandardScaler` fitted centrally using pooled training observations, or independently at each federated client?

- **Answer:** **`StandardScaler` is fitted centrally on the pooled $70\%$ training split of each seed**—not independently per client.
- **Exact Code Evidence:**
  - `BNPL_FL_Research/src/preprocessing.py` — `build_preprocessor()` (lines 126–143) constructs `ColumnTransformer([("num", StandardScaler(), num_cols), ("cat", OneHotEncoder(...), cat_cols)])`.
  - `BNPL_FL_Research/src/preprocessing.py` — `prepare_dataset_for_seed()` (lines 146–176) fits the preprocessor once strictly on the pooled $70\%$ training DataFrame (`X_train = preprocessor.fit_transform(train_df[feature_cols]).astype(np.float32)`) and transforms `val_df` and `test_df` using those fitted parameters (`fit_transform` is never called on validation, test, or individual client subsets).
  - `BNPL_FL_Research/src/federated_models.py` — `run_federated_experiment()` (line 163) and `BNPL_FL_Research/src/supplementary_experiments.py` — `_run_supp_fl()` (line 376) slice `prepared.X_train[idx]` for each federated client.
- **Documentation Note:** `BNPL_FL_Research/manuscript/sections/sec03_methodology.tex` (line 5) explains that sharing training means and variances across a horizontal consortium is mathematically equivalent to one-shot federated aggregation of sufficient statistics ($\sum x_i$, $\sum x_i^2$, $n_k$) without pooling raw rows, though in this simulation it was computed directly on the pooled seed training array before partitioning.

---

## 2. How is categorical encoding performed in the federated setting?

- **Answer:** Categorical encoding uses **full-rank `OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.float64)`** fitted centrally on each seed's pooled $70\%$ training split inside the same `ColumnTransformer` as `StandardScaler`.
- **Exact Code Evidence:**
  - `BNPL_FL_Research/src/preprocessing.py` — `build_preprocessor()` (lines 133–140) and `prepare_dataset_for_seed()` (lines 172–175).
  - `BNPL_FL_Research/src/config.py` — `BNPL_CATEGORICAL_FEATURES = ["employment_type", "product_category", "location"]` (lines 59–63; yielding `22` total encoded dimensions alongside `7` numeric features) and `UCI_CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE"]` (line 98; yielding `33` total encoded dimensions alongside `20` numeric features, preserving undocumented codes `EDUCATION` in `{0, 5, 6}` and `MARRIAGE=0` rather than deleting or imputing them; see `reports/data_audit.md` lines 53–56).
  - Full-rank one-hot encoding alongside model intercepts and collinear `debt_to_income_ratio` is regularized via $L_2$ penalties (`weight_decay = 1e-4` in PyTorch/FedAvg, $L_2$ `C` in scikit-learn LR).
  - For BNPL geographic federation (`geo_k6`), all six country clients retain the identical `22`-dimensional encoded schema for architectural and communication-payload parity (`manuscript/sections/sec03_methodology.tex` line 12), meaning the client's own `location` indicator column is constant within each local country shard.

---

## 3. Does federated training use centralized validation data for checkpoint selection?

- **Answer:** **Yes.** Both primary FedAvg runs and Tier 1/Tier 2 supplementary runs evaluate the global aggregated model on the **pooled centralized $15\%$ validation split** (`prepared.X_val`, `prepared.y_val`) at every communication round for checkpoint selection and early stopping, as well as for post-aggregation threshold tuning (`select_optimal_threshold`) and Tier 2 1D Platt scaling. The $15\%$ held-out test set (`prepared.X_test`, `prepared.y_test`) is never touched during training, checkpointing, threshold selection, or calibration.
- **Exact Code Evidence:**
  - Primary 360-run FL (`BNPL_FL_Research/src/federated_models.py` — `run_federated_experiment()`):
    - Lines 180–182: `eval_torch_loss_and_auc(global_model, prepared.X_val, prepared.y_val)`
    - Lines 208–220: Updates `best_global_state` when `val_loss < best_val_loss - 1e-6`, enforces `cfg.fl_min_rounds = 15` and `cfg.fl_patience = 10`.
    - Lines 228–234: Selects F1-optimal threshold `val_opt_t` on `(prepared.y_val, p_val)`.
  - Supplementary Tier 1 & Tier 2 FL (`BNPL_FL_Research/src/supplementary_experiments.py` — `_run_supp_fl()`):
    - Lines 392–395 & 419–434: Monitors either `val_loss < best_score - 1e-6` (Tier 1) or `val_auc > best_score + 1e-6` (Tier 2) on `(prepared.X_val, prepared.y_val)`.
    - Lines 515–522 (Tier 2): Fits 1D Platt scaling (`LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)`) strictly on `(z_val.reshape(-1, 1), prepared.y_val)` before transforming `z_test`.
  - Explicitly disclosed as a simulation design choice / centralized dependency in `manuscript/sections/sec03_methodology.tex` (line 31), `reports/PROJECT_COMPLETION_REPORT.md` (§ 6), and the ICDSBS 2027 manuscript (§ III-B, § IV-E, § V).

---

## 4. How is the held-out test set divided into simulated client-level test slices?

- **Answer:** Client-level test slices are constructed post-training exclusively for client fairness diagnostics (`client_metrics.csv` rows with `eval_scope == "global_model_on_client_test"`), while all headline test metrics evaluate the global aggregated model on the **full pooled $15\%$ held-out test split** (`prepared.X_test`, `prepared.y_test`).
- **Exact Code Evidence:**
  - `BNPL_FL_Research/src/client_partitioning.py` — `build_client_test_slices()` (lines 116–171):
    - **BNPL Geographic (`geo_k6`, `is_geographic=True`):** Deterministic exact slicing by country on `test_df["location"].values == country` (lines 131–137).
    - **IID, Dirichlet Non-IID, and Tier 1 (`is_geographic=False`):** Separately permutes held-out `y_test == 0` and `y_test == 1` indices using `np.random.default_rng(seed + 99999)` (lines 139–151), then allocates them across clients in proportion to each client's training class-0 count `c0_counts` and class-1 count `c1_counts` using largest-remainder integer rounding (`_allocate()`, lines 153–167).
  - `BNPL_FL_Research/src/federated_models.py` — `run_federated_experiment()`:
    - Headline global test metrics (recorded in `federated_results.csv` / `all_experiment_results.csv`): computed on full `prepared.y_test, p_test` (lines 226, 238–240).
    - Client-level diagnostic rows (`client_metrics.csv`): `global_model_on_client_test` uses `c_test_idx = partition.client_test_indices[cid]` (lines 252–284); `local_model_on_global_test` evaluates each client's local checkpoint on the full global `prepared.X_test, prepared.y_test` (lines 287–321).

---

## 5. What is the exact measurement window and definition of `app_usage_frequency`?

- **Answer:** **Cannot be established.** The public Kaggle dataset creator (`shree0910`, *Buy Now and Pay Later Fintech ML Dataset*) provides no documentation specifying the observation window, platform scope, aggregation formula, or physical units of `app_usage_frequency`.
- **Empirical Audit Facts Observed in Repository Artifacts:**
  - `BNPL_FL_Research/reports/data_dictionary.md` (line 14) and `BNPL_FL_Research/src/data_audit.py` (line 399) describe it only from observed values as `"Platform app usage index (1.0..10.0)"` (`float64`, included as an audited application-time numeric predictor).
  - `BNPL_FL_Research/reports/data_audit.md` (line 25) records across all `10,345` BNPL rows: `mean = 5.5241`, `std = 2.5904`, `min = 1.0000`, `median = 5.5500`, `max = 10.0000`, Pearson $r = +0.0039$ with `default_flag`, and mutual information `0.0062`.

---

## 6. Confirm the mathematical definition of `debt_to_income_ratio`.

- **Answer:** **`debt_to_income_ratio` is mathematically identical to `purchase_amount / monthly_income`** across all `10,345` observations in the BNPL dataset.
- **Exact Verification Evidence:**
  - `BNPL_FL_Research/src/data_audit.py` (line 286 & line 548) computes `purchase_amount / monthly_income` vs. `debt_to_income_ratio`.
  - `BNPL_FL_Research/data/metadata/audit_summary.json` (`bnpl.dti_identity`) and `BNPL_FL_Research/reports/feature_leakage_audit.md` (§ 2.4, line 40):
    - Pearson correlation `corr = 1.0` (`1.000000000000`)
    - Maximum absolute error `max_err = 9.974659986866641e-17` (~floating-point machine epsilon)
  - Thus, it represents the single-purchase checkout obligation divided by reported monthly income (not total external household debt service). Because both `purchase_amount` and `monthly_income` exist at checkout, it is leak-free and retained while noting exact collinearity with those two inputs.

---

## 7. How is the default target generated, if documented by the original dataset creator?

- **Answer:** **Cannot be established — the exact synthetic generation formula for BNPL `default_flag` is undocumented by the original creator.**
- **Evidence & Scope Boundaries:**
  - **Dataset A (Synthetic BNPL `default_flag`):** `BNPL_FL_Research/reports/dataset_provenance.md` (§ 1) and `BNPL_FL_Research/reports/feature_leakage_audit.md` (§ 3) explicitly state that the public Kaggle dataset documentation does not disclose how `default_flag` (`6,305` non-defaults, `4,040` defaults, `39.05%` prevalence) was generated. Empirically, even when all `15` candidate columns including leaky post-origination variables (`repayment_delay_days`, `missed_payments`, `risk_score`, `customer_segment`) are included, 5-fold cross-validated ROC-AUC reaches `0.7523` (LR) and `0.7651` (depth-5 Decision Tree) versus `0.6999` (LR) and `0.6952` (RF) on the `10` audited features (`audit_summary.json`), indicating stochastic/probabilistic synthetic target assignment rather than a purely deterministic threshold rule. Conversely, `risk_score = 340 - 0.4*credit_score + 2*repayment_delay_days + 20*missed_payments` ($R^2 = 1.000000$, max residual `1.61e-12`) and `customer_segment` (`100.00%` tree reconstruction from `credit_score` and `risk_score`) were mathematically verified and excluded.
  - **Dataset B (UCI `default_payment_next_month`):** Real historical binary next-month default indicator (October 2005 outcome predicted from April–September 2005 billing/payment records, `22.12%` prevalence) documented by Yeh & Lien (2009), UCI Dataset ID 350 (`reports/dataset_provenance.md` § 2).

---

## 8. How are the 10 paired train/validation/test splits constructed?

- **Answer:** Two-stage stratified random splitting (`70%` train / `15%` validation / `15%` test) over integer row indices using scikit-learn `train_test_split`, cached once per `(dataset, seed)` so every centralized, primary FL, Tier 1, and Tier 2 model shares identical paired splits.
- **Exact Code Evidence:**
  - `BNPL_FL_Research/src/config.py` — `ExperimentConfig.seeds` (lines 133–135): `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]` (persisted in `experiments/results/random_seeds.csv`).
  - `BNPL_FL_Research/src/preprocessing.py` — `create_or_load_splits()` (lines 79–123):
    1. Stage 1: `train_test_split(all_idx, test_size=0.30, stratify=y, random_state=seed)` separates `70%` training (`7,241` BNPL; `21,000` UCI) from `30%` temp.
    2. Stage 2: `train_test_split(temp_idx, test_size=0.50, stratify=y[temp_idx], random_state=seed + 1)` bisects the `30%` temp set equally into `15%` validation (`1,552` BNPL; `4,500` UCI) and `15%` held-out test (`1,552` BNPL; `4,500` UCI).
    3. Sorted index arrays are saved to `experiments/results/splits/{dataset}_seed{seed}_splits.npz` with strict disjointness/exhaustiveness assertions (`lines 120–122`). Because all 10 seeds resample the same finite corpus, splits overlap across seeds ($n_{\text{test}}/n_{\text{train}} = 0.15 / 0.70 = 0.2143$).

---

## 9. How are the client partitions generated for IID, non-IID, geographic, label-skew-only, and quantity-skew-only experiments?

All five schemes partition **strictly the $70\%$ training indices** with deterministic disjointness and full-coverage assertions:

1. **IID (`iid_k3`, `iid_k5`, `iid_k10`):**
   - `BNPL_FL_Research/src/client_partitioning.py` — `partition_iid()` (lines 46–53).
   - Uses `StratifiedKFold(n_splits=K, shuffle=True, random_state=seed)`, producing nearly equal client counts (`Gini <= 0.0001`) and global class balance (`mean JSD <= 0.00001`).
2. **Joint Non-IID Dirichlet ($\alpha = 0.3$; `non_iid_a0.3_k3/k5/k10`):**
   - `BNPL_FL_Research/src/client_partitioning.py` — `partition_dirichlet_non_iid()` (lines 56–100).
   - Using `np.random.default_rng(seed + 1000 * K)`, independently draws `p0 ~ Dir(0.3 * 1_K)` for negatives and `p1 ~ Dir(0.3 * 1_K)` for positives, splitting permuted class index arrays at cumulative cuts until all clients satisfy `c0 + c1 >= 50` and `c0, c1 >= 5` (fallback `min_per_class` `2 -> 1`, max `5,000` attempts). Because class proportions are drawn independently without fixing total client counts, this introduces **both** label skew and quantity skew (e.g., `K=5` `n_k` in `[79, 4559]` on BNPL and `[132, 15253]` on UCI).
3. **BNPL Geographic (`geo_k6`):**
   - `BNPL_FL_Research/src/client_partitioning.py` — `partition_geographic()` (lines 103–113).
   - Partitions `train_df` strictly by `train_df["location"]` across `BNPL_COUNTRIES = ["Australia", "Canada", "Germany", "India", "UK", "USA"]`. Empirically near-IID ($\chi^2 = 2.1343, p = 0.8303$, `mean JSD = 0.000073` bits).
4. **Tier 1 Label-Skew-Only (`label_skew_only_k5`):**
   - `BNPL_FL_Research/src/supplementary_experiments.py` — `partition_label_skew_only()` (lines 89–136) and `_bounded_integer_allocation()` (lines 64–86).
   - Enforces equal client sizes `n_k` within `±1` sample (`1,448–1,449` BNPL; `4,200` UCI; `Gini <= 0.0001`), draws `w ~ Dir(0.3 * 1_5)` using `default_rng(seed + 55555 + offset)` (`offset=0` BNPL, `1000` UCI), allocates positive counts `c1` within `[5, n_k - 5]` summing to `n1_tot` via `_bounded_integer_allocation()`, assigns `c0 = n_k - c1`, and rejects draws with `mean JSD < 0.06` (observed `mean JSD = 0.12024` BNPL, `0.10551` UCI).
5. **Tier 1 Quantity-Skew-Only (`quantity_skew_only_k5`):**
   - `BNPL_FL_Research/src/supplementary_experiments.py` — `partition_quantity_skew_only()` (lines 139–169).
   - Extracts the exact client sample-size vector `n_k` from that seed's `non_iid_a0.3_k5` partition (`Gini = 0.3843` BNPL, `0.3855` UCI), computes uniform class-1 targets `n_k * (n1_tot / n_tot)`, rounds via `_bounded_integer_allocation()` within `[1, n_k - 1]`, and shuffles class indices with `default_rng(seed + 77777 + offset)`, producing `mean JSD = 0.00000` (max per-client JSD `< 4.1e-6`).

---

## 10. What is the exact communication-payload calculation?

- **Answer:** Communication overhead is **analytical uncompressed `float32` parameter payload accounting** (`measurement_type = "theoretical_uncompressed_float32_payload"`), NOT measured network packet traffic (clients run sequentially on one workstation). It omits transport headers, TLS, JSON/protobuf wrappers, and gradient-compression savings.
- **Exact Formula & Code Evidence:**
  - `BNPL_FL_Research/src/federated_models.py` (lines 137–138, 204, 323–349) & `BNPL_FL_Research/src/supplementary_experiments.py` (lines 351–352, 415, 451–453, 467–489):
    - `param_count` $P = \sum_{p \in \text{model.parameters()}, \text{req\_grad}} |p|$ (`23` BNPL LR, `34` UCI LR, `3,777` BNPL MLP, `4,481` UCI MLP).
    - Single-message payload (bytes): `payload_bytes_float32` $= 4 \cdot P$.
    - Per-round bidirectional transfer across $K$ full-participation clients (downlink broadcast + uplink upload): $2 \cdot K \cdot 4P$ bytes.
    - Cumulative executed bytes: `total_bytes_executed` $= 2 \cdot R_{\text{executed}} \cdot K \cdot 4P$ (and `total_bytes_to_best` $= 2 \cdot R_{\text{best}} \cdot K \cdot 4P$).
    - Converted to binary mebibytes ($\text{MiB}$, $1\text{ MiB} = 1,024^2 = 1,048,576$ bytes): stored in `total_mb_executed` in primary `communication_metrics.csv` (`0.0079–0.1297 MiB` LR; `1.2967–17.0937 MiB` MLP per run) and `total_mib_executed` in supplementary `tier1_/tier2_communication_metrics.csv`.

---

## 11. What are the precise statistical comparison families used for Holm correction?

All Holm–Bonferroni corrections use `statsmodels.stats.multitest.multipletests(pvals, alpha=0.05, method="holm")`:

1. **Primary 360-Run Paired Wilcoxon Tests (`405` total tests; `BNPL_FL_Research/src/statistics.py` lines 173–319, saved to `experiments/results/statistical_tests.csv`):**
   Evaluated across `5` primary metrics (`roc_auc`, `pr_auc`, `f1`, `recall`, `brier_score`) under two hierarchical Holm schemes:
   - **Micro-families (`p_adjusted_holm`, column `family`):** `100` families of size `3` to `7` (e.g., per `{dataset} × {metric}` sub-hypothesis: `RQ1_cent_sklearn_vs_fed_lr` / `RQ1_cent_pytorch_vs_fed_lr` / `RQ1_cent_mlp_vs_fed_mlp` across `7` BNPL or `6` UCI FL regimes; `RQ2_iid_vs_noniid_{model}` across `K ∈ {3, 5, 10}` [size 3]; `RQ3_K_{ptype}_{model}` across pairwise `(3v5, 5v10, 3v10)` [size 3]; `Centralized_vs_XGB` across 3 baselines [size 3]).
   - **Broader Group Families (`p_adjusted_holm_group`, lines 311–317):** Grouped by `["dataset", "comparison_group", "metric"]`, yielding `40` families of sizes `3` (`Centralized_Baselines`), `6` (`RQ2_IID_vs_NonIID`), `12` (`RQ3_Client_Count`), `18` (`UCI RQ1_Centralized_vs_Federated`), and `21` (`BNPL RQ1_Centralized_vs_Federated`).
2. **Primary Friedman Tests (`40` total tests; `src/statistics.py` lines 322–369, `friedman_tests.csv`):**
   Single global Holm family of size `40` (`2 datasets × 2 partition types × 2 FL models × 5 metrics`) testing $K \in \{3, 5, 10\}$.
3. **Supplementary Tier 1 Paired Wilcoxon Tests (`144` total tests; `BNPL_FL_Research/src/supplementary_analysis.py` lines 147–177, `tier1_statistical_tests.csv`):**
   Grouped by `["dataset", "metric"]` across `6` metrics (`roc_auc`, `pr_auc`, `recall`, `f1`, `brier_score`, `ece`), producing `12` families of size `12` each (`2 FL models × 6 contrasts`: `qty_only - iid`, `label_only - iid`, `joint_non_iid - iid`, `joint - label_only`, `joint - qty_only`, and `2x2_interaction`).
4. **Supplementary Tier 2 Paired Wilcoxon Tests (`60` total tests; `src/supplementary_analysis.py` lines 180–214, `tier2_statistical_tests.csv`):**
   Grouped by `["dataset", "metric"]` across `6` metrics (`12` families total, with per-dataset sizes `roc_auc=4`, `pr_auc=2`, `f1=4`, `brier_score=6`, `ece=6`, `recall=8` covering `auc_ckpt_uncal - orig_bce`, `auc_ckpt_platt - orig_bce`, `platt - uncal`, and `auc_ckpt_platt - iid_k5`).

---

## 12. Which statistical comparisons use Nadeau–Bengio correction, and are their $p$-values adjusted for multiplicity?

- **Formula & Rationale (`BNPL_FL_Research/src/supplementary_analysis.py` — `_nadeau_bengio_stats()`, lines 27–51):**
  For $n=10$ overlapping stratified $70\%/15\%/15\%$ splits ($n_{\text{test}} / n_{\text{train}} = 0.15 / 0.70 = 0.2143$), Nadeau & Bengio (2003) inflates the paired standard error by $\sqrt{1/10 + 0.15/0.70} / \sqrt{1/10} \approx 1.773\times$, yielding a two-sided Student-$t$ statistic with $df = n - 1 = 9$:
  $$\text{SE}_{\text{NB}} = \text{sd}_{\text{diff}} \sqrt{\frac{1}{10} + \frac{0.15}{0.70}}, \qquad t_{\text{NB}} = \frac{\bar{\Delta}}{\text{SE}_{\text{NB}}}, \qquad p_{\text{NB}} = 2\bigl(1 - F_{t_9}(|t_{\text{NB}}|)\bigr).$$
- **Exact Comparisons Computed:**
  1. **Selected Primary Pairs (`18` rows in `experiments/supplementary/nadeau_bengio_primary.csv`, lines 96–138; reported in `tables/tab15_nadeau_bengio_sensitivity.csv`):** Targeted audit of key `roc_auc` and `recall` contrasts (`centralized_xgb vs centralized_mlp`, `centralized_mlp vs fedavg_mlp` for `iid_k3/k5/k10` and `geo_k6`, and `IID vs Non-IID` `K=3/5/10` on `BNPL` and `UCI`).
  2. **All Tier 1 Pairs (`144` rows in `experiments/supplementary/tier1_statistical_tests.csv`, lines 161–169).**
  3. **All Tier 2 Pairs (`60` rows in `experiments/supplementary/tier2_statistical_tests.csv`, lines 205–206).**
- **Are Nadeau–Bengio $p$-values adjusted for multiplicity?**
  **NO.** In all three files (`nadeau_bengio_primary.csv`, `tier1_statistical_tests.csv`, and `tier2_statistical_tests.csv`), `multipletests(..., method="holm")` is applied **only** to the Wilcoxon `p_value` column (`p_adjusted_holm` / `grp_holm_p`), whereas `nb_p_value` is a raw unadjusted two-sided $t$-test sensitivity diagnostic. It must be interpreted strictly as an exploratory variance sensitivity check rather than a multiplicity-adjusted confirmation.
