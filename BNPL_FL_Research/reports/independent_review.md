# Independent Methodology and Manuscript Review Report

**Reviewer Agent:** Read-only `independent_reviewer` subagent (`Model: pro`; conversation `d24a541e-725d-4229-8755-7f68d43a6eff`).  
*(Note on model selection: The project brief requested Claude Opus 5.5 where available; because Claude Opus 5.5 is not available in the runtime subagent model selector, the highest-capability independent `pro` reasoning model was used instead.)*  
**Audit Scope:** Full read-only inspection of `src/*.py`, `run_all.py`, `experiments/configurations/experiment_config.json`, `experiments/results/*.csv`, `reports/*.md`, `tables/*.tex`, `manuscript/main.tex`, `manuscript/references.bib`, and `manuscript/sections/*.tex`.

---

## Summary of Reviewer Verification & Dispositions

Every criticism raised by the independent reviewer was verified against the source code, raw CSV outputs, LaTeX logs, and external bibliographic records before taking action.

### Critical Issues

| # | Reviewer Finding | Independent Verification Evidence | Disposition & Action Taken |
|---|---|---|---|
| C1 | **Non-IID FedAvg Optimization Instability & Round-1 Checkpoint Collapse:** Under stateless SGD (`lr=0.05` LR, `lr=0.02` MLP) and `fl_patience=10, fl_min_rounds=15`, `25/120` non-IID FL runs collapsed to `rounds_to_best=1` (`17/30` UCI `fedavg_lr`, `4/30` UCI `fedavg_mlp`, `3/30` BNPL `fedavg_lr`, `1/30` BNPL `fedavg_mlp`), including 2 UCI `fedavg_mlp` `k5` seeds with all-negative predictions. `sec05` initially conceded oscillations only for UCI `fedavg_lr`. | Verified directly in `communication_metrics.csv` and `client_metrics.csv`. Zero (`0/140`) IID/Geographic FL runs collapsed to Round 1, confirming the phenomenon is strictly tied to severe Dirichlet skew + stateless SGD. | **Accepted & Documented (Frozen Protocol Preserved).** We intentionally did NOT re-tune SGD hyperparameters post-hoc after observing test metrics (which would violate pre-registration integrity). Instead, we updated `sec00`, `sec04`, and `sec05` to report the exact `25/120` Round-1 collapse counts across both `fedavg_lr` and `fedavg_mlp` transparently as a key empirical finding. |
| C2 | **False "10-Seed Permutation" Claim in `sec05`:** `sec05` claimed single-seed SHAP was mitigated by "10-seed permutation and coefficient-alignment checks", whereas `run_all.py` called `run_interpretability(seed=42)` and `n_repeats=10` was 10 feature-shuffle repeats on seed 42 only. | Verified in `run_all.py` and `src/interpretability.py`: `bnpl_permutation_importance.csv` (`66` rows = `22 x 3` models) and `uci_permutation_importance.csv` (`99` rows = `33 x 3` models) cover seed 42 only; only `lr_weight_alignment.csv` spans all 10 seeds. | **Accepted & Fixed.** Rewrote `sec05_discussion_conclusion.tex` to state accurately: *"single-seed (42) TreeSHAP and 10-repeat permutation importance restricted to centralized models (complemented by 10-seed LR vs. FedAvg-LR coefficient alignment, while federated MLP feature attributions remain unexamined)"*. |
| C3 | **Multiplicity Micro-Families, Unadjusted Friedman Tests, Correlated Splits & `mean_diff` vs `r_rb` Sign:** Holm corrections used micro-families (`3–7` comparisons, contradicting "6–7" prose in `statistical_analysis.md`), Friedman tests were unadjusted, 10 overlapping `70/15/15` splits are correlated, and `tab08` omitted `median_diff`. | Verified in `src/statistics.py` and `tables/tab08_statistical_tests.tex` (e.g., BNPL `fedavg_lr` IID vs Non-IID `K=10` had `mean_diff=+0.0002`, `r_rb=-0.636`). | **Accepted & Fixed (Post-Hoc Analysis Only).** Updated `src/statistics.py` and `tab08` to compute `median_diff`, add broader group-level Holm correction (`p_adjusted_holm_group`, yielding `176/405` significant vs `211/405` micro-family), apply Holm correction across all 40 Friedman tests (`11/40` significant), fix family-size wording, and document the correlated finite-corpus resampling limitation in `reports/statistical_analysis.md` and `sec04`/`sec05`. |
| C4 | **Direct Numerical Mismatches in Manuscript Prose (`sec00`, `sec04`):** (a) `sec04` attributed `p_Holm=1.000` to both BNPL `fedavg_mlp` and `fedavg_lr` at `K=5,10` (actually `fedavg_lr` had `0.2617` and `0.2520`); (b) `sec04` stated 50 rounds and `0.026–0.088 MB` for IID `fedavg_lr` (ignoring UCI `fedavg_lr` early stopping at `34.0–41.8` rounds and `0.108 MiB`); (c) `sec00` quoted `0.02–0.09 MB` for LR instead of `0.015–0.108 MiB`. | Verified directly against `statistical_tests.csv` and `tab09_communication_overhead.csv`. | **Accepted & Fixed.** Corrected all three prose passages in `sec00_abstract.tex` and `sec04_results.tex` to match `tab08` and `tab09` verbatim. |
| C5 | **Pooled Validation Monitoring & Asymmetric Grid Tuning:** FL early stopping and threshold selection used the pooled centralized validation split; classical baselines tuned grids on validation while PyTorch/FedAvg used fixed SGD hyperparameters. | Verified in `src/federated_models.py`, `src/centralized_models.py`, and `src/config.py`. | **Accepted & Documented (Frozen Protocol Preserved).** Explicitly documented both design choices in `sec03_methodology.tex`, `sec05_discussion_conclusion.tex` (Limitations & Threats to Validity), and `PROJECT_COMPLETION_REPORT.md`. |

---

### Moderate Issues

| # | Reviewer Finding | Disposition & Action Taken |
|---|---|---|
| M1 | **Confounded Quantity Skew + Label Skew in Dirichlet (`tab03` masked disparity):** Independent `p0`, `p1` Dirichlet draws create up to `>200x` sample-count disparity (`91` to `20,684` on UCI `k3`), causing unequal gradient steps under fixed `E=2, B=64`. | **Accepted & Fixed/Documented.** Added `Min n_k` and `Max n_k` columns to `tab03_client_partition_heterogeneity.{csv,tex}` and explicitly discussed the combined label+quantity skew (FedNova effect) in `sec03`, `sec04`, and `sec05`. |
| M2 | **`tab11` Concealed Precision Drop Under Val-Opt Thresholds:** BNPL `Val-Opt` boosted recall to `0.93–0.95` while lowering precision to `0.489–0.497` (`t* ~ 0.25–0.30`). | **Accepted & Fixed.** Added `val_opt_threshold`, `opt_precision`, and `opt_specificity` to `aggregated_summary.csv`, added `Prec (t=0.50)`, `Mean t*`, and `Prec (Val-Opt)` to `tab11_threshold_comparison.{csv,tex}`, and discussed the precision-recall trade-off honestly in `sec04`. |
| M3 | **ECE Omitted from `tab04`–`tab07`:** Promised in `sec03` and computed in `aggregated_summary.csv`, but absent from result tables. | **Accepted & Fixed.** Added `ECE` (`ece_mean ± ece_std`) to `tab04`–`tab07` and discussed calibration degradation (`0.0136 -> 0.0846` on UCI MLP Non-IID `K=5`) in `sec04`. |
| M4 | **Binary MiB/KiB Labeled as Decimal MB/KB:** Code divides by `1024` and `1024^2`. | **Accepted & Fixed.** Relabeled `tab09_communication_overhead.{csv,tex}`, `fig13_communication_overhead.{png,pdf}`, and manuscript text to `KiB` and `MiB` ($1\text{ MiB} = 1024^2\text{ bytes}$). |
| M5 | **Bibliographic Errors in `references.bib`:** Verified via literature search: `wang2024federated` authors (`Jin Xiao, Lu Wang, Jianrong Yao`), `berg2025bnpl` (`volume = 171`), `reddy2024fraud` (full author list & `Kolli, Chandra Sekhar`), `he2023credit` (full author names & vertical FL distinction). | **Accepted & Fixed.** Verified all four records via web search and corrected `manuscript/references.bib` and `sec01_intro_bg_lit.tex`. |
| M6 | **Full-Rank OHE & Collinear DTI Under $L_2$ Penalty:** Redundant columns and local-constant `location` indicator in `geo_k6`. | **Accepted & Documented.** Explicitly documented in `sec03_methodology.tex` (noting regularization under $L_2$ weight decay and architectural/payload parity across BNPL regimes). |

---

### Minor Issues

| # | Reviewer Finding | Disposition & Action Taken |
|---|---|---|
| m1 | Depth-4 tree description in `sec02` and `feature_leakage_audit.md` omitted that 4 candidate columns were passed (fitted splits used 2). | **Accepted & Fixed** in both `reports/feature_leakage_audit.md` and `sec02_datasets_audit.tex`. |
| m2 | Stale `# 2x3 grid` comment above `plt.subplots(2, 4, ...)` in `src/visualization.py`. | **Accepted & Fixed.** Updated comment to `2x4 grid`. |
| m3 | Front-matter placeholders (`\author{Honours Research Study}`, `\date{\today}`) in `main.tex`. | **Deferred to Author.** Retained neutral academic title/author placeholder for user personalization upon submission. |
| m4 | Clarify local simulation timing in `tab09`. | **Accepted & Fixed.** Renamed column to `Sim Time (s)` and clarified sequential workstation simulation in `tab09` caption. |
| m5 | Reviewer could not verify pytest execution since it ran read-only without invoking pytest. | **Resolved in Stage 14.** Added `tests/test_end_to_end_artifacts.py` and executed full `pytest` suite after all edits (`8/8` tests passing). |

---

## Confirmed Strengths Verified by Independent Reviewer
1. Mathematical leakage proofs (`risk_score` $R^2=1.000000$, `customer_segment` 100% deterministic tree, `debt_to_income_ratio` identity) and elimination of `+0.0524` CV AUC leakage inflation.
2. Strict deterministic `70/15/15` split isolation, train-only `ColumnTransformer` fitting, and zero test-set contamination in hyperparameter/threshold selection.
3. Exact sample-size-weighted `float64` FedAvg aggregation across all trainable parameters including `LayerNorm` scale/shift weights.
4. Strict cross-dataset separation (BNPL vs. UCI never merged or conflated), candid disclosure of 100% synthetic BNPL provenance, and honest FedAvg privacy boundaries.
