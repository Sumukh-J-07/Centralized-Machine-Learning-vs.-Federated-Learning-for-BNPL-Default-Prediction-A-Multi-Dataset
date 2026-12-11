# ICDSBS 2027 Submission — Experimental Results Traceability Matrix

Every quantitative claim, table cell, figure value, and statistical p-value reported in `main.tex` and `main.pdf` was programmatically verified against the preserved CSV/JSON experiment artifacts.

## 1. Dataset Provenance & Feature Leakage Audit

| Metric / Audit Claim | Paper Value | Verified Source Value | Source File |
|---|---|---|---|
| BNPL shape & prevalence | 10,345 rows, 17 cols; 6,305 non-def, 4,040 def (39.05%) | 10345 rows, 17 cols; 6305 non-def, 4040 def (39.05%) | `data/metadata/audit_summary.json` |
| BNPL risk_score identity | R^2 = 1.000000, max err 1.61e-12 | R^2 = 1.000000, max_err = 1.61e-12 | `data/metadata/audit_summary.json` |
| BNPL customer_segment tree | 100.00% accuracy | 100.00% accuracy | `data/metadata/audit_summary.json` |
| BNPL 5-fold CV AUC inflation | +0.0524 (0.7523 vs 0.6999) | +0.0524 (0.7523 vs 0.6999) | `data/metadata/audit_summary.json` |
| BNPL geographic chi2 / JSD | chi2=2.134, p=0.830, mean JSD=7.3e-5 | chi2=2.134, p=0.830, mean JSD=7.3e-05 | `audit_summary.json & client_partitions_summary.csv` |
| UCI shape & prevalence | 30,000 rows, 23 predictors, 22.12% def | 30000 rows, 23 predictors, 22.12% def | `data/metadata/audit_summary.json` |

## 2. Table I Verification (`all_experiment_results.csv`, 360 Primary Runs)

| Dataset | Model | Regime | Verified ROC-AUC | Verified PR-AUC | Verified Recall | Verified F1 | Verified ECE |
|---|---|---|---|---|---|---|---|
| BNPL | `centralized_xgb` | `centralized` | 0.7113 ± 0.0080 | 0.5595 ± 0.0168 | 0.4228 ± 0.0416 | 0.4843 ± 0.0268 | 0.0233 |
| BNPL | `centralized_lr_sklearn` | `centralized` | 0.7014 ± 0.0050 | 0.5461 ± 0.0104 | 0.4455 ± 0.0126 | 0.4929 ± 0.0089 | 0.0443 |
| BNPL | `centralized_rf` | `centralized` | 0.6987 ± 0.0100 | 0.5435 ± 0.0157 | 0.4053 ± 0.0316 | 0.4662 ± 0.0206 | 0.0243 |
| BNPL | `centralized_mlp` | `centralized` | 0.7004 ± 0.0104 | 0.5481 ± 0.0155 | 0.4244 ± 0.0620 | 0.4749 ± 0.0376 | 0.0190 |
| BNPL | `fedavg_mlp` | `iid_k3` | 0.6985 ± 0.0086 | 0.5440 ± 0.0153 | 0.5165 ± 0.0521 | 0.5247 ± 0.0249 | 0.0213 |
| BNPL | `fedavg_mlp` | `iid_k5` | 0.6925 ± 0.0108 | 0.5351 ± 0.0171 | 0.4959 ± 0.0625 | 0.5095 ± 0.0332 | 0.0185 |
| BNPL | `fedavg_mlp` | `iid_k10` | 0.6821 ± 0.0143 | 0.5203 ± 0.0198 | 0.4521 ± 0.0655 | 0.4811 ± 0.0412 | 0.0190 |
| BNPL | `fedavg_mlp` | `geo_k6` | 0.6904 ± 0.0125 | 0.5315 ± 0.0189 | 0.4771 ± 0.0535 | 0.5005 ± 0.0299 | 0.0197 |
| BNPL | `fedavg_mlp` | `non_iid_a0.3_k5` | 0.6900 ± 0.0116 | 0.5307 ± 0.0178 | 0.3789 ± 0.0846 | 0.4382 ± 0.0595 | 0.0374 |
| UCI | `centralized_xgb` | `centralized` | 0.7821 ± 0.0080 | 0.5585 ± 0.0169 | 0.3682 ± 0.0141 | 0.4763 ± 0.0138 | 0.0135 |
| UCI | `centralized_rf` | `centralized` | 0.7805 ± 0.0075 | 0.5567 ± 0.0161 | 0.3618 ± 0.0129 | 0.4701 ± 0.0134 | 0.0155 |
| UCI | `centralized_lr_sklearn` | `centralized` | 0.7231 ± 0.0068 | 0.5058 ± 0.0163 | 0.2426 ± 0.0140 | 0.3613 ± 0.0178 | 0.0506 |
| UCI | `centralized_mlp` | `centralized` | 0.7779 ± 0.0070 | 0.5540 ± 0.0145 | 0.3711 ± 0.0173 | 0.4775 ± 0.0147 | 0.0124 |
| UCI | `fedavg_mlp` | `iid_k3` | 0.7771 ± 0.0067 | 0.5528 ± 0.0137 | 0.3742 ± 0.0155 | 0.4802 ± 0.0156 | 0.0130 |
| UCI | `fedavg_mlp` | `iid_k5` | 0.7745 ± 0.0062 | 0.5491 ± 0.0136 | 0.3788 ± 0.0135 | 0.4821 ± 0.0123 | 0.0136 |
| UCI | `fedavg_mlp` | `iid_k10` | 0.7699 ± 0.0060 | 0.5445 ± 0.0149 | 0.3797 ± 0.0130 | 0.4817 ± 0.0114 | 0.0154 |
| UCI | `fedavg_mlp` | `non_iid_a0.3_k5` | 0.7504 ± 0.0405 | 0.5127 ± 0.0564 | 0.2270 ± 0.1466 | 0.3130 ± 0.1907 | 0.0846 |

## 3. Table II Verification (`tier1_factor_isolation_results.csv` + Primary K=5 Baselines)

| Dataset | Model | Condition | Verified ROC-AUC | Verified Recall | Verified F1 | Verified ECE | R1 Collapses |
|---|---|---|---|---|---|---|---|
| BNPL | `fedavg_lr` | `iid_k5` | 0.6951 ± 0.0050 | 0.4178 ± 0.0151 | 0.4707 ± 0.0105 | 0.0461 ± 0.0081 | 0/10 |
| BNPL | `fedavg_lr` | `quantity_skew_only_k5` | 0.6968 ± 0.0055 | 0.4266 ± 0.0204 | 0.4781 ± 0.0160 | 0.0437 ± 0.0066 | 0/10 |
| BNPL | `fedavg_lr` | `label_skew_only_k5` | 0.6951 ± 0.0052 | 0.3540 ± 0.0332 | 0.4293 ± 0.0269 | 0.0470 ± 0.0079 | 0/10 |
| BNPL | `fedavg_lr` | `non_iid_a0.3_k5` | 0.6931 ± 0.0074 | 0.2125 ± 0.1340 | 0.2849 ± 0.1460 | 0.0734 ± 0.0236 | 1/10 |
| BNPL | `fedavg_mlp` | `iid_k5` | 0.6925 ± 0.0108 | 0.4959 ± 0.0625 | 0.5095 ± 0.0332 | 0.0185 ± 0.0059 | 0/10 |
| BNPL | `fedavg_mlp` | `quantity_skew_only_k5` | 0.6952 ± 0.0113 | 0.4995 ± 0.0557 | 0.5135 ± 0.0301 | 0.0214 ± 0.0068 | 0/10 |
| BNPL | `fedavg_mlp` | `label_skew_only_k5` | 0.6851 ± 0.0144 | 0.4013 ± 0.1470 | 0.4385 ± 0.1383 | 0.0542 ± 0.0242 | 0/10 |
| BNPL | `fedavg_mlp` | `non_iid_a0.3_k5` | 0.6900 ± 0.0116 | 0.3789 ± 0.0846 | 0.4382 ± 0.0595 | 0.0374 ± 0.0264 | 0/10 |
| UCI | `fedavg_lr` | `iid_k5` | 0.7210 ± 0.0065 | 0.2370 ± 0.0167 | 0.3558 ± 0.0215 | 0.0517 ± 0.0048 | 0/10 |
| UCI | `fedavg_lr` | `quantity_skew_only_k5` | 0.7209 ± 0.0064 | 0.2358 ± 0.0167 | 0.3548 ± 0.0210 | 0.0523 ± 0.0051 | 0/10 |
| UCI | `fedavg_lr` | `label_skew_only_k5` | 0.7164 ± 0.0129 | 0.0402 ± 0.0143 | 0.0759 ± 0.0260 | 0.0544 ± 0.0068 | 1/10 |
| UCI | `fedavg_lr` | `non_iid_a0.3_k5` | 0.7073 ± 0.0144 | 0.0900 ± 0.0930 | 0.1447 ± 0.1427 | 0.0693 ± 0.0310 | 5/10 |
| UCI | `fedavg_mlp` | `iid_k5` | 0.7745 ± 0.0062 | 0.3788 ± 0.0135 | 0.4821 ± 0.0123 | 0.0136 ± 0.0024 | 0/10 |
| UCI | `fedavg_mlp` | `quantity_skew_only_k5` | 0.7759 ± 0.0061 | 0.3784 ± 0.0144 | 0.4820 ± 0.0139 | 0.0143 ± 0.0048 | 0/10 |
| UCI | `fedavg_mlp` | `label_skew_only_k5` | 0.7569 ± 0.0171 | 0.1866 ± 0.0745 | 0.2895 ± 0.1016 | 0.1078 ± 0.0200 | 0/10 |
| UCI | `fedavg_mlp` | `non_iid_a0.3_k5` | 0.7504 ± 0.0405 | 0.2270 ± 0.1466 | 0.3130 ± 0.1907 | 0.0846 ± 0.0617 | 2/10 |

## 4. Table III Verification (`tier2_checkpointing_results.csv` + Orig. Non-IID K=5)

| Dataset | Model | Criterion | Mean Best Rd | R1 Collapses | Verified AUC | Verified Rec | Verified F1 | Verified ECE |
|---|---|---|---|---|---|---|---|---|
| BNPL | `fedavg_lr` | BCE (Orig.) | 40.5 | 1/10 | 0.6931 | 0.2125 | 0.2849 | 0.0734 |
| BNPL | `fedavg_lr` | AUC (Uncal.) | 48.5 | 0/10 | 0.6952 | 0.2050 | 0.2760 | 0.0796 |
| BNPL | `fedavg_lr` | AUC+Platt | 48.5 | 0/10 | 0.6952 | 0.4201 | 0.4712 | 0.0462 |
| BNPL | `fedavg_mlp` | BCE (Orig.) | 37.0 | 0/10 | 0.6900 | 0.3789 | 0.4382 | 0.0374 |
| BNPL | `fedavg_mlp` | AUC (Uncal.) | 41.4 | 0/10 | 0.6903 | 0.3825 | 0.4318 | 0.0452 |
| BNPL | `fedavg_mlp` | AUC+Platt | 41.4 | 0/10 | 0.6903 | 0.4056 | 0.4585 | 0.0294 |
| UCI | `fedavg_lr` | BCE (Orig.) | 12.1 | 5/10 | 0.7073 | 0.0900 | 0.1447 | 0.0693 |
| UCI | `fedavg_lr` | AUC (Uncal.) | 38.4 | 0/10 | 0.7190 | 0.0854 | 0.1394 | 0.0831 |
| UCI | `fedavg_lr` | AUC+Platt | 38.4 | 0/10 | 0.7190 | 0.2228 | 0.3385 | 0.0524 |
| UCI | `fedavg_mlp` | BCE (Orig.) | 26.2 | 2/10 | 0.7504 | 0.2270 | 0.3130 | 0.0846 |
| UCI | `fedavg_mlp` | AUC (Uncal.) | 37.1 | 0/10 | 0.7656 | 0.2243 | 0.3118 | 0.0908 |
| UCI | `fedavg_mlp` | AUC+Platt | 37.1 | 0/10 | 0.7656 | 0.3459 | 0.4546 | 0.0122 |

## 5. Optimization, Payload & Statistical Claims
- Primary non-IID Round-1 collapses: `25/120` (`20.8%`), vs. `0/140` in IID + geographic FL (`all_experiment_results.csv`).
- Primary non-IID zero-recall runs at `t=0.50`: `7/120` (`all_experiment_results.csv`).
- Analytical uncompressed `float32` payload per run: LR `0.0079–0.1297 MiB`, MLP `1.2967–17.0937 MiB` (`communication_metrics.csv`).
- All stated primary Wilcoxon (`p_micro`, `p_grp`), Friedman (`p_adjusted_holm`), Tier 1 (`tier1_statistical_tests.csv`), Tier 2 (`tier2_statistical_tests.csv`), and exploratory Nadeau-Bengio (`nadeau_bengio_primary.csv`, `tier1/2_statistical_tests.csv`) p-values match underlying CSV outputs identically.
