# Supplementary Experiments & Validation Comparison Report

**Scope:** Master synthesis of the **120 supplementary runs** (Tier 1: `80` factor-isolation runs; Tier 2: `40` checkpointing-sensitivity runs) compared strictly against the preserved original **360-run** pre-registered matrix.

---

## 1. Original vs. Supplementary Inventory & Preservation Integrity

| Matrix | Runs | Status | Output Location | Purpose |
|---|---:|:---:|---|---|
| Original Pre-Registered Matrix | 360 | `360/360 COMPLETED` | `experiments/results/` | Primary benchmark (5 centralized + IID/Non-IID/Geo FL across 10 seeds) |
| Tier 1: Factor Isolation (`K=5`) | 80 | `80/80 COMPLETED` | `experiments/supplementary/` | Isolate `label_skew_only_k5` vs. `quantity_skew_only_k5` |
| Tier 2: Checkpointing Sensitivity (`K=5`) | 40 | `40/40 COMPLETED` | `experiments/supplementary/` | Isolate `val_roc_auc` checkpointing + val-only Platt scaling |

All `45` original files tracked in `experiments/results/original_360_sha256_manifest.json` (plus full backup at `BNPL_FL_Research_v1_original_backup/`) remain strictly separate from supplementary outputs.

---

## 2. Original vs. Supplementary Scientific Comparison

1. **Explaining Non-IID Degradation (Tier 1):** The original study observed severe Recall@$0.50$ drops, calibration degradation, and Round-1 collapses under Dirichlet ($\alpha=0.3$) partitioning. Tier 1 proves that **quantity skew alone (`quantity_skew_only_k5`, Gini `0.384–0.386`, `JSD = 0.00000`) causes zero collapses (`0/40`) and zero predictive degradation** relative to `iid_k5`. Conversely, **label skew alone (`label_skew_only_k5`, equal client sizes) causes significant Recall@$0.50$ and ECE degradation** (e.g., UCI `fedavg_mlp` Recall `0.3788 -> 0.1866`, ECE `0.0136 -> 0.1078`), while combining label skew and quantity skew (`non_iid_a0.3_k5`) amplifies Round-1 collapses (`1/40 -> 8/40`) and cross-seed instability.
2. **Explaining Round-1 Stateless-SGD Collapses (Tier 2):** In the original protocol, `25/120` non-IID runs (`8/40` at $K=5$) rolled back to Round 1 because validation BCE loss rose past Round 1 under bias drift. Tier 2 confirms that `val_roc_auc` checkpointing eliminates Round-1 lock-in (`8/40 -> 0/40`) and improves UCI rank ordering (`fedavg_lr` `0.7073 -> 0.7190`; `fedavg_mlp` `0.7504 -> 0.7656`), but **fails to fix Recall@$0.50$ or ECE until validation-only Platt scaling is applied**. Even then, `UCI fedavg_mlp` trails `iid_k5`, confirming genuine non-IID representation drift alongside bias miscalibration.
3. **Resampling Correlation Sensitivity (Nadeau & Bengio, 2003):** Accounting for overlapping `70/15/15` splits (`SE × 1.773`) confirms that large structural gaps (`Cent MLP vs. FedAvg-MLP IID K=10`, `UCI XGB vs. MLP`, `Label-Skew-Only` Recall/ECE drops) remain statistically robust ($p_{\text{NB}} < 0.05$), whereas smaller or high-variance differences (`BNPL XGB vs. MLP`, `UCI Joint Non-IID K=5` ROC-AUC) lose parametric significance under finite-corpus variance correction.
