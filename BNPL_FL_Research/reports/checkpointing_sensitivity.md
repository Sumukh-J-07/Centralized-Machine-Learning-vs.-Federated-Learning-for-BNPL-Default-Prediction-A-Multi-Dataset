# Tier 2 Checkpointing Sensitivity Analysis: Validation BCE vs. Validation ROC-AUC (`K = 5`, Non-IID)

**Status:** Exploratory post-experiment sensitivity analysis (`40` runs: `2 datasets × 2 FL models × non_iid_a0.3_k5 × 10 seeds`), stored strictly separate from the original `360`-run study in `experiments/supplementary/`.

---

## 1. Protocol & Zero-Leakage Calibration Setup
All `40` runs used the exact saved `70/15/15` splits, exact `non_iid_a0.3_k5` partitions, and identical stateless SGD schedule (`lr = 0.05` LR, `lr = 0.02` MLP, `E = 2`, `B = 64`, `min_rounds = 15`, `patience = 10`). The sole training-time change replaced `min(val_loss)` with `max(val_roc_auc)` for checkpoint selection and early stopping. After restoring the best validation ROC-AUC checkpoint, test metrics were evaluated both **uncalibrated** (`sigmoid(z_test)`) and after **validation-only 1D Platt scaling** (`LogisticRegression` fitted strictly on `(z_val, y_val)`).

---

## 2. Original vs. ROC-AUC Checkpointing & Platt Calibration Summary

| Dataset | Model | Criterion | Mean Best Rd | R1 Collapses | ROC-AUC | Recall ($0.50$) | F1 ($0.50$) | Brier | ECE |
|---|---|---|---:|:---:|---:|---:|---:|---:|---:|
| BNPL | `fedavg_lr` | Val BCE (Original) | 40.5 | 1/10 | 0.6931 ± 0.0074 | 0.2125 ± 0.1340 | 0.2849 ± 0.1460 | 0.2148 ± 0.0050 | 0.0734 ± 0.0236 |
| BNPL | `fedavg_lr` | Val AUC (Uncal.) | 48.5 | 0/10 | 0.6952 ± 0.0055 | 0.2050 ± 0.1358 | 0.2760 ± 0.1494 | 0.2159 ± 0.0070 | 0.0796 ± 0.0320 |
| BNPL | `fedavg_lr` | Val AUC + Val Platt | 48.5 | 0/10 | 0.6952 ± 0.0055 | 0.4201 ± 0.0351 | 0.4712 ± 0.0225 | 0.2093 ± 0.0016 | 0.0462 ± 0.0059 |
| BNPL | `fedavg_mlp` | Val BCE (Original) | 37.0 | 0/10 | 0.6900 ± 0.0116 | 0.3789 ± 0.0846 | 0.4382 ± 0.0595 | 0.2096 ± 0.0064 | 0.0374 ± 0.0264 |
| BNPL | `fedavg_mlp` | Val AUC (Uncal.) | 41.4 | 0/10 | 0.6903 ± 0.0130 | 0.3825 ± 0.1423 | 0.4318 ± 0.1085 | 0.2108 ± 0.0084 | 0.0452 ± 0.0342 |
| BNPL | `fedavg_mlp` | Val AUC + Val Platt | 41.4 | 0/10 | 0.6903 ± 0.0130 | 0.4056 ± 0.0641 | 0.4585 ± 0.0472 | 0.2080 ± 0.0035 | 0.0294 ± 0.0080 |
| UCI | `fedavg_lr` | Val BCE (Original) | 12.1 | 5/10 | 0.7073 ± 0.0144 | 0.0900 ± 0.0930 | 0.1447 ± 0.1427 | 0.1576 ± 0.0123 | 0.0693 ± 0.0310 |
| UCI | `fedavg_lr` | Val AUC (Uncal.) | 38.4 | 0/10 | 0.7190 ± 0.0052 | 0.0854 ± 0.0859 | 0.1394 ± 0.1328 | 0.1588 ± 0.0137 | 0.0831 ± 0.0424 |
| UCI | `fedavg_lr` | Val AUC + Val Platt | 38.4 | 0/10 | 0.7190 ± 0.0052 | 0.2228 ± 0.0338 | 0.3385 ± 0.0410 | 0.1461 ± 0.0017 | 0.0524 ± 0.0051 |
| UCI | `fedavg_mlp` | Val BCE (Original) | 26.2 | 2/10 | 0.7504 ± 0.0405 | 0.2270 ± 0.1466 | 0.3130 ± 0.1907 | 0.1545 ± 0.0233 | 0.0846 ± 0.0617 |
| UCI | `fedavg_mlp` | Val AUC (Uncal.) | 37.1 | 0/10 | 0.7656 ± 0.0107 | 0.2243 ± 0.1428 | 0.3118 ± 0.1810 | 0.1532 ± 0.0197 | 0.0908 ± 0.0650 |
| UCI | `fedavg_mlp` | Val AUC + Val Platt | 37.1 | 0/10 | 0.7656 ± 0.0107 | 0.3459 ± 0.0276 | 0.4546 ± 0.0227 | 0.1376 ± 0.0022 | 0.0122 ± 0.0038 |

---

## 3. Key Findings & Balanced Scientific Interpretation

1. **Elimination of Round-1 Collapses (`8/40 -> 0/40`):** Selecting checkpoints by `val_roc_auc` completely eliminated Round-1 lock-in across all 40 runs, increasing mean selected rounds from `12.1 -> 38.4` (UCI `fedavg_lr`) and `26.2 -> 37.1` (UCI `fedavg_mlp`).
2. **ROC-AUC Checkpointing Alone Does NOT Fix Calibration or Recall:** Without post-hoc calibration, `Val AUC (Uncal.)` improved UCI rank discrimination (`fedavg_lr`: `0.7073 -> 0.7190`, Holm $p = 0.0195$; `fedavg_mlp`: `0.7504 -> 0.7656`, Holm $p = 0.0156$), yet Recall@$0.50$ remained collapsed (`0.0854` and `0.2243`) and ECE worsened slightly (`0.0831` and `0.0908`). This proves that non-IID FedAvg learns usable feature representations even while its output bias remains miscalibrated.
3. **Validation-Only Platt Scaling Recovers Calibration, Not Full IID Parity:** Fitted Platt intercepts were consistently positive (`mean b = +0.3265` BNPL LR, `+0.9741` UCI LR, `+0.5762` UCI MLP), correcting systematic negative logit bias. Platt scaling restored `BNPL fedavg_lr` Recall to `0.4201` (matching `iid_k5` `0.4178`, Holm $p = 1.000$) and reduced `UCI fedavg_mlp` ECE from `0.0908` to `0.0122` (Holm $p = 0.0117$). However, `UCI fedavg_mlp` still trailed `iid_k5` in ROC-AUC (`0.7656` vs. `0.7745`, raw $p = 0.0273$, Holm $p = 0.0586$) and Recall (`0.3459` vs. `0.3788`, Holm $p = 0.0469$), and Platt scaling presupposes access to a small representative validation sample at the coordinator.
