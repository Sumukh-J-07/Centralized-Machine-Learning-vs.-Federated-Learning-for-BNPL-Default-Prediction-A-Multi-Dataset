# Tier 1 Factor Isolation Analysis: Label Skew vs. Quantity Skew (`K = 5`)

**Status:** Exploratory post-experiment supplementary analysis (`80` runs: `2 datasets × 2 FL models × 2 controls × 10 paired seeds`), stored strictly separate from the original `360`-run study in `experiments/supplementary/`.

---

## 1. Experimental Isolation Verification

To disentangle the confounded factors inside `non_iid_a0.3_k5`, two orthogonal controls were constructed on the identical saved `70/15/15` splits (`42..909`) at `K = 5` clients:

| Dataset | Condition | Min $n_k$ | Max $n_k$ | Mean Gini | Min Def. Rate | Max Def. Rate | Mean JSD |
|---|---|---:|---:|---:|---:|---:|---:|
| BNPL | `iid_k5` (Original) | 1,448 | 1,449 | 0.0001 | 39.02% | 39.09% | 0.00000 |
| BNPL | `quantity_skew_only_k5` | 79 | 4,559 | 0.3843 | 38.92% | 39.29% | 0.00000 |
| BNPL | `label_skew_only_k5` | 1,448 | 1,449 | 0.0001 | 0.35% | 99.65% | 0.12024 |
| BNPL | `non_iid_a0.3_k5` (Original Joint) | 79 | 4,559 | 0.3843 | 0.67% | 99.48% | 0.10224 |
| UCI | `iid_k5` (Original) | 4,200 | 4,200 | 0.0000 | 22.12% | 22.12% | 0.00000 |
| UCI | `quantity_skew_only_k5` | 132 | 15,253 | 0.3855 | 21.97% | 22.14% | 0.00000 |
| UCI | `label_skew_only_k5` | 4,200 | 4,200 | 0.0000 | 0.12% | 99.88% | 0.10551 |
| UCI | `non_iid_a0.3_k5` (Original Joint) | 132 | 15,253 | 0.3855 | 0.08% | 95.66% | 0.09346 |

- `quantity_skew_only_k5` reproduces the exact sample-size vector of `non_iid_a0.3_k5` (`Gini = 0.3843 / 0.3855`) while eliminating label skew (`JSD = 0.00000`).
- `label_skew_only_k5` enforces equal client sizes (`Gini <= 0.0001`, uniform `1/5` FedAvg weights, identical local step counts per round) while preserving strong Dirichlet label skew (`mean JSD = 0.12024 / 0.10551`).

---

## 2. 2×2 Factorial Performance Summary (Mean ± SD, 10 Seeds, $t = 0.50$)

| Dataset | Model | Condition | ROC-AUC | PR-AUC | Recall ($0.50$) | F1 ($0.50$) | Brier | ECE | R1 Collapses |
|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
| BNPL | `fedavg_lr` | IID | 0.6951 ± 0.0050 | 0.5387 ± 0.0096 | 0.4178 ± 0.0151 | 0.4707 ± 0.0105 | 0.2092 ± 0.0016 | 0.0461 ± 0.0081 | 0/10 |
| BNPL | `fedavg_lr` | Qty-Skew Only | 0.6968 ± 0.0055 | 0.5406 ± 0.0095 | 0.4266 ± 0.0204 | 0.4781 ± 0.0160 | 0.2091 ± 0.0017 | 0.0437 ± 0.0066 | 0/10 |
| BNPL | `fedavg_lr` | Label-Skew Only | 0.6951 ± 0.0052 | 0.5386 ± 0.0099 | 0.3540 ± 0.0332 | 0.4293 ± 0.0269 | 0.2095 ± 0.0015 | 0.0470 ± 0.0079 | 0/10 |
| BNPL | `fedavg_lr` | Joint Non-IID | 0.6931 ± 0.0074 | 0.5361 ± 0.0123 | 0.2125 ± 0.1340 | 0.2849 ± 0.1460 | 0.2148 ± 0.0050 | 0.0734 ± 0.0236 | 1/10 |
| BNPL | `fedavg_mlp` | IID | 0.6925 ± 0.0108 | 0.5351 ± 0.0171 | 0.4959 ± 0.0625 | 0.5095 ± 0.0332 | 0.2058 ± 0.0017 | 0.0185 ± 0.0059 | 0/10 |
| BNPL | `fedavg_mlp` | Qty-Skew Only | 0.6952 ± 0.0113 | 0.5405 ± 0.0175 | 0.4995 ± 0.0557 | 0.5135 ± 0.0301 | 0.2055 ± 0.0019 | 0.0214 ± 0.0068 | 0/10 |
| BNPL | `fedavg_mlp` | Label-Skew Only | 0.6851 ± 0.0144 | 0.5273 ± 0.0241 | 0.4013 ± 0.1470 | 0.4385 ± 0.1383 | 0.2128 ± 0.0068 | 0.0542 ± 0.0242 | 0/10 |
| BNPL | `fedavg_mlp` | Joint Non-IID | 0.6900 ± 0.0116 | 0.5307 ± 0.0178 | 0.3789 ± 0.0846 | 0.4382 ± 0.0595 | 0.2096 ± 0.0064 | 0.0374 ± 0.0264 | 0/10 |
| UCI | `fedavg_lr` | IID | 0.7210 ± 0.0065 | 0.5044 ± 0.0160 | 0.2370 ± 0.0167 | 0.3558 ± 0.0215 | 0.1452 ± 0.0018 | 0.0517 ± 0.0048 | 0/10 |
| UCI | `fedavg_lr` | Qty-Skew Only | 0.7209 ± 0.0064 | 0.5044 ± 0.0161 | 0.2358 ± 0.0167 | 0.3548 ± 0.0210 | 0.1453 ± 0.0018 | 0.0523 ± 0.0051 | 0/10 |
| UCI | `fedavg_lr` | Label-Skew Only | 0.7164 ± 0.0129 | 0.4975 ± 0.0266 | 0.0402 ± 0.0143 | 0.0759 ± 0.0260 | 0.1531 ± 0.0031 | 0.0544 ± 0.0068 | 1/10 |
| UCI | `fedavg_lr` | Joint Non-IID | 0.7073 ± 0.0144 | 0.4812 ± 0.0277 | 0.0900 ± 0.0930 | 0.1447 ± 0.1427 | 0.1576 ± 0.0123 | 0.0693 ± 0.0310 | 5/10 |
| UCI | `fedavg_mlp` | IID | 0.7745 ± 0.0062 | 0.5491 ± 0.0136 | 0.3788 ± 0.0135 | 0.4821 ± 0.0123 | 0.1354 ± 0.0020 | 0.0136 ± 0.0024 | 0/10 |
| UCI | `fedavg_mlp` | Qty-Skew Only | 0.7759 ± 0.0061 | 0.5515 ± 0.0149 | 0.3784 ± 0.0144 | 0.4820 ± 0.0139 | 0.1353 ± 0.0020 | 0.0143 ± 0.0048 | 0/10 |
| UCI | `fedavg_mlp` | Label-Skew Only | 0.7569 ± 0.0171 | 0.5249 ± 0.0276 | 0.1866 ± 0.0745 | 0.2895 ± 0.1016 | 0.1533 ± 0.0096 | 0.1078 ± 0.0200 | 0/10 |
| UCI | `fedavg_mlp` | Joint Non-IID | 0.7504 ± 0.0405 | 0.5127 ± 0.0564 | 0.2270 ± 0.1466 | 0.3130 ± 0.1907 | 0.1545 ± 0.0233 | 0.0846 ± 0.0617 | 2/10 |

---

## 3. Main Effects & Interaction Conclusions

1. **Quantity Skew Alone Does Not Degrade Performance:** Across all `40` `quantity_skew_only_k5` runs, `0/40` collapsed to Round 1, and neither Recall@$0.50$, F1, Brier, ECE, nor ROC-AUC degraded relative to `iid_k5` (all Holm $p \ge 0.0645$, $p_{\text{NB}} \ge 0.1348$; on BNPL, `qty_only` actually showed tiny positive raw Wilcoxon differences $+0.0017$ LR / $+0.0027$ MLP ROC-AUC that were non-significant after Holm/Nadeau–Bengio).
2. **Label Skew Drives Discrimination, Calibration & Recall Loss:** Even with identical client sizes (`1/5` FedAvg weights, uniform local SGD steps), `label_skew_only_k5` reproduces severe Recall@$0.50$ and calibration degradation:
   - `UCI fedavg_mlp`: ROC-AUC $\Delta = -0.0176$ ($p_{\text{Holm}} = 0.0234, p_{\text{NB}} = 0.0396, r_{\text{rb}} = -1.000$), Recall $\Delta = -0.1922$ ($p_{\text{Holm}} = 0.0234, p_{\text{NB}} = 0.0008$), ECE $\Delta = +0.0943$ ($p_{\text{Holm}} = 0.0234, p_{\text{NB}} = 9.4 \times 10^{-6}$).
   - `UCI fedavg_lr`: Recall $\Delta = -0.1969$ ($p_{\text{Holm}} = 0.0234, p_{\text{NB}} = 6.1 \times 10^{-9}$).
   - `BNPL fedavg_lr`: Recall $\Delta = -0.0639$ ($p_{\text{Holm}} = 0.0234, p_{\text{NB}} = 0.0019$).
   - `BNPL fedavg_mlp`: ECE $\Delta = +0.0357$ ($p_{\text{Holm}} = 0.0234, p_{\text{NB}} = 0.0306$).
3. **Quantity Skew Amplifies Collapse Incidence & Variance Under Label Skew:** Adding quantity skew to label skew increases Round-1 collapses from `1/40` (`label_skew_only_k5`) to `8/40` (`non_iid_a0.3_k5`), widens cross-seed SD (e.g., UCI `fedavg_mlp` ROC-AUC SD `0.0171 -> 0.0405`), and pushes BNPL `fedavg_lr` Recall lower (`0.3540 -> 0.2125`, interaction $\Delta = -0.1502$, raw $p = 0.0137$, Holm $p = 0.0957$).
