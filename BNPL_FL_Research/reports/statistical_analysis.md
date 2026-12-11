# Statistical Comparison Report

## 1. Statistical Methodology & Power Caution
- **Statistical Unit of Comparison:** Each paired observation corresponds to an independent random seed ($n = 10$ paired splits sharing identical train/val/test observations across models). Individual test-set borrowers are NOT treated as independent repetitions. Because the 10 stratified `70/15/15` splits are resampled from the same finite dataset, they share overlapping observations; reported $p$-values therefore quantify seed-resampling consistency conditional on the fixed dataset rather than independent population draws.
- **Test Procedure:** Two-sided exact Wilcoxon signed-rank test, adjusted via **Holm–Bonferroni** step-down ($\alpha = 0.05$) at two levels: (i) per hypothesis sub-family (sizes 3–7 comparisons) and (ii) across each broader `dataset x comparison_group x metric` family (sizes 3–21 comparisons). Friedman tests across $K \in \{3, 5, 10\}$ are also Holm-adjusted across all 40 tests.
- **Effect Sizes & Uncertainty:** Both mean paired difference $\Delta_{\text{mean}}$ and median paired difference $\Delta_{\text{med}}$ are reported alongside rank-biserial correlation $r_{\text{rb}}$ (range $[-1, +1]$), paired Cohen's $d_z$, and 95% bootstrap confidence intervals (10,000 resamples). Note that skewed differences across $n=10$ seeds can occasionally produce opposite signs between $\Delta_{\text{mean}}$ and signed-rank $r_{\text{rb}}$.
- **Interpretation Safeguard:** With $n = 10$ paired seeds, the minimum achievable two-sided exact Wilcoxon $p$-value is $2 / 2^{10} = 0.00195$. Moderate numerical gaps may remain statistically non-significant after Holm–Bonferroni correction, and non-significance must NOT be misconstrued as proof of exact equivalence.
- **Overall Summary:** Across 405 pre-registered paired tests (5 metrics across RQ1, RQ2, RQ3, and centralized baselines), **211** tests remained significant at $\alpha = 0.05$ under micro-family Holm correction, and **176** remained significant under broader group-level Holm correction.

## 2. Primary ROC-AUC Paired Comparisons (Holm-Adjusted)
| Dataset | Comparison | Mean A | Mean B | $\Delta_{\text{mean}}$ | $\Delta_{\text{med}}$ | 95% Boot CI ($\Delta$) | $W$ | Raw $p$ | Micro Holm $p$ | Group Holm $p$ | $r_{\text{rb}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BNPL | centralized_lr_sklearn vs fedavg_lr (geo_k6) | 0.7014 | 0.6937 | +0.0078 | +0.0090 | [+0.0054, +0.0101] | 0.0 | 0.0020 | 0.0137 (YES) | 0.0410 (YES) | +1.000 |
| BNPL | centralized_lr_pytorch vs fedavg_lr (geo_k6) | 0.6986 | 0.6937 | +0.0049 | +0.0044 | [+0.0032, +0.0069] | 0.0 | 0.0020 | 0.0137 (YES) | 0.0410 (YES) | +1.000 |
| BNPL | centralized_mlp vs fedavg_mlp (geo_k6) | 0.7004 | 0.6904 | +0.0100 | +0.0105 | [+0.0041, +0.0157] | 5.0 | 0.0195 | 0.0586 (NO) | 0.0977 (NO) | +0.818 |
| BNPL | centralized_lr_sklearn vs fedavg_lr (iid_k10) | 0.7014 | 0.6898 | +0.0116 | +0.0137 | [+0.0089, +0.0142] | 0.0 | 0.0020 | 0.0137 (YES) | 0.0410 (YES) | +1.000 |
| BNPL | centralized_lr_pytorch vs fedavg_lr (iid_k10) | 0.6986 | 0.6898 | +0.0088 | +0.0077 | [+0.0061, +0.0117] | 0.0 | 0.0020 | 0.0137 (YES) | 0.0410 (YES) | +1.000 |
| BNPL | centralized_mlp vs fedavg_mlp (iid_k10) | 0.7004 | 0.6821 | +0.0183 | +0.0177 | [+0.0107, +0.0264] | 0.0 | 0.0020 | 0.0137 (YES) | 0.0410 (YES) | +1.000 |
| BNPL | centralized_lr_sklearn vs fedavg_lr (iid_k3) | 0.7014 | 0.6981 | +0.0033 | +0.0034 | [+0.0022, +0.0044] | 0.0 | 0.0020 | 0.0137 (YES) | 0.0410 (YES) | +1.000 |
| BNPL | centralized_lr_pytorch vs fedavg_lr (iid_k3) | 0.6986 | 0.6981 | +0.0005 | +0.0004 | [-0.0014, +0.0023] | 19.0 | 0.4316 | 0.4316 (NO) | 0.8633 (NO) | +0.309 |
| BNPL | centralized_mlp vs fedavg_mlp (iid_k3) | 0.7004 | 0.6985 | +0.0019 | +0.0017 | [-0.0015, +0.0053] | 19.0 | 0.4316 | 0.4316 (NO) | 0.8633 (NO) | +0.309 |
| BNPL | centralized_lr_sklearn vs fedavg_lr (iid_k5) | 0.7014 | 0.6951 | +0.0063 | +0.0069 | [+0.0045, +0.0081] | 0.0 | 0.0020 | 0.0137 (YES) | 0.0410 (YES) | +1.000 |
| BNPL | centralized_lr_pytorch vs fedavg_lr (iid_k5) | 0.6986 | 0.6951 | +0.0035 | +0.0026 | [+0.0016, +0.0055] | 3.0 | 0.0098 | 0.0391 (YES) | 0.0781 (NO) | +0.891 |
| BNPL | centralized_mlp vs fedavg_mlp (iid_k5) | 0.7004 | 0.6925 | +0.0079 | +0.0069 | [+0.0032, +0.0129] | 5.0 | 0.0195 | 0.0586 (NO) | 0.0977 (NO) | +0.818 |
| BNPL | centralized_lr_sklearn vs fedavg_lr (non_iid_a0.3_k10) | 0.7014 | 0.6897 | +0.0117 | +0.0081 | [+0.0060, +0.0210] | 0.0 | 0.0020 | 0.0137 (YES) | 0.0410 (YES) | +1.000 |
| BNPL | centralized_lr_pytorch vs fedavg_lr (non_iid_a0.3_k10) | 0.6986 | 0.6897 | +0.0089 | +0.0046 | [+0.0042, +0.0160] | 0.0 | 0.0020 | 0.0137 (YES) | 0.0410 (YES) | +1.000 |
| BNPL | centralized_mlp vs fedavg_mlp (non_iid_a0.3_k10) | 0.7004 | 0.6854 | +0.0150 | +0.0156 | [+0.0104, +0.0196] | 0.0 | 0.0020 | 0.0137 (YES) | 0.0410 (YES) | +1.000 |
| BNPL | centralized_lr_sklearn vs fedavg_lr (non_iid_a0.3_k3) | 0.7014 | 0.6898 | +0.0116 | +0.0058 | [+0.0032, +0.0251] | 1.0 | 0.0039 | 0.0137 (YES) | 0.0410 (YES) | +0.964 |
| BNPL | centralized_lr_pytorch vs fedavg_lr (non_iid_a0.3_k3) | 0.6986 | 0.6898 | +0.0088 | +0.0033 | [+0.0010, +0.0221] | 6.0 | 0.0273 | 0.0547 (NO) | 0.0977 (NO) | +0.782 |
| BNPL | centralized_mlp vs fedavg_mlp (non_iid_a0.3_k3) | 0.7004 | 0.6819 | +0.0185 | +0.0116 | [+0.0069, +0.0319] | 2.0 | 0.0059 | 0.0293 (YES) | 0.0527 (NO) | +0.927 |
| BNPL | centralized_lr_sklearn vs fedavg_lr (non_iid_a0.3_k5) | 0.7014 | 0.6931 | +0.0084 | +0.0083 | [+0.0057, +0.0116] | 0.0 | 0.0020 | 0.0137 (YES) | 0.0410 (YES) | +1.000 |
| BNPL | centralized_lr_pytorch vs fedavg_lr (non_iid_a0.3_k5) | 0.6986 | 0.6931 | +0.0055 | +0.0047 | [+0.0025, +0.0091] | 3.0 | 0.0098 | 0.0391 (YES) | 0.0781 (NO) | +0.891 |
| BNPL | centralized_mlp vs fedavg_mlp (non_iid_a0.3_k5) | 0.7004 | 0.6900 | +0.0104 | +0.0067 | [+0.0037, +0.0183] | 4.0 | 0.0137 | 0.0547 (NO) | 0.0820 (NO) | +0.855 |
| BNPL | fedavg_lr: IID vs Non-IID (K=3) | 0.6981 | 0.6898 | +0.0083 | +0.0029 | [+0.0001, +0.0220] | 12.0 | 0.1309 | 0.2617 (NO) | 0.5234 (NO) | +0.564 |
| BNPL | fedavg_mlp: IID vs Non-IID (K=3) | 0.6985 | 0.6819 | +0.0166 | +0.0056 | [+0.0055, +0.0303] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0117 (YES) | +1.000 |
| BNPL | fedavg_lr: IID vs Non-IID (K=5) | 0.6951 | 0.6931 | +0.0020 | +0.0006 | [-0.0002, +0.0054] | 14.0 | 0.1934 | 0.2617 (NO) | 0.5801 (NO) | +0.491 |
| BNPL | fedavg_mlp: IID vs Non-IID (K=5) | 0.6925 | 0.6900 | +0.0025 | +0.0007 | [-0.0037, +0.0087] | 22.0 | 0.6250 | 1.0000 (NO) | 1.0000 (NO) | +0.200 |
| BNPL | fedavg_lr: IID vs Non-IID (K=10) | 0.6898 | 0.6897 | +0.0002 | -0.0024 | [-0.0047, +0.0082] | 10.0 | 0.0840 | 0.2520 (NO) | 0.4199 (NO) | -0.636 |
| BNPL | fedavg_mlp: IID vs Non-IID (K=10) | 0.6821 | 0.6854 | -0.0033 | -0.0003 | [-0.0112, +0.0041] | 23.0 | 0.6953 | 1.0000 (NO) | 1.0000 (NO) | -0.164 |
| BNPL | fedavg_lr (iid): K=3 vs K=5 | 0.6981 | 0.6951 | +0.0030 | +0.0034 | [+0.0023, +0.0038] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0234 (YES) | +1.000 |
| BNPL | fedavg_lr (iid): K=5 vs K=10 | 0.6951 | 0.6898 | +0.0053 | +0.0055 | [+0.0042, +0.0064] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0234 (YES) | +1.000 |
| BNPL | fedavg_lr (iid): K=3 vs K=10 | 0.6981 | 0.6898 | +0.0083 | +0.0095 | [+0.0066, +0.0099] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0234 (YES) | +1.000 |
| BNPL | fedavg_mlp (iid): K=3 vs K=5 | 0.6985 | 0.6925 | +0.0060 | +0.0048 | [+0.0036, +0.0088] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0234 (YES) | +1.000 |
| BNPL | fedavg_mlp (iid): K=5 vs K=10 | 0.6925 | 0.6821 | +0.0104 | +0.0097 | [+0.0071, +0.0143] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0234 (YES) | +1.000 |
| BNPL | fedavg_mlp (iid): K=3 vs K=10 | 0.6985 | 0.6821 | +0.0164 | +0.0151 | [+0.0114, +0.0225] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0234 (YES) | +1.000 |
| BNPL | fedavg_lr (non_iid): K=3 vs K=5 | 0.6898 | 0.6931 | -0.0032 | +0.0014 | [-0.0185, +0.0070] | 22.0 | 0.6250 | 1.0000 (NO) | 1.0000 (NO) | +0.200 |
| BNPL | fedavg_lr (non_iid): K=5 vs K=10 | 0.6931 | 0.6897 | +0.0034 | +0.0005 | [-0.0033, +0.0127] | 24.0 | 0.7695 | 1.0000 (NO) | 1.0000 (NO) | +0.127 |
| BNPL | fedavg_lr (non_iid): K=3 vs K=10 | 0.6898 | 0.6897 | +0.0002 | +0.0031 | [-0.0160, +0.0123] | 10.0 | 0.0840 | 0.2520 (NO) | 0.5039 (NO) | +0.636 |
| BNPL | fedavg_mlp (non_iid): K=3 vs K=5 | 0.6819 | 0.6900 | -0.0081 | -0.0021 | [-0.0236, +0.0053] | 23.0 | 0.6953 | 1.0000 (NO) | 1.0000 (NO) | -0.164 |
| BNPL | fedavg_mlp (non_iid): K=5 vs K=10 | 0.6900 | 0.6854 | +0.0046 | +0.0087 | [-0.0011, +0.0101] | 13.0 | 0.1602 | 0.4805 (NO) | 0.8008 (NO) | +0.527 |
| BNPL | fedavg_mlp (non_iid): K=3 vs K=10 | 0.6819 | 0.6854 | -0.0034 | +0.0022 | [-0.0179, +0.0092] | 26.0 | 0.9219 | 1.0000 (NO) | 1.0000 (NO) | +0.055 |
| BNPL | centralized_xgb vs centralized_mlp | 0.7113 | 0.7004 | +0.0109 | +0.0104 | [+0.0048, +0.0170] | 4.0 | 0.0137 | 0.0137 (YES) | 0.0137 (YES) | +0.855 |
| BNPL | centralized_xgb vs centralized_rf | 0.7113 | 0.6987 | +0.0126 | +0.0138 | [+0.0099, +0.0150] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0059 (YES) | +1.000 |
| BNPL | centralized_xgb vs centralized_lr_sklearn | 0.7113 | 0.7014 | +0.0099 | +0.0095 | [+0.0059, +0.0139] | 1.0 | 0.0039 | 0.0078 (YES) | 0.0078 (YES) | +0.964 |
| UCI | centralized_lr_sklearn vs fedavg_lr (iid_k10) | 0.7231 | 0.7208 | +0.0023 | +0.0023 | [+0.0017, +0.0030] | 0.0 | 0.0020 | 0.0117 (YES) | 0.0352 (YES) | +1.000 |
| UCI | centralized_lr_pytorch vs fedavg_lr (iid_k10) | 0.7207 | 0.7208 | -0.0000 | +0.0000 | [-0.0007, +0.0005] | 24.0 | 0.7695 | 1.0000 (NO) | 1.0000 (NO) | +0.127 |
| UCI | centralized_mlp vs fedavg_mlp (iid_k10) | 0.7779 | 0.7699 | +0.0079 | +0.0080 | [+0.0056, +0.0105] | 1.0 | 0.0039 | 0.0195 (YES) | 0.0469 (YES) | +0.964 |
| UCI | centralized_lr_sklearn vs fedavg_lr (iid_k3) | 0.7231 | 0.7211 | +0.0020 | +0.0023 | [+0.0011, +0.0028] | 3.0 | 0.0098 | 0.0117 (YES) | 0.0879 (NO) | +0.891 |
| UCI | centralized_lr_pytorch vs fedavg_lr (iid_k3) | 0.7207 | 0.7211 | -0.0004 | -0.0003 | [-0.0011, +0.0003] | 19.0 | 0.4316 | 1.0000 (NO) | 1.0000 (NO) | -0.309 |
| UCI | centralized_mlp vs fedavg_mlp (iid_k3) | 0.7779 | 0.7771 | +0.0008 | +0.0007 | [-0.0001, +0.0017] | 14.0 | 0.1934 | 0.1934 (NO) | 0.7734 (NO) | +0.491 |
| UCI | centralized_lr_sklearn vs fedavg_lr (iid_k5) | 0.7231 | 0.7210 | +0.0022 | +0.0025 | [+0.0014, +0.0030] | 0.0 | 0.0020 | 0.0117 (YES) | 0.0352 (YES) | +1.000 |
| UCI | centralized_lr_pytorch vs fedavg_lr (iid_k5) | 0.7207 | 0.7210 | -0.0002 | -0.0002 | [-0.0009, +0.0004] | 19.0 | 0.4316 | 1.0000 (NO) | 1.0000 (NO) | -0.309 |
| UCI | centralized_mlp vs fedavg_mlp (iid_k5) | 0.7779 | 0.7745 | +0.0034 | +0.0032 | [+0.0018, +0.0050] | 1.0 | 0.0039 | 0.0195 (YES) | 0.0469 (YES) | +0.964 |
| UCI | centralized_lr_sklearn vs fedavg_lr (non_iid_a0.3_k10) | 0.7231 | 0.7049 | +0.0182 | +0.0140 | [+0.0099, +0.0271] | 0.0 | 0.0020 | 0.0117 (YES) | 0.0352 (YES) | +1.000 |
| UCI | centralized_lr_pytorch vs fedavg_lr (non_iid_a0.3_k10) | 0.7207 | 0.7049 | +0.0158 | +0.0107 | [+0.0075, +0.0248] | 3.0 | 0.0098 | 0.0586 (NO) | 0.0879 (NO) | +0.891 |
| UCI | centralized_mlp vs fedavg_mlp (non_iid_a0.3_k10) | 0.7779 | 0.7462 | +0.0317 | +0.0128 | [+0.0116, +0.0685] | 0.0 | 0.0020 | 0.0117 (YES) | 0.0352 (YES) | +1.000 |
| UCI | centralized_lr_sklearn vs fedavg_lr (non_iid_a0.3_k3) | 0.7231 | 0.7112 | +0.0119 | +0.0107 | [+0.0053, +0.0200] | 0.0 | 0.0020 | 0.0117 (YES) | 0.0352 (YES) | +1.000 |
| UCI | centralized_lr_pytorch vs fedavg_lr (non_iid_a0.3_k3) | 0.7207 | 0.7112 | +0.0095 | +0.0065 | [+0.0034, +0.0171] | 4.0 | 0.0137 | 0.0684 (NO) | 0.0879 (NO) | +0.855 |
| UCI | centralized_mlp vs fedavg_mlp (non_iid_a0.3_k3) | 0.7779 | 0.7517 | +0.0261 | +0.0134 | [+0.0103, +0.0502] | 1.0 | 0.0039 | 0.0195 (YES) | 0.0469 (YES) | +0.964 |
| UCI | centralized_lr_sklearn vs fedavg_lr (non_iid_a0.3_k5) | 0.7231 | 0.7073 | +0.0158 | +0.0088 | [+0.0065, +0.0266] | 0.0 | 0.0020 | 0.0117 (YES) | 0.0352 (YES) | +1.000 |
| UCI | centralized_lr_pytorch vs fedavg_lr (non_iid_a0.3_k5) | 0.7207 | 0.7073 | +0.0134 | +0.0058 | [+0.0044, +0.0239] | 7.0 | 0.0371 | 0.1484 (NO) | 0.1855 (NO) | +0.745 |
| UCI | centralized_mlp vs fedavg_mlp (non_iid_a0.3_k5) | 0.7779 | 0.7504 | +0.0274 | +0.0088 | [+0.0071, +0.0563] | 3.0 | 0.0098 | 0.0195 (YES) | 0.0879 (NO) | +0.891 |
| UCI | fedavg_lr: IID vs Non-IID (K=3) | 0.7211 | 0.7112 | +0.0099 | +0.0081 | [+0.0035, +0.0177] | 5.0 | 0.0195 | 0.0391 (YES) | 0.0586 (NO) | +0.818 |
| UCI | fedavg_mlp: IID vs Non-IID (K=3) | 0.7771 | 0.7517 | +0.0254 | +0.0113 | [+0.0097, +0.0494] | 1.0 | 0.0039 | 0.0078 (YES) | 0.0195 (YES) | +0.964 |
| UCI | fedavg_lr: IID vs Non-IID (K=5) | 0.7210 | 0.7073 | +0.0136 | +0.0062 | [+0.0043, +0.0246] | 5.0 | 0.0195 | 0.0391 (YES) | 0.0586 (NO) | +0.818 |
| UCI | fedavg_mlp: IID vs Non-IID (K=5) | 0.7745 | 0.7504 | +0.0240 | +0.0069 | [+0.0046, +0.0524] | 6.0 | 0.0273 | 0.0273 (YES) | 0.0586 (NO) | +0.782 |
| UCI | fedavg_lr: IID vs Non-IID (K=10) | 0.7208 | 0.7049 | +0.0159 | +0.0107 | [+0.0077, +0.0246] | 1.0 | 0.0039 | 0.0117 (YES) | 0.0195 (YES) | +0.964 |
| UCI | fedavg_mlp: IID vs Non-IID (K=10) | 0.7699 | 0.7462 | +0.0237 | +0.0056 | [+0.0040, +0.0609] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0117 (YES) | +1.000 |
| UCI | fedavg_lr (iid): K=3 vs K=5 | 0.7211 | 0.7210 | +0.0002 | +0.0002 | [-0.0004, +0.0009] | 23.0 | 0.6953 | 1.0000 (NO) | 1.0000 (NO) | +0.164 |
| UCI | fedavg_lr (iid): K=5 vs K=10 | 0.7210 | 0.7208 | +0.0002 | +0.0002 | [-0.0001, +0.0005] | 18.0 | 0.3750 | 1.0000 (NO) | 1.0000 (NO) | +0.345 |
| UCI | fedavg_lr (iid): K=3 vs K=10 | 0.7211 | 0.7208 | +0.0004 | +0.0002 | [-0.0003, +0.0010] | 19.0 | 0.4316 | 1.0000 (NO) | 1.0000 (NO) | +0.309 |
| UCI | fedavg_mlp (iid): K=3 vs K=5 | 0.7771 | 0.7745 | +0.0026 | +0.0027 | [+0.0018, +0.0034] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0234 (YES) | +1.000 |
| UCI | fedavg_mlp (iid): K=5 vs K=10 | 0.7745 | 0.7699 | +0.0046 | +0.0042 | [+0.0033, +0.0059] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0234 (YES) | +1.000 |
| UCI | fedavg_mlp (iid): K=3 vs K=10 | 0.7771 | 0.7699 | +0.0072 | +0.0068 | [+0.0054, +0.0090] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0234 (YES) | +1.000 |
| UCI | fedavg_lr (non_iid): K=3 vs K=5 | 0.7112 | 0.7073 | +0.0039 | +0.0010 | [-0.0040, +0.0126] | 21.0 | 0.5566 | 1.0000 (NO) | 1.0000 (NO) | +0.236 |
| UCI | fedavg_lr (non_iid): K=5 vs K=10 | 0.7073 | 0.7049 | +0.0024 | +0.0070 | [-0.0132, +0.0161] | 18.0 | 0.3750 | 1.0000 (NO) | 1.0000 (NO) | +0.345 |
| UCI | fedavg_lr (non_iid): K=3 vs K=10 | 0.7112 | 0.7049 | +0.0063 | +0.0044 | [-0.0076, +0.0195] | 21.0 | 0.5566 | 1.0000 (NO) | 1.0000 (NO) | +0.236 |
| UCI | fedavg_mlp (non_iid): K=3 vs K=5 | 0.7517 | 0.7504 | +0.0013 | -0.0060 | [-0.0099, +0.0134] | 26.0 | 0.9219 | 1.0000 (NO) | 1.0000 (NO) | +0.055 |
| UCI | fedavg_mlp (non_iid): K=5 vs K=10 | 0.7504 | 0.7462 | +0.0043 | +0.0049 | [-0.0379, +0.0556] | 27.0 | 1.0000 | 1.0000 (NO) | 1.0000 (NO) | +0.018 |
| UCI | fedavg_mlp (non_iid): K=3 vs K=10 | 0.7517 | 0.7462 | +0.0055 | -0.0010 | [-0.0324, +0.0526] | 24.0 | 0.7695 | 1.0000 (NO) | 1.0000 (NO) | -0.127 |
| UCI | centralized_xgb vs centralized_mlp | 0.7821 | 0.7779 | +0.0042 | +0.0049 | [+0.0025, +0.0058] | 3.0 | 0.0098 | 0.0195 (YES) | 0.0195 (YES) | +0.891 |
| UCI | centralized_xgb vs centralized_rf | 0.7821 | 0.7805 | +0.0016 | +0.0015 | [+0.0001, +0.0030] | 9.0 | 0.0645 | 0.0645 (NO) | 0.0645 (NO) | +0.673 |
| UCI | centralized_xgb vs centralized_lr_sklearn | 0.7821 | 0.7231 | +0.0590 | +0.0598 | [+0.0558, +0.0621] | 0.0 | 0.0020 | 0.0059 (YES) | 0.0059 (YES) | +1.000 |

## 3. Friedman Tests for Client-Count Sensitivity ($K \in \{3, 5, 10\}$)
| Dataset | Partition | Model | Metric | $K=3$ | $K=5$ | $K=10$ | $\chi^2_F$ | Raw $p$ | Holm $p$ | Sig? |
|---|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
| BNPL | iid | fedavg_lr | roc_auc | 0.6981 | 0.6951 | 0.6898 | 20.000 | 0.0000 | 0.0018 | YES |
| BNPL | iid | fedavg_lr | pr_auc | 0.5418 | 0.5387 | 0.5342 | 20.000 | 0.0000 | 0.0018 | YES |
| BNPL | iid | fedavg_lr | f1 | 0.4792 | 0.4707 | 0.4614 | 15.744 | 0.0004 | 0.0122 | YES |
| BNPL | iid | fedavg_mlp | roc_auc | 0.6985 | 0.6925 | 0.6821 | 20.000 | 0.0000 | 0.0018 | YES |
| BNPL | iid | fedavg_mlp | pr_auc | 0.5440 | 0.5351 | 0.5203 | 18.200 | 0.0001 | 0.0038 | YES |
| BNPL | iid | fedavg_mlp | f1 | 0.5247 | 0.5095 | 0.4811 | 9.800 | 0.0074 | 0.2160 | NO |
| BNPL | non_iid | fedavg_lr | roc_auc | 0.6898 | 0.6931 | 0.6897 | 5.000 | 0.0821 | 1.0000 | NO |
| BNPL | non_iid | fedavg_lr | pr_auc | 0.5339 | 0.5361 | 0.5324 | 1.400 | 0.4966 | 1.0000 | NO |
| BNPL | non_iid | fedavg_lr | f1 | 0.2825 | 0.2849 | 0.3804 | 2.600 | 0.2725 | 1.0000 | NO |
| BNPL | non_iid | fedavg_mlp | roc_auc | 0.6819 | 0.6900 | 0.6854 | 1.400 | 0.4966 | 1.0000 | NO |
| BNPL | non_iid | fedavg_mlp | pr_auc | 0.5279 | 0.5307 | 0.5261 | 1.400 | 0.4966 | 1.0000 | NO |
| BNPL | non_iid | fedavg_mlp | f1 | 0.4287 | 0.4382 | 0.4176 | 0.200 | 0.9048 | 1.0000 | NO |
| UCI | iid | fedavg_lr | roc_auc | 0.7211 | 0.7210 | 0.7208 | 1.800 | 0.4066 | 1.0000 | NO |
| UCI | iid | fedavg_lr | pr_auc | 0.5048 | 0.5044 | 0.5042 | 1.800 | 0.4066 | 1.0000 | NO |
| UCI | iid | fedavg_lr | f1 | 0.3618 | 0.3558 | 0.3582 | 3.800 | 0.1496 | 1.0000 | NO |
| UCI | iid | fedavg_mlp | roc_auc | 0.7771 | 0.7745 | 0.7699 | 20.000 | 0.0000 | 0.0018 | YES |
| UCI | iid | fedavg_mlp | pr_auc | 0.5528 | 0.5491 | 0.5445 | 18.200 | 0.0001 | 0.0038 | YES |
| UCI | iid | fedavg_mlp | f1 | 0.4802 | 0.4821 | 0.4817 | 0.200 | 0.9048 | 1.0000 | NO |
| UCI | non_iid | fedavg_lr | roc_auc | 0.7112 | 0.7073 | 0.7049 | 1.400 | 0.4966 | 1.0000 | NO |
| UCI | non_iid | fedavg_lr | pr_auc | 0.4856 | 0.4812 | 0.4783 | 0.200 | 0.9048 | 1.0000 | NO |
| UCI | non_iid | fedavg_lr | f1 | 0.1119 | 0.1447 | 0.0793 | 1.800 | 0.4066 | 1.0000 | NO |
| UCI | non_iid | fedavg_mlp | roc_auc | 0.7517 | 0.7504 | 0.7462 | 0.800 | 0.6703 | 1.0000 | NO |
| UCI | non_iid | fedavg_mlp | pr_auc | 0.5154 | 0.5127 | 0.5106 | 0.200 | 0.9048 | 1.0000 | NO |
| UCI | non_iid | fedavg_mlp | f1 | 0.3380 | 0.3130 | 0.3326 | 0.154 | 0.9260 | 1.0000 | NO |

---

## 4. Nadeau–Bengio (2003) Correlated-Split Sensitivity Analysis (Original 360-Run Matrix)
Because the 10 stratified `70/15/15` splits share overlapping training and test observations ($n_{\text{test}}/n_{\text{train}} = 0.15/0.70 = 0.2143$), Nadeau–Bengio variance correction inflates the naive standard error by $\sqrt{1/10 + 0.2143} / \sqrt{1/10} = 1.773\times$. Key primary paired comparisons (`experiments/supplementary/nadeau_bengio_primary.csv`):

| Dataset | Comparison | Metric | Mean $\Delta$ | Wilcoxon $p$ | Grp Holm $p$ | NB $t$ | NB $p$ | Both Sig? |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| BNPL | `centralized_xgb vs centralized_mlp` | `roc_auc` | +0.0109 | 0.0137 | 0.0137 | +1.84 | 0.0986 | No |
| BNPL | `centralized_mlp vs fedavg_mlp (iid_k3)` | `roc_auc` | +0.0019 | 0.4316 | 0.8633 | +0.59 | 0.5703 | No |
| BNPL | `centralized_mlp vs fedavg_mlp (iid_k10)` | `roc_auc` | +0.0183 | 0.0020 | 0.0410 | +2.44 | 0.0376 | Yes |
| BNPL | `centralized_mlp vs fedavg_mlp (geo_k6)` | `roc_auc` | +0.0100 | 0.0195 | 0.0977 | +1.80 | 0.1046 | No |
| BNPL | `fedavg_lr: IID vs Non-IID (K=5)` | `recall` | +0.2053 | 0.0039 | 0.0234 | +2.63 | 0.0274 | Yes |
| BNPL | `fedavg_mlp: IID vs Non-IID (K=5)` | `recall` | +0.1170 | 0.0059 | 0.0234 | +2.38 | 0.0410 | Yes |
| UCI | `centralized_xgb vs centralized_mlp` | `roc_auc` | +0.0042 | 0.0098 | 0.0195 | +2.66 | 0.0261 | Yes |
| UCI | `centralized_mlp vs fedavg_mlp (iid_k3)` | `roc_auc` | +0.0008 | 0.1934 | 0.7734 | +0.88 | 0.4016 | No |
| UCI | `centralized_mlp vs fedavg_mlp (iid_k10)` | `roc_auc` | +0.0079 | 0.0039 | 0.0469 | +3.33 | 0.0089 | Yes |
| UCI | `fedavg_lr: IID vs Non-IID (K=5)` | `recall` | +0.1471 | 0.0039 | 0.0117 | +2.52 | 0.0330 | Yes |
| UCI | `fedavg_mlp: IID vs Non-IID (K=5)` | `roc_auc` | +0.0240 | 0.0273 | 0.0586 | +0.99 | 0.3464 | No |

## 5. Supplementary Tier 1 Factorial Tests (`K = 5`, 80 Runs)
- **Quantity-Skew-Only vs. IID:** Zero significant degradation on any metric across BNPL or UCI (`Holm p >= 0.0645`, `NB p >= 0.1348`).
- **Label-Skew-Only vs. IID:** Significant degradation in `UCI fedavg_mlp` ROC-AUC ($\Delta = -0.0176$, Holm $p = 0.0234$, `NB p = 0.0396`), Recall ($\Delta = -0.1922$, Holm $p = 0.0234$, `NB p = 0.0008`), and ECE ($\Delta = +0.0943$, Holm $p = 0.0234$, `NB p = 9.4e-6`); `UCI fedavg_lr` Recall ($\Delta = -0.1969$, Holm $p = 0.0234$, `NB p = 6.1e-9`); `BNPL fedavg_lr` Recall ($\Delta = -0.0639$, Holm $p = 0.0234$, `NB p = 0.0019`); and `BNPL fedavg_mlp` ECE ($\Delta = +0.0357$, Holm $p = 0.0234$, `NB p = 0.0306`).
- **2×2 Interaction Contrast:** Non-significant after Holm correction (`Holm p >= 0.0879`), though joint skew increases `BNPL fedavg_lr` Recall drop (`-0.2053` vs `-0.0639` label-only) and multiplies Round-1 collapses (`1/40 -> 8/40`).

## 6. Supplementary Tier 2 Checkpointing Sensitivity Tests (`K = 5`, 40 Runs)
- **`Val AUC (Uncal.)` vs. `Val BCE (Original)`:** Improves ROC-AUC on UCI (`fedavg_lr`: $+0.0116$, Holm $p = 0.0195$; `fedavg_mlp`: $+0.0152$, Holm $p = 0.0156$), with zero significant improvement in Recall ($p_{\text{Holm}} \ge 0.2734$) or ECE ($p_{\text{Holm}} \ge 0.0547$).
- **`Val AUC + Val Platt` vs. `Val BCE (Original)`:** Significantly improves Recall and Brier/ECE on `BNPL fedavg_lr` (Recall $+0.2076$, Holm $p = 0.0156$, `NB p = 0.0304`; ECE $-0.0272$, Holm $p = 0.0117$, `NB p = 0.0455`), `UCI fedavg_lr` (Recall $+0.1328$, Holm $p = 0.0313$, `NB p = 0.0354`), and `UCI fedavg_mlp` (Recall $+0.1189$, Holm $p = 0.0313$; Brier $-0.0169$, Holm $p = 0.0117$; ECE $-0.0724$, Holm $p = 0.0117$).
