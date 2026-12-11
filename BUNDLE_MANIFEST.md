# BNPL Final IEEE Paper Review Handoff — Bundle Manifest

- **Archive:** `BNPL_Final_Review_Handoff.zip`
- **Source Project Status:** Completely unmodified (`0` files altered during packaging)
- **Archive Root Prefix:** `BNPL_Final_Review_Handoff/`

## Category Summary

| Category | Files | Uncompressed Size | Compressed Size |
|---|---:|---:|---:|
| 1. ICDSBS 2027 5-Page IEEE Paper Source, PDF, Figures, Template & Audits | 10 | 743.3 KiB (761,128 B) | 449.3 KiB (460,095 B) |
| 2. Full-Study Manuscript Sources & All Generated Table Files | 38 | 143.0 KiB (146,387 B) | 49.4 KiB (50,557 B) |
| 3. Original 360-Run Experimental Results, Registry, Stats, Config & Manifest | 24 | 4.27 MiB (4,478,786 B) | 1.07 MiB (1,125,309 B) |
| 4. Supplementary 120-Run Results, Stats & Calibration Outputs (Separate Folder) | 14 | 1.67 MiB (1,749,204 B) | 385.9 KiB (395,185 B) |
| 5. Complete Verification Source Code & Reproducibility Files | 19 | 247.1 KiB (253,012 B) | 68.7 KiB (70,302 B) |
| 6. Research, Leakage, Provenance & Audit Reports | 12 | 103.7 KiB (106,195 B) | 40.4 KiB (41,334 B) |
| 7. Review Handoff Clarification Document (`METHODOLOGY_CLARIFICATIONS.md`) | 1 | 20.6 KiB (21,131 B) | 8.0 KiB (8,210 B) |
| **Total Indexed Review Artifacts** (+ `BUNDLE_MANIFEST.md` inside ZIP) | **118 (+1)** | **7.17 MiB (7,515,843 B)** | **2.05 MiB (2,150,992 B)** |

## Excluded Artifacts

- `.venv/`, `__pycache__/`, `*.pyc`, `.cache/`, `.pytest_cache/`
- `data/raw/` (raw `.xlsx` / UCI CSVs) and `data/processed/`
- `BNPL_FL_Research_v1_original_backup/`
- Model checkpoints (`experiments/results/checkpoints/`, `experiments/supplementary/checkpoints/`), `.npz` split/prediction binaries, and `.pt` files
- Execution logs (`experiments/logs/`)
- LaTeX build auxiliaries (`.aux`, `.log`, `.out`, `.toc`, `.bbl`, `.blg`)
- Standalone 33-page figure exports (`figures/`) and duplicate 33-page compiled `manuscript/main.pdf` (keeping full-study `.tex` sections and generated `tables/*.csv/*.tex`, plus the 5-page `ICDSBS_2027_Submission/main.pdf` and its referenced vector figures)

## Complete File & SHA-256 Inventory

### 1. ICDSBS 2027 5-Page IEEE Paper Source, PDF, Figures, Template & Audits

| Path Inside Archive (`BNPL_Final_Review_Handoff/...`) | Uncompressed | Compressed | SHA-256 |
|---|---:|---:|---|
| `ICDSBS_2027_Submission/main.tex` | 27.2 KiB (27,899 B) | 9.4 KiB (9,649 B) | `9e3123437898a9909ff74fac6df3faa35d3bff407cd658f8601a0e418723c8b0` |
| `ICDSBS_2027_Submission/references.bib` | 4.9 KiB (5,065 B) | 2.1 KiB (2,169 B) | `6e3dd3cc44fa5d1d59568263b16604fa791dffca4991641d0c219f44623db4af` |
| `ICDSBS_2027_Submission/main.pdf` | 294.8 KiB (301,900 B) | 287.4 KiB (294,290 B) | `5c4c30eb85e025ee2a0896c824c91d55ae4250f2ea7651141257f56b7412a4de` |
| `ICDSBS_2027_Submission/IEEEtran.cls` | 275.3 KiB (281,957 B) | 66.3 KiB (67,889 B) | `da751920a317ed318b7b5cd7fa585a6cc7d28502d457856382e9be24b10a3bd7` |
| `ICDSBS_2027_Submission/IEEEtran.bst` | 56.4 KiB (57,748 B) | 13.1 KiB (13,462 B) | `314f0ece704568faf827011bac498650691b2b5ee06320720830e782416d5a5f` |
| `ICDSBS_2027_Submission/figures/fig1_centralized_vs_fl_noniid.pdf` | 36.6 KiB (37,436 B) | 33.1 KiB (33,931 B) | `58812b0d6631a5a4a640cd3539a4c7fff53efd158a58d7e02616fd85b6daf4da` |
| `ICDSBS_2027_Submission/figures/fig2_tier1_tier2_sensitivity.pdf` | 36.1 KiB (37,003 B) | 33.2 KiB (34,003 B) | `22b576acfad428a58d2590cfbbc66ed44f4997de04286eff02a063d5a628c3a5` |
| `ICDSBS_2027_Submission/submission_checklist.md` | 2.8 KiB (2,862 B) | 1.6 KiB (1,595 B) | `acdccbf6fe68a7f2cf4e0e601261d5881f72c773d6472e1b6c26d65def909484` |
| `ICDSBS_2027_Submission/anonymity_audit.md` | 1.3 KiB (1,368 B) | 663 B (663 B) | `2a72c69b842224d8718fec18366b5af2cd9469aee8877705ee5d569df36cb4a4` |
| `ICDSBS_2027_Submission/results_traceability.md` | 7.7 KiB (7,890 B) | 2.4 KiB (2,444 B) | `814c35a454298b74d216fdacb8b499b49d5ea6e36c0af571eee8ef4ce4d594a1` |

### 2. Full-Study Manuscript Sources & All Generated Table Files

| Path Inside Archive (`BNPL_Final_Review_Handoff/...`) | Uncompressed | Compressed | SHA-256 |
|---|---:|---:|---|
| `manuscript/main.tex` | 1.3 KiB (1,295 B) | 618 B (618 B) | `e16e0febc89dbd20308e9db39aa7dcb7ebee57fa8d862b4cc656d7bdff464969` |
| `manuscript/references.bib` | 11.0 KiB (11,267 B) | 4.0 KiB (4,048 B) | `06111abd1a00a98a9eab3d1bb82e1f8eac4d425fb9715c9b1c3b2e99456db3e0` |
| `manuscript/sections/sec00_abstract.tex` | 3.1 KiB (3,136 B) | 1.6 KiB (1,628 B) | `8190a7d7938b8f53a1fbf937602590d35b3ddb95b16c1c7b47d0b5dc2aeefd94` |
| `manuscript/sections/sec01_intro_bg_lit.tex` | 9.3 KiB (9,516 B) | 3.9 KiB (3,969 B) | `fe3e86e155e8833fcd8cbff25a4a3d4ce3c9edeca4cff220ec2883d47c645c96` |
| `manuscript/sections/sec02_datasets_audit.tex` | 8.9 KiB (9,147 B) | 3.6 KiB (3,672 B) | `e6ee2dcb6d02a58e804483dbad7d14ba401338a391f2858e265c4251d211bf59` |
| `manuscript/sections/sec03_methodology.tex` | 9.2 KiB (9,389 B) | 4.0 KiB (4,134 B) | `cbe9a6f329a12d71afd24325687cff02fe19a4026bffac72766bf647f30f34d5` |
| `manuscript/sections/sec04_results.tex` | 22.9 KiB (23,451 B) | 7.6 KiB (7,832 B) | `a8767519b143c4c25972e01e0191a6ed24b22384d06382bcf3aee052a7baf7ef` |
| `manuscript/sections/sec05_discussion_conclusion.tex` | 9.4 KiB (9,673 B) | 4.2 KiB (4,293 B) | `99c6fd4d5a20445e6142ce2de43a6d28e8c8b0f02e902df45242fe9525210c3b` |
| `tables/tab01_dataset_summary.csv` | 253 B (253 B) | 198 B (198 B) | `e40fb10efbc482f2c9d165801da12564af97c563cd6faff800d85902904197a9` |
| `tables/tab01_dataset_summary.tex` | 553 B (553 B) | 357 B (357 B) | `cddc3068704ee6eb56e8f599801c5ac2d27afdeeb2dbf405aac54cdaf35f68bc` |
| `tables/tab02_bnpl_leakage_audit.csv` | 848 B (848 B) | 379 B (379 B) | `f0ad0cee531066595ec32b6773de78a2853259614aff1982bfe3f16b51eec8d1` |
| `tables/tab02_bnpl_leakage_audit.tex` | 1.3 KiB (1,323 B) | 558 B (558 B) | `73c30c207a5062eb397605af53d2bd1899d78f31aa8948334cd58ba480427e38` |
| `tables/tab03_client_partition_heterogeneity.csv` | 905 B (905 B) | 387 B (387 B) | `b7301853c6ebc6c16690cbf89f71b6db1276e68a3a9d6a4d7c24d4374a67d95c` |
| `tables/tab03_client_partition_heterogeneity.tex` | 1.5 KiB (1,552 B) | 623 B (623 B) | `f19972fb7f8fd811336a352d379c3bc0a2503d361b0555ee18d8d41756409866` |
| `tables/tab04_bnpl_centralized_results.csv` | 971 B (971 B) | 422 B (422 B) | `a632e68403029f5961124408b00218bafa9fe734f6de0b6acc97161c18dcf44b` |
| `tables/tab04_bnpl_centralized_results.tex` | 1.5 KiB (1,533 B) | 636 B (636 B) | `023a47ba004fea630cdc219eeaed01e120bf5d828c4216911933128f3b686054` |
| `tables/tab05_bnpl_federated_results.csv` | 2.7 KiB (2,808 B) | 945 B (945 B) | `afe074f9f35405cb7a00956e3e30405382d9a366a26221bc54fa1fd4f3ae66f7` |
| `tables/tab05_bnpl_federated_results.tex` | 3.8 KiB (3,898 B) | 1.2 KiB (1,199 B) | `475b380fe1adddbbb419a9043fd14e8637da2cf7991cea86b54e6e25b3104ff9` |
| `tables/tab06_uci_centralized_results.csv` | 971 B (971 B) | 412 B (412 B) | `923aa3bd4b4cbfe5e6f5a699de8f6146366c3513dfb1c57ee07c5bcb127c94f5` |
| `tables/tab06_uci_centralized_results.tex` | 1.5 KiB (1,543 B) | 635 B (635 B) | `047d94742983b679d6583412b44d0f79f04345f0f2eac908bb754496903929e9` |
| `tables/tab07_uci_federated_results.csv` | 2.4 KiB (2,429 B) | 834 B (834 B) | `0fea15aa734a57dce59d73273e6a54ee6ee6c8b7fe9aeeeaf626ad9f30bd1310` |
| `tables/tab07_uci_federated_results.tex` | 3.3 KiB (3,419 B) | 1.1 KiB (1,098 B) | `92f9c24d0b38831e6a242dd4f32a1fa9948aee33316320d0db3899a8cbd52c1b` |
| `tables/tab08_statistical_tests.csv` | 9.5 KiB (9,755 B) | 1.4 KiB (1,468 B) | `62794ba081df129034215fef7c025bc66fdb1ebc75fa605259476b1bc02a803c` |
| `tables/tab08_statistical_tests.tex` | 12.2 KiB (12,443 B) | 1.8 KiB (1,807 B) | `594f72f02de3f926faa989e4543c513eb8263285cad6520fb00675c6be32387c` |
| `tables/tab09_communication_overhead.csv` | 1.9 KiB (1,986 B) | 621 B (621 B) | `0f5e2f0d996b8c0127df100cd24e065a3abe2566646b0da29ceb9a6c461bd23e` |
| `tables/tab09_communication_overhead.tex` | 3.0 KiB (3,115 B) | 935 B (935 B) | `975ba9982c0eef7365f550f1004cd74812c458d6b0d19774978d4dde5721ed24` |
| `tables/tab10_cross_domain_synthesis.csv` | 210 B (210 B) | 141 B (141 B) | `1c057b4c95c1f7a0d061f40577dc9b7c239283c76978afe1c70fed9e1eeaf869` |
| `tables/tab10_cross_domain_synthesis.tex` | 553 B (553 B) | 331 B (331 B) | `441f7dc8df8ebf84657c1284b4d0d870f1f1a450fe2167c52579a899bc05cc48` |
| `tables/tab11_threshold_comparison.csv` | 1.3 KiB (1,354 B) | 509 B (509 B) | `dcbd910baaa9f356cb613370093fd9f127e72d8ae930984029cef3cee50b95b1` |
| `tables/tab11_threshold_comparison.tex` | 2.0 KiB (2,037 B) | 736 B (736 B) | `de35f609e716df35d75e89c0fae52880e8548968ef4282724e1aa424cc48347c` |
| `tables/tab12_factor_isolation_partitions.csv` | 561 B (561 B) | 270 B (270 B) | `6502d57cbd3ba12d82bf4b2aad65f54276b7090c91230b28dfade864144b1aa5` |
| `tables/tab12_factor_isolation_partitions.tex` | 1000 B (1,000 B) | 462 B (462 B) | `44709b153ef04ad26d3bcbb4083957f30bea7eeeba395b38006bac7cc3544d5f` |
| `tables/tab13_factor_isolation_results.csv` | 2.2 KiB (2,228 B) | 742 B (742 B) | `d00a8d412d80480c81a3ed140b48579555046a047f828a8da65b87e302ac9e5c` |
| `tables/tab13_factor_isolation_results.tex` | 3.1 KiB (3,185 B) | 994 B (994 B) | `371adfba4704cef73675978d5136d2e9e8516c2ddc530e5ea75088a50ac076f7` |
| `tables/tab14_checkpointing_sensitivity.csv` | 1.6 KiB (1,608 B) | 569 B (569 B) | `5ba0d7949bd622148669ebd775ca2c4f68f572bc716487b8e593a58107fc3bf9` |
| `tables/tab14_checkpointing_sensitivity.tex` | 2.4 KiB (2,470 B) | 853 B (853 B) | `3493ff01fd4c002dde759cc7986c14be052ec6614a0f9889b5b5258896211ce7` |
| `tables/tab15_nadeau_bengio_sensitivity.csv` | 1.6 KiB (1,630 B) | 499 B (499 B) | `dd519ee5d711ee6d29110b0c59bb8c75d7b1e001ccc5bf34fa856d2550026afc` |
| `tables/tab15_nadeau_bengio_sensitivity.tex` | 2.3 KiB (2,372 B) | 743 B (743 B) | `3a18eb534bc27d34e818d51c24e6506cfb0a55bf6faea8e7986acb7dc50fa5dc` |

### 3. Original 360-Run Experimental Results, Registry, Stats, Config & Manifest

| Path Inside Archive (`BNPL_Final_Review_Handoff/...`) | Uncompressed | Compressed | SHA-256 |
|---|---:|---:|---|
| `experiments/results/aggregated_summary.csv` | 96.0 KiB (98,326 B) | 41.3 KiB (42,301 B) | `ae41783ffde3bc78bebd4d327e1e0e414cb91f4be86ddfcc655c04132161fe89` |
| `experiments/results/all_experiment_results.csv` | 222.8 KiB (228,183 B) | 65.2 KiB (66,728 B) | `de6759d18648e600b4ddea601db2db33e6293707d3de5b746732663d0c9131fc` |
| `experiments/results/centralized_results.csv` | 61.2 KiB (62,658 B) | 19.7 KiB (20,159 B) | `480c5dfe9974e335fd34d37fc178b488a0bf648e11aae7749bfdf08b001bbd42` |
| `experiments/results/client_metrics.csv` | 1010.4 KiB (1,034,631 B) | 227.9 KiB (233,368 B) | `42360d75fa283e6fe25d764318a8db96423a795adf0f948535da32a562f65a40` |
| `experiments/results/client_partitions_summary.csv` | 105.1 KiB (107,621 B) | 22.9 KiB (23,405 B) | `dcfadc6ae33df281edf9ca20ed618dd7289fdbabfda2b2d6df0c4c39fcfeb91a` |
| `experiments/results/communication_metrics.csv` | 58.1 KiB (59,518 B) | 7.9 KiB (8,098 B) | `a8ec305b0b017c6576d7396e92024909ef9b750fb5c8371fd6f4f625102dead6` |
| `experiments/results/experiment_registry.csv` | 34.6 KiB (35,476 B) | 1.9 KiB (1,912 B) | `497e2f503a78125bde0861fb606599ff3e9f3be507af878c369caef6a4ff72df` |
| `experiments/results/federated_results.csv` | 162.1 KiB (165,985 B) | 46.8 KiB (47,907 B) | `958b3a8d96a0160035908455c895426643df54a1e3206a231a6bcbc33103148d` |
| `experiments/results/friedman_tests.csv` | 5.9 KiB (6,006 B) | 1.9 KiB (1,901 B) | `e634a8dd2ce3259bb8ed3235e98e4e4a3b6a289f26be215b6e04d14d08340844` |
| `experiments/results/original_360_sha256_manifest.json` | 6.7 KiB (6,861 B) | 2.5 KiB (2,535 B) | `5a1cf301be293f614e3eda10e908e75748e95f12196ec8bde7b9069f8b8ac452` |
| `experiments/results/random_seeds.csv` | 75 B (75 B) | 64 B (64 B) | `321e56793e59a12ee43eccc6bc4206b7dc59a5c6973c99af654cfe2333669c94` |
| `experiments/results/round_history.csv` | 2.18 MiB (2,287,439 B) | 572.9 KiB (586,601 B) | `985f5ea042475fbce3f4afbf09b9966a1c48434bd8e8514755657bc3ba713258` |
| `experiments/results/statistical_tests.csv` | 155.8 KiB (159,577 B) | 33.9 KiB (34,687 B) | `921b71d6f9d2f9be39d1e0f6191d939536be4c25b6e8cec8fc45c961d8a0666c` |
| `experiments/results/interpretability/bnpl_lr_coefficients.csv` | 75.6 KiB (77,372 B) | 15.3 KiB (15,691 B) | `479198ec028a6e8176541d4556b92732e3526c818e7c8ef27c5137e445242a72` |
| `experiments/results/interpretability/bnpl_permutation_importance.csv` | 5.5 KiB (5,606 B) | 1.9 KiB (1,932 B) | `8dfad91dcef8aac86c6b8818c346b93aca6c4c88a10f085d022d09f2276a7458` |
| `experiments/results/interpretability/bnpl_xgb_shap_summary.csv` | 1.1 KiB (1,149 B) | 549 B (549 B) | `7c8751354aaaff597544220ddb6381bad9017e02630f462eedcf86254d1b5983` |
| `experiments/results/interpretability/lr_weight_alignment.csv` | 2.9 KiB (2,936 B) | 1.2 KiB (1,221 B) | `cffc5ac42f3aedefdc1607e65abe2ee3d3f8162be29e6ca968c18ea9c88f0619` |
| `experiments/results/interpretability/uci_lr_coefficients.csv` | 77.3 KiB (79,127 B) | 17.4 KiB (17,848 B) | `84cb66107ee2b419231d7940f47ffd10eee41217a510b1fe232d555f9e91372f` |
| `experiments/results/interpretability/uci_permutation_importance.csv` | 6.9 KiB (7,024 B) | 2.4 KiB (2,450 B) | `8e56ec2a238aea1868b7d4f9a81e58f5a6e7e35226b8055f0ab65bc8c6a7d5b3` |
| `experiments/results/interpretability/uci_xgb_shap_summary.csv` | 1.2 KiB (1,275 B) | 552 B (552 B) | `bc11d0e3bccca6e647042a1478136f7f4d8b8197583e1c1a776c4f301c95da92` |
| `experiments/configurations/experiment_config.json` | 2.8 KiB (2,885 B) | 1008 B (1,008 B) | `ba98b2dcd4c4381e6ad82a7e0523325ee8fb15ec7196604fbb1c6ce5862eee59` |
| `data/metadata/audit_summary.json` | 33.4 KiB (34,243 B) | 8.0 KiB (8,165 B) | `2400d1d75cde27a2ffcaf02cb71c72ccf6b885f9ce30c8a321f0f715dd58a151` |
| `data/metadata/dataset_statistics.csv` | 8.8 KiB (9,046 B) | 4.5 KiB (4,573 B) | `066adefd0346740a5b9a6c50c7f1ed6711981c99ab81943177d5b874e2fd1d45` |
| `data/metadata/feature_dictionary.csv` | 5.6 KiB (5,767 B) | 1.6 KiB (1,654 B) | `b10a65aeaf63267152f21c311a0f73f1dccb23a005e77a3d050a758bc0642e93` |

### 4. Supplementary 120-Run Results, Stats & Calibration Outputs (Separate Folder)

| Path Inside Archive (`BNPL_Final_Review_Handoff/...`) | Uncompressed | Compressed | SHA-256 |
|---|---:|---:|---|
| `experiments/supplementary/nadeau_bengio_primary.csv` | 2.9 KiB (3,000 B) | 1.1 KiB (1,157 B) | `afa4a7c32b0e58be0bb95d95e4d84f791db4c870b5ab51503d9ca1aa0a71b395` |
| `experiments/supplementary/tier1_client_metrics.csv` | 185.4 KiB (189,884 B) | 34.9 KiB (35,696 B) | `2a59d13cad7af52430d0a2b3cdbdc601cbd6ed4f73edc1bc4264b693009e5eba` |
| `experiments/supplementary/tier1_communication_metrics.csv` | 21.3 KiB (21,853 B) | 3.0 KiB (3,081 B) | `c0783fd227aa092793fb8cb8ab456d0ddc988b3d069bdcc32e76a91d821fa447` |
| `experiments/supplementary/tier1_factor_isolation_results.csv` | 47.2 KiB (48,282 B) | 15.6 KiB (16,007 B) | `d69db120ea25c2f77cfc992b3ca94b8de18aeeaa6c474d6ba67acc1e9bb2fe15` |
| `experiments/supplementary/tier1_partitions_summary.csv` | 30.7 KiB (31,453 B) | 8.3 KiB (8,539 B) | `ac215f88373a9d109a9dd962ea1d50792afb7f1341e32d9d11f6b737cf0848c1` |
| `experiments/supplementary/tier1_registry.csv` | 8.5 KiB (8,749 B) | 550 B (550 B) | `430c3590a7f2a4baac8512b7e417dfa71345ad92cbca868c352fd203b0a5390c` |
| `experiments/supplementary/tier1_round_history.csv` | 811.5 KiB (831,016 B) | 175.8 KiB (179,968 B) | `5c9b990a76ec495ad15e15ed78a20eec0c120b4d805aa652ebdb323a1fea5b54` |
| `experiments/supplementary/tier1_statistical_tests.csv` | 50.1 KiB (51,289 B) | 17.6 KiB (18,043 B) | `4565c0e92f54a8fd98ba12c4f69a41953a4129ea2d88934607ae0545b82ec63c` |
| `experiments/supplementary/tier2_checkpointing_long.csv` | 50.1 KiB (51,312 B) | 14.8 KiB (15,139 B) | `07b45e331cf5c4493a43c272045af9b4b0730865c567ea36e5869d2417e0e22b` |
| `experiments/supplementary/tier2_checkpointing_results.csv` | 16.1 KiB (16,446 B) | 6.5 KiB (6,700 B) | `848b123266b5ef6116c35fc26f30a5f1ffff394283de9a2f1130d876aedbd5b5` |
| `experiments/supplementary/tier2_communication_metrics.csv` | 10.7 KiB (10,985 B) | 1.7 KiB (1,768 B) | `b1110242c521ec2c8094d5b283b1f882168d345c97657cf3c879b8cc49ab6240` |
| `experiments/supplementary/tier2_registry.csv` | 4.5 KiB (4,652 B) | 380 B (380 B) | `8907277257fccfb63f477afd403fa722563e0bee51cb672337c81c4705f771f4` |
| `experiments/supplementary/tier2_round_history.csv` | 447.7 KiB (458,466 B) | 97.7 KiB (100,034 B) | `3a41a36ed75958249aec93d0394eae9d72dcc28fc7fe153c89c5a68237a2472b` |
| `experiments/supplementary/tier2_statistical_tests.csv` | 21.3 KiB (21,817 B) | 7.9 KiB (8,123 B) | `33bbf4da7655a7182d9171bc3af9a8326efdd299628adcb4449e10cebb70e1a2` |

### 5. Complete Verification Source Code & Reproducibility Files

| Path Inside Archive (`BNPL_Final_Review_Handoff/...`) | Uncompressed | Compressed | SHA-256 |
|---|---:|---:|---|
| `src/__init__.py` | 93 B (93 B) | 91 B (91 B) | `35a3af4b70576686b035f2f793c538b4c5451fe62885a5b7d4a4882e22e673e8` |
| `src/centralized_models.py` | 13.6 KiB (13,921 B) | 3.4 KiB (3,500 B) | `2ecb28a055cc3d4b0a8ff5420c183504432f27cbab569e3e0098e98359d34a65` |
| `src/client_partitioning.py` | 9.8 KiB (10,029 B) | 3.0 KiB (3,077 B) | `57b6b4127e1ad46e2a56d32a80695ae153d73e6d7bba61802345a1e4bdcf32e6` |
| `src/config.py` | 7.2 KiB (7,376 B) | 2.5 KiB (2,608 B) | `bb2675d564c50baa966475849afeae71907badcd6de48091e72310c3e08c8cb3` |
| `src/data_acquisition.py` | 7.6 KiB (7,821 B) | 2.6 KiB (2,665 B) | `cb2fe050005936764ebdd374e3de3964c92fc632fa7a58dcc67bf5d1db87a26b` |
| `src/data_audit.py` | 35.6 KiB (36,413 B) | 10.4 KiB (10,629 B) | `2c81c0ad112d560c939ed0f8a592b49ffc91633ccc3dcf0561bb02817da3728c` |
| `src/evaluation.py` | 4.8 KiB (4,945 B) | 1.4 KiB (1,456 B) | `1c59bbda2a6dccd1e3d7222a3f8aa978788a8803c9987ef0c0c3b137ff36640d` |
| `src/experiment_runner.py` | 10.3 KiB (10,504 B) | 2.6 KiB (2,686 B) | `71cfd869bc5292124ad1bdcc7ad0a4643ebb21411757e1ce1d30716108b32440` |
| `src/federated_models.py` | 15.0 KiB (15,400 B) | 3.8 KiB (3,868 B) | `77c2a8698f23bdd3e732e6eedaadef6c727c38872c9bfc8692ddc8ce58c7ccc7` |
| `src/interpretability.py` | 8.4 KiB (8,562 B) | 2.3 KiB (2,393 B) | `eb4bcbf8dfa28673609f7f0797119ce2099ad32c2b9fc4ffc77979c5ac9ae47e` |
| `src/preprocessing.py` | 6.1 KiB (6,262 B) | 1.8 KiB (1,887 B) | `e784e80f37cc6e6fd2ea7417306e2dfa3519cdf8504f85995b31447d3481c303` |
| `src/statistics.py` | 20.0 KiB (20,468 B) | 5.3 KiB (5,446 B) | `8ad182a85cb4a4acda55ddb3074aa5c3fe59c10f42c17916763fc2dd2978e40e` |
| `src/supplementary_analysis.py` | 23.2 KiB (23,761 B) | 5.3 KiB (5,469 B) | `af51ed42eb3e1083a77718104b4a164e1801c017d9fa9bff9f4761e81d488bb2` |
| `src/supplementary_experiments.py` | 30.4 KiB (31,174 B) | 7.6 KiB (7,823 B) | `b9a0f2323bc376fd758fb49e36979a5fb705258a307c79a546a2c315e0e16098` |
| `src/tables.py` | 14.7 KiB (15,065 B) | 4.2 KiB (4,255 B) | `50f0589ed7a893210605ea8c99dd20327e5e39c387b56a2eb520c81b572472ee` |
| `src/visualization.py` | 30.7 KiB (31,429 B) | 8.0 KiB (8,180 B) | `46cd36f2cbec2da3f524316ba98549910b6fed4faa63cb6a1b9ddf1d5d59c293` |
| `run_all.py` | 3.3 KiB (3,365 B) | 1.3 KiB (1,371 B) | `6e942ff05c2a07b3b14aea7c7be09d0fbe9dd004dab7b18b78868c0ed31cec42` |
| `README.md` | 5.5 KiB (5,633 B) | 2.4 KiB (2,418 B) | `8be5255a93965169e78525c5af589f5cc188e46935a3dccf8a2ef4f85e233806` |
| `requirements.txt` | 791 B (791 B) | 480 B (480 B) | `a879dfa46ffed556a07d0dfb7f1f20bed8c300d1d9c41cbf47c0315ac7224284` |

### 6. Research, Leakage, Provenance & Audit Reports

| Path Inside Archive (`BNPL_Final_Review_Handoff/...`) | Uncompressed | Compressed | SHA-256 |
|---|---:|---:|---|
| `reports/POST_EXPERIMENT_RESEARCH_AUDIT.md` | 24.0 KiB (24,620 B) | 9.8 KiB (9,996 B) | `75c1e591a70ad0d5ae170ca75d9652a8904cd432947f03c5e60b7555382c492b` |
| `reports/PROJECT_COMPLETION_REPORT.md` | 12.1 KiB (12,351 B) | 5.2 KiB (5,295 B) | `0162e96abda4a7fe24043c59012fd9fcfcaa400b1179545db8c7f9291b0b3ed8` |
| `reports/checkpointing_sensitivity.md` | 4.4 KiB (4,556 B) | 1.9 KiB (1,965 B) | `452b65092a2bff3a0795b9fd5985d1afa6691634610ec10f4bfb217f4b03851d` |
| `reports/data_audit.md` | 6.3 KiB (6,484 B) | 2.9 KiB (3,007 B) | `0fb6973678f7b14bc9f1e89ad16ad3ce690802d2730515cb81c1db002ff4140a` |
| `reports/data_dictionary.md` | 5.1 KiB (5,235 B) | 1.4 KiB (1,401 B) | `6e04ad56865319b22e38460ca4ef8c0d2683fb348b36377a81fed0c37ba176c2` |
| `reports/dataset_provenance.md` | 3.3 KiB (3,329 B) | 1.8 KiB (1,836 B) | `e31dbe8a428409f0f6366ba7b67b2eea8d77f38c29db8e3b6dfa2e1bf945cbb7` |
| `reports/experimental_protocol.md` | 4.9 KiB (5,053 B) | 2.5 KiB (2,590 B) | `6fbd658e9f5e100aa683a92629d25562d507786cc2653933095102df72c4757b` |
| `reports/factor_isolation_analysis.md` | 6.1 KiB (6,281 B) | 2.3 KiB (2,329 B) | `5ecd5122d67865089f743fabd5b3993f3df3d317e858fe4a5ff8c3eeaf7a9ec8` |
| `reports/feature_leakage_audit.md` | 4.0 KiB (4,086 B) | 1.8 KiB (1,871 B) | `43b9b1468397fde2597fd02a649e6a191664ff59314ee150cebf04e323fc4ae4` |
| `reports/independent_review.md` | 9.3 KiB (9,536 B) | 4.3 KiB (4,375 B) | `ead4d000e422a2f26bd8d10c269f984d19a47373645e082b50a063258d007ec8` |
| `reports/statistical_analysis.md` | 21.1 KiB (21,646 B) | 5.0 KiB (5,145 B) | `b885b66f12d2ad46cc023de19c332244a0cd80347dc27fe2faa5091033811a7d` |
| `reports/supplementary_experiments.md` | 2.9 KiB (3,018 B) | 1.5 KiB (1,524 B) | `52d271f3b9c98796f594dd10a54f558626266750573e00ef84185ae1c0cf6e87` |

### 7. Review Handoff Clarifications

| Path Inside Archive (`BNPL_Final_Review_Handoff/...`) | Uncompressed | Compressed | SHA-256 |
|---|---:|---:|---|
| `METHODOLOGY_CLARIFICATIONS.md` | 20.6 KiB (21,131 B) | 8.0 KiB (8,210 B) | `22b66fc7557afdcf41e2b4dc48d37aa2ca7e719ca0bfa698e2691d1980d57bb0` |
