# Frozen Experimental Protocol

**Status:** Frozen prior to test-set evaluation  
**Study:** Centralized Machine Learning vs. Federated Learning for BNPL Default Prediction: A Multi-Dataset Comparative Study

## 1. Datasets & Audited Feature Sets
- **Dataset A (BNPL):** `data/processed/bnpl_audited.csv` ($N = 10,345$; 10 audited predictors -> 22 transformed dimensions after one-hot encoding; target `default_flag`, 39.05% positive). Excluded: `user_id`, `transaction_date`, `repayment_delay_days`, `missed_payments`, `risk_score`, `customer_segment`.
- **Dataset B (UCI):** `data/processed/uci_audited.csv` ($N = 30,000$; 23 historical predictors -> 33 transformed dimensions after one-hot encoding `SEX`, `EDUCATION`, `MARRIAGE`; target `default_payment_next_month`, 22.12% positive). Datasets are never merged.

## 2. Splits, Preprocessing, and Seeds
- **Random Seeds ($n=10$):** `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]`. Justification: $n=10$ paired seeds allows two-sided exact Wilcoxon signed-rank minimum $p = 2 / 2^{10} = 0.00195 < 0.05$, whereas $n=5$ cannot achieve $\alpha = 0.05$ ($p_{\min} = 0.0625$).
- **Data Splits:** Stratified 70% train / 15% validation / 15% test per `(dataset, seed)`. Identical split indices shared across all centralized and federated runs for that `(dataset, seed)`.
- **Leak-Free Preprocessing:** `StandardScaler` (numeric) + `OneHotEncoder(handle_unknown='ignore')` (categorical) fitted strictly on the 70% training split of each seed. For horizontal FL, sharing global training mean/std and category vocabulary is mathematically equivalent to one-shot federated sufficient-statistics aggregation ($\sum x_i, \sum x_i^2, n_k$) without raw record exchange. No SMOTE or synthetic resampling is used.

## 3. Client Partitioning (Training Split Only)
- **IID ($K \in \{3, 5, 10\}$):** Stratified random K-fold assignment.
- **Non-IID Dirichlet ($\alpha = 0.3$, $K \in \{3, 5, 10\}$):** Class-wise Dirichlet allocation with deterministic minimum-count guardrails (`min_samples_per_client >= 50`, `min_per_class >= 5`, relaxing `min_per_class` only if infeasible).
- **BNPL Geographic ($K = 6$):** Partitioned strictly by `location` (`Australia`, `Canada`, `Germany`, `India`, `UK`, `USA`).
- Client heterogeneity is quantified via Jensen-Shannon divergence (JSD, base 2), Total Variation (TV) distance, and client default-rate dispersion.

## 4. Models & Optimization
- **Centralized Models (5 per dataset per seed):**
  1. `centralized_lr_sklearn`: `LogisticRegression(solver='lbfgs')`, $C \in \{0.01, 0.1, 1.0, 10.0\}$ selected on val ROC-AUC.
  2. `centralized_lr_pytorch`: `Linear(d, 1)`, SGD (`lr=0.05`, `weight_decay=1e-4`, `batch_size=64`, max 100 epochs, patience 15, min 20) — matches FedAvg-LR optimizer/budget.
  3. `centralized_rf`: `RandomForestClassifier`, grid over `n_estimators in {200, 400}`, `max_depth in {6, 10, 16, None}`, `min_samples_leaf in {2, 10}` selected on val ROC-AUC.
  4. `centralized_xgb`: `XGBClassifier(tree_method='hist', n_estimators=400, early_stopping_rounds=25)`, grid over `max_depth in {3, 5, 7}`, `learning_rate in {0.03, 0.1}` selected on val ROC-AUC.
  5. `centralized_mlp`: `Linear(d,64)->LayerNorm(64)->ReLU->Dropout(0.2)->Linear(64,32)->LayerNorm(32)->ReLU->Dropout(0.2)->Linear(32,1)`, SGD (`lr=0.02`, `weight_decay=1e-4`, `batch_size=64`, max 100 epochs, patience 15, min 20). `LayerNorm` avoids non-trainable `BatchNorm` running-stat drift under FL.
- **Federated Models (FedAvg, full client participation):**
  - `fedavg_lr` and `fedavg_mlp` with identical architectures, loss (`BCEWithLogitsLoss`), and optimizer (`SGD`, `weight_decay=1e-4`, `batch_size=64`) to centralized PyTorch baselines.
  - Local epochs `E = 2`, max communication rounds `R = 50` (total gradient epochs = 100), early stopping `patience = 10` rounds (min 15 rounds) on global validation loss.
  - Exact sample-size-weighted averaging across all trainable parameters: $\theta^{(r+1)} = \sum_{k=1}^K \frac{n_k}{N} \theta_k^{(r)}$.
- **Total Pre-Registered Runs:** $100$ centralized + $140$ BNPL federated + $120$ UCI federated = **$360$ runs**.

## 5. Evaluation & Statistical Protocol
- **Test Evaluation:** Performed centrally on the untouched 15% held-out test set using the restored best-validation checkpoint. Threshold-dependent metrics reported primarily at `0.50`, plus validation-selected F1-optimal threshold (`0.10..0.90` step `0.01`, never tuned on test).
- **Communication Accounting:** Theoretical uncompressed `float32` payload size (`4 * param_count` bytes per uplink/downlink message), distinguished explicitly from real network measurements.
- **Paired Statistical Tests ($n=10$ seeds):** Two-sided exact Wilcoxon signed-rank tests with Holm-Bonferroni correction per hypothesis family (RQ1 centralized-vs-FL, RQ2 IID-vs-non-IID, RQ3 client-count sensitivity with Friedman test, and centralized model rankings), reporting test statistic, raw $p$, adjusted $p$, rank-biserial correlation $r_{\text{rb}}$, paired $\Delta$, Cohen's $d_z$, and 95% bootstrap CIs.
