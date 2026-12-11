# Federated Learning vs. Centralized Machine Learning for BNPL Default Prediction

A rigorous, leak-free empirical research pipeline comparing **Centralized Machine Learning** against **Federated Learning (FedAvg)** for Buy Now, Pay Later (BNPL) credit risk prediction across identical architectures, optimization budgets, and temporal test splits.

---

## 1. Repository Structure

```text
research_pipeline/
├── README.md                          # Comprehensive pipeline documentation and run commands
├── requirements.txt                   # Phase 1 and Phase 2 dependencies (includes PyTorch)
├── configs/
│   ├── phase1.yaml                    # Phase 1 dataset, feature allowlists, and splitting policy
│   └── phase2.yaml                    # Phase 2 experiment, model architecture, and FedAvg settings
├── src/
│   ├── __init__.py
│   ├── inspect_workspace.py           # Phase 1: Directory, Git, and SHA-256 integrity inspection
│   ├── data_audit.py                  # Phase 1: Comprehensive schema and statistical audit
│   ├── leakage_audit.py               # Phase 1: Target semantics & mathematical contamination proofs
│   ├── split_data.py                  # Phase 1: Chronological temporal splitting & customer overlap audit
│   ├── preprocess.py                  # Phase 1: Scikit-learn Pipeline fitted strictly on train split
│   ├── models.py                      # Phase 2: PyTorch MLP (BNPLNet) & communication volume calculator
│   ├── partition.py                   # Phase 2: IID, Location Cohort, and Dirichlet label-skew partitioning
│   ├── metrics.py                     # Phase 2: ROC-AUC, PR-AUC, F1, Brier Score, ECE, Confusion Matrix
│   ├── centralized.py                 # Phase 2: Centralized neural network benchmark trainer
│   ├── fedavg.py                      # Phase 2: Transparent sample-count-weighted FedAvg implementation
│   └── experiments.py                 # Phase 2: Multi-seed orchestrator, plot generator, & report builder
├── tests/
│   ├── __init__.py
│   ├── test_data_audit.py             # Phase 1: Audit extraction and duplicate tests
│   ├── test_leakage_rules.py          # Phase 1: Feature allowlist and mathematical reconstruction tests
│   ├── test_temporal_split.py         # Phase 1: Chronological boundary and overlap tests
│   ├── test_preprocessing.py          # Phase 1: Training-only fit and unseen category tests
│   ├── test_models.py                 # Phase 2: Model shape, parameter count, and communication tests
│   ├── test_partitioning.py           # Phase 2: IID, Location, and Dirichlet partition tests
│   ├── test_fedavg.py                 # Phase 2: Sample-count-weighted aggregation & reproducibility tests
│   └── test_evaluation_metrics.py     # Phase 2: Metric calculations and positive-class semantics tests
├── reports/
│   ├── workspace_inspection_report.md
│   ├── data_provenance_report.md
│   ├── data_quality_audit.md
│   ├── feature_leakage_audit.md
│   ├── unresolved_scientific_questions.md
│   ├── phase1_completion_report.md
│   ├── phase2_research_report.md      # Comprehensive Phase 2 comparative research report
│   ├── figures/                       # Generated publication plots from actual executed runs
│   │   ├── roc_curves_comparison.png
│   │   ├── pr_curves_comparison.png
│   │   ├── convergence_trajectories.png
│   │   └── client_partition_distributions.png
│   └── results/                       # Machine-readable experiment outputs across seeds
│       ├── raw_experiment_results.csv
│       ├── raw_experiment_results.json
│       ├── experiment_summary.csv
│       └── client_partition_profiles.csv
└── data/
    ├── README.md
    ├── splits/                        # Chronological splits (train: 6621, val: 1655, test: 2069)
    └── processed/                     # Preprocessed features (22 features) and serialized pipeline
```

---

## 2. Environment Setup (macOS)

From the project root (`/Users/sumukhj/Documents/Honours Research`):

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r research_pipeline/requirements.txt
```

---

## 3. Running Phase 1 (Audit & Temporal Splitting)

```bash
python3 -m research_pipeline.src.inspect_workspace && \
python3 -m research_pipeline.src.data_audit && \
python3 -m research_pipeline.src.leakage_audit && \
python3 -m research_pipeline.src.split_data && \
python3 -m research_pipeline.src.preprocess
```

---

## 4. Running Phase 2 (Centralized vs. Federated Learning)

Execute the full comparative suite across 3 random seeds (`[42, 101, 2024]`):

```bash
python3 -u run_phase2.py
# Or directly via module:
python3 -u -m research_pipeline.src.experiments
```

This command executes:
1. **Centralized Baseline**: 90 epochs over pooled training dataset.
2. **FedAvg (IID Partition)**: 6 clients, uniform partition, 30 rounds × 3 local epochs.
3. **FedAvg (Non-IID Location Cohorts)**: 6 simulated geographic cohorts (`location`), 30 rounds × 3 local epochs.
4. **FedAvg (Non-IID Dirichlet $\alpha=0.5$)**: 6 clients with label skew, 30 rounds × 3 local epochs.
5. Saves raw metrics to `reports/results/raw_experiment_results.json` and summary table to `reports/results/experiment_summary.csv`.
6. Generates high-resolution figures in `reports/figures/`.
7. Compiles the research report in `reports/phase2_research_report.md`.

---

## 5. Running Automated Unit Tests

Execute the complete suite of 24 unit tests:

```bash
python3 -m pytest research_pipeline/tests -v
```

All 24 unit tests execute in ~5-6 seconds using isolated synthetic fixtures and verify:
- Phase 1 data extraction, duplicate checks, leakage rules, and temporal integrity.
- Phase 2 model topology, FedAvg sample-count-weighted parameter aggregation, reproducibility, partitioning, and positive-class metrics.

---

## 6. Key Empirical Results Summary (Untouched Temporal Test Set)

| Strategy | ROC-AUC | PR-AUC | Precision (Default) | Recall (Default) | F1-Score | Brier Score | ECE | Runtime (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Centralized Baseline** | 0.6981 ± 0.0057 | 0.5199 ± 0.0044 | 0.5281 ± 0.0098 | 0.5193 ± 0.0259 | 0.5234 ± 0.0142 | 0.2050 ± 0.0014 | 0.0214 ± 0.0062 | 7.01 ± 0.08 |
| **FedAvg (IID)** | 0.6967 ± 0.0022 | 0.5179 ± 0.0029 | 0.5283 ± 0.0053 | 0.4991 ± 0.0136 | 0.5132 ± 0.0068 | 0.2053 ± 0.0004 | 0.0231 ± 0.0034 | 6.60 ± 0.29 |
| **FedAvg (Location Cohorts)** | 0.6959 ± 0.0010 | 0.5199 ± 0.0027 | 0.5255 ± 0.0016 | 0.5017 ± 0.0191 | 0.5132 ± 0.0097 | 0.2049 ± 0.0004 | 0.0214 ± 0.0019 | 6.58 ± 0.20 |
| **FedAvg (Dirichlet $\alpha=0.5$)** | 0.6922 ± 0.0057 | 0.5151 ± 0.0056 | 0.5100 ± 0.0178 | 0.1146 ± 0.0786 | 0.1796 ± 0.1003 | 0.2195 ± 0.0175 | 0.0938 ± 0.0567 | 6.38 ± 0.05 |

*Positive Class Semantics: Class 1 = Defaulted Borrower (Test set base rate = 38.38%).*

---

## 7. Mandatory Research Disclaimers

1. **Simulation-Based Findings:** The dataset is synthetic. Findings reflect algorithmic behavior under simulated conditions and cannot be interpreted as empirical default prediction performance in commercial BNPL lending.
2. **No Claim of Federated Superiority:** FedAvg achieves parity with Centralized ML under balanced conditions, with its core advantage being data locality rather than superior predictive accuracy.
3. **No Formal Privacy Guarantees:** No differential privacy noise or cryptographic secure aggregation was added in this phase; raw parameter aggregation preserves data residence but does not mathematically eliminate reconstruction attacks.
