# Centralized Machine Learning vs. Federated Learning for BNPL Default Prediction: A Multi-Dataset Comparative Study

End-to-end, leakage-audited, reproducible honours research repository comparing centralized machine learning baselines against Federated Averaging (FedAvg) across two separated credit-default datasets:

1. **Primary Dataset (Synthetic BNPL):** `Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx` ($N = 10,345$, 17 columns; 10 audited checkout-time features after excluding deterministic post-origination leakage). Source: Kaggle (`https://www.kaggle.com/datasets/shree0910/buy-now-and-pay-later-fintech-ml-dataset`).
2. **Secondary Cross-Domain Benchmark (Historical Credit Card):** *UCI Default of Credit Card Clients* (Dataset ID 350, $N = 30,000$, 24 columns; DOI: `10.24432/C55S3H`, CC BY 4.0, creator I-Cheng Yeh, 2009).

---

## Directory Structure

```text
BNPL_FL_Research/
├── data/
│   ├── raw/                  # Untouched raw BNPL workbook, UCI CSVs, and metadata JSON
│   ├── processed/            # Audited feature tables (bnpl_audited.csv, uci_audited.csv)
│   └── metadata/             # feature_dictionary.csv, dataset_statistics.csv, audit_summary.json
├── src/
│   ├── config.py             # Paths, audited schemas, and frozen ExperimentConfig
│   ├── data_acquisition.py   # SHA-256 verification & official UCI 350 acquisition
│   ├── data_audit.py         # Quality, target-generation, and leakage audit + reports
│   ├── preprocessing.py      # Stratified 70/15/15 splits and train-only StandardScaler/OHE
│   ├── client_partitioning.py# IID, Dirichlet (alpha=0.3), and BNPL Geographic (K=6) partitions
│   ├── centralized_models.py # LR (sklearn & PyTorch), Random Forest, XGBoost, MLP
│   ├── federated_models.py   # PyTorch FedAvg (LR & MLP), per-round logging, payload accounting
│   ├── evaluation.py         # 10+ metrics at t=0.50 & validation-selected F1-optimal threshold
│   ├── statistics.py         # Paired Wilcoxon signed-rank, Holm-Bonferroni, Friedman, CIs
│   ├── interpretability.py   # XGBoost TreeSHAP, permutation importance, LR weight alignment
│   ├── visualization.py      # 18 publication-quality PNG + PDF figures
│   ├── tables.py             # 11 primary programmatic CSV + LaTeX booktabs tables
│   ├── experiment_runner.py  # 360-run parallel orchestrator and experiment registry
│   ├── supplementary_experiments.py # Tier 1 (80 runs) & Tier 2 (40 runs) isolated pipelines
│   └── supplementary_analysis.py    # Nadeau-Bengio check, Tier 1/2 stats, tab12-15, fig16-17
├── experiments/
│   ├── configurations/       # Frozen experiment_config.json
│   ├── logs/                 # Execution log
│   ├── results/              # Original 360-run CSVs + original_360_sha256_manifest.json
│   └── supplementary/        # Isolated 120-run Tier 1 & Tier 2 outputs (zero overlap)
├── figures/                  # 20 PNG + 20 PDF figures (fig01..fig17)
├── tables/                   # 15 CSV + 15 LaTeX tables (tab01..tab15)
├── reports/                  # Audit, supplementary, stats, review, and completion reports
├── manuscript/               # Complete LaTeX source (main.tex, sections/, references.bib, main.pdf)
├── tests/                    # Automated pytest verification suite (including SHA-256 preservation)
├── requirements.txt          # Pinned Python dependencies
└── run_all.py                # Single master reproduction script (original 360 runs)
```

---

## Reproducing the Entire Study

### 1. Environment Setup
Python 3.13+ is used inside `BNPL_FL_Research/.venv`:
```bash
python3 -m venv BNPL_FL_Research/.venv
BNPL_FL_Research/.venv/bin/python -m pip install -r BNPL_FL_Research/requirements.txt
```
*(Note: On macOS ARM64, if `xgboost` cannot locate system `libomp.dylib`, point its rpath to scikit-learn's bundled `libomp.dylib` via `install_name_tool -add_rpath "@loader_path/../../sklearn/.dylibs" BNPL_FL_Research/.venv/lib/python3.13/site-packages/xgboost/lib/libxgboost.dylib`.)*

### 2. Run Automated Tests
```bash
BNPL_FL_Research/.venv/bin/pytest BNPL_FL_Research/tests -v
```

### 3. Run the Master Pipeline (All 360 Runs, Statistics, Interpretability, Figures & Tables)
```bash
# Quick 1-seed validation smoke test:
BNPL_FL_Research/.venv/bin/python BNPL_FL_Research/run_all.py --smoke-test

# Full 10-seed reproducible execution (360 runs):
BNPL_FL_Research/.venv/bin/python BNPL_FL_Research/run_all.py --workers 4
```
*(Use `--skip-acquisition` if `data/raw/` is already populated offline.)*

### 4. Run Post-Experiment Supplementary Analyses (`120` Runs + Nadeau–Bengio Check)
```bash
# Pre-flight isolation verification:
BNPL_FL_Research/.venv/bin/python -m BNPL_FL_Research.src.supplementary_experiments --preflight-only

# Execute Tier 1 (80 factor-isolation runs) & Tier 2 (40 checkpointing-sensitivity runs):
BNPL_FL_Research/.venv/bin/python -m BNPL_FL_Research.src.supplementary_experiments --workers 4

# Generate Nadeau-Bengio sensitivity, Tier 1/2 stats, tab12-15, and fig16-17:
BNPL_FL_Research/.venv/bin/python -m BNPL_FL_Research.src.supplementary_analysis
```

### 5. Compile the LaTeX Manuscript
```bash
cd BNPL_FL_Research/manuscript
rm -f main.aux main.bbl main.blg main.log main.out main.pdf
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
