"""Central frozen configuration and paths for the BNPL vs. UCI FL comparative study."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
CONFIG_DIR = EXPERIMENTS_DIR / "configurations"
LOGS_DIR = EXPERIMENTS_DIR / "logs"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
SPLITS_DIR = RESULTS_DIR / "splits"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
INTERP_DIR = RESULTS_DIR / "interpretability"

FIGURES_DIR = PROJECT_ROOT / "figures"
TABLES_DIR = PROJECT_ROOT / "tables"
REPORTS_DIR = PROJECT_ROOT / "reports"
MANUSCRIPT_DIR = PROJECT_ROOT / "manuscript"
CACHE_DIR = PROJECT_ROOT / ".cache" / "matplotlib"

# Ensure Matplotlib uses a writable local cache
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))

ORIGINAL_BNPL_SOURCE = WORKSPACE_ROOT / "Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx"
BNPL_RAW_PATH = RAW_DATA_DIR / "Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx"
BNPL_EXPECTED_SHA256 = "e846fadf82549e17b27ec34e4fc26334abb665732b819a228ed01cb82ea0ee3a"

UCI_RAW_PATH = RAW_DATA_DIR / "uci_default_credit_card_clients_raw.csv"
UCI_CANONICAL_PATH = RAW_DATA_DIR / "uci_default_credit_card_clients.csv"
UCI_METADATA_PATH = RAW_DATA_DIR / "uci_metadata.json"

BNPL_AUDITED_PATH = PROCESSED_DATA_DIR / "bnpl_audited.csv"
UCI_AUDITED_PATH = PROCESSED_DATA_DIR / "uci_audited.csv"

# Audited BNPL Feature Inventory
BNPL_TARGET = "default_flag"
BNPL_NUMERIC_FEATURES: List[str] = [
    "age",
    "monthly_income",
    "credit_score",
    "purchase_amount",
    "bnpl_installments",
    "app_usage_frequency",
    "debt_to_income_ratio",
]
BNPL_CATEGORICAL_FEATURES: List[str] = [
    "employment_type",
    "product_category",
    "location",
]
BNPL_AUDITED_FEATURES: List[str] = BNPL_NUMERIC_FEATURES + BNPL_CATEGORICAL_FEATURES
BNPL_EXCLUDED_LEAKY_FEATURES: List[str] = [
    "repayment_delay_days",
    "missed_payments",
    "risk_score",
    "customer_segment",
]
BNPL_NON_FEATURE_COLS: List[str] = ["user_id", "transaction_date", "default_flag"]
BNPL_COUNTRIES: List[str] = ["Australia", "Canada", "Germany", "India", "UK", "USA"]

# Audited UCI Feature Inventory
UCI_TARGET = "default_payment_next_month"
UCI_NUMERIC_FEATURES: List[str] = [
    "LIMIT_BAL",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]
UCI_CATEGORICAL_FEATURES: List[str] = ["SEX", "EDUCATION", "MARRIAGE"]
UCI_AUDITED_FEATURES: List[str] = UCI_NUMERIC_FEATURES + UCI_CATEGORICAL_FEATURES

UCI_RAW_TO_CANONICAL: Dict[str, str] = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
    "Y": "default_payment_next_month",
}


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable frozen configuration for all centralized and federated runs."""

    seeds: List[int] = field(
        default_factory=lambda: [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
    )
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    client_counts: List[int] = field(default_factory=lambda: [3, 5, 10])
    dirichlet_alpha: float = 0.3
    min_samples_per_client: int = 50
    min_per_class: int = 5

    # PyTorch / FedAvg shared optimization hyperparameters
    batch_size: int = 64
    lr_logistic: float = 0.05
    lr_mlp: float = 0.02
    weight_decay: float = 1e-4
    mlp_hidden_dims: List[int] = field(default_factory=lambda: [64, 32])
    mlp_dropout: float = 0.2
    local_epochs: int = 2
    max_rounds: int = 50
    fl_patience: int = 10
    fl_min_rounds: int = 15
    centralized_max_epochs: int = 100
    centralized_patience: int = 15
    centralized_min_epochs: int = 20

    # Classical centralized model tuning grids (validation ROC-AUC selection)
    lr_sklearn_c_grid: List[float] = field(
        default_factory=lambda: [0.01, 0.1, 1.0, 10.0]
    )
    rf_n_estimators_grid: List[int] = field(default_factory=lambda: [200, 400])
    rf_max_depth_grid: List[int | None] = field(
        default_factory=lambda: [6, 10, 16, None]
    )
    rf_min_samples_leaf_grid: List[int] = field(default_factory=lambda: [2, 10])
    xgb_n_estimators: int = 400
    xgb_early_stopping_rounds: int = 25
    xgb_max_depth_grid: List[int] = field(default_factory=lambda: [3, 5, 7])
    xgb_learning_rate_grid: List[float] = field(default_factory=lambda: [0.03, 0.1])
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8

    # Evaluation
    default_threshold: float = 0.50
    threshold_grid_start: float = 0.10
    threshold_grid_end: float = 0.90
    threshold_grid_step: float = 0.01
    ece_num_bins: int = 10

    # Statistical analysis
    bootstrap_resamples: int = 10000
    alpha_level: float = 0.05


def ensure_directories() -> None:
    """Create all required project directories if missing."""
    for d in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        METADATA_DIR,
        CONFIG_DIR,
        LOGS_DIR,
        RESULTS_DIR,
        SPLITS_DIR,
        CHECKPOINTS_DIR,
        PREDICTIONS_DIR,
        INTERP_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        REPORTS_DIR,
        MANUSCRIPT_DIR,
        MANUSCRIPT_DIR / "sections",
        CACHE_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def save_experiment_config(
    cfg: ExperimentConfig | None = None,
    path: Path | None = None,
) -> Path:
    """Persist the frozen experiment configuration to JSON."""
    cfg = cfg or ExperimentConfig()
    out_path = path or (CONFIG_DIR / "experiment_config.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment_config": asdict(cfg),
        "datasets": {
            "bnpl": {
                "target": BNPL_TARGET,
                "numeric_features": BNPL_NUMERIC_FEATURES,
                "categorical_features": BNPL_CATEGORICAL_FEATURES,
                "excluded_leaky_features": BNPL_EXCLUDED_LEAKY_FEATURES,
                "countries": BNPL_COUNTRIES,
                "expected_sha256": BNPL_EXPECTED_SHA256,
            },
            "uci": {
                "target": UCI_TARGET,
                "numeric_features": UCI_NUMERIC_FEATURES,
                "categorical_features": UCI_CATEGORICAL_FEATURES,
                "uci_id": 350,
                "doi": "10.24432/C55S3H",
            },
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
