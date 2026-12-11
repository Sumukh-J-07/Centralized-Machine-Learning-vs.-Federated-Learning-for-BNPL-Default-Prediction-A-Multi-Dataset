"""
Leakage-Safe Preprocessing Pipeline Module
Fits transformations strictly on training data and transforms validation and test splits.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import yaml
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def build_preprocessing_pipeline(
    numeric_features: List[str],
    categorical_features: List[str],
    numeric_strategy: str = "median",
    categorical_strategy: str = "most_frequent",
    handle_unknown_cat: str = "ignore",
) -> ColumnTransformer:
    """Constructs a scikit-learn ColumnTransformer for numeric and categorical features."""
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=numeric_strategy)),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=categorical_strategy)),
            ("onehot", OneHotEncoder(handle_unknown=handle_unknown_cat, sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numeric_features),
            ("cat", cat_pipeline, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor


def run_preprocessing(config_path: str = "research_pipeline/configs/phase1.yaml") -> Dict[str, Any]:
    """Loads temporal splits, fits preprocessor on train only, and exports processed data."""
    workspace_root = Path(os.getcwd())
    cfg_file = workspace_root / config_path
    
    with open(cfg_file, "r") as f:
        config = yaml.safe_load(f)

    splits_dir = workspace_root / config["paths"]["splits_dir"]
    train_path = splits_dir / "train.csv"
    val_path = splits_dir / "val.csv"
    test_path = splits_dir / "test.csv"

    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        raise FileNotFoundError("Splits not found. Run split_data.py prior to preprocessing.")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    target_col = config["dataset"]["target_column"]
    approved_features = config["feature_policy"]["strict_allowlist"]

    # Integrity verification: target column must never enter feature allowlist
    if target_col in approved_features:
        raise ValueError(f"SECURITY VIOLATION: Target '{target_col}' detected in approved feature list!")

    # Separate target
    y_train = train_df[target_col].to_numpy()
    y_val = val_df[target_col].to_numpy()
    y_test = test_df[target_col].to_numpy()

    # Extract allowed feature subsets
    X_train_raw = train_df[approved_features].copy()
    X_val_raw = val_df[approved_features].copy()
    X_test_raw = test_df[approved_features].copy()

    # Partition features into numeric and categorical
    numeric_features = X_train_raw.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X_train_raw.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    # Construct pipeline
    preprocessor = build_preprocessing_pipeline(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        numeric_strategy=config["preprocessing"]["numeric_imputation"],
        categorical_strategy=config["preprocessing"]["categorical_imputation"],
        handle_unknown_cat=config["preprocessing"]["handle_unknown_categorical"],
    )

    # FIT ONLY ON TRAINING SET
    preprocessor.fit(X_train_raw)

    # TRANSFORM ALL SETS WITHOUT REFITTING
    X_train_trans = preprocessor.transform(X_train_raw)
    X_val_trans = preprocessor.transform(X_val_raw)
    X_test_trans = preprocessor.transform(X_test_raw)

    # Extract transformed feature names
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    encoded_cat_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
    all_feature_names = numeric_features + encoded_cat_names

    # Convert to DataFrames for clean persistence
    X_train_proc = pd.DataFrame(X_train_trans, columns=all_feature_names)
    X_val_proc = pd.DataFrame(X_val_trans, columns=all_feature_names)
    X_test_proc = pd.DataFrame(X_test_trans, columns=all_feature_names)

    # Target series
    y_train_proc = pd.Series(y_train, name=target_col)
    y_val_proc = pd.Series(y_val, name=target_col)
    y_test_proc = pd.Series(y_test, name=target_col)

    # Export paths
    proc_dir = workspace_root / config["paths"]["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)

    X_train_proc.to_csv(proc_dir / "train_features.csv", index=False)
    y_train_proc.to_csv(proc_dir / "train_target.csv", index=False)
    X_val_proc.to_csv(proc_dir / "val_features.csv", index=False)
    y_val_proc.to_csv(proc_dir / "val_target.csv", index=False)
    X_test_proc.to_csv(proc_dir / "test_features.csv", index=False)
    y_test_proc.to_csv(proc_dir / "test_target.csv", index=False)

    # Serialize fitted pipeline
    joblib.dump(preprocessor, proc_dir / "preprocessor.joblib")

    meta = {
        "preprocessor_type": "scikit-learn ColumnTransformer",
        "fit_split": "train_only",
        "fit_records": len(X_train_proc),
        "raw_feature_count": len(approved_features),
        "raw_numeric_features": numeric_features,
        "raw_categorical_features": categorical_features,
        "processed_feature_count": len(all_feature_names),
        "processed_feature_names": all_feature_names,
        "target_column": target_col,
        "train_class_ratio": float(round(y_train.mean(), 4)),
        "val_class_ratio": float(round(y_val.mean(), 4)),
        "test_class_ratio": float(round(y_test.mean(), 4)),
    }

    with open(proc_dir / "preprocessing_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[Preprocessing] Complete.")
    print(f"  Fitted exclusively on train: {len(X_train_proc)} rows.")
    print(f"  Raw features ({len(approved_features)}) -> Encoded features ({len(all_feature_names)}).")
    print(f"  Artifacts saved to: {proc_dir}")

    return meta


if __name__ == "__main__":
    run_preprocessing()
