"""
Temporal Splitting Module
Partitions BNPL dataset chronologically into Train, Validation, and Test sets.
Audits customer overlap and temporal boundaries.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, Tuple
import yaml
import pandas as pd


def perform_temporal_split(config_path: str = "research_pipeline/configs/phase1.yaml") -> Dict[str, Any]:
    """Performs reproducible chronological split, audits customer overlap, and writes split files."""
    workspace_root = Path(os.getcwd())
    cfg_file = workspace_root / config_path
    
    with open(cfg_file, "r") as f:
        config = yaml.safe_load(f)

    raw_path = workspace_root / config["dataset"]["raw_path"]
    df = pd.read_excel(raw_path)

    date_col = config["dataset"]["date_column"]
    id_col = config["dataset"]["customer_id_column"]
    target_col = config["dataset"]["target_column"]

    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in dataset.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    # Convert to datetime and sort
    df[date_col] = pd.to_datetime(df[date_col])
    # Sort chronologically by date; tie-break deterministically with id_col
    df_sorted = df.sort_values(by=[date_col, id_col], ascending=[True, True]).reset_index(drop=True)

    n_total = len(df_sorted)
    test_ratio = float(config["evaluation"]["splits"]["test_ratio"])
    val_ratio = float(config["evaluation"]["splits"]["val_ratio"])
    train_ratio = float(config["evaluation"]["splits"]["train_ratio"])

    # Calculate index cutoffs
    test_size = int(round(n_total * test_ratio))
    val_size = int(round(n_total * val_ratio))
    train_size = n_total - test_size - val_size

    train_df = df_sorted.iloc[:train_size].copy()
    val_df = df_sorted.iloc[train_size : train_size + val_size].copy()
    test_df = df_sorted.iloc[train_size + val_size :].copy()

    # Verify temporal boundary integrity
    train_max_date = train_df[date_col].max()
    val_min_date = val_df[date_col].min()
    val_max_date = val_df[date_col].max()
    test_min_date = test_df[date_col].min()

    temporal_leak_train_val = bool(train_max_date > val_min_date)
    temporal_leak_val_test = bool(val_max_date > test_min_date)

    # Customer Overlap Audit
    train_ids = set(train_df[id_col])
    val_ids = set(val_df[id_col])
    test_ids = set(test_df[id_col])

    overlap_train_val = len(train_ids.intersection(val_ids))
    overlap_train_test = len(train_ids.intersection(test_ids))
    overlap_val_test = len(val_ids.intersection(test_ids))

    # Target class distribution per split
    def get_class_dist(split_df: pd.DataFrame) -> Dict[str, Any]:
        counts = split_df[target_col].value_counts().to_dict()
        props = split_df[target_col].value_counts(normalize=True).to_dict()
        return {
            "total_records": len(split_df),
            "counts": {str(k): int(v) for k, v in counts.items()},
            "proportions": {str(k): round(float(v), 4) for k, v in props.items()},
        }

    metadata = {
        "dataset": config["dataset"]["raw_path"],
        "total_observations": n_total,
        "split_policy": "Strict Chronological Split",
        "split_ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        "split_counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "temporal_boundaries": {
            "train": {
                "start": str(train_df[date_col].min().date()),
                "end": str(train_max_date.date()),
            },
            "val": {
                "start": str(val_min_date.date()),
                "end": str(val_max_date.date()),
            },
            "test": {
                "start": str(test_min_date.date()),
                "end": str(test_df[date_col].max().date()),
            },
        },
        "temporal_leakage_detected": temporal_leak_train_val or temporal_leak_val_test,
        "customer_overlap": {
            "train_val_overlap_count": overlap_train_val,
            "train_test_overlap_count": overlap_train_test,
            "val_test_overlap_count": overlap_val_test,
            "is_customer_disjoint": (overlap_train_val + overlap_train_test + overlap_val_test) == 0,
            "note": "1:1 mapping between customers and transactions means zero customer overlap across temporal sets.",
        },
        "target_distributions": {
            "train": get_class_dist(train_df),
            "val": get_class_dist(val_df),
            "test": get_class_dist(test_df),
        },
    }

    # Save splits to data/splits
    splits_dir = workspace_root / config["paths"]["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)

    train_df.to_parquet(splits_dir / "train.parquet", index=False)
    val_df.to_parquet(splits_dir / "val.parquet", index=False)
    test_df.to_parquet(splits_dir / "test.parquet", index=False)

    with open(splits_dir / "split_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[Temporal Split] Complete.")
    print(f"  Train: {len(train_df)} rows ({metadata['temporal_boundaries']['train']['start']} to {metadata['temporal_boundaries']['train']['end']})")
    print(f"  Val:   {len(val_df)} rows ({metadata['temporal_boundaries']['val']['start']} to {metadata['temporal_boundaries']['val']['end']})")
    print(f"  Test:  {len(test_df)} rows ({metadata['temporal_boundaries']['test']['start']} to {metadata['temporal_boundaries']['test']['end']})")
    print(f"  Metadata saved to: {splits_dir / 'split_metadata.json'}")

    return metadata


if __name__ == "__main__":
    perform_temporal_split()
