"""Stage 5: Deterministic stratified splitting and leak-free train-only preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    BNPL_AUDITED_PATH,
    BNPL_CATEGORICAL_FEATURES,
    BNPL_NUMERIC_FEATURES,
    BNPL_TARGET,
    SPLITS_DIR,
    UCI_AUDITED_PATH,
    UCI_CATEGORICAL_FEATURES,
    UCI_NUMERIC_FEATURES,
    UCI_TARGET,
)


@dataclass
class PreparedDataset:
    """Container for a single seed's split and leak-free preprocessed arrays."""

    dataset_name: str
    seed: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    feature_names: List[str]
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    preprocessor: ColumnTransformer


def get_dataset_spec(dataset_name: str) -> Tuple[Path, List[str], List[str], str]:
    """Return path, numeric columns, categorical columns, and target column."""
    if dataset_name == "bnpl":
        return (
            BNPL_AUDITED_PATH,
            BNPL_NUMERIC_FEATURES,
            BNPL_CATEGORICAL_FEATURES,
            BNPL_TARGET,
        )
    if dataset_name == "uci":
        return (
            UCI_AUDITED_PATH,
            UCI_NUMERIC_FEATURES,
            UCI_CATEGORICAL_FEATURES,
            UCI_TARGET,
        )
    raise ValueError(f"Unknown dataset_name: {dataset_name}")


def load_audited_dataframe(dataset_name: str) -> pd.DataFrame:
    """Load audited dataset CSV from data/processed/."""
    path, _, _, _ = get_dataset_spec(dataset_name)
    if not path.exists():
        raise FileNotFoundError(
            f"Audited dataset file not found at {path}. Run data_audit first."
        )
    return pd.read_csv(path)


def create_or_load_splits(
    df: pd.DataFrame,
    dataset_name: str,
    target_col: str,
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create or load deterministic stratified 70/15/15 train/val/test integer indices."""
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-9
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    split_file = SPLITS_DIR / f"{dataset_name}_seed{seed}_splits.npz"

    if split_file.exists():
        data = np.load(split_file)
        train_idx = data["train_idx"]
        val_idx = data["val_idx"]
        test_idx = data["test_idx"]
    else:
        all_idx = np.arange(len(df))
        y = df[target_col].values
        train_idx, temp_idx = train_test_split(
            all_idx,
            test_size=(val_ratio + test_ratio),
            stratify=y,
            random_state=seed,
        )
        rel_test = test_ratio / (val_ratio + test_ratio)
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=rel_test,
            stratify=y[temp_idx],
            random_state=seed + 1,
        )
        train_idx = np.sort(train_idx)
        val_idx = np.sort(val_idx)
        test_idx = np.sort(test_idx)
        np.savez(split_file, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)

    # Verify strictly disjoint and exhaustive
    s_tr, s_va, s_te = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0
    assert len(s_tr) + len(s_va) + len(s_te) == len(df)
    return train_idx, val_idx, test_idx


def build_preprocessor(
    num_cols: List[str], cat_cols: List[str]
) -> ColumnTransformer:
    """Create leak-free preprocessing transformer (fit strictly on training data)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(
                    sparse_output=False, handle_unknown="ignore", dtype=np.float64
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_dataset_for_seed(
    dataset_name: str,
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> PreparedDataset:
    """Load audited dataset, apply stratified 70/15/15 split, and fit train-only scaler/encoder."""
    df = load_audited_dataframe(dataset_name)
    _, num_cols, cat_cols, target_col = get_dataset_spec(dataset_name)
    feature_cols = num_cols + cat_cols

    train_idx, val_idx, test_idx = create_or_load_splits(
        df=df,
        dataset_name=dataset_name,
        target_col=target_col,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_train = preprocessor.fit_transform(train_df[feature_cols]).astype(np.float32)
    X_val = preprocessor.transform(val_df[feature_cols]).astype(np.float32)
    X_test = preprocessor.transform(test_df[feature_cols]).astype(np.float32)

    y_train = train_df[target_col].values.astype(np.int64)
    y_val = val_df[target_col].values.astype(np.int64)
    y_test = test_df[target_col].values.astype(np.int64)

    feature_names = list(preprocessor.get_feature_names_out())

    return PreparedDataset(
        dataset_name=dataset_name,
        seed=seed,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        feature_names=feature_names,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        preprocessor=preprocessor,
    )
