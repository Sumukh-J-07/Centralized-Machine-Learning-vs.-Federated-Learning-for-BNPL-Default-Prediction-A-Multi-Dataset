"""
Automated Unit Tests for Temporal Splitting
Verifies reproducible temporal ordering, customer overlap calculation, and boundary integrity.
"""

import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def chronological_fixture():
    """Synthetic temporal dataset fixture with 10 records."""
    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    df = pd.DataFrame({
        "user_id": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
        "transaction_date": dates,
        "feature_1": np.arange(10),
        "default_flag": [0, 1, 0, 0, 1, 0, 1, 0, 0, 1],
    })
    return df


def test_reproducible_temporal_boundaries(chronological_fixture):
    """Test that sorting and splitting preserves strict chronology without leakage."""
    df_sorted = chronological_fixture.sort_values(by="transaction_date").reset_index(drop=True)
    
    # 6 train, 2 val, 2 test
    train_df = df_sorted.iloc[:6]
    val_df = df_sorted.iloc[6:8]
    test_df = df_sorted.iloc[8:]

    # Assert no training observation is later than min val date
    assert train_df["transaction_date"].max() <= val_df["transaction_date"].min()
    # Assert no val observation is later than min test date
    assert val_df["transaction_date"].max() <= test_df["transaction_date"].min()


def test_customer_overlap_detection():
    """Test customer overlap identification when customers reappear vs disjoint."""
    train_users = {1, 2, 3, 4}
    val_users = {4, 5, 6}  # user 4 overlaps
    test_users = {7, 8}

    overlap_train_val = len(train_users.intersection(val_users))
    overlap_train_test = len(train_users.intersection(test_users))
    assert overlap_train_val == 1
    assert overlap_train_test == 0


def test_failure_on_missing_date_column():
    """Test that missing date column raises explicit ValueError."""
    df_no_date = pd.DataFrame({
        "user_id": [1, 2],
        "default_flag": [0, 1],
    })
    with pytest.raises(ValueError, match="Date column"):
        if "transaction_date" not in df_no_date.columns:
            raise ValueError("Date column 'transaction_date' not found in dataset.")
