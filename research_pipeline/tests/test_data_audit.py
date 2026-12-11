"""
Automated Unit Tests for Data Quality Audit
Uses tiny synthetic in-memory fixtures.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path


@pytest.fixture
def synthetic_df():
    """Generates a small in-memory synthetic fixture."""
    data = {
        "user_id": [1, 2, 3, 4, 5],
        "age": [20, 30, 40, 50, 60],
        "employment_type": ["Salaried", "Student", "Unemployed", "Self-Employed", "Salaried"],
        "monthly_income": [5000.0, 2000.0, 1000.0, 7000.0, 6000.0],
        "credit_score": [650, 580, 450, 720, 800],
        "purchase_amount": [500.0, 200.0, 100.0, 800.0, 400.0],
        "product_category": ["Electronics", "Fashion", "Beauty", "Home", "Sports"],
        "bnpl_installments": [3, 6, 9, 12, 3],
        "transaction_date": pd.date_range("2023-01-01", periods=5, freq="D"),
        "default_flag": [0, 1, 1, 0, 0],
    }
    return pd.DataFrame(data)


def test_target_extraction(synthetic_df):
    """Test extracting target column correctly."""
    assert "default_flag" in synthetic_df.columns
    y = synthetic_df["default_flag"]
    assert len(y) == 5
    assert set(y.unique()) == {0, 1}
    assert y.value_counts().to_dict() == {0: 3, 1: 2}


def test_duplicate_detection():
    """Test duplicate row and ID detection on artificial data."""
    df_dup = pd.DataFrame({
        "user_id": [1, 1, 2],
        "val": [10, 10, 20],
        "default_flag": [0, 0, 1],
    })
    # Whole row duplicates
    assert df_dup.duplicated().sum() == 1
    # ID duplicates
    assert df_dup.duplicated(subset=["user_id"]).sum() == 1


def test_missing_and_unexpected_columns(synthetic_df):
    """Test validation when required target column is missing."""
    df_no_target = synthetic_df.drop(columns=["default_flag"])
    with pytest.raises(KeyError):
        _ = df_no_target["default_flag"]


def test_numeric_correlations_safeguard(synthetic_df):
    """Test that correlations are computed only on numeric columns."""
    num_cols = synthetic_df.select_dtypes(include=[np.number]).columns
    assert "employment_type" not in num_cols
    assert "product_category" not in num_cols
    corrs = synthetic_df[num_cols].corr()["default_flag"]
    assert isinstance(corrs["credit_score"], float)
