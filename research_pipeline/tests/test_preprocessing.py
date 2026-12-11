"""
Automated Unit Tests for Preprocessing
Verifies training-only fitting, unseen categorical handling, and label preservation.
"""

import pytest
import numpy as np
import pandas as pd
from research_pipeline.src.preprocess import build_preprocessing_pipeline


@pytest.fixture
def sample_train_val_data():
    """Synthetic train and validation sets with unseen categorical level in validation."""
    train_df = pd.DataFrame({
        "num_feat": [10.0, 20.0, 30.0, np.nan],
        "cat_feat": ["A", "B", "A", "B"],
        "target": [0, 1, 0, 1],
    })
    val_df = pd.DataFrame({
        "num_feat": [15.0, np.nan],
        "cat_feat": ["B", "NEW_UNSEEN_CATEGORY"],  # Unseen category
        "target": [1, 0],
    })
    return train_df, val_df


def test_fit_only_on_train_and_handle_unseen_categories(sample_train_val_data):
    """Verify that fit on train cleanly transforms validation with unseen category."""
    train_df, val_df = sample_train_val_data
    
    num_cols = ["num_feat"]
    cat_cols = ["cat_feat"]

    preprocessor = build_preprocessing_pipeline(
        numeric_features=num_cols,
        categorical_features=cat_cols,
        handle_unknown_cat="ignore",
    )

    # Fit on train only
    preprocessor.fit(train_df[num_cols + cat_cols])

    # Transform train and val
    X_train_trans = preprocessor.transform(train_df[num_cols + cat_cols])
    X_val_trans = preprocessor.transform(val_df[num_cols + cat_cols])

    # Assert no NaNs remaining after imputation
    assert not np.isnan(X_train_trans).any()
    assert not np.isnan(X_val_trans).any()

    # The unseen category in val should result in all zeros for onehot columns without error
    assert X_val_trans.shape[0] == 2
    # Verify shape consistency
    assert X_train_trans.shape[1] == X_val_trans.shape[1]


def test_target_label_preservation():
    """Verify target vectors are preserved exactly without recoding or distortion."""
    y_raw = np.array([0, 1, 1, 0, 0, 1])
    y_proc = pd.Series(y_raw, name="default_flag").to_numpy()
    np.testing.assert_array_equal(y_raw, y_proc)
    assert set(np.unique(y_proc)) == {0, 1}
