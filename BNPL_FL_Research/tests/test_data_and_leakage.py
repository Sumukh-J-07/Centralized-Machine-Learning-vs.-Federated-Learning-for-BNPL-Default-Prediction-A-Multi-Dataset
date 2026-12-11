"""Unit tests for dataset integrity, provenance checksums, and feature leakage controls."""

from __future__ import annotations

import pandas as pd

from BNPL_FL_Research.src.config import (
    BNPL_AUDITED_FEATURES,
    BNPL_AUDITED_PATH,
    BNPL_EXCLUDED_LEAKY_FEATURES,
    BNPL_EXPECTED_SHA256,
    BNPL_RAW_PATH,
    UCI_AUDITED_FEATURES,
    UCI_AUDITED_PATH,
    UCI_CANONICAL_PATH,
)
from BNPL_FL_Research.src.data_acquisition import compute_sha256
from BNPL_FL_Research.src.preprocessing import prepare_dataset_for_seed


def test_raw_bnpl_checksum_and_shape():
    assert BNPL_RAW_PATH.exists()
    assert compute_sha256(BNPL_RAW_PATH) == BNPL_EXPECTED_SHA256
    df = pd.read_excel(BNPL_RAW_PATH)
    assert df.shape == (10345, 17)
    assert df["user_id"].nunique() == 10345
    assert df["default_flag"].value_counts().to_dict() == {0: 6305, 1: 4040}


def test_uci_canonical_shape_and_target():
    assert UCI_CANONICAL_PATH.exists()
    df = pd.read_csv(UCI_CANONICAL_PATH)
    assert df.shape == (30000, 24)
    assert int(df.isna().sum().sum()) == 0
    assert df["default_payment_next_month"].value_counts().to_dict() == {0: 23364, 1: 6636}


def test_excluded_leaky_features_absent_from_audited_and_preprocessed():
    bnpl_aud = pd.read_csv(BNPL_AUDITED_PATH)
    for col in BNPL_EXCLUDED_LEAKY_FEATURES:
        assert col not in bnpl_aud.columns

    prep = prepare_dataset_for_seed("bnpl", seed=42)
    joined = " ".join(prep.feature_names)
    for col in BNPL_EXCLUDED_LEAKY_FEATURES + ["user_id", "transaction_date", "default_flag"]:
        assert col not in joined
    assert len(BNPL_AUDITED_FEATURES) == 10
    assert prep.X_train.shape[1] == 22

    uci_aud = pd.read_csv(UCI_AUDITED_PATH)
    assert len(UCI_AUDITED_FEATURES) == 23
    assert uci_aud.shape == (30000, 24)
