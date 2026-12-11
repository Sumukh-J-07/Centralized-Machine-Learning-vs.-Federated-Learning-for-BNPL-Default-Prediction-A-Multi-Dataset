"""Unit tests for stratified splits, train-only preprocessing, and client partitioning."""

from __future__ import annotations

import numpy as np

from BNPL_FL_Research.src.client_partitioning import create_partition
from BNPL_FL_Research.src.preprocessing import prepare_dataset_for_seed


def test_split_disjointness_and_train_only_scaler():
    prep = prepare_dataset_for_seed("bnpl", seed=42)
    tr, va, te = set(prep.train_idx.tolist()), set(prep.val_idx.tolist()), set(prep.test_idx.tolist())
    assert len(tr & va) == 0
    assert len(tr & te) == 0
    assert len(va & te) == 0
    assert len(tr) + len(va) + len(te) == 10345

    # Standardized numeric features (first 7 columns) must have mean~0, std~1 on TRAIN only
    num_tr = prep.X_train[:, :7]
    assert np.allclose(num_tr.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(num_tr.std(axis=0, ddof=0), 1.0, atol=1e-4)

    # Validation mean should NOT be forced to 0 (confirming scaler was not fit on val/test)
    num_va = prep.X_val[:, :7]
    assert not np.allclose(num_va.mean(axis=0), 0.0, atol=1e-6)


def test_iid_noniid_and_geographic_partitions():
    prep = prepare_dataset_for_seed("bnpl", seed=42)

    p_iid = create_partition("bnpl", "iid_k5", prep.y_train, prep.y_test, seed=42)
    p_non = create_partition("bnpl", "non_iid_a0.3_k5", prep.y_train, prep.y_test, seed=42)
    p_geo = create_partition(
        "bnpl", "geo_k6", prep.y_train, prep.y_test, seed=42, train_df=prep.train_df, test_df=prep.test_df
    )

    assert p_iid.num_clients == 5
    assert p_non.num_clients == 5
    assert p_geo.num_clients == 6
    assert p_non.mean_jsd > 5.0 * p_iid.mean_jsd
    assert (p_non.max_default_rate - p_non.min_default_rate) > 0.25

    # All client training sets disjoint and exhaustive
    for part in [p_iid, p_non, p_geo]:
        all_idx = np.concatenate(list(part.client_train_indices.values()))
        assert len(all_idx) == len(prep.y_train)
        assert len(np.unique(all_idx)) == len(prep.y_train)
        all_te_idx = np.concatenate(list(part.client_test_indices.values()))
        assert len(all_te_idx) == len(prep.y_test)
        assert len(np.unique(all_te_idx)) == len(prep.y_test)
