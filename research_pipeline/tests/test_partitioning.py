"""
Unit Tests for Client Partitioning Strategies (IID, Location, Dirichlet).
"""

import pytest
import numpy as np
import pandas as pd
from research_pipeline.src.partition import (
    partition_iid,
    partition_location,
    partition_dirichlet,
    summarize_partitions,
)


def test_partition_iid_completeness():
    """Verify IID partition covers all samples without duplicates or loss."""
    n_samples = 1000
    n_clients = 5
    partitions = partition_iid(n_samples, n_clients, seed=42)

    assert len(partitions) == n_clients
    all_indices = []
    for client_id, idxs in partitions.items():
        all_indices.extend(idxs.tolist())

    assert len(all_indices) == n_samples
    assert len(set(all_indices)) == n_samples


def test_partition_location_cohorts():
    """Verify location-based partition groups properly without data loss."""
    df = pd.DataFrame({
        "location": ["USA", "UK", "Canada", "USA", "UK", "Germany"],
        "val": range(6),
    })
    partitions = partition_location(df)
    assert set(partitions.keys()) == {"USA", "UK", "Canada", "Germany"}
    assert len(partitions["USA"]) == 2
    assert len(partitions["UK"]) == 2
    assert len(partitions["Canada"]) == 1
    assert len(partitions["Germany"]) == 1

    # Check total union
    all_idx = set()
    for idxs in partitions.values():
        all_idx.update(idxs)
    assert all_idx == set(range(6))


def test_partition_dirichlet_preservation():
    """Verify Dirichlet partition preserves all labels and covers entire dataset."""
    rng = np.random.RandomState(42)
    y = rng.choice([0, 1], size=600, p=[0.6, 0.4])
    partitions = partition_dirichlet(y, num_clients=4, alpha=0.5, seed=42)

    assert len(partitions) == 4
    all_idx = []
    for idxs in partitions.values():
        all_idx.extend(idxs.tolist())

    assert len(all_idx) == 600
    assert len(set(all_idx)) == 600

    summary = summarize_partitions(partitions, y, "dirichlet_test")
    assert len(summary) == 4
    assert summary["sample_count"].sum() == 600
