"""
Dataset Partitioning Module for Federated Learning Simulations.
Supports IID, Location-based Simulated Cohorts, and Dirichlet Label-Skew Partitioning.
"""

from typing import Dict, List, Any, Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class TabularDataset(Dataset):
    """PyTorch Dataset for tabular features and binary target."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32)
        if y_tensor.ndim == 1:
            y_tensor = y_tensor.unsqueeze(1)
        elif y_tensor.ndim > 2:
            y_tensor = y_tensor.view(-1, 1)
        self.y = y_tensor

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def partition_iid(
    num_samples: int,
    num_clients: int = 6,
    seed: int = 42,
) -> Dict[Union[int, str], np.ndarray]:
    """
    Uniform IID partitioning: randomly and evenly distributes sample indices among clients.
    """
    rng = np.random.RandomState(seed)
    indices = np.arange(num_samples)
    rng.shuffle(indices)
    
    # Split as evenly as possible
    splits = np.array_split(indices, num_clients)
    return {i: splits[i] for i in range(num_clients)}


def partition_location(
    train_splits_df: pd.DataFrame,
) -> Dict[Union[int, str], np.ndarray]:
    """
    Non-IID partitioning based on geographic location column.
    CRITICAL DISCLAIMER: These cohorts represent simulated geographical client clusters,
    NOT empirical data from distinct commercial lending institutions.
    """
    if "location" not in train_splits_df.columns:
        raise ValueError("Location column required for location-based cohort partition.")
    
    locations = sorted(train_splits_df["location"].unique())
    partitions: Dict[Union[int, str], np.ndarray] = {}
    
    for loc in locations:
        loc_indices = train_splits_df.index[train_splits_df["location"] == loc].to_numpy()
        partitions[loc] = loc_indices
        
    return partitions


def partition_dirichlet(
    y: np.ndarray,
    num_clients: int = 6,
    alpha: float = 0.5,
    seed: int = 42,
) -> Dict[Union[int, str], np.ndarray]:
    """
    Non-IID partitioning using Dirichlet label distribution Dir(alpha).
    Lower alpha values (e.g. 0.1, 0.5) induce higher class imbalance across clients.
    """
    rng = np.random.RandomState(seed)
    y_flat = y.flatten()
    unique_classes = np.unique(y_flat)
    
    client_indices: Dict[int, List[int]] = {i: [] for i in range(num_clients)}
    
    for c in unique_classes:
        c_indices = np.where(y_flat == c)[0]
        rng.shuffle(c_indices)
        
        # Draw proportions from Dirichlet distribution
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        
        # Convert proportions to counts ensuring sum equals len(c_indices)
        proportions = proportions / proportions.sum()
        counts = (proportions * len(c_indices)).astype(int)
        
        # Distribute remaining elements due to rounding
        diff = len(c_indices) - counts.sum()
        for idx in range(diff):
            counts[idx % num_clients] += 1
            
        start_idx = 0
        for i, count in enumerate(counts):
            client_indices[i].extend(c_indices[start_idx : start_idx + count].tolist())
            start_idx += count

    # Convert to sorted numpy arrays
    final_partitions: Dict[Union[int, str], np.ndarray] = {}
    for i, idx_list in client_indices.items():
        arr = np.array(idx_list, dtype=int)
        rng.shuffle(arr)
        final_partitions[i] = arr

    return final_partitions


def summarize_partitions(
    partitions: Dict[Union[int, str], np.ndarray],
    y: np.ndarray,
    strategy_name: str,
) -> pd.DataFrame:
    """
    Produces summary statistics table for client partitions (sample count, default rate).
    """
    y_flat = y.flatten()
    total_samples = len(y_flat)
    records = []
    
    for client_id, indices in partitions.items():
        client_y = y_flat[indices]
        n_samples = len(client_y)
        defaults = int((client_y == 1).sum())
        non_defaults = int((client_y == 0).sum())
        default_rate = defaults / n_samples if n_samples > 0 else 0.0
        
        records.append({
            "strategy": strategy_name,
            "client_id": str(client_id),
            "sample_count": n_samples,
            "sample_share": round(n_samples / total_samples, 4),
            "non_defaults": non_defaults,
            "defaults": defaults,
            "default_rate": round(default_rate, 4),
        })
        
    return pd.DataFrame(records)


def create_client_data_loaders(
    X: np.ndarray,
    y: np.ndarray,
    partitions: Dict[Union[int, str], np.ndarray],
    batch_size: int = 64,
    shuffle: bool = True,
) -> Dict[Union[int, str], DataLoader]:
    """
    Constructs PyTorch DataLoaders for each partitioned client.
    """
    loaders: Dict[Union[int, str], DataLoader] = {}
    for client_id, indices in partitions.items():
        client_X = X[indices]
        client_y = y[indices]
        dataset = TabularDataset(client_X, client_y)
        loaders[client_id] = DataLoader(
            dataset,
            batch_size=min(batch_size, len(dataset)),
            shuffle=shuffle,
            drop_last=False,
        )
    return loaders
