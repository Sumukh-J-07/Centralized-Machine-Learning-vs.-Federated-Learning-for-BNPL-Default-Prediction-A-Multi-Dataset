"""Client partitioning (IID, Dirichlet non-IID, BNPL Geographic) and heterogeneity metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.model_selection import StratifiedKFold

from .config import BNPL_COUNTRIES


@dataclass
class PartitionResult:
    """Client partition assignments over training data and heterogeneity summary."""

    dataset_name: str
    seed: int
    regime: str
    partition_type: str
    num_clients: int
    alpha: Optional[float]
    client_train_indices: Dict[str, np.ndarray]
    client_test_indices: Dict[str, np.ndarray]
    client_summary_rows: List[Dict[str, object]]
    mean_jsd: float
    mean_tv: float
    min_default_rate: float
    max_default_rate: float
    std_default_rate: float


def _kl_tv_jsd(p: np.ndarray, q: np.ndarray) -> Tuple[float, float]:
    """Compute base-2 Jensen-Shannon divergence (squared JS distance) and TV distance."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    js_dist = float(jensenshannon(p, q, base=2.0))
    jsd = js_dist ** 2
    tv = 0.5 * float(np.sum(np.abs(p - q)))
    return jsd, tv


def partition_iid(y_train: np.ndarray, num_clients: int, seed: int) -> Dict[str, np.ndarray]:
    """Stratified random IID partitioning across K clients."""
    skf = StratifiedKFold(n_splits=num_clients, shuffle=True, random_state=seed)
    dummy_X = np.zeros((len(y_train), 1), dtype=np.float32)
    clients: Dict[str, np.ndarray] = {}
    for cid, (_, client_idx) in enumerate(skf.split(dummy_X, y_train)):
        clients[f"client_{cid}"] = np.sort(client_idx)
    return clients


def partition_dirichlet_non_iid(
    y_train: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    min_samples_per_client: int = 50,
    min_per_class: int = 5,
    max_attempts: int = 5000,
) -> Dict[str, np.ndarray]:
    """Class-wise Dirichlet label-skew partitioning with deterministic minimum-count guardrails."""
    rng = np.random.default_rng(seed + 1000 * num_clients)
    idx_0 = np.where(y_train == 0)[0]
    idx_1 = np.where(y_train == 1)[0]

    for req_class_min in (min_per_class, 2, 1):
        for _ in range(max_attempts):
            p0 = rng.dirichlet(np.repeat(alpha, num_clients))
            p1 = rng.dirichlet(np.repeat(alpha, num_clients))

            perm0 = rng.permutation(idx_0)
            perm1 = rng.permutation(idx_1)

            cuts0 = (np.cumsum(p0)[:-1] * len(perm0)).astype(int)
            cuts1 = (np.cumsum(p1)[:-1] * len(perm1)).astype(int)

            splits0 = np.split(perm0, cuts0)
            splits1 = np.split(perm1, cuts1)

            valid = True
            for k in range(num_clients):
                c0 = len(splits0[k])
                c1 = len(splits1[k])
                if (c0 + c1) < min_samples_per_client or c0 < req_class_min or c1 < req_class_min:
                    valid = False
                    break
            if valid:
                return {
                    f"client_{k}": np.sort(np.concatenate([splits0[k], splits1[k]]))
                    for k in range(num_clients)
                }

    raise RuntimeError(
        f"Failed to generate valid Dirichlet(alpha={alpha}) partition for K={num_clients} "
        f"within {max_attempts} attempts."
    )


def partition_geographic(train_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Partition BNPL training data strictly by the 6 natural country groups."""
    if "location" not in train_df.columns:
        raise ValueError("Geographic partitioning requires 'location' column.")
    clients: Dict[str, np.ndarray] = {}
    for country in BNPL_COUNTRIES:
        idx = np.where(train_df["location"].values == country)[0]
        if len(idx) == 0:
            raise ValueError(f"Zero training records found for country={country}")
        clients[country] = np.sort(idx)
    return clients


def build_client_test_slices(
    y_test: np.ndarray,
    client_train_indices: Dict[str, np.ndarray],
    y_train: np.ndarray,
    seed: int,
    test_df: Optional[pd.DataFrame] = None,
    is_geographic: bool = False,
) -> Dict[str, np.ndarray]:
    """Construct disjoint post-training test slices matching each client's distribution.

    For Geographic BNPL, slices strictly by test_df['location'].
    For IID/Non-IID, allocates held-out test class-0 and class-1 records proportionally
    to each client's training class counts so per-client evaluation reflects local skew
    without touching training data or leaking test labels into training.
    """
    if is_geographic:
        if test_df is None or "location" not in test_df.columns:
            raise ValueError("Geographic test slicing requires test_df with 'location'.")
        return {
            c: np.sort(np.where(test_df["location"].values == c)[0])
            for c in client_train_indices.keys()
        }

    rng = np.random.default_rng(seed + 99999)
    client_names = list(client_train_indices.keys())
    c0_counts = np.array(
        [np.sum(y_train[client_train_indices[c]] == 0) for c in client_names],
        dtype=np.float64,
    )
    c1_counts = np.array(
        [np.sum(y_train[client_train_indices[c]] == 1) for c in client_names],
        dtype=np.float64,
    )

    t0_idx = rng.permutation(np.where(y_test == 0)[0])
    t1_idx = rng.permutation(np.where(y_test == 1)[0])

    def _allocate(indices: np.ndarray, weights: np.ndarray) -> List[np.ndarray]:
        probs = weights / weights.sum()
        raw = probs * len(indices)
        counts = np.floor(raw).astype(int)
        # Ensure at least 1 if possible when client had >=1 training sample of that class
        rem = len(indices) - counts.sum()
        if rem > 0:
            order = np.argsort(-(raw - counts))
            for i in order[:rem]:
                counts[i] += 1
        cuts = np.cumsum(counts)[:-1]
        return np.split(indices, cuts)

    s0 = _allocate(t0_idx, c0_counts)
    s1 = _allocate(t1_idx, c1_counts)
    return {
        cname: np.sort(np.concatenate([s0[i], s1[i]]))
        for i, cname in enumerate(client_names)
    }


def create_partition(
    dataset_name: str,
    regime: str,
    y_train: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    train_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    dirichlet_alpha: float = 0.3,
    min_samples_per_client: int = 50,
    min_per_class: int = 5,
) -> PartitionResult:
    """Dispatch partition regime and compute formal client heterogeneity statistics."""
    is_geo = False
    alpha: Optional[float] = None

    if regime.startswith("iid_k"):
        k = int(regime.split("iid_k")[1])
        ptype = "iid"
        client_train = partition_iid(y_train, num_clients=k, seed=seed)
    elif regime.startswith("non_iid_a"):
        # e.g. non_iid_a0.3_k5
        parts = regime.split("_k")
        k = int(parts[1])
        alpha = float(parts[0].split("non_iid_a")[1])
        ptype = "non_iid_dirichlet"
        client_train = partition_dirichlet_non_iid(
            y_train=y_train,
            num_clients=k,
            alpha=alpha,
            seed=seed,
            min_samples_per_client=min_samples_per_client,
            min_per_class=min_per_class,
        )
    elif regime == "geo_k6":
        if dataset_name != "bnpl" or train_df is None:
            raise ValueError("geo_k6 is only valid for BNPL with train_df.")
        k = 6
        ptype = "geographic"
        is_geo = True
        client_train = partition_geographic(train_df)
    else:
        raise ValueError(f"Unknown partition regime: {regime}")

    client_test = build_client_test_slices(
        y_test=y_test,
        client_train_indices=client_train,
        y_train=y_train,
        seed=seed,
        test_df=test_df,
        is_geographic=is_geo,
    )

    # Verify disjoint & complete coverage of training indices
    all_tr = np.concatenate(list(client_train.values()))
    assert len(all_tr) == len(y_train) and len(np.unique(all_tr)) == len(y_train)

    global_p1 = float(np.mean(y_train))
    global_dist = np.array([1.0 - global_p1, global_p1], dtype=np.float64)

    summary_rows: List[Dict[str, object]] = []
    jsds: List[float] = []
    tvs: List[float] = []
    rates: List[float] = []

    for cid, idx in client_train.items():
        yc = y_train[idx]
        n_k = int(len(yc))
        n_pos = int(np.sum(yc == 1))
        n_neg = n_k - n_pos
        rate = float(n_pos / n_k)
        c_dist = np.array([1.0 - rate, rate], dtype=np.float64)
        jsd, tv = _kl_tv_jsd(c_dist, global_dist)
        jsds.append(jsd)
        tvs.append(tv)
        rates.append(rate)
        summary_rows.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "regime": regime,
                "partition_type": ptype,
                "num_clients": k,
                "alpha": alpha if alpha is not None else np.nan,
                "client_id": cid,
                "train_samples": n_k,
                "train_share": float(n_k / len(y_train)),
                "train_neg": n_neg,
                "train_pos": n_pos,
                "train_default_rate": rate,
                "test_samples": int(len(client_test[cid])),
                "jsd_from_global": jsd,
                "tv_from_global": tv,
            }
        )

    return PartitionResult(
        dataset_name=dataset_name,
        seed=seed,
        regime=regime,
        partition_type=ptype,
        num_clients=k,
        alpha=alpha,
        client_train_indices=client_train,
        client_test_indices=client_test,
        client_summary_rows=summary_rows,
        mean_jsd=float(np.mean(jsds)),
        mean_tv=float(np.mean(tvs)),
        min_default_rate=float(np.min(rates)),
        max_default_rate=float(np.max(rates)),
        std_default_rate=float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0,
    )
