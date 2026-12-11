"""Stage 9: Parallel experiment matrix orchestrator and registry management."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch

from .centralized_models import run_centralized_model
from .client_partitioning import create_partition
from .config import (
    LOGS_DIR,
    RESULTS_DIR,
    ExperimentConfig,
    ensure_directories,
    save_experiment_config,
)
from .federated_models import run_federated_experiment
from .preprocessing import prepare_dataset_for_seed

CENTRALIZED_MODELS = [
    "centralized_lr_sklearn",
    "centralized_lr_pytorch",
    "centralized_rf",
    "centralized_xgb",
    "centralized_mlp",
]

FEDERATED_FAMILIES = ["lr", "mlp"]

BNPL_REGIMES = [
    "iid_k3",
    "iid_k5",
    "iid_k10",
    "non_iid_a0.3_k3",
    "non_iid_a0.3_k5",
    "non_iid_a0.3_k10",
    "geo_k6",
]

UCI_REGIMES = [
    "iid_k3",
    "iid_k5",
    "iid_k10",
    "non_iid_a0.3_k3",
    "non_iid_a0.3_k5",
    "non_iid_a0.3_k10",
]


def build_experiment_registry(seeds: List[int]) -> pd.DataFrame:
    """Create complete traceable registry of all pre-registered runs."""
    rows: List[Dict[str, Any]] = []
    for dataset, regimes in [("bnpl", BNPL_REGIMES), ("uci", UCI_REGIMES)]:
        for seed in seeds:
            for m in CENTRALIZED_MODELS:
                rows.append(
                    {
                        "run_id": f"{dataset}__{m}__centralized__k1__seed{seed}",
                        "dataset": dataset,
                        "seed": seed,
                        "paradigm": "centralized",
                        "model_name": m,
                        "regime": "centralized",
                    }
                )
            for regime in regimes:
                k = int(regime.split("k")[-1])
                for fam in FEDERATED_FAMILIES:
                    m = f"fedavg_{fam}"
                    rows.append(
                        {
                            "run_id": f"{dataset}__{m}__{regime}__k{k}__seed{seed}",
                            "dataset": dataset,
                            "seed": seed,
                            "paradigm": "federated",
                            "model_name": m,
                            "regime": regime,
                        }
                    )
    return pd.DataFrame(rows)


def _execute_seed_bundle(
    dataset: str,
    seed: int,
    cfg: ExperimentConfig,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Execute all centralized and federated runs for a single (dataset, seed) pair."""
    torch.set_num_threads(1)
    prepared = prepare_dataset_for_seed(
        dataset_name=dataset,
        seed=seed,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
    )

    results: List[Dict[str, Any]] = []
    rounds: List[Dict[str, Any]] = []
    client_metrics: List[Dict[str, Any]] = []
    comms: List[Dict[str, Any]] = []
    part_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    # 1. Centralized models
    for model_name in CENTRALIZED_MODELS:
        try:
            rec, _ = run_centralized_model(
                prepared=prepared,
                model_name=model_name,
                cfg=cfg,
                save_artifacts=save_artifacts,
            )
            results.append(rec)
        except Exception as exc:
            failures.append(
                {
                    "run_id": f"{dataset}__{model_name}__centralized__k1__seed{seed}",
                    "error": repr(exc),
                }
            )

    # 2. Federated regimes
    regimes = BNPL_REGIMES if dataset == "bnpl" else UCI_REGIMES
    for regime in regimes:
        part = create_partition(
            dataset_name=dataset,
            regime=regime,
            y_train=prepared.y_train,
            y_test=prepared.y_test,
            seed=seed,
            train_df=prepared.train_df,
            test_df=prepared.test_df,
            dirichlet_alpha=cfg.dirichlet_alpha,
            min_samples_per_client=cfg.min_samples_per_client,
            min_per_class=cfg.min_per_class,
        )
        part_rows.extend(part.client_summary_rows)

        for fam in FEDERATED_FAMILIES:
            k = part.num_clients
            run_id = f"{dataset}__fedavg_{fam}__{regime}__k{k}__seed{seed}"
            try:
                out = run_federated_experiment(
                    prepared=prepared,
                    partition=part,
                    model_family=fam,
                    cfg=cfg,
                    save_artifacts=save_artifacts,
                )
                results.append(out["result"])
                rounds.extend(out["rounds"])
                client_metrics.extend(out["client_metrics"])
                comms.append(out["communication"])
            except Exception as exc:
                failures.append({"run_id": run_id, "error": repr(exc)})

    return {
        "dataset": dataset,
        "seed": seed,
        "results": results,
        "rounds": rounds,
        "client_metrics": client_metrics,
        "comms": comms,
        "part_rows": part_rows,
        "failures": failures,
    }


def run_experiments(
    cfg: ExperimentConfig | None = None,
    seeds_override: List[int] | None = None,
    max_workers: int = 4,
    save_artifacts: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Run full or smoke-test experiment matrix and persist all required CSV outputs."""
    ensure_directories()
    cfg = cfg or ExperimentConfig()
    save_experiment_config(cfg)

    seeds = list(seeds_override) if seeds_override is not None else list(cfg.seeds)
    pd.DataFrame({"seed_index": list(range(len(seeds))), "seed": seeds}).to_csv(
        RESULTS_DIR / "random_seeds.csv", index=False
    )

    registry_df = build_experiment_registry(seeds)

    logging.basicConfig(
        filename=str(LOGS_DIR / "experiment_run.log"),
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        force=True,
    )
    logging.info("Starting experiment matrix: %d planned runs across %d seeds.", len(registry_df), len(seeds))

    tasks = [(dataset, seed) for dataset in ["bnpl", "uci"] for seed in seeds]
    all_results: List[Dict[str, Any]] = []
    all_rounds: List[Dict[str, Any]] = []
    all_client_metrics: List[Dict[str, Any]] = []
    all_comms: List[Dict[str, Any]] = []
    all_parts: List[Dict[str, Any]] = []
    failure_map: Dict[str, str] = {}

    if max_workers <= 1 or len(tasks) == 1:
        for dataset, seed in tasks:
            bundle = _execute_seed_bundle(dataset, seed, cfg, save_artifacts=save_artifacts)
            all_results.extend(bundle["results"])
            all_rounds.extend(bundle["rounds"])
            all_client_metrics.extend(bundle["client_metrics"])
            all_comms.extend(bundle["comms"])
            all_parts.extend(bundle["part_rows"])
            for f in bundle["failures"]:
                failure_map[f["run_id"]] = f["error"]
            print(f"[DONE] dataset={dataset} seed={seed} runs={len(bundle['results'])} failures={len(bundle['failures'])}")
            logging.info("Completed dataset=%s seed=%d runs=%d failures=%d", dataset, seed, len(bundle["results"]), len(bundle["failures"]))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_execute_seed_bundle, dataset, seed, cfg, save_artifacts): (dataset, seed)
                for dataset, seed in tasks
            }
            for fut in as_completed(futures):
                dataset, seed = futures[fut]
                bundle = fut.result()
                all_results.extend(bundle["results"])
                all_rounds.extend(bundle["rounds"])
                all_client_metrics.extend(bundle["client_metrics"])
                all_comms.extend(bundle["comms"])
                all_parts.extend(bundle["part_rows"])
                for f in bundle["failures"]:
                    failure_map[f["run_id"]] = f["error"]
                print(f"[DONE] dataset={dataset} seed={seed} runs={len(bundle['results'])} failures={len(bundle['failures'])}")
                logging.info("Completed dataset=%s seed=%d runs=%d failures=%d", dataset, seed, len(bundle["results"]), len(bundle["failures"]))

    all_df = pd.DataFrame(all_results).sort_values(
        ["dataset", "paradigm", "model_name", "regime", "seed"]
    ).reset_index(drop=True)
    cent_df = all_df[all_df["paradigm"] == "centralized"].reset_index(drop=True)
    fed_df = all_df[all_df["paradigm"] == "federated"].reset_index(drop=True)
    rounds_df = pd.DataFrame(all_rounds).sort_values(
        ["dataset", "model_name", "regime", "seed", "round"]
    ).reset_index(drop=True)
    client_df = pd.DataFrame(all_client_metrics).sort_values(
        ["dataset", "model_name", "regime", "seed", "eval_scope", "client_id"]
    ).reset_index(drop=True)
    comm_df = pd.DataFrame(all_comms).sort_values(
        ["dataset", "model_name", "regime", "seed"]
    ).reset_index(drop=True)
    parts_df = pd.DataFrame(all_parts).sort_values(
        ["dataset", "regime", "seed", "client_id"]
    ).reset_index(drop=True)

    completed_ids = set(all_df["run_id"].tolist())
    registry_df["status"] = [
        "FAILED" if rid in failure_map else ("COMPLETED" if rid in completed_ids else "MISSING")
        for rid in registry_df["run_id"]
    ]
    registry_df["error_message"] = [failure_map.get(rid, "") for rid in registry_df["run_id"]]

    all_df.to_csv(RESULTS_DIR / "all_experiment_results.csv", index=False)
    cent_df.to_csv(RESULTS_DIR / "centralized_results.csv", index=False)
    fed_df.to_csv(RESULTS_DIR / "federated_results.csv", index=False)
    rounds_df.to_csv(RESULTS_DIR / "round_history.csv", index=False)
    client_df.to_csv(RESULTS_DIR / "client_metrics.csv", index=False)
    comm_df.to_csv(RESULTS_DIR / "communication_metrics.csv", index=False)
    parts_df.to_csv(RESULTS_DIR / "client_partitions_summary.csv", index=False)
    registry_df.to_csv(RESULTS_DIR / "experiment_registry.csv", index=False)

    return {
        "all": all_df,
        "centralized": cent_df,
        "federated": fed_df,
        "rounds": rounds_df,
        "client_metrics": client_df,
        "communication": comm_df,
        "partitions": parts_df,
        "registry": registry_df,
    }
