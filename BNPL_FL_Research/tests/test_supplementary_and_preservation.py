"""Verification tests for original 360-run preservation and exploratory Tier 1 / Tier 2 supplementary artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from BNPL_FL_Research.src.config import PROJECT_ROOT, RESULTS_DIR

SUPPLEMENTARY_DIR = PROJECT_ROOT / "experiments" / "supplementary"
BACKUP_ROOT = PROJECT_ROOT.parent / "BNPL_FL_Research_v1_original_backup"

# Only presentation tables regenerated for TeX caption escaping and rebuilt main.pdf differ from v1 backup.
ALLOWED_PRESENTATION_UPDATES = {
    "tables/tab04_bnpl_centralized_results.tex",
    "tables/tab05_bnpl_federated_results.tex",
    "tables/tab06_uci_centralized_results.tex",
    "tables/tab07_uci_federated_results.tex",
    "tables/tab09_communication_overhead.tex",
    "manuscript/main.pdf",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_original_360_sha256_preservation():
    manifest_path = RESULTS_DIR / "original_360_sha256_manifest.json"
    assert manifest_path.exists(), f"Missing SHA-256 manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest) == 45

    assert BACKUP_ROOT.exists(), f"Missing original project backup directory: {BACKUP_ROOT}"
    for rel_path, meta in manifest.items():
        backup_file = BACKUP_ROOT / rel_path
        assert backup_file.exists(), f"Missing file in backup: {backup_file}"
        assert _sha256(backup_file) == meta["sha256"], f"Backup SHA-256 mismatch: {rel_path}"

        if rel_path not in ALLOWED_PRESENTATION_UPDATES:
            active_file = PROJECT_ROOT / rel_path
            assert active_file.exists(), f"Missing preserved original file: {active_file}"
            assert _sha256(active_file) == meta["sha256"], f"Original file modified unexpectedly: {rel_path}"


def test_tier1_factor_isolation_invariants():
    reg = pd.read_csv(SUPPLEMENTARY_DIR / "tier1_registry.csv")
    res = pd.read_csv(SUPPLEMENTARY_DIR / "tier1_factor_isolation_results.csv")
    part = pd.read_csv(SUPPLEMENTARY_DIR / "tier1_partitions_summary.csv")
    stats = pd.read_csv(SUPPLEMENTARY_DIR / "tier1_statistical_tests.csv")
    orig_part = pd.read_csv(RESULTS_DIR / "client_partitions_summary.csv")

    assert len(reg) == 80
    assert (reg["status"] == "COMPLETED").all()
    assert len(res) == 80
    assert len(part) == 200
    assert len(stats) == 144

    for col in ["roc_auc", "pr_auc", "brier_score", "ece", "recall", "precision", "f1"]:
        assert int(res[col].isna().sum()) == 0, f"Unexpected NaNs in Tier 1 {col}"

    # Verify label_skew_only_k5 enforces equal client sample sizes and non-trivial label skew.
    lbl = part[part["regime"] == "label_skew_only_k5"]
    assert len(lbl) == 100
    for (ds, seed), grp in lbl.groupby(["dataset", "seed"]):
        assert int(grp["train_samples"].max() - grp["train_samples"].min()) <= 1, (
            f"Label-skew client size imbalance detected for {ds} seed={seed}"
        )
    for ds in ["bnpl", "uci"]:
        assert float(lbl[lbl["dataset"] == ds]["jsd_from_global"].mean()) > 0.08

    # Verify quantity_skew_only_k5 eliminates label skew, matches non_iid_a0.3_k5 size vectors, and has 0/40 R1 collapses.
    qty = part[part["regime"] == "quantity_skew_only_k5"]
    assert len(qty) == 100
    assert float(qty["jsd_from_global"].max()) < 1e-4

    orig_joint = orig_part[orig_part["regime"] == "non_iid_a0.3_k5"]
    for (ds, seed), grp in qty.groupby(["dataset", "seed"]):
        ref = orig_joint[(orig_joint["dataset"] == ds) & (orig_joint["seed"] == seed)]
        assert sorted(grp["train_samples"].tolist()) == sorted(ref["train_samples"].tolist()), (
            f"Quantity-skew size vector mismatch for {ds} seed={seed}"
        )

    qty_res = res[res["regime"] == "quantity_skew_only_k5"]
    assert len(qty_res) == 40
    assert (qty_res["best_epoch_or_round"] > 1).all(), "Expected 0 Round-1 collapses under quantity_skew_only_k5"


def test_tier2_checkpointing_and_platt_invariants():
    reg = pd.read_csv(SUPPLEMENTARY_DIR / "tier2_registry.csv")
    res = pd.read_csv(SUPPLEMENTARY_DIR / "tier2_checkpointing_results.csv")
    long_df = pd.read_csv(SUPPLEMENTARY_DIR / "tier2_checkpointing_long.csv")
    stats = pd.read_csv(SUPPLEMENTARY_DIR / "tier2_statistical_tests.csv")
    nb = pd.read_csv(SUPPLEMENTARY_DIR / "nadeau_bengio_primary.csv")

    assert len(reg) == 40
    assert (reg["status"] == "COMPLETED").all()
    assert len(res) == 40
    assert len(long_df) == 80
    assert len(stats) == 60
    assert len(nb) == 18

    assert (res["best_round"] > 1).all(), "Expected 0 Round-1 collapses under val_roc_auc checkpointing"
    assert (res["platt_coef_a"] > 0.0).all(), "Expected positive validation Platt slopes"
    assert float((res["roc_auc_uncal"] - res["roc_auc_platt"]).abs().max()) < 1e-4
