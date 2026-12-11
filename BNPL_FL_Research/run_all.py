"""Master reproducible pipeline entry point for BNPL vs. UCI FL comparative study."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow running both `python run_all.py` from BNPL_FL_Research/ and `python BNPL_FL_Research/run_all.py`
REPO_ROOT = Path(__file__).resolve().parent
PARENT_ROOT = REPO_ROOT.parent
if str(PARENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PARENT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".cache" / "matplotlib"))

from BNPL_FL_Research.src.config import ExperimentConfig, ensure_directories
from BNPL_FL_Research.src.data_acquisition import run_acquisition
from BNPL_FL_Research.src.data_audit import run_data_audit
from BNPL_FL_Research.src.experiment_runner import run_experiments
from BNPL_FL_Research.src.interpretability import run_interpretability
from BNPL_FL_Research.src.statistics import run_statistical_analysis
from BNPL_FL_Research.src.tables import generate_all_tables
from BNPL_FL_Research.src.visualization import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run BNPL vs. UCI Centralized & Federated Learning research pipeline."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run 1-seed (seed=42) end-to-end validation smoke test without overwriting full 10-seed results.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel seed worker processes (default: 4).",
    )
    parser.add_argument(
        "--skip-acquisition",
        action="store_true",
        help="Skip dataset download if raw files are already verified locally.",
    )
    args = parser.parse_args()

    ensure_directories()
    cfg = ExperimentConfig()

    print("=== STEP 1: Data Acquisition & Checksum Verification ===")
    if not args.skip_acquisition:
        acq = run_acquisition()
        print(f"BNPL: {acq['bnpl']['rows']}x{acq['bnpl']['columns']} | UCI: {acq['uci']['rows']}x{acq['uci']['columns']}")

    print("=== STEP 2: Data Quality & Feature Leakage Audit ===")
    run_data_audit()

    if args.smoke_test:
        print("=== STEP 3: Smoke Test (Seed 42 Only) ===")
        out = run_experiments(cfg=cfg, seeds_override=[42], max_workers=1, save_artifacts=True)
        print("Smoke test runs completed:", len(out["all"]))
        print("Registry statuses:\n", out["registry"]["status"].value_counts().to_dict())
        return

    print("=== STEP 3: Full 10-Seed Experiment Matrix (360 Runs) ===")
    out = run_experiments(cfg=cfg, max_workers=args.workers, save_artifacts=True)
    print("Completed runs:", len(out["all"]))
    print("Registry statuses:\n", out["registry"]["status"].value_counts().to_dict())

    print("=== STEP 4: Paired Statistical Analysis (Wilcoxon + Holm + Friedman) ===")
    run_statistical_analysis(out["all"], cfg=cfg)

    print("=== STEP 5: Model Interpretability (SHAP + Permutation + FL Weight Alignment) ===")
    run_interpretability(seed=cfg.seeds[0], cfg=cfg)

    print("=== STEP 6: Publication Figures & LaTeX Tables ===")
    figs = generate_all_figures(cfg=cfg)
    tabs = generate_all_tables()
    print(f"Generated {len(figs)} PNG/PDF figure pairs and {len(tabs)} LaTeX tables.")


if __name__ == "__main__":
    main()
