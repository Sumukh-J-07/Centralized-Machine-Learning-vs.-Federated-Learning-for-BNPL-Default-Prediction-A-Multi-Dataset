"""End-to-end artifact verification tests for reproducibility, numerical completeness, and manuscript integrity."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from BNPL_FL_Research.src.config import (
    CONFIG_DIR,
    FIGURES_DIR,
    MANUSCRIPT_DIR,
    METADATA_DIR,
    REPORTS_DIR,
    RESULTS_DIR,
    TABLES_DIR,
)


def test_required_result_files_and_360_runs():
    required_files = [
        RESULTS_DIR / "all_experiment_results.csv",
        RESULTS_DIR / "centralized_results.csv",
        RESULTS_DIR / "federated_results.csv",
        RESULTS_DIR / "client_metrics.csv",
        RESULTS_DIR / "communication_metrics.csv",
        RESULTS_DIR / "statistical_tests.csv",
        RESULTS_DIR / "friedman_tests.csv",
        RESULTS_DIR / "aggregated_summary.csv",
        RESULTS_DIR / "random_seeds.csv",
        RESULTS_DIR / "experiment_registry.csv",
        CONFIG_DIR / "experiment_config.json",
    ]
    for path in required_files:
        assert path.exists(), f"Missing required output: {path}"

    reg = pd.read_csv(RESULTS_DIR / "experiment_registry.csv")
    assert len(reg) == 360
    assert (reg["status"] == "COMPLETED").all()

    all_df = pd.read_csv(RESULTS_DIR / "all_experiment_results.csv")
    assert len(all_df) == 360
    for col in ["roc_auc", "pr_auc", "brier_score", "accuracy", "precision", "recall", "f1", "balanced_accuracy", "specificity"]:
        assert int(all_df[col].isna().sum()) == 0, f"Unexpected NaNs in {col}"

    cent_df = pd.read_csv(RESULTS_DIR / "centralized_results.csv")
    fed_df = pd.read_csv(RESULTS_DIR / "federated_results.csv")
    assert len(cent_df) == 100
    assert len(fed_df) == 260


def test_required_reports_figures_tables_and_manuscript():
    for rep in [
        "data_audit.md",
        "feature_leakage_audit.md",
        "dataset_provenance.md",
        "data_dictionary.md",
        "experimental_protocol.md",
        "statistical_analysis.md",
        "independent_review.md",
        "POST_EXPERIMENT_RESEARCH_AUDIT.md",
        "supplementary_experiments.md",
        "factor_isolation_analysis.md",
        "checkpointing_sensitivity.md",
        "PROJECT_COMPLETION_REPORT.md",
    ]:
        assert (REPORTS_DIR / rep).exists(), f"Missing report: {rep}"

    st_df = pd.read_csv(RESULTS_DIR / "statistical_tests.csv")
    assert "median_diff" in st_df.columns
    assert "p_adjusted_holm_group" in st_df.columns

    assert (METADATA_DIR / "feature_dictionary.csv").exists()
    assert (METADATA_DIR / "dataset_statistics.csv").exists()
    cfg = json.loads((CONFIG_DIR / "experiment_config.json").read_text(encoding="utf-8"))
    assert len(cfg["experiment_config"]["seeds"]) == 10

    pngs = list(FIGURES_DIR.glob("*.png"))
    pdfs = list(FIGURES_DIR.glob("*.pdf"))
    assert len(pngs) == 20
    assert len(pdfs) == 20

    tex_tables = list(TABLES_DIR.glob("*.tex"))
    csv_tables = list(TABLES_DIR.glob("*.csv"))
    assert len(tex_tables) == 15
    assert len(csv_tables) == 15

    pdf_path = MANUSCRIPT_DIR / "main.pdf"
    assert pdf_path.exists() and pdf_path.stat().st_size > 100_000
    log_txt = (MANUSCRIPT_DIR / "main.log").read_text(encoding="utf-8", errors="ignore")
    assert not any(line.startswith("! ") for line in log_txt.splitlines()), "LaTeX error ('! ') found in main.log"
    assert "invalid in math mode" not in log_txt
    assert "Label(s) may have changed" not in log_txt
    assert "Undefined control sequence" not in log_txt
    assert "There were undefined citations" not in log_txt
    assert "There were undefined references" not in log_txt

    blg_txt = (MANUSCRIPT_DIR / "main.blg").read_text(encoding="utf-8", errors="ignore")
    assert "warning$ -- 0" in blg_txt, "Expected zero BibTeX warnings in main.blg"

    aux_txt = (MANUSCRIPT_DIR / "main.aux").read_text(encoding="utf-8", errors="ignore")
    bib_txt = (MANUSCRIPT_DIR / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_txt))
    cited_keys = set(re.findall(r"\\bibcite\{([^}]+)\}", aux_txt))
    assert len(bib_keys) == 32
    assert bib_keys == cited_keys, f"Mismatch between bib keys and main.aux: {bib_keys ^ cited_keys}"

    tex_sources = (MANUSCRIPT_DIR / "main.tex").read_text(encoding="utf-8") + "\n" + "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((MANUSCRIPT_DIR / "sections").glob("*.tex"))
    )
    tabs_used = set(re.findall(r"tables/(tab\d+_[a-zA-Z0-9_]+)", tex_sources))
    tabs_disk = {p.stem for p in tex_tables}
    assert tabs_used == tabs_disk, f"Table inclusion mismatch: {tabs_disk ^ tabs_used}"

    figs_used = set(re.findall(r"figures/(fig[a-zA-Z0-9_]+\.pdf)", tex_sources))
    figs_disk = {p.name for p in pdfs}
    assert figs_used == figs_disk, f"Figure inclusion mismatch: {figs_disk ^ figs_used}"
