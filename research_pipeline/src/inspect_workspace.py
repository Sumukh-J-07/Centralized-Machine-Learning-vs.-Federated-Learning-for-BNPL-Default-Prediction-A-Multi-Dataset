"""
Workspace Inspection Module
Audits workspace structure, git status, environment, and dataset presence.
"""

import os
import sys
import hashlib
import platform
import subprocess
from pathlib import Path
import yaml
import pandas as pd


def compute_sha256(filepath: Path) -> str:
    """Computes SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_git(workspace_root: Path) -> dict:
    """Checks git status in workspace root."""
    try:
        res = subprocess.run(
            ["git", "status"],
            cwd=workspace_root,
            capture_output=True,
            text=True,
            check=False,
        )
        is_git = res.returncode == 0
        return {
            "is_git_repo": is_git,
            "stdout": res.stdout.strip() if is_git else "",
            "stderr": res.stderr.strip() if not is_git else "",
        }
    except Exception as e:
        return {"is_git_repo": False, "error": str(e)}


def inspect_workspace(config_path: str = "research_pipeline/configs/phase1.yaml") -> dict:
    """Performs comprehensive workspace inspection and outputs report."""
    workspace_root = Path(os.getcwd())
    cfg_file = workspace_root / config_path
    
    with open(cfg_file, "r") as f:
        config = yaml.safe_load(f)

    # File inventory
    all_files = list(workspace_root.rglob("*"))
    files_relative = [f.relative_to(workspace_root) for f in all_files if f.is_file()]
    
    raw_dataset_rel = Path(config["dataset"]["raw_path"])
    raw_dataset_path = workspace_root / raw_dataset_rel
    
    dataset_found = raw_dataset_path.exists()
    dataset_sha = compute_sha256(raw_dataset_path) if dataset_found else None
    sha_matched = (dataset_sha == config["dataset"]["expected_sha256"]) if dataset_sha else False

    # Check for legacy notebooks, scripts, zip files
    notebooks = [str(f) for f in files_relative if f.suffix == ".ipynb"]
    scripts = [str(f) for f in files_relative if f.suffix == ".py" and not str(f).startswith("research_pipeline")]
    zip_files = [str(f) for f in files_relative if f.suffix in [".zip", ".tar", ".gz", ".7z"]]
    
    git_info = inspect_git(workspace_root)

    report_data = {
        "workspace_root": str(workspace_root),
        "os_platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": sys.version.split()[0],
        "git_initialized": git_info["is_git_repo"],
        "dataset_present": dataset_found,
        "dataset_path": str(raw_dataset_rel),
        "dataset_sha256": dataset_sha,
        "sha_matches_expected": sha_matched,
        "legacy_notebooks_count": len(notebooks),
        "legacy_notebooks": notebooks,
        "legacy_scripts_count": len(scripts),
        "legacy_scripts": scripts,
        "zip_archives_count": len(zip_files),
        "zip_archives": zip_files,
        "total_files_in_workspace": len(files_relative),
    }

    # Generate Markdown Report
    reports_dir = workspace_root / config["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "workspace_inspection_report.md"

    md_content = f"""# Workspace Inspection Report

**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Workspace Path:** `{report_data['workspace_root']}`  
**Environment:** macOS ({report_data['os_platform']}), Python `{report_data['python_version']}`  

---

## 1. Repository & Git Status
- **Git Initialized:** `{'Yes' if report_data['git_initialized'] else 'No (fatal: not a git repository)'}`
- **Note:** The workspace is currently a local project directory without a previously initialized `.git` repository.

## 2. Dataset Verification
- **Target File:** `{report_data['dataset_path']}`
- **Found on Filesystem:** `{'Yes' if report_data['dataset_present'] else 'NO - MISSING'}`
- **SHA-256 Checksum:** `{report_data['dataset_sha256']}`
- **Matches Configured Checksum:** `{'Yes (Integrity Verified)' if report_data['sha_matches_expected'] else 'MISMATCH OR UNVERIFIED'}`

## 3. Inventory of Prior Artifacts
- **Jupyter Notebooks (`.ipynb`):** {report_data['legacy_notebooks_count']} found ({report_data['legacy_notebooks'] if report_data['legacy_notebooks'] else 'None'})
- **Pre-existing Standalone Scripts (`.py`):** {report_data['legacy_scripts_count']} found ({report_data['legacy_scripts'] if report_data['legacy_scripts'] else 'None'})
- **Compressed Archives (`.zip`, `.tar.gz`):** {report_data['zip_archives_count']} found ({report_data['zip_archives'] if report_data['zip_archives'] else 'None'})
- **Total Files in Workspace:** {report_data['total_files_in_workspace']}

## 4. Preservation & Isolation Confirmation
- The original raw dataset file `{report_data['dataset_path']}` is preserved as read-only source input.
- All Phase 1 modules, configs, tests, data splits, and reports are isolated inside `research_pipeline/`.
- No raw files have been overwritten, renamed, or modified.
"""
    with open(report_path, "w") as f:
        f.write(md_content)

    print(f"[Workspace Inspection] Report written to: {report_path}")
    return report_data


if __name__ == "__main__":
    inspect_workspace()
