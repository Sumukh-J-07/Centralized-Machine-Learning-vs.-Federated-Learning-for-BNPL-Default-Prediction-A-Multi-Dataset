"""Stage 2: Dataset acquisition, checksum verification, and provenance preservation."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from .config import (
    BNPL_COUNTRIES,
    BNPL_EXPECTED_SHA256,
    BNPL_RAW_PATH,
    ORIGINAL_BNPL_SOURCE,
    UCI_CANONICAL_PATH,
    UCI_METADATA_PATH,
    UCI_RAW_PATH,
    UCI_RAW_TO_CANONICAL,
    ensure_directories,
)

UCI_ARCHIVE_URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default+of+credit+card+clients.zip"
)


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def acquire_bnpl_dataset() -> Dict[str, Any]:
    """Copy the original BNPL Excel file verbatim to data/raw/ and verify integrity."""
    ensure_directories()
    if not ORIGINAL_BNPL_SOURCE.exists():
        raise FileNotFoundError(
            f"Original BNPL workbook not found at {ORIGINAL_BNPL_SOURCE}"
        )

    if not BNPL_RAW_PATH.exists():
        shutil.copy2(ORIGINAL_BNPL_SOURCE, BNPL_RAW_PATH)

    src_sha = compute_sha256(ORIGINAL_BNPL_SOURCE)
    raw_sha = compute_sha256(BNPL_RAW_PATH)
    if src_sha != raw_sha:
        raise RuntimeError(
            f"Checksum mismatch after copy: source={src_sha}, raw={raw_sha}"
        )
    if raw_sha != BNPL_EXPECTED_SHA256:
        raise RuntimeError(
            f"BNPL SHA-256 mismatch: expected={BNPL_EXPECTED_SHA256}, actual={raw_sha}"
        )

    df = pd.read_excel(BNPL_RAW_PATH)
    assert df.shape == (10345, 17), f"Unexpected BNPL shape: {df.shape}"
    assert df["user_id"].nunique() == 10345, "Expected 10,345 unique user_ids"
    assert int(df.isna().sum().sum()) == 0, "Unexpected missing values in BNPL"
    assert int(df.duplicated().sum()) == 0, "Unexpected duplicate rows in BNPL"
    assert sorted(df["location"].unique().tolist()) == sorted(BNPL_COUNTRIES)

    target_counts = df["default_flag"].value_counts().to_dict()
    assert target_counts == {0: 6305, 1: 4040}, f"Unexpected target counts: {target_counts}"

    return {
        "dataset": "bnpl",
        "path": str(BNPL_RAW_PATH),
        "sha256": raw_sha,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "target_counts": {int(k): int(v) for k, v in target_counts.items()},
        "countries": sorted(df["location"].unique().tolist()),
    }


def _fetch_uci_via_ucimlrepo() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch UCI dataset 350 via the official ucimlrepo Python package."""
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=350)
    X = ds.data.features.copy()
    y = ds.data.targets.copy()
    raw_df = pd.concat([X, y], axis=1)

    variables_records = (
        ds.variables.to_dict(orient="records")
        if hasattr(ds.variables, "to_dict")
        else []
    )
    metadata = {
        "acquisition_method": "ucimlrepo.fetch_ucirepo(id=350)",
        "metadata": dict(ds.metadata) if hasattr(ds, "metadata") else {},
        "variables": variables_records,
    }
    return raw_df, metadata


def _fetch_uci_via_official_archive() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fallback strictly to the official UCI Machine Learning Repository zip archive."""
    req = urllib.request.Request(
        UCI_ARCHIVE_URL, headers={"User-Agent": "BNPL-FL-Honours-Research/1.0"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        zip_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        xls_names = [n for n in zf.namelist() if n.lower().endswith((".xls", ".xlsx"))]
        if not xls_names:
            raise RuntimeError(f"No Excel file inside UCI archive: {zf.namelist()}")
        with zf.open(xls_names[0]) as xf:
            df = pd.read_excel(io.BytesIO(xf.read()), header=1)

    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    if "default payment next month" in df.columns:
        df = df.rename(
            columns={"default payment next month": "default_payment_next_month"}
        )

    metadata = {
        "acquisition_method": f"official_uci_zip:{UCI_ARCHIVE_URL}",
        "metadata": {
            "uci_id": 350,
            "name": "Default of Credit Card Clients",
            "creator": "I-Cheng Yeh",
            "year": 2009,
            "doi": "10.24432/C55S3H",
            "license": "CC BY 4.0",
        },
        "variables": [{"name": col} for col in df.columns],
    }
    return df, metadata


def acquire_uci_dataset(force_refresh: bool = False) -> Dict[str, Any]:
    """Acquire UCI Default of Credit Card Clients (ID 350) and verify provenance."""
    ensure_directories()
    if (
        not force_refresh
        and UCI_RAW_PATH.exists()
        and UCI_CANONICAL_PATH.exists()
        and UCI_METADATA_PATH.exists()
    ):
        canonical_df = pd.read_csv(UCI_CANONICAL_PATH)
        return {
            "dataset": "uci",
            "path": str(UCI_CANONICAL_PATH),
            "sha256": compute_sha256(UCI_CANONICAL_PATH),
            "rows": int(canonical_df.shape[0]),
            "columns": int(canonical_df.shape[1]),
            "target_counts": {
                int(k): int(v)
                for k, v in canonical_df["default_payment_next_month"]
                .value_counts()
                .to_dict()
                .items()
            },
            "cached": True,
        }

    try:
        raw_df, metadata = _fetch_uci_via_ucimlrepo()
    except Exception as exc_repo:
        try:
            raw_df, metadata = _fetch_uci_via_official_archive()
            metadata["ucimlrepo_error"] = repr(exc_repo)
        except Exception as exc_zip:
            raise RuntimeError(
                f"Official UCI Dataset 350 download failed via both ucimlrepo ({exc_repo!r}) "
                f"and official archive ({exc_zip!r})."
            ) from exc_zip

    raw_df.to_csv(UCI_RAW_PATH, index=False)

    # Map X1..X23, Y to canonical column names if present
    rename_map = {k: v for k, v in UCI_RAW_TO_CANONICAL.items() if k in raw_df.columns}
    canonical_df = raw_df.rename(columns=rename_map)

    expected_cols = list(UCI_RAW_TO_CANONICAL.values())
    missing_cols = [c for c in expected_cols if c not in canonical_df.columns]
    if missing_cols:
        raise RuntimeError(f"Missing expected UCI canonical columns: {missing_cols}")

    canonical_df = canonical_df[expected_cols].copy()
    assert canonical_df.shape == (30000, 24), f"Unexpected UCI shape: {canonical_df.shape}"
    assert int(canonical_df.isna().sum().sum()) == 0, "Unexpected nulls in UCI dataset"
    canonical_df.to_csv(UCI_CANONICAL_PATH, index=False)

    UCI_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )

    target_counts = canonical_df["default_payment_next_month"].value_counts().to_dict()
    return {
        "dataset": "uci",
        "path": str(UCI_CANONICAL_PATH),
        "sha256": compute_sha256(UCI_CANONICAL_PATH),
        "rows": int(canonical_df.shape[0]),
        "columns": int(canonical_df.shape[1]),
        "target_counts": {int(k): int(v) for k, v in target_counts.items()},
        "acquisition_method": metadata.get("acquisition_method"),
        "cached": False,
    }


def run_acquisition() -> Dict[str, Any]:
    """Acquire and verify both primary and secondary datasets."""
    bnpl_info = acquire_bnpl_dataset()
    uci_info = acquire_uci_dataset()
    return {"bnpl": bnpl_info, "uci": uci_info}


if __name__ == "__main__":
    summary = run_acquisition()
    print(json.dumps(summary, indent=2))
