"""
Automated Unit Tests for Leakage Rules
Verifies exclusion of targets, IDs, and contaminated/post-origination features.
"""

import pytest
import yaml
from pathlib import Path
from research_pipeline.src.leakage_audit import audit_feature_leakage


def test_target_excluded_from_strict_allowlist():
    """Verify that default_flag is strictly excluded from feature allowlist."""
    cfg_path = Path("research_pipeline/configs/phase1.yaml")
    with open(cfg_path, "r") as f:
        config = yaml.safe_load(f)
    
    strict_features = config["feature_policy"]["strict_allowlist"]
    assert "default_flag" not in strict_features
    assert "user_id" not in strict_features
    assert "transaction_date" not in strict_features


def test_leakage_prone_columns_excluded_by_default():
    """Verify that post-origination and contaminated features are not in strict allowlist."""
    cfg_path = Path("research_pipeline/configs/phase1.yaml")
    with open(cfg_path, "r") as f:
        config = yaml.safe_load(f)
    
    strict_features = config["feature_policy"]["strict_allowlist"]
    provisional = config["feature_policy"]["provisional_features"]

    # Must be marked provisional/excluded
    assert "repayment_delay_days" in provisional
    assert "missed_payments" in provisional
    assert "risk_score" in provisional
    assert "customer_segment" in provisional

    # Must NOT be in strict early-prediction allowlist
    assert "repayment_delay_days" not in strict_features
    assert "missed_payments" not in strict_features
    assert "risk_score" not in strict_features
    assert "customer_segment" not in strict_features


def test_mathematical_risk_score_reconstruction():
    """Verify mathematical proof that risk_score embeds delay and missed payments."""
    results = audit_feature_leakage()
    assert results["risk_score_r2"] > 0.9999
    assert results["risk_score_exact_match"] is True
    assert results["customer_segment_accuracy"] > 0.99
