"""Tests for readable SHAP evidence and training-derived thresholds."""

from __future__ import annotations

import pytest

from src.rules import assess_threat, derive_thresholds, generate_alert


def test_alert_uses_training_thresholds_and_formats_rates_as_percentages() -> None:
    thresholds = {
        "same_srv_rate": {"q25": 0.2, "q75": 0.7, "constant": False},
        "serror_rate": {"q25": 0.1, "q75": 0.5, "constant": False},
    }
    top_features = [
        {"feature": "same_srv_rate", "shap_value": 1.4},
        {"feature": "serror_rate", "shap_value": 0.8},
    ]

    alert = generate_alert(
        "DoS",
        0.98,
        top_features,
        {"same_srv_rate": 1.0, "serror_rate": 0.98},
        thresholds,
    )

    assert "DoS alert (98.0% confidence)" in alert
    assert "same-service connection rate was high (100%)" in alert
    assert "connection SYN error rate was high (98%)" in alert
    assert "supported the predicted class" in alert


def test_alert_describes_unmatched_one_hot_category_and_negative_contribution() -> None:
    alert = generate_alert(
        "Probe",
        0.75,
        [{"feature": "service_http", "shap_value": -0.5}],
        {"service": "ftp_data"},
        {},
    )

    assert "destination service was ftp_data (not http)" in alert
    assert "weighed against the predicted class" in alert


def test_thresholds_are_derived_for_numeric_training_features() -> None:
    thresholds = derive_thresholds()

    assert "same_srv_rate" in thresholds
    assert thresholds["same_srv_rate"]["q25"] <= thresholds["same_srv_rate"]["q75"]
    assert "protocol_type" not in thresholds


def test_threat_assessment_prioritizes_privilege_and_access_attacks() -> None:
    u2r = assess_threat("U2R")
    r2l = assess_threat("R2L")
    dos = assess_threat("DoS")
    probe = assess_threat("Probe")
    normal = assess_threat("Normal")

    assert u2r["priority_rank"] == r2l["priority_rank"] == 1
    assert u2r["severity"] == r2l["severity"] == "Critical"
    assert dos["priority_rank"] < probe["priority_rank"] < normal["priority_rank"]
    assert "isolate" in u2r["recommended_action"]
    assert "No incident response action" in normal["recommended_action"]


def test_threat_assessment_rejects_an_unknown_prediction() -> None:
    with pytest.raises(ValueError, match="No threat assessment"):
        assess_threat("Unknown")
