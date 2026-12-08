"""Turn a flow's top TreeSHAP features into a readable IDS alert."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, TypedDict

import joblib
import numpy as np
import pandas as pd

from src.preprocess import (
    CATEGORICAL_COLUMNS,
    DEFAULT_DATASET,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    OPTIONAL_METADATA_COLUMNS,
    load_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "splits.joblib"
DEFAULT_EXPLANATION = PROJECT_ROOT / "reports" / "xai" / "flow_0_explanation.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "xai"
OPTIONAL_INPUT_COLUMNS = OPTIONAL_METADATA_COLUMNS

FEATURE_DESCRIPTIONS = {
    "duration": "connection duration",
    "protocol_type": "network protocol",
    "service": "destination service",
    "flag": "connection state",
    "src_bytes": "bytes sent from source to destination",
    "dst_bytes": "bytes sent from destination to source",
    "land": "same-source-and-destination-address indicator",
    "wrong_fragment": "malformed fragment count",
    "urgent": "urgent packet count",
    "hot": "suspicious-operation count",
    "num_failed_logins": "failed login count",
    "logged_in": "successful login indicator",
    "num_compromised": "compromised-condition count",
    "root_shell": "root shell indicator",
    "su_attempted": "su command attempt count",
    "num_root": "root-access count",
    "num_file_creations": "file creation count",
    "num_shells": "shell count",
    "num_access_files": "accessed-file operation count",
    "num_outbound_cmds": "outbound command count",
    "is_host_login": "host login indicator",
    "is_guest_login": "guest login indicator",
    "count": "recent connections to this host",
    "srv_count": "recent connections to this service",
    "serror_rate": "connection SYN error rate",
    "srv_serror_rate": "service SYN error rate",
    "rerror_rate": "connection reject error rate",
    "srv_rerror_rate": "service reject error rate",
    "same_srv_rate": "same-service connection rate",
    "diff_srv_rate": "different-service connection rate",
    "srv_diff_host_rate": "service connections to different hosts rate",
    "dst_host_count": "recent connections to this destination host",
    "dst_host_srv_count": "recent connections to this host and service",
    "dst_host_same_srv_rate": "destination-host same-service rate",
    "dst_host_diff_srv_rate": "destination-host different-service rate",
    "dst_host_same_src_port_rate": "destination-host same-source-port rate",
    "dst_host_srv_diff_host_rate": "service connections to different hosts rate",
    "dst_host_serror_rate": "destination-host SYN error rate",
    "dst_host_srv_serror_rate": "destination-host service SYN error rate",
    "dst_host_rerror_rate": "destination-host reject error rate",
    "dst_host_srv_rerror_rate": "destination-host service reject error rate",
}
BINARY_FEATURES = {
    "land",
    "logged_in",
    "root_shell",
    "is_host_login",
    "is_guest_login",
}


class ThreatAssessment(TypedDict):
    """Model-class-based triage guidance for one predicted flow."""

    severity: str
    priority: str
    priority_rank: int
    badge_class: str
    recommended_action: str


THREAT_ASSESSMENTS: dict[str, ThreatAssessment] = {
    "U2R": {
        "severity": "Critical",
        "priority": "P1 - Immediate",
        "priority_rank": 1,
        "badge_class": "danger",
        "recommended_action": (
            "Verify the alert, isolate the affected host if confirmed, investigate "
            "unauthorized privilege changes, and preserve evidence for incident response."
        ),
    },
    "R2L": {
        "severity": "Critical",
        "priority": "P1 - Immediate",
        "priority_rank": 1,
        "badge_class": "danger",
        "recommended_action": (
            "Verify the login activity; disable confirmed compromised accounts, "
            "revoke active sessions, reset credentials, and review authentication logs."
        ),
    },
    "DoS": {
        "severity": "High",
        "priority": "P2 - High",
        "priority_rank": 2,
        "badge_class": "warning",
        "recommended_action": (
            "Check service impact, apply rate limits or upstream DDoS filtering "
            "if needed, and review source traffic before blocking."
        ),
    },
    "Probe": {
        "severity": "Medium",
        "priority": "P3 - Review",
        "priority_rank": 3,
        "badge_class": "info",
        "recommended_action": (
            "Review firewall and service logs, restrict confirmed scanning sources, "
            "and harden exposed services."
        ),
    },
    "Normal": {
        "severity": "Informational",
        "priority": "P4 - Monitor",
        "priority_rank": 4,
        "badge_class": "success",
        "recommended_action": "No incident response action; continue routine monitoring.",
    },
}


def assess_threat(predicted_class: str) -> ThreatAssessment:
    """Return class-based triage guidance without implying a confirmed incident."""
    try:
        return THREAT_ASSESSMENTS[predicted_class].copy()
    except KeyError as error:
        raise ValueError(
            f"No threat assessment is defined for predicted class {predicted_class!r}."
        ) from error


def load_raw_flow(
    dataset_path: Path,
    row_index: int,
    flow_csv: Path | None = None,
) -> pd.DataFrame:
    """Load one raw flow using the dataset schema, optionally from a CSV."""
    if row_index < 0:
        raise ValueError("--row-index must be zero or greater.")

    if flow_csv is None:
        frame = load_dataset(dataset_path)
    else:
        if not flow_csv.is_file():
            raise FileNotFoundError(f"Flow CSV not found: {flow_csv}")
        try:
            frame = pd.read_csv(flow_csv)
        except (pd.errors.ParserError, UnicodeDecodeError) as error:
            raise ValueError(f"Could not parse flow CSV at {flow_csv}: {error}") from error
        frame.columns = [str(column).strip() for column in frame.columns]
        allowed = set(FEATURE_COLUMNS) | OPTIONAL_INPUT_COLUMNS
        missing = sorted(set(FEATURE_COLUMNS) - set(frame.columns))
        extra = sorted(set(frame.columns) - allowed)
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing columns: {', '.join(missing)}")
            if extra:
                details.append(f"unexpected columns: {', '.join(extra)}")
            raise ValueError("Invalid flow CSV columns (" + "; ".join(details) + ").")
        if frame.empty:
            raise ValueError(f"Flow CSV contains no rows: {flow_csv}")

    if row_index >= len(frame):
        raise ValueError(
            f"Row index {row_index} is out of range for {len(frame)} flow rows."
        )
    flow = frame.iloc[[row_index]][FEATURE_COLUMNS].copy()
    if flow.isnull().any().any():
        columns = flow.columns[flow.isnull().any()].tolist()
        raise ValueError(f"Flow contains missing feature values in: {columns}")
    return flow


def derive_thresholds(
    dataset_path: Path = DEFAULT_DATASET,
    splits_path: Path = DEFAULT_PROCESSED_PATH,
) -> dict[str, dict[str, float | bool]]:
    """Calculate numeric quartile thresholds using only the training partition."""
    if not splits_path.is_file():
        raise FileNotFoundError(f"Processed split file not found: {splits_path}")

    dataset = load_dataset(dataset_path)
    splits = joblib.load(splits_path)
    training_rows = dataset.iloc[np.asarray(splits["train_indices"], dtype=int)]
    thresholds: dict[str, dict[str, float | bool]] = {}
    for feature in NUMERIC_COLUMNS:
        values = pd.to_numeric(training_rows[feature], errors="raise").to_numpy(
            dtype=float
        )
        lower, upper = np.quantile(values, [0.25, 0.75])
        thresholds[feature] = {
            "q25": float(lower),
            "q75": float(upper),
            "constant": bool(np.isclose(lower, upper)),
        }
    return thresholds


def _format_value(feature: str, value: Any) -> str:
    """Format raw flow values with feature-appropriate units."""
    number = float(value)
    if feature in BINARY_FEATURES:
        return "present" if number >= 0.5 else "absent"
    if feature.endswith("_rate") and 0.0 <= number <= 1.0:
        return f"{number:.0%}"
    if np.isclose(number, round(number)):
        return f"{int(round(number)):,}"
    return f"{number:.3g}"


def _feature_evidence(
    encoded_name: str,
    shap_value: float,
    flow: Mapping[str, Any],
    thresholds: Mapping[str, Mapping[str, float | bool]],
) -> str:
    """Describe one SHAP feature using its raw flow value and training quartiles."""
    categorical_feature = next(
        (
            feature
            for feature in CATEGORICAL_COLUMNS
            if encoded_name.startswith(f"{feature}_")
        ),
        None,
    )
    if categorical_feature is not None:
        category = encoded_name[len(categorical_feature) + 1 :]
        actual = str(flow[categorical_feature]).strip()
        if actual == category:
            statement = (
                f"{FEATURE_DESCRIPTIONS[categorical_feature]} was {category}"
            )
        else:
            statement = (
                f"{FEATURE_DESCRIPTIONS[categorical_feature]} was {actual} "
                f"(not {category})"
            )
    else:
        if encoded_name not in FEATURE_DESCRIPTIONS:
            raise ValueError(f"No readable description for feature: {encoded_name}")
        if encoded_name not in flow:
            raise ValueError(f"Raw flow is missing feature: {encoded_name}")
        value = float(flow[encoded_name])
        description = FEATURE_DESCRIPTIONS[encoded_name]
        formatted_value = _format_value(encoded_name, value)

        if encoded_name in BINARY_FEATURES:
            state = "enabled" if value >= 0.5 else "not enabled"
            statement = f"{description} was {state}"
        elif encoded_name in thresholds and not thresholds[encoded_name]["constant"]:
            lower = float(thresholds[encoded_name]["q25"])
            upper = float(thresholds[encoded_name]["q75"])
            if value >= upper:
                level = "high"
            elif value <= lower:
                level = "low"
            else:
                level = "within its typical training range"
            statement = f"{description} was {level} ({formatted_value})"
        else:
            statement = f"{description} was {formatted_value}"

    direction = (
        "supported" if shap_value >= 0 else "weighed against"
    )
    return f"{statement} ({direction} the predicted class)"


def generate_alert(
    predicted_class: str,
    confidence: float,
    top_shap_features: list[dict[str, Any]],
    raw_flow: pd.DataFrame | pd.Series | Mapping[str, Any],
    thresholds: Mapping[str, Mapping[str, float | bool]],
    top_k: int = 3,
) -> str:
    """Convert top TreeSHAP features and raw values into a plain-English alert."""
    if top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1.")
    if isinstance(raw_flow, pd.DataFrame):
        if len(raw_flow) != 1:
            raise ValueError("raw_flow must contain exactly one row.")
        flow: Mapping[str, Any] = {
            str(name): value for name, value in raw_flow.iloc[0].to_dict().items()
        }
    elif isinstance(raw_flow, pd.Series):
        flow = {str(name): value for name, value in raw_flow.to_dict().items()}
    else:
        flow = raw_flow
    selected_features = sorted(
        top_shap_features,
        key=lambda item: abs(float(item["shap_value"])),
        reverse=True,
    )[:top_k]
    if not selected_features:
        raise ValueError("At least one SHAP feature is required to generate an alert.")

    evidence = [
        _feature_evidence(
            str(item["feature"]),
            float(item["shap_value"]),
            flow,
            thresholds,
        )
        for item in selected_features
    ]
    if predicted_class == "Normal":
        heading = f"Normal flow classification ({confidence:.1%} confidence)"
    else:
        heading = f"{predicted_class} alert ({confidence:.1%} confidence)"
    return f"{heading}: " + "; ".join(evidence) + "."


def run_rule_extraction(
    explanation_path: Path = DEFAULT_EXPLANATION,
    dataset_path: Path = DEFAULT_DATASET,
    splits_path: Path = DEFAULT_PROCESSED_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    flow_csv: Path | None = None,
    row_index: int | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Build training-derived thresholds and generate an alert for an XAI report."""
    if not explanation_path.is_file():
        raise FileNotFoundError(f"XAI explanation report not found: {explanation_path}")
    with explanation_path.open("r", encoding="utf-8") as file:
        explanation = json.load(file)

    selected_row = explanation["row_index"] if row_index is None else row_index
    raw_flow = load_raw_flow(dataset_path, selected_row, flow_csv)
    thresholds = derive_thresholds(dataset_path, splits_path)
    models_dir.mkdir(parents=True, exist_ok=True)
    thresholds_path = models_dir / "feature_thresholds.json"
    with thresholds_path.open("w", encoding="utf-8") as file:
        json.dump(thresholds, file, indent=2)

    alert_text = generate_alert(
        predicted_class=explanation["prediction"],
        confidence=float(explanation["confidence"]),
        top_shap_features=explanation["top_shap_features"],
        raw_flow=raw_flow,
        thresholds=thresholds,
        top_k=top_k,
    )
    result = {
        "row_index": selected_row,
        "prediction": explanation["prediction"],
        "confidence": explanation["confidence"],
        "top_k": top_k,
        "alert": alert_text,
        "thresholds_path": str(thresholds_path),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"flow_{selected_row}_alert.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(alert_text)
    print(f"Training thresholds saved to: {thresholds_path}")
    print(f"Alert report saved to: {output_path}")
    return result


def main() -> int:
    """Run rule extraction for a saved XAI report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explanation", type=Path, default=DEFAULT_EXPLANATION)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--splits", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--flow-csv",
        type=Path,
        help="Optional headered CSV used to create the XAI explanation.",
    )
    parser.add_argument(
        "--row-index",
        type=int,
        help="Override the row index recorded in the XAI explanation.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    try:
        run_rule_extraction(
            explanation_path=args.explanation,
            dataset_path=args.dataset,
            splits_path=args.splits,
            models_dir=args.models_dir,
            output_dir=args.output_dir,
            flow_csv=args.flow_csv,
            row_index=args.row_index,
            top_k=args.top_k,
        )
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
