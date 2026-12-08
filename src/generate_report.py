"""Rebuild project metrics, figures, XAI measurements, and report data."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluate import (
    DEFAULT_MODELS_DIR,
    DEFAULT_PROCESSED_PATH,
    DEFAULT_REPORTS_DIR,
    evaluate_saved_models,
)
from src.explain import DEFAULT_DATASET, run_explanations
from src.rules import run_rule_extraction

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_validation_scores(reports_dir: Path) -> dict[str, dict[str, float]] | None:
    """Load saved validation scores when available."""
    path = reports_dir / "validation_scores.json"
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _read_metrics(metrics_path: Path) -> list[dict[str, Any]]:
    """Load metrics CSV rows as typed report data."""
    with metrics_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in (
            "validation_macro_f1",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
        ):
            row[key] = float(row[key])
    return rows


def generate_report(
    dataset_path: Path = DEFAULT_DATASET,
    splits_path: Path = DEFAULT_PROCESSED_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    row_index: int = 0,
    global_samples: int = 500,
    latency_samples: int = 25,
    lime_samples: int = 500,
) -> dict[str, Any]:
    """Recreate evaluation/XAI outputs and write a compact report manifest."""
    validation_scores = _read_validation_scores(reports_dir)
    evaluate_saved_models(
        splits_path=splits_path,
        models_dir=models_dir,
        reports_dir=reports_dir,
        validation_scores=validation_scores,
    )
    xai_dir = reports_dir / "xai"
    xai_result = run_explanations(
        dataset_path=dataset_path,
        row_index=row_index,
        models_dir=models_dir,
        splits_path=splits_path,
        output_dir=xai_dir,
        global_samples=global_samples,
        latency_samples=latency_samples,
        lime_samples=lime_samples,
    )
    alert_result = run_rule_extraction(
        explanation_path=xai_dir / f"flow_{row_index}_explanation.json",
        dataset_path=dataset_path,
        splits_path=splits_path,
        models_dir=models_dir,
        output_dir=xai_dir,
        row_index=row_index,
    )
    selection_path = reports_dir / "model_selection.json"
    selection = {}
    if selection_path.is_file():
        with selection_path.open("r", encoding="utf-8") as file:
            selection = json.load(file)

    confusion_plots = sorted(
        str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        for path in (reports_dir / "figures").glob("*_confusion_matrix.png")
    )
    summary_plots = sorted(
        str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        for path in xai_dir.glob("shap_summary_*.png")
    )
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": str(dataset_path),
        "selected_models": selection,
        "metrics": _read_metrics(reports_dir / "metrics.csv"),
        "fidelity": xai_result["fidelity"],
        "latency": xai_result["latency"],
        "example_alert": alert_result["alert"],
        "figures": {
            "confusion_matrices": confusion_plots,
            "shap_global_importance": "reports/xai/shap_global_importance.png",
            "shap_class_summaries": summary_plots,
            "local_waterfall": f"reports/xai/flow_{row_index}_shap_waterfall.png",
            "local_lime": f"reports/xai/flow_{row_index}_lime.png",
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "project_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(f"Project report data saved to: {report_path}")
    return result


def main() -> int:
    """Generate the project report assets from saved models and data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--splits", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--row-index", type=int, default=0)
    parser.add_argument("--global-samples", type=int, default=500)
    parser.add_argument("--latency-samples", type=int, default=25)
    parser.add_argument("--lime-samples", type=int, default=500)
    args = parser.parse_args()

    try:
        generate_report(
            dataset_path=args.dataset,
            splits_path=args.splits,
            models_dir=args.models_dir,
            reports_dir=args.reports_dir,
            row_index=args.row_index,
            global_samples=args.global_samples,
            latency_samples=args.latency_samples,
            lime_samples=args.lime_samples,
        )
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
