"""Evaluate saved NSL-KDD classifiers and write comparison reports."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import joblib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "splits.joblib"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_NAMES = [
    "decision_tree",
    "logistic_regression",
    "random_forest",
    "xgboost",
]
TASK_NAMES = ["binary", "five_class"]
CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
BINARY_LABELS = [0, 1]


def decode_predictions(
    model_name: str, task: str, predictions: np.ndarray
) -> np.ndarray:
    """Convert XGBoost's encoded five-class predictions to class names."""
    if model_name == "xgboost" and task == "five_class":
        return np.asarray(CLASS_NAMES)[predictions.astype(int)]
    return predictions


def calculate_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, task: str
) -> tuple[dict[str, float], np.ndarray, Sequence[str | int]]:
    """Calculate task-appropriate classification metrics and confusion matrix."""
    labels: Sequence[str | int] = (
        BINARY_LABELS if task == "binary" else CLASS_NAMES
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    if task == "binary":
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=[1], average="binary", zero_division=0
        )
        false_positive_rate = (
            float(matrix[0, 1] / matrix[0].sum()) if matrix[0].sum() else 0.0
        )
    else:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASS_NAMES,
            average="macro",
            zero_division=0,
        )
        class_false_positive_rates = []
        total = int(matrix.sum())
        for class_index in range(len(CLASS_NAMES)):
            true_positive = int(matrix[class_index, class_index])
            false_positive = int(matrix[:, class_index].sum() - true_positive)
            false_negative = int(matrix[class_index, :].sum() - true_positive)
            true_negative = total - true_positive - false_positive - false_negative
            denominator = false_positive + true_negative
            class_false_positive_rates.append(
                false_positive / denominator if denominator else 0.0
            )
        false_positive_rate = float(np.mean(class_false_positive_rates))

    return (
        {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "false_positive_rate": float(false_positive_rate),
        },
        matrix,
        labels,
    )


def save_confusion_matrix(
    matrix: np.ndarray,
    labels: Sequence[str | int],
    title: str,
    output_path: Path,
) -> None:
    """Save a labeled confusion matrix plot without requiring a display."""
    display_labels = ["Normal", "Attack"] if labels == BINARY_LABELS else labels
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(display_labels)),
        yticks=np.arange(len(display_labels)),
        xticklabels=display_labels,
        yticklabels=display_labels,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def evaluate_saved_models(
    splits_path: Path = DEFAULT_PROCESSED_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    validation_scores: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """Evaluate every saved binary and five-class model on the held-out test set."""
    if not splits_path.is_file():
        raise FileNotFoundError(f"Processed split file not found: {splits_path}")

    splits: dict[str, Any] = joblib.load(splits_path)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = reports_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for task in TASK_NAMES:
        y_true = splits[f"y_test_{task}"]
        for model_name in MODEL_NAMES:
            model_path = models_dir / f"{model_name}_{task}.joblib"
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Trained model not found: {model_path}. Run `python -m src.train` first."
                )
            model = joblib.load(model_path)
            predictions = decode_predictions(
                model_name, task, np.asarray(model.predict(splits["X_test"]))
            )
            metrics, matrix, labels = calculate_metrics(y_true, predictions, task)
            key = f"{model_name}_{task}"
            rows.append(
                {
                    "model": model_name,
                    "task": task,
                    "validation_macro_f1": (
                        validation_scores.get(task, {}).get(model_name, np.nan)
                        if validation_scores
                        else np.nan
                    ),
                    **metrics,
                }
            )
            save_confusion_matrix(
                matrix,
                labels,
                f"{model_name.replace('_', ' ').title()} - {task.replace('_', ' ').title()}",
                figure_dir / f"{key}_confusion_matrix.png",
            )

    results = pd.DataFrame(rows)
    results.to_csv(reports_dir / "metrics.csv", index=False, float_format="%.6f")
    print(
        results.sort_values(["task", "f1"], ascending=[True, False]).to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        )
    )
    print(f"\nMetrics saved to: {reports_dir / 'metrics.csv'}")
    print(f"Confusion matrices saved to: {figure_dir}")
    return results


def main() -> int:
    """Recreate evaluation reports for models that have already been trained."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    args = parser.parse_args()

    try:
        validation_path = args.reports_dir / "validation_scores.json"
        validation_scores = None
        if validation_path.is_file():
            with validation_path.open("r", encoding="utf-8") as file:
                validation_scores = json.load(file)
        evaluate_saved_models(
            args.splits,
            args.models_dir,
            args.reports_dir,
            validation_scores=validation_scores,
        )
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
