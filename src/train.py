"""Train binary and five-class intrusion classifiers on preprocessed NSL-KDD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.evaluate import (
    CLASS_NAMES,
    DEFAULT_MODELS_DIR,
    DEFAULT_PROCESSED_PATH,
    DEFAULT_REPORTS_DIR,
    evaluate_saved_models,
)

RANDOM_STATE = 42
VALIDATION_SIZE = 0.2
MODEL_NAMES = [
    "decision_tree",
    "logistic_regression",
    "random_forest",
    "xgboost",
]
TASK_NAMES = ["binary", "five_class"]


def make_model(model_name: str, task: str) -> Any:
    """Create a deterministic classifier with CPU-only training settings."""
    if model_name == "decision_tree":
        return DecisionTreeClassifier(random_state=RANDOM_STATE)
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if model_name == "xgboost":
        common_parameters = {
            "n_estimators": 100 if task == "five_class" else 250,
            "max_depth": 5 if task == "five_class" else 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": RANDOM_STATE,
            "n_jobs": 1,
            "tree_method": "hist",
        }
        if task == "binary":
            return XGBClassifier(
                **common_parameters,
                objective="binary:logistic",
                eval_metric="logloss",
            )
        return XGBClassifier(
            **common_parameters,
            objective="multi:softprob",
            num_class=len(CLASS_NAMES),
            eval_metric="mlogloss",
        )
    raise ValueError(f"Unsupported model name: {model_name}")


def encode_target(model_name: str, task: str, target: np.ndarray) -> np.ndarray:
    """Encode five-class names only for XGBoost, which requires numeric labels."""
    if model_name == "xgboost" and task == "five_class":
        class_to_id = {name: index for index, name in enumerate(CLASS_NAMES)}
        return np.asarray([class_to_id[str(value)] for value in target], dtype=np.int32)
    if task == "binary":
        return np.asarray(target, dtype=np.int32)
    return target


def validation_macro_f1(
    model_name: str,
    task: str,
    predictions: np.ndarray,
    expected: np.ndarray,
) -> float:
    """Decode XGBoost class IDs before calculating validation macro F1."""
    if model_name == "xgboost" and task == "five_class":
        predictions = np.asarray(CLASS_NAMES)[predictions.astype(int)]
    return float(f1_score(expected, predictions, average="macro", zero_division=0))


def train_models(
    splits_path: Path = DEFAULT_PROCESSED_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict[str, dict[str, float]]:
    """Select models on validation data, refit on training data, and evaluate."""
    if not splits_path.is_file():
        raise FileNotFoundError(
            f"Processed split file not found: {splits_path}. Run "
            "`python -m src.preprocess` first."
        )

    splits: dict[str, Any] = joblib.load(splits_path)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    validation_scores: dict[str, dict[str, float]] = {}
    selected_models: dict[str, str] = {}

    for task in TASK_NAMES:
        y_train = np.asarray(splits[f"y_train_{task}"])
        train_indices, validation_indices = train_test_split(
            np.arange(len(y_train)),
            test_size=VALIDATION_SIZE,
            random_state=RANDOM_STATE,
            stratify=y_train,
        )
        X_train = splits["X_train"]
        X_fit, X_validation = X_train[train_indices], X_train[validation_indices]
        y_fit, y_validation = y_train[train_indices], y_train[validation_indices]
        validation_scores[task] = {}

        for model_name in MODEL_NAMES:
            validation_model = make_model(model_name, task)
            validation_model.fit(X_fit, encode_target(model_name, task, y_fit))
            predictions = np.asarray(validation_model.predict(X_validation))
            validation_scores[task][model_name] = validation_macro_f1(
                model_name, task, predictions, y_validation
            )

            final_model = make_model(model_name, task)
            final_model.fit(X_train, encode_target(model_name, task, y_train))
            joblib.dump(final_model, models_dir / f"{model_name}_{task}.joblib")
            print(
                f"Trained {model_name} ({task}); validation macro F1="
                f"{validation_scores[task][model_name]:.4f}"
            )

        selected_models[task] = max(
            MODEL_NAMES, key=lambda name: validation_scores[task][name]
        )

    for task, model_name in selected_models.items():
        source = models_dir / f"{model_name}_{task}.joblib"
        best_path = (
            models_dir / "best_model.joblib"
            if task == "five_class"
            else models_dir / "best_binary_model.joblib"
        )
        joblib.dump(joblib.load(source), best_path)

    selection = {
        task: {
            "model": model_name,
            "validation_macro_f1": validation_scores[task][model_name],
            "selection_metric": "validation_macro_f1",
        }
        for task, model_name in selected_models.items()
    }
    with (reports_dir / "model_selection.json").open("w", encoding="utf-8") as file:
        json.dump(selection, file, indent=2)
    with (reports_dir / "validation_scores.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(validation_scores, file, indent=2)

    print("\nHeld-out test metrics:")
    evaluate_saved_models(
        splits_path=splits_path,
        models_dir=models_dir,
        reports_dir=reports_dir,
        validation_scores=validation_scores,
    )
    print("\nSelected models (validation macro F1):")
    for task, model_name in selected_models.items():
        print(f"  {task}: {model_name} ({validation_scores[task][model_name]:.4f})")
    print(f"Saved best five-class model: {models_dir / 'best_model.joblib'}")
    print(f"Saved best binary model: {models_dir / 'best_binary_model.joblib'}")
    return validation_scores


def main() -> int:
    """Run training and test evaluation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    args = parser.parse_args()

    try:
        train_models(args.splits, args.models_dir, args.reports_dir)
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
