"""Generate TreeSHAP and LIME explanations for the saved five-class model."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.evaluate import CLASS_NAMES
from src.preprocess import (
    DEFAULT_DATASET,
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    OPTIONAL_METADATA_COLUMNS,
    load_dataset,
    transform_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "splits.joblib"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "xai"
RANDOM_STATE = 42
OPTIONAL_FLOW_COLUMNS = OPTIONAL_METADATA_COLUMNS


def load_flow(
    dataset_path: Path,
    flow_csv: Path | None,
    row_index: int,
) -> tuple[pd.DataFrame, str | None]:
    """Load one feature row from NSL-KDD or a headered flow CSV."""
    if row_index < 0:
        raise ValueError("--row-index must be zero or greater.")

    if flow_csv is None:
        frame = load_dataset(dataset_path)
        if row_index >= len(frame):
            raise ValueError(
                f"Row index {row_index} is out of range for {len(frame)} dataset rows."
            )
        selected = frame.iloc[[row_index]]
        return selected[FEATURE_COLUMNS], str(selected.iloc[0][LABEL_COLUMN])

    if not flow_csv.is_file():
        raise FileNotFoundError(f"Flow CSV not found: {flow_csv}")
    try:
        frame = pd.read_csv(flow_csv)
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"Could not parse flow CSV at {flow_csv}: {error}") from error
    frame.columns = [str(column).strip() for column in frame.columns]
    allowed = set(FEATURE_COLUMNS) | OPTIONAL_FLOW_COLUMNS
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
            f"Row index {row_index} is out of range for {len(frame)} CSV rows."
        )

    selected = frame.iloc[[row_index]]
    features = selected[FEATURE_COLUMNS].copy()
    if features.isnull().any().any():
        columns = features.columns[features.isnull().any()].tolist()
        raise ValueError(f"Flow contains missing feature values in: {columns}")
    label_column = LABEL_COLUMN if LABEL_COLUMN in selected.columns else "attack"
    label = str(selected.iloc[0][label_column]) if label_column in selected.columns else None
    return features, label


def class_explanation(
    explanation: shap.Explanation,
    row_index: int,
    class_index: int,
    feature_names: list[str],
) -> shap.Explanation:
    """Select one output class from a multi-class TreeSHAP explanation."""
    shap_values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)
    data = np.asarray(explanation.data)
    return shap.Explanation(
        values=shap_values[row_index, :, class_index],
        base_values=base_values[row_index, class_index],
        data=data[row_index],
        feature_names=feature_names,
    )


def save_global_plots(
    explanation: shap.Explanation,
    features: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
) -> None:
    """Save an aggregate global importance plot and class-wise SHAP summaries."""
    shap_values = np.asarray(explanation.values)
    absolute_values = np.abs(shap_values).mean(axis=(0, 2))
    top_indices = np.argsort(absolute_values)[-20:]
    figure, axis = plt.subplots(figsize=(10, 8))
    axis.barh(
        np.asarray(feature_names)[top_indices],
        absolute_values[top_indices],
        color="#1769aa",
    )
    axis.set(
        xlabel="Mean absolute SHAP value across rows and classes",
        title="Global TreeSHAP feature importance",
    )
    figure.tight_layout()
    figure.savefig(output_dir / "shap_global_importance.png", dpi=160)
    plt.close(figure)

    for class_index, class_name in enumerate(CLASS_NAMES):
        shap.summary_plot(
            shap_values[:, :, class_index],
            features,
            feature_names=feature_names,
            max_display=20,
            show=False,
        )
        figure = plt.gcf()
        figure.set_size_inches(11, 8)
        figure.tight_layout()
        figure.savefig(
            output_dir / f"shap_summary_{class_name.lower()}.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(figure)


def save_lime_plot(
    explanation: Any,
    class_index: int,
    output_path: Path,
    max_features: int,
) -> list[dict[str, float | str]]:
    """Save a local LIME contribution chart and return its readable weights."""
    entries = explanation.as_list(label=class_index)[:max_features]
    labels = [entry[0] for entry in entries]
    weights = [float(entry[1]) for entry in entries]
    order = np.argsort(weights)

    figure, axis = plt.subplots(figsize=(10, max(4, len(entries) * 0.38)))
    colors = ["#c0392b" if weights[index] < 0 else "#228b22" for index in order]
    axis.barh(
        [labels[index] for index in order],
        [weights[index] for index in order],
        color=colors,
    )
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set(
        xlabel="LIME contribution to predicted class",
        title="Local LIME explanation",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return [{"feature": name, "weight": weight} for name, weight in entries]


def measure_fidelity(
    model: Any,
    explainer: shap.TreeExplainer,
    features: np.ndarray,
    baseline: np.ndarray,
    sample_count: int,
    top_k: int = 3,
) -> dict[str, int | float]:
    """Mask each row's top-k SHAP features with training medians and count flips."""
    sample = features[:sample_count]
    prediction = np.asarray(model.predict(sample)).astype(int)
    explanation = explainer(sample, check_additivity=False)
    shap_values = np.asarray(explanation.values)
    changed = sample.copy()

    for row_index, predicted_class in enumerate(prediction):
        row_values = shap_values[row_index, :, predicted_class]
        top_indices = np.argsort(np.abs(row_values))[-top_k:]
        changed[row_index, top_indices] = baseline[top_indices]

    masked_prediction = np.asarray(model.predict(changed)).astype(int)
    flips = int(np.count_nonzero(prediction != masked_prediction))
    return {
        "samples": int(len(sample)),
        "features_masked_per_flow": top_k,
        "prediction_flips": flips,
        "flip_rate": float(flips / len(sample)) if len(sample) else 0.0,
    }


def measure_latency(
    model: Any,
    explainer: shap.TreeExplainer,
    lime_explainer: LimeTabularExplainer,
    features: np.ndarray,
    sample_count: int,
    num_features: int,
    lime_samples: int,
) -> dict[str, float | int]:
    """Measure average TreeSHAP, LIME, and combined explanation latency per flow."""
    sample = features[:sample_count]
    tree_seconds = 0.0
    lime_seconds = 0.0

    for row in sample:
        instance = row.reshape(1, -1)
        predicted_class = int(np.asarray(model.predict(instance))[0])

        start = time.perf_counter()
        explainer(instance, check_additivity=False)
        tree_seconds += time.perf_counter() - start

        start = time.perf_counter()
        lime_explainer.explain_instance(
            row,
            model.predict_proba,
            labels=(predicted_class,),
            num_features=num_features,
            num_samples=lime_samples,
        )
        lime_seconds += time.perf_counter() - start

    count = len(sample)
    tree_ms = tree_seconds * 1000 / count if count else 0.0
    lime_ms = lime_seconds * 1000 / count if count else 0.0
    return {
        "flows": count,
        "tree_shap_ms_per_flow": tree_ms,
        "lime_ms_per_flow": lime_ms,
        "combined_ms_per_flow": tree_ms + lime_ms,
        "lime_perturbation_samples": lime_samples,
    }


def run_explanations(
    dataset_path: Path = DEFAULT_DATASET,
    flow_csv: Path | None = None,
    row_index: int = 0,
    models_dir: Path = DEFAULT_MODELS_DIR,
    splits_path: Path = DEFAULT_PROCESSED_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    global_samples: int = 500,
    latency_samples: int = 25,
    lime_samples: int = 500,
    max_features: int = 12,
) -> dict[str, Any]:
    """Generate global/local explanations, fidelity, and latency measurements."""
    for value, name in [
        (global_samples, "global-samples"),
        (latency_samples, "latency-samples"),
        (lime_samples, "lime-samples"),
        (max_features, "max-features"),
    ]:
        if value < 1:
            raise ValueError(f"--{name} must be a positive integer.")

    model_path = models_dir / "best_model.joblib"
    preprocessor_path = models_dir / "preprocessor.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"Five-class model not found: {model_path}")
    if not preprocessor_path.is_file():
        raise FileNotFoundError(f"Fitted preprocessor not found: {preprocessor_path}")
    if not splits_path.is_file():
        raise FileNotFoundError(f"Processed split file not found: {splits_path}")

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    splits = joblib.load(splits_path)
    feature_names = list(splits["feature_names"])
    training_features = np.asarray(splits["X_train"], dtype=float)
    test_features = np.asarray(splits["X_test"], dtype=float)
    if len(test_features) == 0:
        raise ValueError("The processed test split is empty.")

    raw_flow, ground_truth = load_flow(dataset_path, flow_csv, row_index)
    transformed_flow = transform_features(raw_flow, preprocessor)
    feature_count = min(max_features, len(feature_names))
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_STATE)
    global_count = min(global_samples, len(training_features))
    global_indices = rng.choice(len(training_features), global_count, replace=False)
    global_features = training_features[global_indices]
    tree_explainer = shap.TreeExplainer(model)
    global_explanation = tree_explainer(
        global_features, check_additivity=False
    )
    save_global_plots(
        global_explanation, global_features, feature_names, output_dir
    )

    probabilities = np.asarray(model.predict_proba(transformed_flow))[0]
    predicted_class = int(np.argmax(probabilities))
    predicted_name = CLASS_NAMES[predicted_class]
    confidence = float(probabilities[predicted_class])
    local_explanation = tree_explainer(
        transformed_flow, check_additivity=False
    )
    selected_explanation = class_explanation(
        local_explanation, 0, predicted_class, feature_names
    )

    shap.plots.waterfall(
        selected_explanation,
        max_display=feature_count,
        show=False,
    )
    figure = plt.gcf()
    figure.tight_layout()
    waterfall_path = output_dir / f"flow_{row_index}_shap_waterfall.png"
    figure.savefig(waterfall_path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    lime_explainer = LimeTabularExplainer(
        training_data=training_features,
        feature_names=feature_names,
        class_names=CLASS_NAMES,
        mode="classification",
        discretize_continuous=False,
        random_state=RANDOM_STATE,
    )
    lime_result = lime_explainer.explain_instance(
        transformed_flow[0],
        model.predict_proba,
        labels=(predicted_class,),
        num_features=feature_count,
        num_samples=lime_samples,
    )
    lime_features = save_lime_plot(
        lime_result,
        predicted_class,
        output_dir / f"flow_{row_index}_lime.png",
        feature_count,
    )

    evaluation_count = min(latency_samples, len(test_features))
    fidelity = measure_fidelity(
        model,
        tree_explainer,
        test_features,
        np.median(training_features, axis=0),
        evaluation_count,
    )
    latency = measure_latency(
        model,
        tree_explainer,
        lime_explainer,
        test_features,
        evaluation_count,
        feature_count,
        lime_samples,
    )
    absolute_shap = np.abs(selected_explanation.values)
    top_indices = np.argsort(absolute_shap)[-feature_count:][::-1]
    top_shap_features = [
        {
            "feature": feature_names[index],
            "shap_value": float(selected_explanation.values[index]),
            "transformed_value": float(transformed_flow[0, index]),
        }
        for index in top_indices
    ]

    result = {
        "row_index": row_index,
        "ground_truth": ground_truth,
        "prediction": predicted_name,
        "prediction_index": predicted_class,
        "confidence": confidence,
        "binary_prediction": int(predicted_name != "Normal"),
        "shap_class_base_value": float(
            np.asarray(selected_explanation.base_values, dtype=np.float64).item()
        ),
        "top_shap_features": top_shap_features,
        "lime_features": lime_features,
        "fidelity": fidelity,
        "latency": latency,
        "plots": {
            "global_importance": str(output_dir / "shap_global_importance.png"),
            "waterfall": str(waterfall_path),
            "lime": str(output_dir / f"flow_{row_index}_lime.png"),
        },
    }
    report_path = output_dir / f"flow_{row_index}_explanation.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print(f"Prediction: {predicted_name} (confidence={confidence:.4f})")
    if ground_truth is not None:
        print(f"Dataset label: {ground_truth}")
    print(
        f"Fidelity: masking top 3 SHAP features flipped "
        f"{fidelity['prediction_flips']}/{fidelity['samples']} predictions "
        f"({fidelity['flip_rate']:.1%})."
    )
    print(
        "Average explanation latency per flow: "
        f"TreeSHAP={latency['tree_shap_ms_per_flow']:.2f} ms, "
        f"LIME={latency['lime_ms_per_flow']:.2f} ms, "
        f"combined={latency['combined_ms_per_flow']:.2f} ms."
    )
    print(f"Explanation report: {report_path}")
    print(f"Plots saved to: {output_dir}")
    return result


def main() -> int:
    """Run the XAI workflow from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--flow-csv",
        type=Path,
        help=(
            "Optional headered CSV with 41 feature columns and optional "
            "label/difficulty or attack/level metadata."
        ),
    )
    parser.add_argument(
        "--row-index",
        type=int,
        default=0,
        help="Zero-based row in the NSL-KDD dataset or --flow-csv (default: 0).",
    )
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--splits", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--global-samples", type=int, default=500)
    parser.add_argument("--latency-samples", type=int, default=25)
    parser.add_argument("--lime-samples", type=int, default=500)
    parser.add_argument("--max-features", type=int, default=12)
    args = parser.parse_args()

    try:
        run_explanations(
            dataset_path=args.dataset,
            flow_csv=args.flow_csv,
            row_index=args.row_index,
            models_dir=args.models_dir,
            splits_path=args.splits,
            output_dir=args.output_dir,
            global_samples=args.global_samples,
            latency_samples=args.latency_samples,
            lime_samples=args.lime_samples,
            max_features=args.max_features,
        )
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
