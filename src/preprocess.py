"""Load NSL-KDD, encode features, and create reproducible stratified splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2
EXPLAINER_BACKGROUND_ROWS = 100
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "KDDTrain+_20Percent.txt"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

FEATURE_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]
NUMERIC_COLUMNS = [
    column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS
]
LABEL_COLUMN = "label"
DIFFICULTY_COLUMN = "difficulty"
OPTIONAL_METADATA_COLUMNS = {
    LABEL_COLUMN,
    DIFFICULTY_COLUMN,
    "attack",
    "level",
}
ALL_COLUMNS = FEATURE_COLUMNS + [LABEL_COLUMN, DIFFICULTY_COLUMN]

ATTACK_TO_CLASS = {
    **dict.fromkeys(
        [
            "back",
            "land",
            "neptune",
            "pod",
            "smurf",
            "teardrop",
            "mailbomb",
            "apache",
            "processtable",
            "udpstorm",
            "worm",
        ],
        "DoS",
    ),
    **dict.fromkeys(
        ["satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"], "Probe"
    ),
    **dict.fromkeys(
        [
            "guess_passwd",
            "ftp_write",
            "imap",
            "phf",
            "multihop",
            "warezmaster",
            "warezclient",
            "spy",
            "xlock",
            "xsnoop",
            "snmpguess",
            "snmpgetattack",
            "httptunnel",
            "sendmail",
            "named",
        ],
        "R2L",
    ),
    **dict.fromkeys(
        ["buffer_overflow", "loadmodule", "rootkit", "perl", "sqlattack", "xterm", "ps"],
        "U2R",
    ),
}


def load_dataset(path: Path) -> pd.DataFrame:
    """Read the headerless 43-column NSL-KDD file and validate attack labels."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Put KDDTrain+_20Percent.txt in the "
            "project root or pass its location with --input."
        )

    try:
        frame = pd.read_csv(path, header=None, names=ALL_COLUMNS)
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"Could not parse NSL-KDD dataset at {path}: {error}") from error

    if frame.empty:
        raise ValueError(f"Dataset is empty: {path}")
    if frame.shape[1] != len(ALL_COLUMNS):
        raise ValueError(
            f"Expected {len(ALL_COLUMNS)} columns in {path}, got {frame.shape[1]}."
        )
    if frame.isnull().any().any():
        columns = frame.columns[frame.isnull().any()].tolist()
        raise ValueError(f"Dataset contains missing values in columns: {columns}")

    frame[LABEL_COLUMN] = frame[LABEL_COLUMN].astype(str).str.strip().str.lower()
    frame[LABEL_COLUMN] = frame[LABEL_COLUMN].str.removesuffix(".")
    known_labels = {"normal", *ATTACK_TO_CLASS}
    unknown_labels = sorted(set(frame[LABEL_COLUMN]) - known_labels)
    if unknown_labels:
        raise ValueError(
            "Attack names are missing from the 5-class mapping: "
            + ", ".join(unknown_labels)
        )

    return frame


def make_preprocessor() -> ColumnTransformer:
    """Build the reusable one-hot encoding and numeric scaling transformer."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def densify_matrix(matrix: Any) -> np.ndarray:
    """Return a dense floating-point array from a transformer result."""
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float64)


def transform_features(features: pd.DataFrame, preprocessor: ColumnTransformer) -> np.ndarray:
    """Transform named flow features, allowing unseen category values."""
    expected = set(FEATURE_COLUMNS)
    actual = set(features.columns)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing columns: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected columns: {', '.join(extra)}")
        raise ValueError("Invalid feature columns (" + "; ".join(details) + ").")
    return np.asarray(preprocessor.transform(features[FEATURE_COLUMNS]), dtype=float)


def prepare_dataset(
    input_path: Path,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """Fit preprocessing on the training partition and persist splits/artifacts."""
    frame = load_dataset(input_path)
    feature_frame = frame[FEATURE_COLUMNS]
    attack_names = frame[LABEL_COLUMN].to_numpy()
    class_labels = np.array(
        ["Normal" if attack == "normal" else ATTACK_TO_CLASS[attack] for attack in attack_names]
    )
    binary_labels = (attack_names != "normal").astype(np.int8)

    indices = np.arange(len(frame))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=class_labels,
    )

    preprocessor = make_preprocessor()
    X_train = densify_matrix(preprocessor.fit_transform(feature_frame.iloc[train_indices]))
    X_test = densify_matrix(preprocessor.transform(feature_frame.iloc[test_indices]))
    feature_names = preprocessor.get_feature_names_out().tolist()

    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    encoder = preprocessor.named_transformers_["categorical"]
    scaler = preprocessor.named_transformers_["numeric"]
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")
    joblib.dump(encoder, models_dir / "encoder.joblib")
    joblib.dump(scaler, models_dir / "scaler.joblib")
    background_size = min(EXPLAINER_BACKGROUND_ROWS, len(X_train))
    background_indices = np.random.default_rng(RANDOM_STATE).choice(
        len(X_train),
        size=background_size,
        replace=False,
    )
    np.save(
        models_dir / "shap_background.npy",
        np.asarray(X_train[background_indices], dtype=np.float32),
        allow_pickle=False,
    )

    splits = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train_binary": binary_labels[train_indices],
        "y_test_binary": binary_labels[test_indices],
        "y_train_five_class": class_labels[train_indices],
        "y_test_five_class": class_labels[test_indices],
        "feature_names": feature_names,
        "train_indices": train_indices,
        "test_indices": test_indices,
    }
    joblib.dump(splits, processed_dir / "splits.joblib")
    return splits


def main(argv: list[str] | None = None) -> int:
    """Run preprocessing from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Headerless NSL-KDD input file (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help=f"Directory for processed splits (default: {DEFAULT_PROCESSED_DIR})",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"Directory for fitted preprocessing artifacts (default: {DEFAULT_MODELS_DIR})",
    )
    args = parser.parse_args(argv)

    try:
        splits = prepare_dataset(args.input, args.processed_dir, args.models_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print(f"Dataset rows: {len(splits['train_indices']) + len(splits['test_indices']):,}")
    print(f"Training rows: {len(splits['train_indices']):,}")
    print(f"Test rows: {len(splits['test_indices']):,}")
    print(f"Encoded feature count: {len(splits['feature_names']):,}")
    print(f"Saved splits: {args.processed_dir / 'splits.joblib'}")
    print(f"Saved transformer, encoder, and scaler: {args.models_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
