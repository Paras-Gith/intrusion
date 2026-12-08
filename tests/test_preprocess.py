"""Focused tests for NSL-KDD loading and fitted feature preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.preprocess import (
    ALL_COLUMNS,
    ATTACK_TO_CLASS,
    CATEGORICAL_COLUMNS,
    DEFAULT_DATASET,
    FEATURE_COLUMNS,
    load_dataset,
    make_preprocessor,
    transform_features,
)


def test_load_dataset_uses_43_column_schema_and_known_labels() -> None:
    frame = load_dataset(DEFAULT_DATASET)

    assert len(frame) == 25_192
    assert frame.columns.tolist() == ALL_COLUMNS
    assert set(frame["label"]).issubset({"normal", *ATTACK_TO_CLASS})


def test_preprocessor_scales_numeric_fields_and_ignores_unseen_categories() -> None:
    frame = load_dataset(DEFAULT_DATASET)
    training = frame.iloc[:32][FEATURE_COLUMNS].copy()
    preprocessor = make_preprocessor().fit(training)
    unseen = frame.iloc[[32]][FEATURE_COLUMNS].copy()
    unseen.loc[unseen.index[0], CATEGORICAL_COLUMNS[0]] = "unseen_protocol"

    transformed = transform_features(unseen, preprocessor)
    encoder = preprocessor.named_transformers_["categorical"]
    first_category_width = len(encoder.categories_[0])

    assert transformed.shape[0] == 1
    assert transformed.shape[1] == len(preprocessor.get_feature_names_out())
    assert np.isfinite(transformed).all()
    assert transformed[0, :first_category_width].sum() == 0


def test_load_dataset_rejects_an_unmapped_attack(tmp_path: Path) -> None:
    frame = load_dataset(DEFAULT_DATASET).iloc[[0]].copy()
    frame.loc[frame.index[0], "label"] = "unmapped_attack"
    invalid_path = tmp_path / "unknown-label.txt"
    frame.to_csv(invalid_path, header=False, index=False)

    with pytest.raises(ValueError, match="missing from the 5-class mapping"):
        load_dataset(invalid_path)
