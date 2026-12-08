"""Tests for dashboard CSV validation and large NSL-KDD test uploads."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.app import validate_upload_frame
from src.preprocess import CATEGORICAL_COLUMNS, FEATURE_COLUMNS


def _kdd_test_like_frame(rows: int) -> pd.DataFrame:
    data: dict[str, object] = {
        column: np.zeros(rows, dtype=np.int64)
        for column in FEATURE_COLUMNS
    }
    data[CATEGORICAL_COLUMNS[0]] = ["tcp"] * rows
    data[CATEGORICAL_COLUMNS[1]] = ["http"] * rows
    data[CATEGORICAL_COLUMNS[2]] = ["SF"] * rows
    data["attack"] = ["normal"] * rows
    data["level"] = np.zeros(rows, dtype=np.int64)
    return pd.DataFrame(data)


def test_upload_accepts_kddtest_metadata_and_full_test_set_size() -> None:
    features = validate_upload_frame(_kdd_test_like_frame(22_544))

    assert len(features) == 22_544
    assert features.columns.tolist() == FEATURE_COLUMNS
    assert "attack" not in features
    assert "level" not in features


def test_upload_under_cap_keeps_all_rows_and_ignores_extra_columns() -> None:
    frame = _kdd_test_like_frame(5)
    frame["duration"] = np.arange(5)
    frame["comment"] = "ignored"

    features = validate_upload_frame(frame, max_rows=5)

    assert features["duration"].tolist() == [0, 1, 2, 3, 4]
    assert features.attrs["rows_uploaded"] == 5
    assert features.attrs["rows_analyzed"] == 5


def test_upload_over_cap_samples_deterministically_and_tracks_counts() -> None:
    frame = _kdd_test_like_frame(100)
    frame["duration"] = np.arange(100)

    first = validate_upload_frame(frame, max_rows=20)
    second = validate_upload_frame(frame, max_rows=20)

    assert len(first) == 20
    assert first.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(first, second)
    assert first.attrs["rows_uploaded"] == 100
    assert first.attrs["rows_analyzed"] == 20


def test_upload_rejects_more_than_25000_rows_with_clear_message() -> None:
    with pytest.raises(ValueError, match="maximum supported file is 25,000 rows"):
        validate_upload_frame(_kdd_test_like_frame(25_001))
