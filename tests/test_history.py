"""Tests for deleting individual dashboard history batches."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import app.app as dashboard
from app.app import _database_connection, create_app


def test_health_route_does_not_load_model_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        dashboard,
        "_cached_asset",
        lambda *args: pytest.fail(
            f"health route loaded a model asset: {args!r}"
        ),
    )
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": tmp_path / "health.sqlite3",
            "GENERATED_DIR": tmp_path / "generated",
        }
    )

    response = app.test_client().get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_database_migration_adds_upload_counts_and_detail_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        dashboard,
        "IntrusionService",
        lambda *args: object() if not args else object(),
    )
    database_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_filename TEXT NOT NULL,
                created_at TEXT NOT NULL,
                flow_count INTEGER NOT NULL
            );
            CREATE TABLE flows (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id INTEGER NOT NULL,
                row_index INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                alert TEXT NOT NULL,
                raw_flow_json TEXT NOT NULL,
                shap_features_json TEXT NOT NULL
            );
            INSERT INTO batches (source_filename, created_at, flow_count)
            VALUES ('legacy.csv', '2026-11-29T00:00:00+00:00', 7);
            """
        )

    create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": database_path,
            "GENERATED_DIR": tmp_path / "generated",
        }
    )

    with sqlite3.connect(database_path) as connection:
        batch_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(batches)")
        }
        flow_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(flows)")
        }
        batch = connection.execute(
            "SELECT rows_uploaded, rows_analyzed FROM batches WHERE id = 1"
        ).fetchone()

    assert {"rows_uploaded", "rows_analyzed"} <= batch_columns
    assert "detail_json" in flow_columns
    assert batch == (7, 7)


def test_delete_batch_removes_only_selected_history_and_charts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        dashboard,
        "IntrusionService",
        lambda *args: object() if not args else object(),
    )
    database_path = tmp_path / "history.sqlite3"
    generated_dir = tmp_path / "generated"
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": database_path,
            "GENERATED_DIR": generated_dir,
        }
    )

    with _database_connection(database_path) as connection:
        delete_batch_id = connection.execute(
            "INSERT INTO batches (source_filename, created_at, flow_count) "
            "VALUES (?, ?, ?)",
            ("to-delete.csv", "2026-11-15T00:00:00+00:00", 1),
        ).lastrowid
        keep_batch_id = connection.execute(
            "INSERT INTO batches (source_filename, created_at, flow_count) "
            "VALUES (?, ?, ?)",
            ("keep.csv", "2026-11-15T00:01:00+00:00", 1),
        ).lastrowid
        delete_flow_id = connection.execute(
            """
            INSERT INTO flows (
                batch_id, row_index, created_at, prediction, confidence,
                alert, raw_flow_json, shap_features_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                delete_batch_id,
                0,
                "2026-11-15T00:00:00+00:00",
                "DoS",
                0.9,
                "test alert",
                "{}",
                "[]",
            ),
        ).lastrowid
        keep_flow_id = connection.execute(
            """
            INSERT INTO flows (
                batch_id, row_index, created_at, prediction, confidence,
                alert, raw_flow_json, shap_features_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                keep_batch_id,
                0,
                "2026-11-15T00:01:00+00:00",
                "Normal",
                0.9,
                "test alert",
                "{}",
                "[]",
            ),
        ).lastrowid

    delete_shap = generated_dir / (
        f"flow_{delete_flow_id}_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_shap.png"
    )
    delete_lime = generated_dir / (
        f"flow_{delete_flow_id}_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_lime.png"
    )
    keep_shap = generated_dir / (
        f"flow_{keep_flow_id}_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb_shap.png"
    )
    delete_shap.write_bytes(b"chart")
    delete_lime.write_bytes(b"chart")
    keep_shap.write_bytes(b"chart")

    with app.test_client() as client:
        history = client.get("/history")
        assert history.status_code == 200
        assert b">Delete</button>" in history.data
        assert b"confirm(" in history.data

        response = client.post(f"/history/{delete_batch_id}/delete")
        assert response.status_code == 302
        assert response.headers["Location"].endswith("/history")
        assert client.post("/history/999999/delete").status_code == 404

    with _database_connection(database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM batches WHERE id = ?", (delete_batch_id,)
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM flows WHERE batch_id = ?", (delete_batch_id,)
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM batches WHERE id = ?", (keep_batch_id,)
        ).fetchone()[0] == 1
        assert connection.execute(
            "SELECT COUNT(*) FROM flows WHERE id = ?", (keep_flow_id,)
        ).fetchone()[0] == 1

    assert not delete_shap.exists()
    assert not delete_lime.exists()
    assert keep_shap.exists()
