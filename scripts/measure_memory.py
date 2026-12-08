"""Exercise upload and explanation routes while sampling this process's peak RSS."""

from __future__ import annotations

import io
import os
import sqlite3
import sys
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    os.environ["PORT"] = os.environ.get("PORT", "8000")
    os.environ["MAX_UPLOAD_ROWS"] = "2000"
    os.environ["MAX_UPLOAD_MB"] = "10"
    os.environ["SHAP_BATCH_SIZE"] = "50"
    os.environ["LIME_NUM_SAMPLES"] = "100"

    process = psutil.Process()
    peak_rss = 0
    stop_monitor = threading.Event()

    def monitor_memory() -> None:
        nonlocal peak_rss
        while not stop_monitor.is_set():
            try:
                peak_rss = max(peak_rss, process.memory_info().rss)
            except psutil.NoSuchProcess:
                return
            time.sleep(0.05)

    monitor = threading.Thread(target=monitor_memory, daemon=True)
    monitor.start()

    try:
        import pandas as pd

        from app.app import create_app
        from src.preprocess import ALL_COLUMNS, FEATURE_COLUMNS

        source = pd.read_csv(
            PROJECT_ROOT / "KDDTrain+_20Percent.txt",
            header=None,
            names=ALL_COLUMNS,
            nrows=2_200,
        )[FEATURE_COLUMNS]
        if len(source) < 2_200:
            raise RuntimeError("The included NSL-KDD file has fewer than 2,200 rows.")

        with tempfile.TemporaryDirectory(prefix="intrusion-memory-") as temp_dir:
            temp_path = Path(temp_dir)
            database_path = temp_path / "history.sqlite3"
            models_dir = Path(
                os.environ.get("IDS_MODELS_DIR", PROJECT_ROOT / "models")
            )
            app = create_app(
                {
                    "TESTING": True,
                    "DATABASE_PATH": database_path,
                    "GENERATED_DIR": temp_path / "generated",
                    "MODELS_DIR": models_dir,
                }
            )
            client = app.test_client()
            health = client.get("/health")
            if health.status_code != 200 or health.get_json() != {"status": "ok"}:
                raise RuntimeError("The health endpoint did not return status ok.")
            print(f"RSS after app setup: {process.memory_info().rss / 1024**2:.2f} MB")
            service = app.extensions["intrusion_service"]
            for asset_name in ("model", "preprocessor", "thresholds", "background"):
                getattr(service, asset_name)
                print(
                    f"RSS after loading {asset_name}: "
                    f"{process.memory_info().rss / 1024**2:.2f} MB"
                )
            service.tree_explainer
            print(
                f"RSS after creating TreeExplainer: "
                f"{process.memory_info().rss / 1024**2:.2f} MB"
            )

            small_csv = source.iloc[:2_000].to_csv(index=False).encode("utf-8")
            small_upload = client.post(
                "/upload",
                data={"file": (io.BytesIO(small_csv), "flows_2000.csv")},
                content_type="multipart/form-data",
                follow_redirects=False,
            )
            if small_upload.status_code != 302:
                raise RuntimeError(
                    f"2,000-row upload failed ({small_upload.status_code}): "
                    f"{small_upload.get_data(as_text=True)}"
                )
            small_results = client.get(small_upload.headers["Location"])
            if small_results.status_code != 200:
                raise RuntimeError("Could not load results for the 2,000-row upload.")
            print(f"RSS after 2,000-row upload: {process.memory_info().rss / 1024**2:.2f} MB")

            large_csv = source.to_csv(index=False).encode("utf-8")
            large_upload = client.post(
                "/upload",
                data={"file": (io.BytesIO(large_csv), "flows_over_cap.csv")},
                content_type="multipart/form-data",
                follow_redirects=False,
            )
            if large_upload.status_code != 302:
                raise RuntimeError(
                    f"Over-cap upload failed: {large_upload.status_code}"
                )
            large_results = client.get(large_upload.headers["Location"])
            if (
                large_results.status_code != 200
                or b"random sample of 2,000" not in large_results.data
            ):
                raise RuntimeError("The over-cap upload did not show its sample warning.")
            with closing(sqlite3.connect(database_path)) as connection:
                uploaded, analyzed = connection.execute(
                    "SELECT rows_uploaded, rows_analyzed FROM batches "
                    "WHERE source_filename = ?",
                    ("flows_over_cap.csv",),
                ).fetchone()
                flow_id = connection.execute(
                    "SELECT id FROM flows ORDER BY id LIMIT 1"
                ).fetchone()[0]
            if (uploaded, analyzed) != (2_200, 2_000):
                raise RuntimeError(
                    f"Unexpected sampled counts: uploaded={uploaded}, analyzed={analyzed}"
                )
            print(f"RSS after sampled upload: {process.memory_info().rss / 1024**2:.2f} MB")

            details = client.get(f"/flow/{flow_id}")
            if details.status_code != 200:
                raise RuntimeError("The flow Details page failed.")
            history = client.get("/history")
            summary = client.get("/summary")
            if history.status_code != 200 or b"random sample" not in history.data:
                raise RuntimeError("History did not show the sampling note.")
            if summary.status_code != 200:
                raise RuntimeError("The Summary page failed.")
            print(f"RSS after Details, History, Summary: {process.memory_info().rss / 1024**2:.2f} MB")
    finally:
        stop_monitor.set()
        monitor.join()

    peak_rss = max(peak_rss, process.memory_info().rss)
    print(f"Peak RSS: {peak_rss / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()
