"""Local Flask dashboard for NSL-KDD intrusion predictions and explanations."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import gc
import json
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

import joblib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from flask import (
    Flask,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from lime.lime_tabular import LimeTabularExplainer
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from src.evaluate import CLASS_NAMES
from src.explain import class_explanation
from src.preprocess import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    OPTIONAL_METADATA_COLUMNS,
    transform_features,
)
from src.rules import THREAT_ASSESSMENTS, assess_threat, generate_alert

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "history.sqlite3"
GENERATED_DIR = Path(__file__).resolve().parent / "static" / "generated"
HOSTED_DEFAULTS = "PORT" in os.environ
MAX_UPLOAD_ROWS = int(
    os.environ.get("MAX_UPLOAD_ROWS", "2000" if HOSTED_DEFAULTS else "25000")
)
MAX_ROWS_PER_UPLOAD = 25_000
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "10"))
ANALYSIS_BATCH_SIZE = int(
    os.environ.get("SHAP_BATCH_SIZE", "50" if HOSTED_DEFAULTS else "500")
)
LIME_NUM_SAMPLES = int(
    os.environ.get("LIME_NUM_SAMPLES", "100" if HOSTED_DEFAULTS else "1000")
)
RESULTS_PAGE_SIZE = 100
OPTIONAL_UPLOAD_COLUMNS = OPTIONAL_METADATA_COLUMNS
_ASSET_CACHE: dict[str, Any] = {}


def _json_value(value: Any) -> Any:
    """Convert NumPy scalars into JSON-compatible Python values."""
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return value


def validate_upload_frame(
    frame: pd.DataFrame,
    max_rows: int = MAX_UPLOAD_ROWS,
) -> pd.DataFrame:
    """Validate a CSV and deterministically sample it to the configured cap."""
    frame = frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    missing = sorted(set(FEATURE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(
            "CSV is missing required feature columns: " + ", ".join(missing) + "."
        )
    if frame.empty:
        raise ValueError("The uploaded CSV contains no flow rows.")
    if len(frame) > MAX_ROWS_PER_UPLOAD:
        raise ValueError(
            f"The upload has {len(frame):,} rows; the maximum supported file is "
            f"{MAX_ROWS_PER_UPLOAD:,} rows."
        )

    features = frame[FEATURE_COLUMNS].copy()
    if features.isnull().any().any():
        columns = features.columns[features.isnull().any()].tolist()
        raise ValueError(f"CSV has missing values in columns: {', '.join(columns)}.")
    try:
        for column in NUMERIC_COLUMNS:
            features[column] = pd.to_numeric(
                features[column], errors="raise"
            ).astype(np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "CSV contains a non-numeric value in a numeric feature: "
            f"{error}"
        ) from error
    for column in CATEGORICAL_COLUMNS:
        features[column] = features[column].astype(str).str.strip()
        if features[column].eq("").any():
            raise ValueError(f"CSV contains an empty value in {column}.")
    rows_uploaded = len(features)
    if len(features) > max_rows:
        features = features.sample(n=max_rows, random_state=42).sort_index()
    features.attrs["rows_uploaded"] = rows_uploaded
    features.attrs["rows_analyzed"] = len(features)
    return features


@contextmanager
def _database_connection(
    database_path: Path,
) -> Generator[sqlite3.Connection, None, None]:
    """Open and reliably close a SQLite connection with transaction handling."""
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _initialize_database(database_path: Path) -> None:
    """Create the upload batch and per-flow history tables if needed."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with _database_connection(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_filename TEXT NOT NULL,
                created_at TEXT NOT NULL,
                flow_count INTEGER NOT NULL,
                rows_uploaded INTEGER NOT NULL DEFAULT 0,
                rows_analyzed INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS flows (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id INTEGER NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
                row_index INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                alert TEXT NOT NULL,
                raw_flow_json TEXT NOT NULL,
                shap_features_json TEXT NOT NULL,
                UNIQUE(batch_id, row_index)
            );
            CREATE INDEX IF NOT EXISTS idx_flows_created_at
                ON flows(created_at);
            CREATE INDEX IF NOT EXISTS idx_flows_prediction
                ON flows(prediction);
            """
        )
        batch_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(batches)").fetchall()
        }
        if "rows_uploaded" not in batch_columns:
            connection.execute(
                "ALTER TABLE batches ADD COLUMN rows_uploaded "
                "INTEGER NOT NULL DEFAULT 0"
            )
        if "rows_analyzed" not in batch_columns:
            connection.execute(
                "ALTER TABLE batches ADD COLUMN rows_analyzed "
                "INTEGER NOT NULL DEFAULT 0"
            )
        connection.execute(
            "UPDATE batches SET rows_uploaded = flow_count WHERE rows_uploaded = 0"
        )
        connection.execute(
            "UPDATE batches SET rows_analyzed = flow_count WHERE rows_analyzed = 0"
        )
        flow_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(flows)").fetchall()
        }
        if "detail_json" not in flow_columns:
            connection.execute("ALTER TABLE flows ADD COLUMN detail_json TEXT")


def _cached_asset(path: Path, loader: Any) -> Any:
    key = str(path.resolve())
    if key not in _ASSET_CACHE:
        if not path.is_file():
            raise FileNotFoundError(f"Dashboard model asset is missing: {path}")
        _ASSET_CACHE[key] = loader(path)
    return _ASSET_CACHE[key]


class IntrusionService:
    """Lazily load only the fitted assets used by dashboard requests."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.model_path = models_dir / "best_model.joblib"
        self.preprocessor_path = models_dir / "preprocessor.joblib"
        self.thresholds_path = models_dir / "feature_thresholds.json"
        self.background_path = models_dir / "shap_background.npy"
        self._tree_explainer: shap.TreeExplainer | None = None
        self._lime_explainer: LimeTabularExplainer | None = None
        self._feature_names: list[str] | None = None

    @property
    def model(self) -> Any:
        model = _cached_asset(self.model_path, joblib.load)
        if hasattr(model, "get_params") and "n_jobs" in model.get_params():
            model.set_params(n_jobs=1)
        return model

    @property
    def preprocessor(self) -> Any:
        return _cached_asset(self.preprocessor_path, joblib.load)

    @property
    def thresholds(self) -> dict[str, Any]:
        def load_json(path: Path) -> dict[str, Any]:
            with path.open("r", encoding="utf-8") as file:
                return json.load(file)

        return _cached_asset(self.thresholds_path, load_json)

    @property
    def background(self) -> np.ndarray:
        return _cached_asset(
            self.background_path,
            lambda path: np.load(path, allow_pickle=False),
        )

    @property
    def feature_names(self) -> list[str]:
        if self._feature_names is None:
            self._feature_names = list(self.preprocessor.get_feature_names_out())
        return self._feature_names

    @property
    def tree_explainer(self) -> shap.TreeExplainer:
        if self._tree_explainer is None:
            self._tree_explainer = shap.TreeExplainer(self.model)
        return self._tree_explainer

    @property
    def lime_explainer(self) -> LimeTabularExplainer:
        if self._lime_explainer is None:
            self._lime_explainer = LimeTabularExplainer(
                training_data=self.background,
                feature_names=self.feature_names,
                class_names=CLASS_NAMES,
                mode="classification",
                discretize_continuous=False,
                random_state=42,
            )
        return self._lime_explainer

    def prepare_upload(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Validate upload schema and normalize feature values for inference."""
        return validate_upload_frame(frame)

    def analyze(self, features: pd.DataFrame) -> list[dict[str, Any]]:
        """Predict and explain each flow, returning persistence-ready records."""
        records = []

        for start in range(0, len(features), ANALYSIS_BATCH_SIZE):
            batch = features.iloc[start : start + ANALYSIS_BATCH_SIZE]
            transformed = np.asarray(
                transform_features(batch, self.preprocessor),
                dtype=np.float32,
            )
            probabilities = np.asarray(self.model.predict_proba(transformed))
            prediction_indices = np.argmax(probabilities, axis=1)
            shap_explanation = self.tree_explainer(
                transformed, check_additivity=False
            )
            shap_values = np.asarray(shap_explanation.values)
            transformed_values = np.asarray(transformed, dtype=float)

            for batch_offset, predicted_index in enumerate(prediction_indices):
                feature_position = start + batch_offset
                row_index = int(features.index[feature_position])
                predicted_index = int(predicted_index)
                predicted_class = CLASS_NAMES[predicted_index]
                confidence = float(probabilities[batch_offset, predicted_index])
                class_values = shap_values[batch_offset, :, predicted_index]
                top_indices = np.argsort(np.abs(class_values))[-3:][::-1]
                shap_features = [
                    {
                        "feature": self.feature_names[index],
                        "shap_value": float(class_values[index]),
                        "transformed_value": float(
                            transformed_values[batch_offset, index]
                        ),
                    }
                    for index in top_indices
                ]
                raw_flow = {
                    str(name): _json_value(value)
                    for name, value in features.iloc[feature_position].to_dict().items()
                }
                alert = generate_alert(
                    predicted_class,
                    confidence,
                    shap_features,
                    raw_flow,
                    self.thresholds,
                )
                records.append(
                    {
                        "row_index": row_index,
                        "prediction": predicted_class,
                        "confidence": confidence,
                        "alert": alert,
                        "raw_flow_json": json.dumps(raw_flow, allow_nan=False),
                        "shap_features_json": json.dumps(shap_features),
                    }
                )
            del (
                batch,
                transformed,
                probabilities,
                prediction_indices,
                shap_explanation,
                shap_values,
                transformed_values,
            )
            gc.collect()
        return records

    def explain_flow(
        self, raw_flow: dict[str, Any], generated_dir: Path, flow_id: int
    ) -> dict[str, Any]:
        """Create local TreeSHAP and LIME charts for a stored prediction."""
        frame = pd.DataFrame([raw_flow], columns=FEATURE_COLUMNS)
        transformed = np.asarray(
            transform_features(frame, self.preprocessor),
            dtype=np.float32,
        )
        probabilities = np.asarray(self.model.predict_proba(transformed))[0]
        predicted_index = int(np.argmax(probabilities))
        shap_result = self.tree_explainer(transformed, check_additivity=False)
        selected = class_explanation(
            shap_result, 0, predicted_index, self.feature_names
        )

        generated_dir.mkdir(parents=True, exist_ok=True)
        chart_token = uuid.uuid4().hex
        shap_filename = f"flow_{flow_id}_{chart_token}_shap.png"
        lime_filename = f"flow_{flow_id}_{chart_token}_lime.png"

        shap.plots.waterfall(selected, max_display=12, show=False)
        figure = plt.gcf()
        figure.tight_layout()
        figure.savefig(
            generated_dir / shap_filename,
            dpi=100,
            bbox_inches="tight",
        )
        plt.close(figure)

        lime_result = self.lime_explainer.explain_instance(
            transformed[0],
            self.model.predict_proba,
            labels=(predicted_index,),
            num_features=12,
            num_samples=LIME_NUM_SAMPLES,
        )
        lime_entries = lime_result.as_list(label=predicted_index)
        lime_entries.sort(key=lambda item: abs(item[1]))
        lime_entries = lime_entries[-12:]
        lime_labels = [entry[0] for entry in lime_entries]
        lime_weights = [float(entry[1]) for entry in lime_entries]
        colors = ["#c0392b" if weight < 0 else "#228b22" for weight in lime_weights]
        figure, axis = plt.subplots(figsize=(10, max(4, len(lime_entries) * 0.38)))
        axis.barh(lime_labels, lime_weights, color=colors)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set(
            xlabel="LIME contribution to predicted class",
            title="Local LIME explanation",
        )
        figure.tight_layout()
        figure.savefig(
            generated_dir / lime_filename,
            dpi=100,
            bbox_inches="tight",
        )
        plt.close(figure)

        shap_order = np.argsort(np.abs(selected.values))[-12:][::-1]
        shap_entries = [
            {
                "feature": self.feature_names[index],
                "shap_value": float(selected.values[index]),
                "transformed_value": float(transformed[0, index]),
            }
            for index in shap_order
        ]
        return {
            "shap_filename": shap_filename,
            "lime_filename": lime_filename,
            "shap_features": shap_entries,
            "lime_features": [
                {"feature": label, "weight": weight}
                for label, weight in lime_entries[::-1]
            ],
        }


def create_app(config: dict[str, Any] | None = None) -> Flask:
    """Create the configured Flask application and initialize local assets."""
    app = Flask(__name__)
    database_env = os.environ.get("DB_PATH")
    database_path = Path(database_env) if database_env else DEFAULT_DATABASE_PATH
    if not database_path.is_absolute():
        database_path = PROJECT_ROOT / database_path
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(32)),
        DATABASE_PATH=database_path,
        MODELS_DIR=DEFAULT_MODELS_DIR,
        MAX_CONTENT_LENGTH=int(MAX_UPLOAD_MB * 1024 * 1024),
        GENERATED_DIR=GENERATED_DIR,
    )
    if config:
        app.config.update(config)

    _initialize_database(Path(app.config["DATABASE_PATH"]))
    app.extensions["intrusion_service"] = IntrusionService(Path(app.config["MODELS_DIR"]))
    Path(app.config["GENERATED_DIR"]).mkdir(parents=True, exist_ok=True)

    @app.errorhandler(RequestEntityTooLarge)
    def uploaded_file_too_large(_: RequestEntityTooLarge) -> tuple[str, int]:
        return render_template(
            "upload.html",
            error=f"Upload exceeds the {MAX_UPLOAD_MB:g} MB limit.",
        ), 413

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/")
    def upload_page():
        return render_template("upload.html")

    @app.post("/upload")
    def upload_csv():
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            return render_template("upload.html", error="Choose a CSV file to upload."), 400
        if Path(uploaded.filename).suffix.lower() != ".csv":
            return render_template("upload.html", error="The uploaded file must be a .csv."), 400

        try:
            frame = pd.read_csv(
                uploaded.stream,
                dtype={column: np.float32 for column in NUMERIC_COLUMNS},
            )
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
            return render_template(
                "upload.html",
                error=f"Could not read the CSV: {error}",
            ), 400

        service: IntrusionService = app.extensions["intrusion_service"]
        try:
            features = service.prepare_upload(frame)
            records = service.analyze(features)
        except ValueError as error:
            return render_template("upload.html", error=str(error)), 400

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        original_name = secure_filename(Path(uploaded.filename).name) or "upload.csv"
        database_path = Path(app.config["DATABASE_PATH"])
        rows_uploaded = int(features.attrs["rows_uploaded"])
        rows_analyzed = int(features.attrs["rows_analyzed"])
        with _database_connection(database_path) as connection:
            cursor = connection.execute(
                "INSERT INTO batches "
                "(source_filename, created_at, flow_count, rows_uploaded, rows_analyzed) "
                "VALUES (?, ?, ?, ?, ?)",
                (original_name, created_at, rows_analyzed, rows_uploaded, rows_analyzed),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return an ID for the new upload batch.")
            batch_id = cursor.lastrowid
            connection.executemany(
                """
                INSERT INTO flows (
                    batch_id, row_index, created_at, prediction, confidence,
                    alert, raw_flow_json, shap_features_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        batch_id,
                        record["row_index"],
                        created_at,
                        record["prediction"],
                        record["confidence"],
                        record["alert"],
                        record["raw_flow_json"],
                        record["shap_features_json"],
                    )
                    for record in records
                ],
            )
        del records, features, frame
        gc.collect()
        flash(f"Analyzed {rows_analyzed} flow(s) from {original_name}.", "success")
        return redirect(url_for("batch_results", batch_id=batch_id))

    @app.get("/results/<int:batch_id>")
    def batch_results(batch_id: int):
        with _database_connection(Path(app.config["DATABASE_PATH"])) as connection:
            batch = connection.execute(
                "SELECT * FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if batch is None:
                abort(404)
            page_count = max(
                1,
                (int(batch["flow_count"]) + RESULTS_PAGE_SIZE - 1)
                // RESULTS_PAGE_SIZE,
            )
            page = request.args.get("page", default=1, type=int)
            page = min(max(page, 1), page_count)
            priority_order = "CASE prediction " + " ".join(
                f"WHEN '{prediction}' THEN {assessment['priority_rank']}"
                for prediction, assessment in THREAT_ASSESSMENTS.items()
            ) + " ELSE 99 END"
            flows = connection.execute(
                "SELECT id, row_index, prediction, confidence, alert "
                f"FROM flows WHERE batch_id = ? ORDER BY {priority_order}, "
                "confidence DESC, row_index LIMIT ? OFFSET ?",
                (batch_id, RESULTS_PAGE_SIZE, (page - 1) * RESULTS_PAGE_SIZE),
            ).fetchall()
            assessed_flows = [
                {**dict(flow), "assessment": assess_threat(flow["prediction"])}
                for flow in flows
            ]
        return render_template(
            "results.html",
            batch=batch,
            flows=assessed_flows,
            page=page,
            page_count=page_count,
        )

    @app.get("/flow/<int:flow_id>")
    def flow_detail(flow_id: int):
        with _database_connection(Path(app.config["DATABASE_PATH"])) as connection:
            flow = connection.execute(
                "SELECT * FROM flows WHERE id = ?", (flow_id,)
            ).fetchone()
        if flow is None:
            abort(404)

        generated_dir = Path(app.config["GENERATED_DIR"])
        detail = json.loads(flow["detail_json"]) if flow["detail_json"] else None
        if detail is not None and not all(
            (generated_dir / detail[name]).is_file()
            for name in ("shap_filename", "lime_filename")
        ):
            detail = None
        if detail is None:
            service: IntrusionService = app.extensions["intrusion_service"]
            detail = service.explain_flow(
                json.loads(flow["raw_flow_json"]),
                generated_dir,
                flow_id,
            )
            with _database_connection(Path(app.config["DATABASE_PATH"])) as connection:
                connection.execute(
                    "UPDATE flows SET detail_json = ? WHERE id = ?",
                    (json.dumps(detail), flow_id),
                )
        return render_template(
            "detail.html",
            flow=flow,
            assessment=assess_threat(flow["prediction"]),
            detail=detail,
            raw_flow=json.loads(flow["raw_flow_json"]),
        )

    @app.get("/history")
    def history():
        with _database_connection(Path(app.config["DATABASE_PATH"])) as connection:
            batches = connection.execute(
                "SELECT b.*, "
                "(SELECT COUNT(*) FROM flows f WHERE f.batch_id = b.id) AS saved_count "
                "FROM batches b ORDER BY b.created_at DESC LIMIT 100"
            ).fetchall()
        return render_template("history.html", batches=batches)

    @app.post("/history/<int:batch_id>/delete")
    def delete_batch(batch_id: int):
        with _database_connection(Path(app.config["DATABASE_PATH"])) as connection:
            batch = connection.execute(
                "SELECT source_filename FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if batch is None:
                abort(404)
            flow_ids = [
                row["id"]
                for row in connection.execute(
                    "SELECT id FROM flows WHERE batch_id = ?", (batch_id,)
                ).fetchall()
            ]
            connection.execute("DELETE FROM batches WHERE id = ?", (batch_id,))

        generated_dir = Path(app.config["GENERATED_DIR"])
        image_cleanup_failed = False
        for flow_id in flow_ids:
            for plot_type in ("shap", "lime"):
                for image_path in generated_dir.glob(
                    f"flow_{flow_id}_*_{plot_type}.png"
                ):
                    try:
                        image_path.unlink()
                    except FileNotFoundError:
                        continue
                    except OSError as error:
                        current_app.logger.warning(
                            "Could not remove generated flow chart %s: %s",
                            image_path,
                            error,
                        )
                        image_cleanup_failed = True

        if image_cleanup_failed:
            flash(
                f"Deleted {batch['source_filename']} and its saved flows, "
                "but some generated charts could not be removed.",
                "warning",
            )
        else:
            flash(
                f"Deleted {batch['source_filename']} and {len(flow_ids)} saved flow(s).",
                "success",
            )
        return redirect(url_for("history"))

    @app.get("/summary")
    def summary():
        with _database_connection(Path(app.config["DATABASE_PATH"])) as connection:
            distribution_rows = connection.execute(
                "SELECT prediction, COUNT(*) AS count FROM flows "
                "GROUP BY prediction"
            ).fetchall()
            alert_rows = connection.execute(
                "SELECT date(created_at) AS day, COUNT(*) AS count FROM flows "
                "WHERE prediction != 'Normal' "
                "AND date(created_at) >= date('now', '-29 days') "
                "GROUP BY date(created_at) ORDER BY day"
            ).fetchall()
            total_flows = connection.execute(
                "SELECT COUNT(*) FROM flows"
            ).fetchone()[0]
            attack_flows = connection.execute(
                "SELECT COUNT(*) FROM flows WHERE prediction != 'Normal'"
            ).fetchone()[0]
        distribution = {name: 0 for name in CLASS_NAMES}
        distribution.update({row["prediction"]: row["count"] for row in distribution_rows})
        critical_flows = sum(
            distribution[name]
            for name, assessment in THREAT_ASSESSMENTS.items()
            if assessment["severity"] == "Critical"
        )
        high_flows = sum(
            distribution[name]
            for name, assessment in THREAT_ASSESSMENTS.items()
            if assessment["severity"] == "High"
        )
        return render_template(
            "summary.html",
            class_names=CLASS_NAMES,
            class_counts=[distribution[name] for name in CLASS_NAMES],
            distribution=distribution,
            alert_days=[row["day"] for row in alert_rows],
            alert_counts=[row["count"] for row in alert_rows],
            total_flows=total_flows,
            attack_flows=attack_flows,
            critical_flows=critical_flows,
            high_flows=high_flows,
        )

    return app


if __name__ == "__main__":
    port_is_set = "PORT" in os.environ
    create_app().run(
        host="0.0.0.0" if port_is_set else "127.0.0.1",
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
