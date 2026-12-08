# Explainable AI-Based Network Intrusion Detection

An end-to-end local intrusion-detection project using NSL-KDD,
Decision Tree/Logistic Regression/Random Forest/XGBoost, TreeSHAP, LIME, and a
Flask dashboard.

## Requirements

- Python 3.10 or newer
- Windows PowerShell commands below (other shells can use their virtual-environment activation command)
- The included `KDDTrain+_20Percent.txt` file in the project root

All Python packages should be installed in the project virtual environment.
Bootstrap 5 and Chart.js are loaded from their CDNs by the dashboard; the model,
uploaded flow data, explanations, and SQLite history remain local.

## Setup

From the project root:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, run commands with
`.\.venv\Scripts\python.exe` instead of activating the environment.

## Run the project phases

### 1. Preprocess the dataset

The preprocessing script loads the headerless `KDDTrain+_20Percent.txt` file
from the project root. It validates the 43-column NSL-KDD schema, creates a
stratified 80/20 split using seed 42, one-hot encodes the categorical fields,
and fits numeric scaling on training rows only.

```powershell
python -m src.preprocess
```

Outputs:

- `data/processed/splits.joblib`
- `models/preprocessor.joblib`
- `models/encoder.joblib`
- `models/scaler.joblib`

### 2. Train and evaluate classifiers

```powershell
python -m src.train
```

This trains Decision Tree, Logistic Regression, Random Forest, and XGBoost for
binary and five-class prediction. Model choice uses validation macro F1; the
held-out test split is used for reported metrics. The best five-class classifier
is saved as `models/best_model.joblib`; the best binary model is
`models/best_binary_model.joblib`.

Outputs include model files, `reports/metrics.csv`,
`reports/model_selection.json`, `reports/validation_scores.json`, and
eight confusion-matrix plots under `reports/figures/`.

To recreate evaluation results without retraining:

```powershell
python -m src.evaluate
```

### 3. Generate TreeSHAP and LIME explanations

```powershell
python -m src.explain
```

The default run explains row 0. To select a different row:

```powershell
python -m src.explain --row-index 2
```

To explain a headered CSV, provide all 41 feature columns:

```powershell
python -m src.explain --flow-csv .\my-flow.csv --row-index 0
```

Generated plots and JSON are written to `reports/xai/`. The script also
measures top-three-SHAP-feature masking flips and average TreeSHAP/LIME latency.

### 4. Generate a plain-English rule alert

```powershell
python -m src.rules
```

The default uses the explanation for row 0. For a different dataset row, first
generate its explanation, then pass the matching report:

```powershell
python -m src.explain --row-index 2
python -m src.rules --explanation .\reports\xai\flow_2_explanation.json --top-k 5
```

For a custom CSV, pass the same CSV to both commands. The rule thresholds are
quartiles calculated from the training partition and saved to
`models/feature_thresholds.json`.

### 5. Start the dashboard

Run Phases 1–4 at least once, then start the app:

```powershell
python -m app.app
```

Open <http://127.0.0.1:5000>. The app accepts headered CSVs with the 41 feature
columns; optional `label`/`difficulty` or `attack`/`level` metadata columns are
ignored. Uploads are limited to 25,000 rows and 10 MB; TreeSHAP analysis runs in
500-flow batches and results are paginated 100 rows at a time. This supports the
22,544-flow `KDDTest.csv` format. Results and flow history are stored in the
local `data/history.sqlite3` database.

Dashboard pages:

- Upload flows and view prediction, confidence, and alert
- Review class-based threat severity, response guidance, and priority-sorted results
- Open flow details with a TreeSHAP waterfall and LIME chart
- Use the graph zoom controls on summary and flow-detail visualizations
- Browse prior uploads from SQLite history and delete individual upload batches
- View prediction distribution, daily attack-alert counts, and critical/high-priority totals

Threat triage is advisory and based on the predicted class: U2R and R2L are
Critical/P1, DoS is High/P2, Probe is Medium/P3, and Normal is Informational/P4.
Results sort by priority, then model confidence. The suggested actions are
class-specific defensive next steps; verify evidence and impact before acting.
Model confidence does not establish that an incident is real, and the dashboard
does not automatically block traffic or change accounts.

## Live demo / Deploy on Render

The repository includes a Render Blueprint in `render.yaml`. The free service
uses one Gunicorn worker and thread, 2,000 analyzed rows per upload, a 10 MB
file limit, 50-flow SHAP batches, and 100 LIME perturbation samples when a
Details page is opened. Upload files may contain up to 25,000 rows. Larger
uploads are rejected; files between the hosted 2,000-row cap and 25,000 rows
are accepted and deterministically sampled with seed 42. The results and
History pages explain when a sample was used. Run locally to analyze the full
file (up to 25,000 rows). Try the included [sample_flows.csv](./sample_flows.csv)
in the demo.

The trained model artifacts and processed split currently total less than
80 MB, so the Render build only installs `requirements.txt`; it does not retrain
the models. Health checks use `/health`, which does not load model files.

Do not upload real network traffic, personal data, credentials, or other
sensitive data to the public demo. Render's free filesystem is ephemeral:
SQLite upload history and generated explanation images reset when the service
restarts or is redeployed. Set `DB_PATH` only if you have configured a
persistent disk on a plan that supports one.

### 6. Run tests and generate report assets

```powershell
python -m pytest
python -m src.generate_report
```

For the memory/load check on a development machine, install
`requirements-dev.txt` and run `python scripts/measure_memory.py`.

The report generator refreshes the metrics table and confusion matrices, global
and local SHAP plots, LIME plot, fidelity/latency measurements, rule alert, and
`reports/project_report.json`. It does not retrain the classifiers.

## Dataset schema and label mapping

The file is headerless. Its 43 columns are the 41 network-flow features below,
followed by `label` and `difficulty`:

```text
duration, protocol_type, service, flag, src_bytes, dst_bytes, land,
wrong_fragment, urgent, hot, num_failed_logins, logged_in, num_compromised,
root_shell, su_attempted, num_root, num_file_creations, num_shells,
num_access_files, num_outbound_cmds, is_host_login, is_guest_login, count,
srv_count, serror_rate, srv_serror_rate, rerror_rate, srv_rerror_rate,
same_srv_rate, diff_srv_rate, srv_diff_host_rate, dst_host_count,
dst_host_srv_count, dst_host_same_srv_rate, dst_host_diff_srv_rate,
dst_host_same_src_port_rate, dst_host_srv_diff_host_rate,
dst_host_serror_rate, dst_host_srv_serror_rate, dst_host_rerror_rate,
dst_host_srv_rerror_rate, label, difficulty
```

Categorical fields are `protocol_type`, `service`, and `flag`. Attack labels are
grouped into `Normal`, `DoS`, `Probe`, `R2L`, and `U2R`; binary targets use
`0 = Normal`, `1 = Attack`. The fitted encoder ignores unseen categorical
values during inference.

## Screenshots for a project report

1. Start the Flask app and capture the upload page.
2. Upload a headered CSV containing one or more flows and capture the results
   table.
3. Open a flow’s Details page and capture the TreeSHAP, LIME, and alert panels.
4. Capture the History and Summary pages.
5. Include generated evaluation and XAI images from `reports/figures/` and
   `reports/xai/`.
