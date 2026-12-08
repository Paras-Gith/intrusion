# Explainable AI-Based Network Intrusion Detection System

A complete local intrusion-detection project that combines NSL-KDD classification,
five-class threat triage, TreeSHAP and LIME explanations, and a Flask dashboard.

## Project Overview

The system loads NSL-KDD network flows, preprocesses the 41 feature columns,
trains several machine-learning classifiers, and presents both the prediction
and the evidence behind it.

- Binary detection: Normal versus Attack
- Five-class analysis: Normal, DoS, Probe, R2L, and U2R
- Global and local explanations with TreeSHAP
- Local explanations with LIME
- Plain-English alert summaries
- Priority-based triage and defensive response guidance
- SQLite upload history
- Interactive detection summary charts

## Screenshots

### Upload flows

![image alt](https://github.com/Paras-Gith/intrusion/blob/d2282aa7d3a1566b019520e9186502086978a855/Screenshot%202026-12-08%20234643.png)

### Analysis results

![image alt](https://github.com/Paras-Gith/intrusion/blob/e660e3d1a591334d63148a5b9388b439b14134c1/an.png)

### Flow details and explanations

![image alt](https://github.com/Paras-Gith/intrusion/blob/e660e3d1a591334d63148a5b9388b439b14134c1/f1.png)
![image alt](https://github.com/Paras-Gith/intrusion/blob/e660e3d1a591334d63148a5b9388b439b14134c1/f2.png)
![image alt](https://github.com/Paras-Gith/intrusion/blob/e660e3d1a591334d63148a5b9388b439b14134c1/f3.png)


### Upload history

![image alt](https://github.com/Paras-Gith/intrusion/blob/e660e3d1a591334d63148a5b9388b439b14134c1/his.png)

### Detection summary

![image alt](https://github.com/Paras-Gith/intrusion/blob/07282dbae051f9d746a60c91db4627d7830d4c46/sum.png)

## Dashboard Features

- Upload a CSV containing the 41 NSL-KDD feature columns
- Analyze up to 25,000 flows and up to 10 MB per file
- View binary and five-class predictions
- Review confidence and priority levels
- Open per-flow TreeSHAP and LIME evidence
- Filter, paginate, and review ranked results
- Compare prediction distributions and daily attack counts
- Browse or delete previous uploads stored in SQLite
- Keep model analysis and uploaded flow data on the local machine

## Requirements

- Python 3.10 or newer
- Windows PowerShell
- The included `KDDTrain+_20Percent.txt` dataset
- A virtual environment for project dependencies

## Setup

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents activation:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the Project

### 1. Preprocess the dataset

```powershell
.\.venv\Scripts\python.exe -m src.preprocess
```

This creates the stratified train/test split, fitted preprocessing artifacts,
numeric scaling data, and explanation background data.

### 2. Train and evaluate classifiers

```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.evaluate
```

The training pipeline evaluates:

- Decision Tree
- Logistic Regression
- Random Forest
- XGBoost

Best binary and five-class models are saved in `models/`. Metrics and
confusion matrices are written to `reports/`.

### 3. Generate explanations

```powershell
.\.venv\Scripts\python.exe -m src.explain
.\.venv\Scripts\python.exe -m src.rules
```

TreeSHAP and LIME plots are generated under `reports/xai/`. Global SHAP plots
are also written to `reports/figures/`.

### 4. Start the Flask dashboard

```powershell
.\.venv\Scripts\python.exe -m app.app
```

Open <http://127.0.0.1:5000/>.

## Sample Data

The repository includes ready-made flow files:

- `sample_flows.csv`
- `data/samples/sample_normal_30.csv`
- `data/samples/sample_attack_types.csv`
- `data/samples/sample_attacks_30.csv`
- `data/samples/sample_mixed_100.csv`

Upload `sample_flows.csv` for a quick demonstration.

## Threat Triage

| Predicted class | Priority | Triage severity |
|---|---|---|
| Normal | P4 | Informational |
| Probe | P3 | Medium |
| DoS | P2 | High |
| R2L | P1 | Critical |
| U2R | P1 | Critical |

The priorities and response guidance are defensive recommendations only.
Model confidence does not prove that an incident is real. Verify evidence,
impact, and ownership before blocking traffic or changing accounts.

## NSL-KDD Feature Schema

Each upload must contain these 41 header names:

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
dst_host_srv_rerror_rate
```

Optional metadata columns such as `label`, `difficulty`, `attack`, or `level`
are ignored during inference.

## Storage and Generated Files

- Upload history: `data/history.sqlite3`
- Dashboard database helpers: `app/database.py`
- Trained models: `models/`
- Processed data: `data/processed/`
- Evaluation results: `reports/metrics.csv`
- Confusion matrices: `reports/figures/`
- Explanation plots: `reports/xai/`
- Dashboard screenshots: `docs/screenshots/`

## Tests

Run the full test suite from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Deployment

The repository includes `render.yaml` for deployment on Render. The hosted
version uses Gunicorn and restricts public resources. Do not upload real
network traffic, personal data, credentials, or sensitive information to a
public deployment.

## Safety Notice

This project is a decision-support tool for studying network intrusion
detection. It does not automatically block traffic or modify systems. Validate
every alert with additional network, host, and security logs.
