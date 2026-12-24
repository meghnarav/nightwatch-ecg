# apnea-ecg-fl

Minimal deep learning research project and one-page demo answering:

> **"How much minute-level sleep apnea detection performance do we lose under federated and differentially private training—and who pays for it?"**

## Architecture

```mermaid
flowchart LR
  ECG["Raw ECG (100 Hz)"] --> PP["Shared preprocess_signal (0.5-45 Hz + Quality Gate + Subject/Clinic Splits)"]
  PP --> C["Centralized: HRV LogReg / CNN1D / CNN1DBiLSTM / Temporal ±2m"]
  C --> SEL["Select Best Model & Threshold Strictly on Validation"]
  SEL --> FL["3-Clinic FL: centralized / local_only / fedavg / fedavg_personalized"]
  FL --> DP["DP Sweep (Opacus persistent accountant, window-level ε,δ + secure_mode)"]
  DP --> EV["Disaggregated Eval: Overall, Clinic, Group a/b/c, Subject (with & without rejected min)"]
  EV --> PL["results/privacy_vs_utility.png"]
  PP --> API["FastAPI (validated uploads, JSON export, structured logs)"]
  API --> DB["PostgreSQL (SQLAlchemy jobs)"]
  DB <--> W["Standalone Worker (FOR UPDATE SKIP LOCKED + lease/heartbeat)"]
  API --> UI["Next.js One-Page Light-Mode Demo"]
```

## Benchmark Tables (Populate via `backend/src/run_experiments.py`)

### 1. Centralized Model Selection (strictly on validation)

| Model | Val Score | Coverage % | F1 (Filtered) | F1 (All Min) | PR-AUC | ROC-AUC |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| HRV `LogisticRegression` (GroupKFold) | TBD | TBD | TBD | TBD | TBD | TBD |
| `CNN1DBaseline` (`cnn`) | TBD | TBD | TBD | TBD | TBD | TBD |
| `CNN1DBiLSTM` (`bilstm`) | TBD | TBD | TBD | TBD | TBD | TBD |
| `TemporalContextModel` (`temporal_context`, ±2 min) | TBD | TBD | TBD | TBD | TBD | TBD |

### 2. Federated & Personalization Comparison (mean ± std across seeds)

| Strategy | F1 (Filtered) | F1 (All Min) | Sensitivity | Specificity | PR-AUC | ROC-AUC |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `centralized` | TBD | TBD | TBD | TBD | TBD | TBD |
| `local_only` | TBD | TBD | TBD | TBD | TBD | TBD |
| `fedavg` | TBD | TBD | TBD | TBD | TBD | TBD |
| `fedavg_personalized` | TBD | TBD | TBD | TBD | TBD | TBD |

### 3. DP Sweep on `fedavg` (window-level ε, δ)

| Noise Multiplier | Overall ε (δ=1e-5) | `secure_mode` | F1 | PR-AUC | ROC-AUC | Coverage % |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` (non-DP) | ∞ | `false` | TBD | TBD | TBD | TBD |
| `0.5` | TBD | Logged | TBD | TBD | TBD | TBD |
| `1.0` | TBD | Logged | TBD | TBD | TBD | TBD |
| `2.0` | TBD | Logged | TBD | TBD | TBD | TBD |

See `results/privacy_vs_utility.png` for the utility-vs-epsilon curve with `group_a` / `group_b` / `group_c` breakdown.

## Dataset Download

Download [PhysioNet Apnea-ECG Database v1.0.0](https://physionet.org/content/apnea-ecg/1.0.0/)
into `data/raw/`:

```sh
mkdir -p data/raw
wget -r -N -c -np -nH --cut-dirs=3 -P data/raw \
  https://physionet.org/files/apnea-ecg/1.0.0/
```

## Quickstart

### Backend & Experiments (`backend/`)

```sh
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Preprocess (clears data/processed/ first, logs coverage %)
python src/preprocess.py --all --data-dir ../data/raw --output-dir ../data/processed

# 2. Run centralized comparison, FL study, and DP sweep (--synthetic for dry run)
python src/run_experiments.py --data-dir ../data/processed --output-dir ../results

# 3. Run release-gate tests
pytest -v tests/test_pipeline.py
```

### Docker Compose (`db` + `api` + `worker`)

```sh
docker compose up --build
```

### One-Page Demo (`frontend/`)

```sh
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000` to upload a 100 Hz `.csv`/`.npy` ECG (with explicit sample rate) or click **Load Sample**, monitor job status, inspect the overnight probability timeline with the locked validation threshold, review flagged minutes (**apnea minutes per scorable hour**), and export JSON.

## Limitations & Privacy Scope

- **No AHI fabrication:** This project reports **flagged apnea minutes per scorable hour** (`flagged_minutes / scorable_hours`), never AHI or Normal/Mild/Moderate/Severe diagnostic tiers. Subgroup comparisons use PhysioNet's published `a`/`b`/`c` record groups.
- **Window-level DP only:** Opacus DP-SGD logs `dp_scope: "window-level (protects individual 1-minute windows, NOT whole subjects)"` and explicitly records `secure_mode`. It does **not** guarantee subject/patient-level privacy.
- **Subject mapping:** `RECORD_TO_SUBJECT` in `backend/src/preprocess.py` must be verified against official PhysioNet metadata (age, sex, height, weight) before publishing benchmark numbers.
- **Dataset size:** Only 70 single-lead recordings (35 labeled training records).
- **Not for clinical use:** Research prototype only; not validated on wearables or arrhythmia patients.
