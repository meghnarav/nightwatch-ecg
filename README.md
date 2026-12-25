# apnea-ecg-fl

Minimal deep learning research project and one-page demo prototype answering:

> **"How much minute-level sleep apnea detection performance do we lose under federated and differentially private training—and who pays for it?"**

## Architecture

```mermaid
flowchart LR
  ECG["Raw ECG (100 Hz)"] --> PP["Shared preprocess_signal (0.5-45 Hz + Quality Gate + Subject/Clinic Splits)"]
  PP --> M1["run_milestone1: subject_map.json + folds.json + HRV LogReg"]
  M1 --> C["Centralized: HRV LogReg / CNN1D / CNN1DBiLSTM / Temporal ±2m"]
  C --> SEL["Select Best Model Strictly on Validation (mean within-rec ROC-AUC)"]
  SEL --> FL["3-Clinic FL: centralized / local_only / fedavg / fedavg_personalized"]
  FL --> DP["DP Sweep (Opacus persistent accountant, window-level ε,δ + secure_mode)"]
  DP --> EV["Disaggregated Eval: Overall, Clinic, Group a/b/c, Subject (filtered & all min)"]
  EV --> PL["results/experiments_clean/privacy_vs_utility.png"]
  PP --> API["FastAPI (validated uploads, JSON export, structured logs)"]
  API --> DB["PostgreSQL (SQLAlchemy jobs)"]
  DB <--> W["Standalone Worker (FOR UPDATE SKIP LOCKED + lease/heartbeat)"]
  API --> UI["Next.js One-Page Light-Mode Demo"]
```

## 6-Fold Subject-Grouped CV Results (`dl-rebuild`, seed=42)

Stratified across 24 suspected subject groups (`6` folds × `4` test groups, zero suspected-subject overlap; mean ± std across `n=6` folds). Numbers pulled directly from `results/dl_cv/summary_*_seed_42.json` (Round 1) and `results/dl_cv_v2/summary_*_seed_42.json` (Round 2, commit `4cd5413`):

| Model | Round | `within_record_auc` | `within_record_pr_auc` | `ahi_mae` (min/hr) | Pooled `roc_auc` | Pooled `f1` | Pooled `sensitivity` | Pooled `specificity` | Pooled `accuracy` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rr_baseline` (RR + EDR LogReg) | R1 | 0.7169 ± 0.0646 | 0.5295 ± 0.1651 | 23.5255 ± 13.1154 | **0.7250 ± 0.0966** | **0.5476 ± 0.1318** | **0.7900 ± 0.1651** | 0.4919 ± 0.2905 | 0.5532 ± 0.1825 |
| `resnet1d` (1-min raw ECG) | R1 | 0.6968 ± 0.0751 | 0.5460 ± 0.1768 | **17.6660 ± 2.7516** | 0.6557 ± 0.1142 | 0.4258 ± 0.2869 | 0.5185 ± 0.3556 | 0.6155 ± 0.2561 | 0.6608 ± 0.0682 |
| `resnet1d` (1-min raw ECG) | R2 | **0.7288 ± 0.0839** | **0.5696 ± 0.1663** | 21.4160 ± 7.2655 | 0.5978 ± 0.1383 | 0.3808 ± 0.2813 | 0.4600 ± 0.3564 | 0.6087 ± 0.2789 | 0.6120 ± 0.1260 |
| `cnn_bilstm` (5-min context) | R1 | 0.7282 ± 0.1037 | 0.5412 ± 0.2041 | 18.8828 ± 5.4778 | 0.6590 ± 0.1133 | 0.4632 ± 0.2370 | 0.5395 ± 0.3151 | 0.6724 ± 0.2414 | **0.6659 ± 0.0831** |
| `cnn_bilstm` (5-min context) | R2 | 0.6964 ± 0.0984 | 0.5340 ± 0.1954 | 20.3415 ± 5.9703 | 0.5891 ± 0.1416 | 0.3663 ± 0.2505 | 0.3833 ± 0.3045 | **0.6935 ± 0.2233** | 0.6365 ± 0.1054 |

**Round 2 flags:** `--lr 3e-4 --weight-decay 1e-2 --dropout 0.3 --scheduler cosine --per-record-norm --augment`.

**Key findings:** Round 2 regularization, per-record normalization, and augmentation lifted `resnet1d` substantially on within-recording ranking (`within_record_auc` `0.6968 → 0.7288`, `within_record_pr_auc` `0.5460 → 0.5696`), peaking later instead of overfitting at epochs 1–8. The same stronger regularization slightly underfit `cnn_bilstm` (`within_record_auc` `0.7282 → 0.6964`). Both DL architectures still beat `rr_baseline` on `ahi_mae` and fold-to-fold variance, while `rr_baseline` remained strongest on pooled ROC-AUC (`0.7250`) and F1 (`0.5476`) under strict subject-grouped splits.

![1D Grad-CAM for ResNet1D (Fold 1)](results/dl_cv/gradcam_resnet1d_fold1.png)

## Experimental Setup

All numbers below come strictly from `results/subject_map.json`, `results/folds.json`, `results/milestone1_logreg.json`, and `results/experiments_clean/summary.json`:

- **Dataset & subject grouping:** 35 labeled PhysioNet Apnea-ECG recordings mapped to **24 suspected subject groups** in `results/subject_map.json`. Known duplicate recording pair `c05`/`c06` is forced into the same cluster (`subj_022`, `forced_duplicate_recording`); other demographic matches (same sex and age/height/weight within ±1 on at least 2 numeric fields) are merged via union-find and labeled `suspected_subject_group`. `results/folds.json` has **zero suspected-subject overlap** across `train`, `val`, `test`, and clinics.
- **Balanced clinic split (`seed=42`):**
  - `clinic_1`: 5 train subjects (8 rec), 2 val subjects (3 rec), 1 test subject (3 rec: `a05`, `a10`, `a20`)
  - `clinic_2`: 5 train subjects (5 rec), 2 val subjects (2 rec), 1 test subject (2 rec: `b02`, `b03`)
  - `clinic_3`: 5 train subjects (7 rec), 1 val subject (2 rec), 2 test subjects (3 rec: `a03`, `c02`, `c09`)
  - Total held-out test set: **4 subject groups** (8 recordings; `3,841` accepted / `3,923` total windows, `97.91%` overall coverage).
- **Single-seed / 3-round scope:** Neural and federated experiments use a **single seed (`42`)**, **3 federated rounds**, and **4 test subject groups**. No confidence intervals or statistical-significance claims are made.
- **Selection rule:** Checkpoints and model selection (`selected_model_on_val: "bilstm"`) use validation data only (mean within-recording ROC-AUC).
- **DP scope & accounting:** Window-level `(ε, δ)` with `δ = 1e-5`, `secure_mode=false`, and `pos_weight=1.0` under DP (non-DP FL uses per-client `pos_weight`). `fedavg_personalized` is explicitly **non-private (local fine-tuning)**.

## Verified Results (`balanced` regime, `seed=42`)

### 1. Centralized Model Comparison

| Model | Val Score | Coverage % | F1 (Filtered) | F1 (All Min) | PR-AUC (Filt / All) | ROC-AUC (Filt / All) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| HRV `LogisticRegression` (GroupKFold, thr=`0.5`, `n=3` folds)* | — | 93.94–99.93 | 0.5117 ± 0.2160 | 0.5419 ± 0.1630 | 0.4436 ± 0.2454 / 0.4291 ± 0.1493 | 0.6536 ± 0.2442 / 0.6664 ± 0.2386 |
| HRV `LogisticRegression` (Milestone 1, val-tuned thr, `n=3` folds)† | — | 93.94–99.93 | 0.2337 ± 0.1832 | 0.2468 ± 0.1679 | 0.4436 ± 0.2454 / 0.4291 ± 0.1493 | 0.6536 ± 0.2442 / 0.6664 ± 0.2386 |
| `CNN1DBaseline` (`cnn`) | 0.5828 | 97.91 | 0.2992 | 0.2940 | 0.2710 / 0.2721 | 0.4735 / 0.4676 |
| `CNN1DBiLSTM` (`bilstm`, **selected on val**) | **0.7201** | 97.91 | 0.2873 | 0.2768 | 0.3778 / 0.3640 | 0.5145 / 0.5118 |
| `TemporalContextModel` (`temporal_context`, ±2 min) | 0.6594 | 97.91 | 0.2963 | 0.2902 | 0.3241 / 0.3241 | 0.4227 / 0.4221 |

\* From `hrv_baseline_group_kfold` in `results/experiments_clean/summary.json` (fold coverages: `clinic_1` `99.93%`, `clinic_2` `93.94%`, `clinic_3` `98.45%`).  
† From `results/milestone1_logreg.json` (`runtime_seconds: 102.584`). Mean within-recording ROC-AUC (filtered) by clinic: `clinic_1` `0.5906` (`n=3`), `clinic_2` `0.7310` (`n=2`), `clinic_3` `0.6916` (`n=3`). On the `skewed` regime (`results/milestone1_logreg.json`), summary ROC-AUC was `0.5953 ± 0.2035` (filtered) / `0.5797 ± 0.1872` (all min) and F1 was `0.0518 ± 0.0704` (filtered) / `0.0727 ± 0.1001` (all min).

### 2. Federated & Personalization Comparison (`bilstm`, `seed=42`, `n=1`, 3 rounds)

| Strategy | Privacy Status | F1 (Filt / All) | Sensitivity (Filt / All) | Specificity (Filt / All) | PR-AUC (Filt / All) | ROC-AUC (Filt / All) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `centralized` | Non-private | 0.3607 / 0.3492 | 0.2587 / 0.2489 | 0.9327 / 0.9308 | 0.3706 / 0.3673 | 0.4993 / 0.5031 |
| `local_only` | Non-private | 0.0638 / 0.0692 | 0.0677 / 0.0724 | 0.5965 / 0.5997 | 0.1934 / 0.1990 | 0.3037 / 0.3134 |
| `fedavg` | Non-private | 0.3431 / 0.3362 | 0.3311 / 0.3186 | 0.7707 / 0.7740 | 0.3367 / 0.3386 | 0.4311 / 0.4373 |
| `fedavg_personalized` | **Non-private (local fine-tuning)** | 0.2766 / 0.2700 | 0.2606 / 0.2507 | 0.7613 / 0.7622 | 0.2965 / 0.2983 | 0.3990 / 0.4030 |

### 3. DP Sweep on `fedavg` (`bilstm`, `seed=42`, window-level ε, `δ=1e-5`, `secure_mode=false`)

| Noise Multiplier | Overall ε (`δ=1e-5`) | Clinic ε (`c1 / c2 / c3`) | `secure_mode` | Val Score | F1 (Filt) | PR-AUC (Filt) | ROC-AUC (Filt) | Coverage % |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` (non-DP `fedavg` ref)* | ∞ | — | `false` | — | 0.3431 | 0.3367 | 0.4311 | 97.91 |
| `0.5` | 7.5224 | 6.3924 / 7.5224 / 6.7971 | `false` | 0.6214 | 0.3275 | 0.3547 | 0.4780 | 97.91 |
| `1.0` | 0.8265 | 0.6170 / 0.8265 / 0.6886 | `false` | 0.6102 | 0.2204 | 0.3176 | 0.4783 | 97.91 |
| `2.0` | 0.2708 | 0.2103 / 0.2708 / 0.2313 | `false` | 0.5948 | 0.1310 | 0.3098 | 0.4944 | 97.91 |

\* `dp_sweep` in `results/experiments_clean/summary.json` records `noise_multiplier` in `{0.5, 1.0, 2.0}`; the `0.0` row is taken from `federated_study.fedavg.quality_filtered` for reference. Per-client DP accountant steps and sample rates were identical across the three noise levels (`skipped_empty_batches=0`): `clinic_1` (`726` steps, `sample_rate=0.0041`), `clinic_2` (`456` steps, `sample_rate=0.0066`), `clinic_3` (`609` steps, `sample_rate=0.0049`).

### Disaggregated Snapshot at `noise_multiplier=0.5` (`ε=7.5224`, `quality_filtered` vs. `all_minutes`)

| Subgroup | Subjects (`n`) | Coverage % (Scorable / Total Min) | F1 (Filt / All) | PR-AUC (Filt / All) | ROC-AUC (Filt / All) | Apnea Min/Hr (Filt) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `group_a` | 2 | 99.90 (1996 / 1998) | 0.3968 / 0.3966 | 0.5069 / 0.5063 | 0.5052 / 0.5049 | 13.68 |
| `group_b` (`b02`, `b03`) | 1 | 93.94 (899 / 957) | 0.3218 / 0.3046 | 0.2638 / 0.2552 | **0.7005 / 0.6230** | 28.23 |
| `group_c` | 1 | 97.73 (946 / 968) | 0.0000 / 0.0000 | 0.0028 / 0.0027 | 0.2545 / 0.2539 | 17.89 |
| `clinic_1` | 1 | 99.93 (1478 / 1479) | 0.4821 / 0.4821 | 0.5138 / 0.5136 | 0.5028 / 0.5027 | 18.47 |
| `clinic_2` | 1 | 93.94 (899 / 957) | 0.3218 / 0.3046 | 0.2638 / 0.2552 | 0.7005 / 0.6230 | 28.23 |
| `clinic_3` | 2 | 98.45 (1464 / 1487) | 0.0000 / 0.0000 | 0.1171 / 0.1147 | 0.3115 / 0.3076 | 11.56 |

See `results/experiments_clean/privacy_vs_utility.png` for the plotted curve from this run.

### Honest Takeaway

Test discrimination remained **near chance** across the neural federated runs (`~0.40–0.49` pooled ROC-AUC across `fedavg`, `fedavg_personalized`, and DP runs; `local_only` dropped to `0.3037`). These runs do **not** show that deep learning beats logistic regression or establish a definitive privacy-utility curve.

## Dataset Download

Download [PhysioNet Apnea-ECG Database v1.0.0](https://physionet.org/content/apnea-ecg/1.0.0/) into `data/raw/`:

```sh
mkdir -p data/raw
wget -r -N -c -np -nH --cut-dirs=3 -P data/raw \
  https://physionet.org/files/apnea-ecg/1.0.0/
```

## Quickstart

Requires **Python 3.12**.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Preprocess raw PhysioNet records (clears data/processed/ first, logs coverage %)
python -m backend.src.preprocess --all --data-dir data/raw --output-dir data/processed

# 2. Generate results/subject_map.json, results/folds.json, and Milestone 1 baseline
python -m backend.src.run_milestone1

# 3. Run centralized comparison, FL study, and DP sweep on canonical folds
python -m backend.src.run_experiments \
  --data-dir data/processed \
  --folds-path results/folds.json \
  --output-dir results/experiments_clean

# 4. Run release-gate tests
pytest -v tests/ backend/tests/test_pipeline.py
```

### API / Worker / Frontend (Prototype Code)

The FastAPI backend (`backend/api/`), PostgreSQL worker (`backend/worker/`), `docker-compose.yml`, and Next.js demo (`frontend/`) are included as minimal prototype scaffolding. No pre-trained checkpoint is mounted by default, so inference fails loudly until `MODEL_PATH` points to a real trained checkpoint.

## Limitations & Privacy Scope

- **No AHI fabrication:** This project reports **flagged apnea minutes per scorable hour** (`flagged_minutes / scorable_hours`), never AHI or Normal/Mild/Moderate/Severe diagnostic tiers. Subgroup comparisons use PhysioNet's published `a`/`b`/`c` record groups.
- **Window-level DP only:** Opacus DP-SGD logs `dp_scope: "window-level (protects individual 1-minute windows, NOT whole subjects)"` with `δ = 1e-5` and `secure_mode=false`. Under DP, `pos_weight` is fixed to `1.0` (non-DP FL uses per-client `pos_weight`), and `fedavg_personalized` is explicitly **non-private (local fine-tuning)**.
- **Subject grouping (`verification_required: true`):** 35 recordings are grouped into 24 suspected subject clusters (`c05`/`c06` forced together as a known duplicate recording; remaining demographic matches labeled `suspected_subject_group`).
- **Single-seed / small-test scope:** Results reflect 1 seed (`42`), 3 federated rounds, and 4 held-out test subject groups (8 recordings). Near-chance test ROC-AUC (`~0.40–0.49`) means these runs are an honest negative/mixed empirical baseline, not proof that deep learning outperforms logistic regression.
- **Quality gate caveat (`b03`):** In test record `b03`, the signal quality gate drops 58 of 440 windows (including 42 true apnea minutes in `group_b`: `166` total vs. `124` accepted), cutting `group_b` ROC-AUC from **`0.7005`** (`quality_filtered`) to **`0.6230`** (`all_minutes`) at `noise_multiplier=0.5`. Always report `quality_filtered` and `all_minutes` side by side.
- **Dataset size:** Only 70 single-lead recordings total (35 labeled training records).
- **Not for clinical use:** Research prototype only; not validated on wearables or arrhythmia patients.
