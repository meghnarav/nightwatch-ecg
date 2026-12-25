# Sleep Apnea Detection from Single-Lead ECG Using Deep Learning

Centralized 6-fold subject-grouped benchmark on the [PhysioNet Apnea-ECG Database v1.0.0](https://physionet.org/content/apnea-ecg/1.0.0/) (`35` labeled recordings grouped into `24` inferred/suspected subject clusters, `c05`/`c06` forced together).

> **Research benchmark only — not for clinical use.** This project estimates minute-level **apnea minutes per scorable hour** (`flagged_minutes / scorable_hours`), not clinical polysomnography AHI or diagnostic severity tiers.

## Pipeline Overview

- **Preprocessing (`backend/src/preprocess.py`):** 0.5–45 Hz Butterworth bandpass filtering, 1-minute segmentation (`6,000` samples at 100 Hz), signal quality gate (run before normalization), and per-recording z-score normalization into `data/processed/*_{X,y,q}.npy`.
- **Splits (`backend/src/splits_dl.py`):** Stratified suspected-subject-grouped 6-fold CV across the 24 groups (`4` test groups per fold, zero suspected-subject overlap across train/val/test, validation drawn strictly from the 20 remaining training groups). Folds are persisted to `<output-dir>/folds.json` using `--split-seed` (decoupled from training `--seed`).
- **Models (`backend/src/models_dl.py`):**
  1. `rr_baseline`: R-peak / RR-interval + ECG-Derived Respiration (EDR) + CVHR (`0.01–0.04 Hz`) summary features with `StandardScaler` and regularized `LogisticRegression` (supports `--context-minutes`).
  2. `resnet1d`: Residual 1D-CNN operating directly on raw 1-minute ECG waveforms (`(B, 6000)`).
  3. `cnn_bilstm`: Shared 1D-CNN minute encoder + Bidirectional LSTM over odd-length context windows (`(B, T, 6000)`, zero-padded at recording boundaries).
- **Evaluation (`backend/src/metrics.py`):** Subject-group-weighted `within_record_auc` with `min_apnea_minutes=30` (used for both validation checkpoint selection and test evaluation), pooled metrics, recording-level `apnea_min_per_hr` MAE + Pearson/Spearman correlation, a training-fold **constant-predictor baseline**, and a **prevalence oracle** (pooled only; `within_record_auc = 0.5` by construction).

## Historical Exploratory Results (R1 & R2, `seed=42`, `n=6` folds)

> **Historical note:** The tables below are preserved untouched from earlier exploratory 1-seed runs (`results/dl_cv/` and `results/dl_cv_v2/`) **before** the v3 audit fixes (no `min_apnea_minutes=30` cutoff, no subject-group weighting, `welch(nperseg=64)` on `rr_baseline`, and unequal 1-min vs. 5-min context windows). They are reported for transparency only.

| Model | Run | `within_record_auc` | `within_record_pr_auc` | `apnea_min_per_hr` MAE* | Pooled `roc_auc` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `rr_baseline` (RR + EDR LogReg, 1-min) | R1 | 0.7169 ± 0.0646 | 0.5295 ± 0.1651 | 23.5255 ± 13.1154 | 0.7250 ± 0.0966 |
| `resnet1d` (1-min raw ECG) | R1 | 0.6968 ± 0.0751 | 0.5460 ± 0.1768 | 17.6660 ± 2.7516 | 0.6557 ± 0.1142 |
| `resnet1d` (1-min raw ECG, aug/reg) | R2 | 0.7288 ± 0.0839 | 0.5696 ± 0.1663 | 21.4160 ± 7.2655 | 0.5978 ± 0.1383 |
| `cnn_bilstm` (5-min context) | R1 | 0.7282 ± 0.1037 | 0.5412 ± 0.2041 | 18.8828 ± 5.4778 | 0.6590 ± 0.1133 |
| `cnn_bilstm` (5-min context, aug/reg) | R2 | 0.6964 ± 0.0984 | 0.5340 ± 0.1954 | 20.3415 ± 5.9703 | 0.5891 ± 0.1416 |

\* Stored as `ahi_mae` in historical R1/R2 JSON files; renamed to `apnea_min_per_hr_mae` in v3. Pooled F1 / sensitivity / specificity are intentionally not headlined because pooled validation F1 thresholding produced high fold variance (e.g., F1 std `0.13–0.29`, sensitivity std `0.17–0.36`).

**Honest takeaway from R1/R2:** Under one-seed, subject-grouped 6-fold CV (24 inferred subject groups), all historical R1/R2 models scored roughly `0.70–0.73` mean `within_record_auc`, which is **indistinguishable at `n=6`** (standard error `~0.03–0.04`). `rr_baseline` had the lowest fold std on `within_record_auc` (`0.0646`) and led pooled ROC-AUC (`0.7250`). None of the models reliably beat a constant mean predictor (`~18.1` MAE) on recording-level apnea minutes/hour.

### Qualitative 1D Grad-CAM Illustration (Illustrative Only)

> *Qualitative/illustrative only: no randomized-weights sanity check has been run yet.*

![1D Grad-CAM for ResNet1D (Fold 1, illustrative only)](results/dl_cv/gradcam_resnet1d_fold1.png)

## v3 Remediation & Pending 3-Seed Run (`results/dl_cv_v3/`)

The following fixes are now implemented on `dl-rebuild` ahead of the full 3-seed Kaggle run (`seeds: 42, 43, 44`):

- **Min-30 cutoff + subject-group weighting:** `within_record_auc` and `within_record_pr_auc` enforce `min_apnea_minutes=30` for both validation selection and test evaluation, weight by subject group (preventing duplicate `c05`/`c06` double-counting), and log `n_recordings_both_classes`, `n_recordings_eligible`, and `n_subject_groups`.
- **Naming cleanup:** Renamed `ahi_*` → `apnea_min_per_hr_*` across `metrics.py` and `run_dl_cv.py`.
- **Baselines & correlations:** Added `constant_apnea_rate_baseline`, documented pooled-only `record_prevalence_oracle`, and aggregated recording-level `pearson_r` and `spearman_rho` in `summary_*.json`.
- **Reproducibility & safe resume:** Decoupled `--split-seed` (persisted in `<output-dir>/folds.json`) from training `--seed`; updated `_is_fold_complete` to verify saved `config.json` against current CLI arguments before skipping; embedded `config`, `git_sha`, `split_seed`, and `train_seeds` directly inside `summary_*.json`.
- **Context & spectral parity:** Added `--context-minutes` (e.g., `1` or `5`) to both `rr_baseline` and `cnn_bilstm`, and increased `welch(nperseg=min(len(sig), 256), nfft=max(512, nperseg))` to resolve the `0.01–0.04 Hz` CVHR band.
- **Augmentation & memory notes:** `augment_ecg_batch` now applies circular time jitter independently per sample; `--per-record-norm` is documented as redundant on already z-scored `data/processed/*_X.npy`.

*Status: `results/dl_cv_v3/` results are **pending** the 3-seed Kaggle run.*

## Quickstart (Python 3.12)

CV folds are generated deterministically by `backend/src/splits_dl.py` from `results/subject_map.json` (not from the legacy `results/folds.json`).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Preprocess raw PhysioNet Apnea-ECG records (download into data/raw/ first)
python -m backend.src.preprocess --all --data-dir data/raw --output-dir data/processed

# 2. Run 6-fold v3 benchmark (all 3 models, fixed --split-seed 42, e.g. seed 42)
python -m backend.src.run_dl_cv \
  --data-dir data/processed --output-dir results/dl_cv_v3 \
  --model rr_baseline --context-minutes 5 \
  --folds 6 --split-seed 42 --seed 42

python -m backend.src.run_dl_cv \
  --data-dir data/processed --output-dir results/dl_cv_v3 \
  --model resnet1d --context-minutes 1 \
  --folds 6 --split-seed 42 --seed 42 \
  --epochs 30 --patience 7 --batch-size 64 --lr 3e-4 --weight-decay 1e-2 --dropout 0.3 --scheduler cosine --augment

python -m backend.src.run_dl_cv \
  --data-dir data/processed --output-dir results/dl_cv_v3 \
  --model cnn_bilstm --context-minutes 5 \
  --folds 6 --split-seed 42 --seed 42 \
  --epochs 30 --patience 7 --batch-size 64 --lr 3e-4 --weight-decay 1e-2 --dropout 0.3 --scheduler cosine --augment

# 3. Run unit tests
pytest -v tests/ backend/tests/test_pipeline.py
```

## Dataset Download

Download [PhysioNet Apnea-ECG Database v1.0.0](https://physionet.org/content/apnea-ecg/1.0.0/) into `data/raw/`:

```sh
mkdir -p data/raw
wget -r -N -c -np -nH --cut-dirs=3 -P data/raw \
  https://physionet.org/files/apnea-ecg/1.0.0/
```
