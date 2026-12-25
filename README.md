# nightwatch-ecg

Centralized 6-fold subject-grouped benchmark for minute-level sleep apnea detection from single-lead ECG (PhysioNet Apnea-ECG Database v1.0.0).

## Overview

- **What this project does:** Compares a classical ECG feature baseline (`rr_baseline`) against two deep learning models (`resnet1d` and `cnn_bilstm`) for minute-level sleep apnea detection on the PhysioNet Apnea-ECG dataset.
- **Main finding:** Using strict 6-fold subject-grouped cross-validation (so the same patient isn't in both train and test), the simple physiological baseline outperformed both raw-waveform deep learning models. None of the models beat a constant-mean baseline at estimating recording-level apnea minutes per hour.

## Final v3 Benchmark Results (`results/dl_cv_v3/`, `git_sha=4083346`, `split_seed=42`)

All numbers below come directly from the committed JSONs in `results/dl_cv_v3/` (`summary_*.json`, `folds.json`, and per-fold `metrics.json` / `config.json`; zero `.pt` / `.npz` binaries committed). Protocol: 6 stratified suspected-subject-grouped folds (`24` inferred groups; `c05`/`c06` forced duplicate), **`min_apnea_minutes=30`**, **subject-group weighted** within-recording metrics, fixed `split_seed=42`, and `3` training seeds (`42, 43, 44`) for both deep learning models (`rr_baseline` is deterministic, `seed=42`).

### Main Comparison Table

| Model | Seeds | Context | `within_record_auc` | `within_record_pr_auc` | Pooled `roc_auc` | `apnea_min_per_hr_mae` | Constant Baseline MAE | `pearson_r` | `spearman_rho` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rr_baseline` (RR + EDR + CVHR/VLF LogReg) | `42` | 5 min | **0.7670 ± 0.0607** | **0.7410 ± 0.1305** | **0.7596 ± 0.1054** | **21.0130 ± 9.9481** | 17.9500 ± 6.5347 | **0.4175 ± 0.4621** | **0.4045 ± 0.4005** |
| `resnet1d` (1-min raw ECG, `lr=3e-4`, `wd=1e-2`, aug) | `42,43,44`* | 1 min | 0.6893 ± 0.0555 | 0.6884 ± 0.1794 | 0.6149 ± 0.1213 | 22.0317 ± 4.9131 | 17.9500 ± 6.5347 | -0.0397 ± 0.3922 | -0.1214 ± 0.4296 |
| `cnn_bilstm` (5-min raw ECG, `lr=3e-4`, `wd=1e-2`, aug) | `42,43,44`* | 5 min | 0.6599 ± 0.0955 | 0.6698 ± 0.1819 | 0.5972 ± 0.0949 | 24.3848 ± 6.7153 | 17.9500 ± 6.5347 | -0.1477 ± 0.2236 | -0.1318 ± 0.1901 |

\* For DL models, every column reports **mean ± std across the `n=6` folds** after averaging each fold across seeds `42, 43, 44` (recomputed directly from the committed `results/dl_cv_v3/fold_*/metrics.json` files). All stds in this table are directly comparable (`n=6` fold-to-fold std).

### Per-Seed Breakdown (mean ± std across `n=6` folds)

| Model | Seed | `within_record_auc` | `within_record_pr_auc` | Pooled `roc_auc` | `apnea_min_per_hr_mae` | `pearson_r` | `spearman_rho` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet1d` | `42` | 0.6788 ± 0.0940 | 0.6799 ± 0.1949 | 0.5945 ± 0.1164 | 26.8227 ± 7.3841 | -0.1336 ± 0.3836 | -0.1219 ± 0.4336 |
| `resnet1d` | `43` | 0.6900 ± 0.0567 | 0.6899 ± 0.1761 | 0.6038 ± 0.1342 | 17.2073 ± 3.3538 | -0.0603 ± 0.4967 | -0.2092 ± 0.5286 |
| `resnet1d` | `44` | 0.6992 ± 0.0476 | 0.6955 ± 0.1751 | 0.6464 ± 0.1245 | 22.0650 ± 8.8709 | 0.0746 ± 0.5384 | -0.0331 ± 0.4807 |
| `cnn_bilstm` | `42` | 0.6940 ± 0.0961 | 0.6800 ± 0.1843 | 0.6185 ± 0.1280 | 20.7248 ± 5.6016 | -0.1360 ± 0.4733 | -0.2822 ± 0.3013 |
| `cnn_bilstm` | `43` | 0.6138 ± 0.1198 | 0.6400 ± 0.1930 | 0.5879 ± 0.0903 | 27.5473 ± 10.1991 | -0.0741 ± 0.4020 | 0.0194 ± 0.3915 |
| `cnn_bilstm` | `44` | 0.6717 ± 0.1126 | 0.6893 ± 0.1771 | 0.5853 ± 0.0939 | 24.8822 ± 8.1508 | -0.2330 ± 0.3221 | -0.1325 ± 0.2232 |

### Paired Per-Fold Differences (`split_seed=42`)

Per-fold `metrics.json` files for both DL models are committed in `results/dl_cv_v3/fold_*/` (per-fold `rr_baseline` JSONs were not included in the Kaggle archive, so `rr_baseline` is compared via its 6-fold summary mean):

| Comparison | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Fold 6 | Mean ± Std | Fold Wins |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnn_bilstm` − `resnet1d` (`within_record_auc`, 3-seed avg) | -0.0068 | -0.0301 | +0.0778 | -0.0682 | -0.1260 | -0.0237 | **-0.0295 ± 0.0617** | 1 / 6 |
| `cnn_bilstm` − `resnet1d` (`pooled.roc_auc`, 3-seed avg) | -0.1002 | -0.0851 | +0.0995 | -0.1223 | +0.1336 | -0.0318 | **-0.0177 ± 0.0993** | 2 / 6 |
| `cnn_bilstm` − `resnet1d` (`apnea_min_per_hr_mae`, 3-seed avg) | +10.4473 | +9.0223 | -5.8773 | -1.8263 | -6.5277 | +8.8803 | **+2.3531 ± 7.2649** | 3 / 6 lower |

- Aggregate mean difference vs. `rr_baseline` (6-fold means): `resnet1d` trails by **`-0.0777`** `within_record_auc` and **`-0.1447`** pooled `roc_auc`; `cnn_bilstm` trails by **`-0.1071`** `within_record_auc` and **`-0.1624`** pooled `roc_auc`.

### Key Findings

- **Feature baseline wins clearly under v3:** Once `rr_baseline` received the same 5-minute context window and resolved the `0.01–0.04 Hz` CVHR/VLF Welch band, it outperformed both raw-ECG deep learning models on `within_record_auc` (`0.7670` vs. `0.6893` / `0.6599`), `within_record_pr_auc` (`0.7410` vs. `0.6884` / `0.6698`), pooled `roc_auc` (`0.7596` vs. `0.6149` / `0.5972`), and recording-level correlation (`r=0.4175` vs. near-zero/negative for DL).
- **No model beats the constant baseline on recording-level rate MAE:** Even `rr_baseline` (`21.01` min/hr MAE) is higher than simply predicting the training fold mean (`17.95 ± 6.53` min/hr MAE). Pooled validation F1 thresholding produces noisy recording-level rate estimates.
- **No advantage from 5-min raw-waveform context here:** On these 35 recordings (24 inferred subject groups), `cnn_bilstm` did not beat `resnet1d` (`-0.0295 ± 0.0617` paired `within_record_auc`, `1/6` fold wins) and showed higher seed variance (`0.6138` to `0.6940`).

## Historical Exploratory Runs (Round 1 & Round 2, `seed=42`)

Preserved untouched in `results/dl_cv/` and `results/dl_cv_v2/` from before the v3 `min_apnea_minutes=30`, subject-group weighting, and Welch CVHR/VLF fixes (single training seed `42`, unweighted recording averages):

| Model | Run | `within_record_auc` | `within_record_pr_auc` | `ahi_mae` (legacy key, min/hr) | Pooled `roc_auc` | Pooled `f1` | Pooled `sensitivity` | Pooled `specificity` | Pooled `accuracy` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rr_baseline` (RR + EDR LogReg, 1-min) | R1 | 0.7169 ± 0.0646 | 0.5295 ± 0.1651 | 23.5255 ± 13.1154 | 0.7250 ± 0.0966 | 0.5476 ± 0.1318 | 0.7900 ± 0.1651 | 0.4919 ± 0.2905 | 0.5532 ± 0.1825 |
| `resnet1d` (1-min raw ECG) | R1 | 0.6968 ± 0.0751 | 0.5460 ± 0.1768 | 17.6660 ± 2.7516 | 0.6557 ± 0.1142 | 0.4258 ± 0.2869 | 0.5185 ± 0.3556 | 0.6155 ± 0.2561 | 0.6608 ± 0.0682 |
| `resnet1d` (1-min raw ECG) | R2 | 0.7288 ± 0.0839 | 0.5696 ± 0.1663 | 21.4160 ± 7.2655 | 0.5978 ± 0.1383 | 0.3808 ± 0.2813 | 0.4600 ± 0.3564 | 0.6087 ± 0.2789 | 0.6120 ± 0.1260 |
| `cnn_bilstm` (5-min context) | R1 | 0.7282 ± 0.1037 | 0.5412 ± 0.2041 | 18.8828 ± 5.4778 | 0.6590 ± 0.1133 | 0.4632 ± 0.2370 | 0.5395 ± 0.3151 | 0.6724 ± 0.2414 | 0.6659 ± 0.0831 |
| `cnn_bilstm` (5-min context) | R2 | 0.6964 ± 0.0984 | 0.5340 ± 0.1954 | 20.3415 ± 5.9703 | 0.5891 ± 0.1416 | 0.3663 ± 0.2505 | 0.3833 ± 0.3045 | 0.6935 ± 0.2233 | 0.6365 ± 0.1054 |

### Qualitative 1D Grad-CAM Example

![1D Grad-CAM for ResNet1D (Fold 1)](results/dl_cv/gradcam_resnet1d_fold1.png)

*Qualitative / illustrative only — no randomized-weights sanity check has been run yet.*

## Dataset Download

Download [PhysioNet Apnea-ECG Database v1.0.0](https://physionet.org/content/apnea-ecg/1.0.0/) into `data/raw/`:

```sh
mkdir -p data/raw
wget -r -N -c -np -nH --cut-dirs=3 -P data/raw \
  https://physionet.org/files/apnea-ecg/1.0.0/
```

## Quickstart (Python 3.12)

CV folds for the v3 benchmark are generated by `backend/src/splits_dl.py` and saved to `<output-dir>/folds.json` (not `results/folds.json`).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Preprocess raw PhysioNet records (35 labeled records -> data/processed/*.npy)
python -m backend.src.preprocess --all --data-dir data/raw --output-dir data/processed

# 2. Build results/subject_map.json (24 suspected subject groups, c05/c06 forced together)
python -m backend.src.run_milestone1

# 3. Reproduce v3 6-fold CV (repeat DL models for --seed 42, 43, 44)
python -m backend.src.run_dl_cv \
  --data-dir data/processed \
  --output-dir results/dl_cv_v3 \
  --model rr_baseline \
  --context-minutes 5 \
  --min-apnea-minutes 30 \
  --folds 6 --split-seed 42 --seed 42

python -m backend.src.run_dl_cv \
  --data-dir data/processed \
  --output-dir results/dl_cv_v3 \
  --model resnet1d \
  --folds 6 --epochs 30 --patience 7 --batch-size 64 \
  --lr 3e-4 --weight-decay 1e-2 --dropout 0.3 --scheduler cosine \
  --per-record-norm --augment \
  --min-apnea-minutes 30 --split-seed 42 --seed 42
# Note: --per-record-norm matches Kaggle run_config ("per_record_norm": true),
# though it is redundant on preprocess.py outputs (already z-scored per record).

python -m backend.src.run_dl_cv \
  --data-dir data/processed \
  --output-dir results/dl_cv_v3 \
  --model cnn_bilstm \
  --context-minutes 5 \
  --folds 6 --epochs 30 --patience 7 --batch-size 64 \
  --lr 3e-4 --weight-decay 1e-2 --dropout 0.3 --scheduler cosine \
  --per-record-norm --augment \
  --min-apnea-minutes 30 --split-seed 42 --seed 42
# Note: --per-record-norm matches Kaggle run_config ("per_record_norm": true),
# though it is redundant on preprocess.py outputs (already z-scored per record).

# 4. Run test suite
pytest -v tests/ backend/tests/test_pipeline.py
```

## Limitations

- **No clinical AHI:** Reports **apnea minutes per scorable hour** (`flagged_minutes / scorable_hours`), never clinical PSG AHI or diagnostic severity tiers.
- **Small, inferred-subject cohort:** 35 labeled single-lead recordings grouped into 24 suspected subject clusters (`c05`/`c06` forced duplicate; demographic matches marked `suspected_subject_group`).
- **Context tensor memory:** 5-minute context windows (`(N, 5, 6000)` float32) take ~120 KB/window (~55 MB per 480-minute recording; ~2 GB across 35 records if materialized simultaneously).
- **Not for clinical use:** Research benchmark only; not validated on wearables, arrhythmia patients, or independent external cohorts.
