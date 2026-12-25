# nightwatch-ecg

Centralized 6-fold subject-grouped benchmark for minute-level sleep apnea detection from single-lead ECG (PhysioNet Apnea-ECG Database v1.0.0).

## Historical Exploratory Runs (Round 1 & Round 2, `seed=42`)

> **Important:** The tables below preserve the historical Round 1 (`results/dl_cv/`) and Round 2 (`results/dl_cv_v2/`) exploratory runs verbatim before the v3 metric/split remediation pass. Both runs used a single training seed (`42`), **24 inferred/suspected subject groups** (`c05`/`c06` forced together as a known duplicate recording; demographic matches merged via union-find), and unweighted recording-level averages without the v3 `min_apnea_minutes=30` cutoff.

| Model | Run | `within_record_auc` | `within_record_pr_auc` | `ahi_mae` (legacy key, min/hr) | Pooled `roc_auc` | Pooled `f1` | Pooled `sensitivity` | Pooled `specificity` | Pooled `accuracy` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rr_baseline` (RR + EDR LogReg) | R1 | 0.7169 ± 0.0646 | 0.5295 ± 0.1651 | 23.5255 ± 13.1154 | 0.7250 ± 0.0966 | 0.5476 ± 0.1318 | 0.7900 ± 0.1651 | 0.4919 ± 0.2905 | 0.5532 ± 0.1825 |
| `resnet1d` (1-min raw ECG) | R1 | 0.6968 ± 0.0751 | 0.5460 ± 0.1768 | 17.6660 ± 2.7516 | 0.6557 ± 0.1142 | 0.4258 ± 0.2869 | 0.5185 ± 0.3556 | 0.6155 ± 0.2561 | 0.6608 ± 0.0682 |
| `resnet1d` (1-min raw ECG) | R2 | 0.7288 ± 0.0839 | 0.5696 ± 0.1663 | 21.4160 ± 7.2655 | 0.5978 ± 0.1383 | 0.3808 ± 0.2813 | 0.4600 ± 0.3564 | 0.6087 ± 0.2789 | 0.6120 ± 0.1260 |
| `cnn_bilstm` (5-min context) | R1 | 0.7282 ± 0.1037 | 0.5412 ± 0.2041 | 18.8828 ± 5.4778 | 0.6590 ± 0.1133 | 0.4632 ± 0.2370 | 0.5395 ± 0.3151 | 0.6724 ± 0.2414 | 0.6659 ± 0.0831 |
| `cnn_bilstm` (5-min context) | R2 | 0.6964 ± 0.0984 | 0.5340 ± 0.1954 | 20.3415 ± 5.9703 | 0.5891 ± 0.1416 | 0.3663 ± 0.2505 | 0.3833 ± 0.3045 | 0.6935 ± 0.2233 | 0.6365 ± 0.1054 |

*Round 2 flags:* `--lr 3e-4 --weight-decay 1e-2 --dropout 0.3 --scheduler cosine --per-record-norm --augment` (commit `4cd5413`).

### Honest Summary of Historical R1/R2 Runs

- Under single-seed, suspected-subject-grouped 6-fold CV (24 inferred subject groups), all historical R1/R2 models scored roughly **0.70–0.73** mean `within_record_auc`, which is **indistinguishable at `n=6` folds** (standard error ~0.03–0.04).
- `rr_baseline` had the lowest fold std on `within_record_auc` (`0.0646`) and led pooled `roc_auc` (`0.7250 ± 0.0966`).
- None of the models reliably beat a constant mean predictor (~`18.1` min/hr MAE) on recording-level apnea minutes/hour.
- Pooled `f1`, `sensitivity`, and `specificity` show wide fold-to-fold variance because thresholds were tuned on pooled validation F1 rather than calibrated per recording.

### Qualitative 1D Grad-CAM Example

![1D Grad-CAM for ResNet1D (Fold 1)](results/dl_cv/gradcam_resnet1d_fold1.png)

*Qualitative / illustrative only — no randomized-weights sanity check has been run yet.*

## v3 Remediation & Pending 3-Seed Run

Historical R1/R2 outputs in `results/dl_cv/` and `results/dl_cv_v2/` are left intact. The v3 codebase writes to `results/dl_cv_v3/` and implements:

- **Min-30 cutoff & subject-group weighting:** `min_apnea_minutes=30` enforced for both validation checkpoint selection and test `within_record_auc` / `within_record_pr_auc`. Eligible recordings are averaged within each subject group first (so duplicate `c05`/`c06` are not double-counted), logging both `n_recordings_both_classes` and `n_subject_groups`.
- **Honest metric naming & baselines:** Renamed `ahi_*` → `apnea_min_per_hr_*`, added a training-fold **constant-predictor baseline** (`constant_predictor_baseline`) and pooled-only **prevalence oracle** (`record_prevalence_oracle`), and aggregated recording-level `pearson_r` and `spearman_rho` in `summary_*.json`.
- **Fixed splits & safe resume:** Decoupled `--split-seed` (persisted to `<output-dir>/folds.json`) from training `--seed` so multi-seed runs (`42, 43, 44`) share identical folds. `_is_fold_complete` checks saved `config.json` against current CLI arguments before skipping any fold.
- **Fairer baseline & frequency resolution:** Added `--context-minutes` (`1, 3, 5`) to both `rr_baseline` and `cnn_bilstm` for apples-to-apples context comparison, and increased `welch` resolution (`nperseg=min(len, 256)`, `nfft=max(512, nperseg)`) to resolve the `0.01–0.04 Hz` CVHR/VLF band.
- **Hygiene & provenance:** Full `run_config`, `git_sha`, `split_seed`, and `train_seeds` are written directly into `summary_*.json`; `augment_ecg_batch` documents its shared per-batch time jitter accurately; `--per-record-norm` notes it is redundant on `preprocess.py` outputs.

> **Status:** Code fixes and unit tests are complete on `dl-rebuild`. The 3-seed `results/dl_cv_v3/` Kaggle run is **pending**.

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

# 3. Run v3 6-fold CV (repeat with --seed 42, 43, 44 using fixed --split-seed 42)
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
  --lr 3e-4 --weight-decay 1e-2 --dropout 0.3 --scheduler cosine --augment \
  --min-apnea-minutes 30 --split-seed 42 --seed 42

python -m backend.src.run_dl_cv \
  --data-dir data/processed \
  --output-dir results/dl_cv_v3 \
  --model cnn_bilstm \
  --context-minutes 5 \
  --folds 6 --epochs 30 --patience 7 --batch-size 64 \
  --lr 1e-3 --weight-decay 1e-4 --dropout 0.3 --scheduler cosine \
  --min-apnea-minutes 30 --split-seed 42 --seed 42

# 4. Run test suite
pytest -v tests/ backend/tests/test_pipeline.py
```

## Limitations

- **No clinical AHI:** Reports **apnea minutes per scorable hour** (`flagged_minutes / scorable_hours`), never clinical PSG AHI or diagnostic severity tiers.
- **Small, inferred-subject cohort:** 35 labeled single-lead recordings grouped into 24 suspected subject clusters (`c05`/`c06` forced duplicate; demographic matches marked `suspected_subject_group`).
- **Context tensor memory:** 5-minute context windows (`(N, 5, 6000)` float32) take ~120 KB/window (~55 MB per 480-minute recording; ~2 GB across 35 records if materialized simultaneously).
- **Not for clinical use:** Research benchmark only; not validated on wearables, arrhythmia patients, or independent external cohorts.
