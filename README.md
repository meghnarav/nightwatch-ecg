# nightwatch-ecg

Subject-grouped 6-fold benchmark for minute-level sleep apnea detection from single-lead ECG (PhysioNet Apnea-ECG Database v1.0.0).

## Overview

- **What this project does:** compares simple heart-rate features with deep learning for detecting sleep apnea minute by minute. The v3 benchmark tests raw-ECG networks (`resnet1d`, `cnn_bilstm`) against a feature baseline (`rr_baseline`, called M0 in v4). The preregistered v4 study tests small networks on beat-interval (RR) and ECG-derived respiration (EDR) signals: M1 uses the signals only, and M2 adds the v3 features.
- **v4 finding:** both networks beat M0 on within-record ROC-AUC (M1 0.885, M2 0.845, M0 0.771), so H1 and H2 are wins under the preregistered rules. The simpler M1 scored highest. Its estimates of apnea minutes per hour also beat a constant guess (mean error 9.9 vs. 18.7).
- **How much credit the networks deserve:** less than those wins suggest, because M0 is a weak baseline. Ranking minutes by RR variability alone, one number with no training, scores 0.837. M1 beats that by 0.048 (95% CI 0.014 to 0.084); M2 does not clearly beat it. This check was added after the results were seen.
- **Test nights:** on PhysioNet's 35 test nights, M1 scores 0.946 on the 5 scorable people not in training and 0.912 on all 15. RR variability alone scores 0.901 and 0.869. Per-minute accuracy is 86.3%, below the best contest entries from 2000.
- **v3 finding:** the feature baseline beat both raw-ECG networks, and no v3 model beat a constant guess for apnea minutes per hour.
- **Evidence size:** within-record AUC rests on 15 subject groups from one dataset. This is not clinical validation.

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

## Deviations From the v4 Preregistration

`PREREGISTRATION.md` (tag `v4-prereg`) is unchanged. What was actually done differs from it, or goes beyond it, as follows:

- **Training length:** every model trains for a fixed 20 epochs and averages its last 3 epochs. The preregistered median best epoch is recorded but not used.
- **Final model:** test predictions average the 4 inner-fold models; no single model is refit on the whole outer training set. Platt scaling is fit on single-model logits and applied to that average.
- **M2 features:** an early M2 used new 2 Hz window summaries instead of the v3 features. Two of its test folds were seen (0.824 and 0.790) before it was corrected. M1's seed-42 test scores were also seen before the evaluation script was written.
- **Permutation control:** a first version, which shuffled labels only within recordings, gave about 0.62, so recording-level prevalence alone carries some within-record signal. The final version shuffles labels across recordings and trains for the full 20 epochs. It scored 0.419, 0.495 and 0.369 for seeds 42, 43 and 44, not the expected 0.50. Seeds 43 and 44 were added after seeing the first score. The control is noisy because all test recordings in a fold share one model: 60 untrained copies of M1 averaged 0.503 but ranged from 0.25 to 0.74. The scores give no sign of leakage, which would push them above 0.5, but the control cannot rule out subject overlap or normalization leakage.
- **Augmentation:** the "±10% time-scaling" stretches a window and then squeezes it back, so it does almost nothing (correlation with the input was 0.998 on a sampled window).
- **H3:** the preregistration names no model and no decision rule for it.
- **Ablations:** run with M1 and seed 42 only.

<!-- v4-results:start -->
## v4 Results: RR/EDR Sequence Models

Generated by `python -m backend.src.evaluate_v4 --update-readme`. Hypotheses and decision rules are in `PREREGISTRATION.md`; full numbers and analysis notes are in `results/dl_cv_v4/summary_v4.json`.

| Hypothesis | Model AUC | M0 AUC | Mean Δ | 95% CI | Holm p | Verdict |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **H1 (primary):** M2 vs. M0 | 0.8453 | 0.7713 | +0.0740 | [+0.0210, +0.1241] | 0.0185 | **Win** |
| **H2 (exploratory):** M1 vs. M0 | 0.8848 | 0.7713 | +0.1135 | [+0.0807, +0.1476] | 0.0001 | **Win** |

| H3 (apnea min/hr) | MAE | Constant-mean MAE | MAE reduction | 95% CI | Spearman ρ | Calibration slope | Result |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| M1 | 9.90 | 18.74 | +8.84 | [+4.85, +12.66] | 0.800 | 1.28 | beats constant |
| M2 | 14.26 | 18.74 | +4.48 | [+2.01, +6.84] | 0.560 | 1.24 | beats constant |

- **Endpoint:** within-record ROC-AUC, averaged over the 15 subject groups with at least one eligible recording (≥30 apnea minutes), not all 24. These are means over groups, so M0 differs slightly from its v3 mean over folds (0.7670).
- **Baseline:** M0 trains without the validation records and has no 5-minute spectral features, so a win over M0 does not isolate the CNN's contribution.
- **H3:** the preregistration set no decision rule for H3; here "beats" means the 95% CI of the MAE reduction excludes 0.
- **Data quality:** beat detection is poor in 6 of 35 recordings (`rr_edr_qc.json`). The R-peak detector finds only about 39% of reference beats in `b03`; the JSON includes H1/H2 without its subject group.

### Exploratory Controls (not part of the preregistered tests)

| Simple control (same test records as M1/M2) | Mean AUC | M1 − control | M2 − control |
| --- | :---: | :---: | :---: |
| Logistic regression, v3 features | 0.7775 | +0.1073 [+0.0728, +0.1434] | +0.0677 [+0.0339, +0.1015] |
| Logistic regression, 2 Hz RR/EDR summaries | 0.8196 | +0.0652 [+0.0311, +0.1025] | +0.0256 [-0.0235, +0.0744] |
| RR variability in that minute alone (one number, no training) | 0.8368 | +0.0480 [+0.0141, +0.0844] | +0.0085 [-0.0472, +0.0534] |

M1 minus M2, paired by subject group: +0.0395 [-0.0044, +0.0889].

| M1 ablation (seed 42; `label_permutation` averages seeds 42–44) | Mean AUC | Change vs. full M1 | 95% CI |
| --- | :---: | :---: | :---: |
| `context_1min` | 0.8153 | -0.0678 | [-0.0837, -0.0542] |
| `context_9min` | 0.8860 | +0.0029 | [-0.0046, +0.0104] |
| `drop_edr` | 0.8773 | -0.0059 | [-0.0143, +0.0030] |
| `drop_mask` | 0.8649 | -0.0183 | [-0.0367, -0.0031] |
| `drop_rr` | 0.7037 | -0.1795 | [-0.2496, -0.0990] |
| `label_permutation` | 0.4280 | -0.4568 | [-0.5257, -0.3892] |
| `train_groups_25pct` | 0.7970 | -0.0862 | [-0.1343, -0.0466] |
| `train_groups_50pct` | 0.8584 | -0.0248 | [-0.0435, -0.0090] |
| `train_groups_75pct` | 0.8764 | -0.0068 | [-0.0154, +0.0007] |

Label-permutation control by seed, 0.5 expected: 0.419 (seed 42), 0.495 (seed 43), 0.369 (seed 44).
<!-- v4-results:end -->

## Test Nights: x01 to x35

PhysioNet's 35 test nights, scored with the saved M1 model (`models/m1/`, trained on all 35 labeled nights). Nothing was trained or tuned. The rules were written into `backend/src/evaluate_test_set.py` before scoring, but they are not part of the v4 preregistration. x02 had already been compared with the answers for the demo page. To reproduce: `python -m backend.src.evaluate_test_set` (under a minute); output is in `results/test_set/`.

"New" people match no training night under the study's own rule (same sex; age, height and weight within 1). The rest probably have another night in training.

| Test nights | Nights / people (scored for AUC) | M1 within-night AUC [95% CI] | RR variability alone | M1 − RR variability [95% CI] | Sensitivity / specificity | Accuracy | Error in min/hr, model vs. constant |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **New people** | 12 / 7 (5) | **0.946** [0.909, 0.982] | 0.901 | +0.044 [0.013, 0.079] | 89.6% / 90.6% | 90.2% | 7.6 vs. 17.0 |
| Probably in training | 23 / 18 (10) | **0.896** [0.867, 0.922] | 0.852 | +0.044 [0.002, 0.101] | 75.9% / 89.5% | 84.3% | 7.7 vs. 18.9 |
| All | 35 / 25 (15) | **0.912** [0.887, 0.937] | 0.869 | +0.044 [0.013, 0.084] | 80.5% / 89.9% | 86.3% | 7.7 vs. 18.2 |

- **Small sample:** the headline AUC rests on 5 new people. The gain over RR variability has a sign-flip p of 0.062, the smallest that 5 people can give. New people scoring above seen ones is probably down to which nights they are.
- **Against the 2000 contest:** 86.3% accuracy over all minutes is below the five best [contest entries](https://physionet.org/content/challenge-2000/1.0.0/top-scores.html) on the same nights (87.3% to 92.6%). Those teams could submit several times and see their score.
- **Apnea vs. healthy nights:** estimated minutes per hour separate the 20 nights with at least 100 apnea minutes from the 10 with under 5 with AUC 0.995 (1.000 for new people, 7 vs. 4). No cutoff was set in advance, so this is ranking only. These are extreme groups; the borderline nights are left out.
- **Signal warning:** 5 nights would be marked unreliable (x08, x14, x15, x16, x17), including the two worst: x15 (41 of 200 apnea minutes caught) and x16 (187 false alarms).
- **Minutes the app refuses to score** count as not flagged. The answers cover up to one more minute than the recording on 20 nights; those minutes are left out.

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

## Demo App

**Try it: [meghnarav.github.io/nightwatch-ecg](https://meghnarav.github.io/nightwatch-ecg/).** The site is a report on the whole project, written for a general reader, with the working model inside it. It opens on a finished example night and can score one live. The model runs inside your browser, so an ECG you open never leaves your device. The first run downloads about 30 MB.

**The example night (x02)** is the first PhysioNet test recording whose age, sex, height and weight match nobody in the 35 training recordings; x01, used before, matches a07 and a16 and is probably the same person. The page shows the experts' published answers next to the model's: they agree on 427 of 469 minutes (204 of 209 apnea minutes caught, 37 of 260 normal minutes wrongly flagged). That is one night; see [Test Nights](#test-nights-x01-to-x35) for all 35. The charts are drawn from `frontend/src/data/`, which `python -m backend.src.build_report_data` rebuilds from the committed results.

The public site and the Docker version share the same page and the same scoring code (`backend/src/screening.py`). The browser uses a NumPy copy of M1 instead of PyTorch; on all 70 recordings (34,395 minutes) it flags exactly the same minutes. Pushing to `main` republishes the site once every test passes. To build it yourself: `cd frontend && npm ci && npm run build:browser-demo` writes it to `frontend/out`.

### Run it with Docker

A FastAPI service queues uploaded ECGs in PostgreSQL, a worker scores them with M1, and a Next.js dashboard shows the result. The trained model is in this repository (`models/m1/`), so all you need is Docker and Node:

```sh
docker compose up -d --build          # API on :8000, plus the worker and database
cd frontend && npm ci && npm run dev  # dashboard on :3000
```

- **Model:** the study's M1 recipe, trained on all 35 labeled recordings. It has no held-out score of its own; the cross-validated v4 results are the evidence for the recipe. Uploading a PhysioNet `a`, `b` or `c` recording only shows the model its own training data. To retrain it (a few minutes): `python -m backend.src.demo_m1`.
- **Signal warning:** the dashboard warns when two independent heartbeat detectors agree on under 95% of beats, when heartbeats can be followed in under 80% of minutes, or when a recording is shorter than an hour. The 95% limit was picked on the study's own recordings, where it catches all 6 with poor beat detection and also flags 5 of the other 29. A recording with no warning can still be scored wrongly.
- **Minutes without usable heartbeats** are not scored. The study did score them, so apnea minutes per hour can differ slightly from the study's.
- **Dashboard address:** if it runs anywhere other than `localhost:3000`, tell the API, for example `ALLOWED_ORIGINS=https://your-dashboard.example docker compose up`, or it will be rejected.
- **Privacy:** raw ECG uploads are deleted once a job completes or fails.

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

# 4. Reproduce v4: one command, safe to stop and rerun (see below)
python -m backend.src.reproduce_v4

# 5. Run test suite
pytest -v tests/ backend/tests/
```

### Rerunning v4

`reproduce_v4` checks the setup, does whatever is missing, then evaluates. The finished runs are in this repository, so with the raw data in place it only prepares the signals and re-evaluates, with no retraining.

```sh
python -m backend.src.reproduce_v4 --check                      # progress and problems; changes nothing
python -m backend.src.reproduce_v4                              # finish whatever is left, then evaluate
python -m backend.src.reproduce_v4 --output-dir runs/my_rerun   # whole study from scratch, about 5 hours
```

- **Interrupted?** Run the same command again. Finished folds are kept, and only folds in progress are lost.
- **Something failed?** Each batch is retried once. Logs are in `runs/reproduce_v4/`.
- **Quick code check:** `python -m backend.src.run_dl_cv_v4 --smoke-test` writes to `runs/smoke_v4`, never to the real results.

The record-ID probe is separate: `python -m backend.src.record_id_probe_v4`.

## Repository Layout

| Path | Contents |
| --- | --- |
| `backend/src/*_v4.py`, `results/dl_cv_v4/` | v4 RR/EDR models, evaluation and results |
| `backend/src/run_dl_cv.py`, `models_dl.py`, `splits_dl.py`, `metrics.py`, `results/dl_cv_v3/` | v3 benchmark, including the M0 baseline and the shared folds |
| `backend/src/run_milestone1.py`, `run_experiments.py`, `run_cv.py`, `train_*.py`, `results/experiments_clean/` | Earlier logistic-regression, federated and differential-privacy experiments |
| `backend/api/`, `backend/worker/`, `frontend/`, `docker-compose.yml` | Demo app: FastAPI service, job worker and Next.js report and dashboard (look and wording: `frontend/design.md`) |

## Limitations

- **Few independent subjects:** only 15 of the 24 subject groups have a recording eligible for within-record AUC, so confidence intervals are wide and exclude healthy sleepers entirely.
- **Beat detection:** the v4 detector agrees poorly with PhysioNet's reference beats in 6 of 35 recordings. In `b03` it finds about 39% of them, and the quality mask alone separates apnea from normal minutes (AUC 0.85).
- **Offline only:** v4 normalizes each recording using the whole night, so its results do not carry over to real-time detection.
- **No clinical AHI:** Reports **apnea minutes per scorable hour** (`flagged_minutes / scorable_hours`), never clinical PSG AHI or diagnostic severity tiers.
- **Small, inferred-subject cohort:** 35 labeled single-lead recordings grouped into 24 suspected subject clusters (`c05`/`c06` forced duplicate; demographic matches marked `suspected_subject_group`).
- **Context tensor memory:** 5-minute context windows (`(N, 5, 6000)` float32) take ~120 KB/window (~55 MB per 480-minute recording; ~2 GB across 35 records if materialized simultaneously).
- **Not for clinical use:** Research benchmark only; not validated on wearables, arrhythmia patients, or independent external cohorts.

## Copyright

Copyright © 2027 Meghna Ravikumar. All rights reserved. No part of this software may be reproduced or distributed without permission.
