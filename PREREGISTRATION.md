# v4 Preregistration: Small RR/EDR Sequence Models vs. Physiological Baseline

Frozen before any v4 training or tuning runs.

## Hypotheses
- **H1 (Primary):** A hybrid model (`M2`: 2 Hz RR/EDR/mask sequence CNN + standardized v3 features) beats `M0` (`rr_baseline` v3, frozen) on per-group within-recording ROC-AUC.
- **H2 (Exploratory):** A sequence-only CNN (`M1`: 2 Hz RR/EDR/mask only) matches or beats `M0` on per-group within-recording ROC-AUC.
- **H3:** Calibrated recording-level apnea-minutes estimates (`60 * mean(calibrated_prob)`) beat the training-only constant-mean predictor on MAE across the 35 pooled out-of-fold recordings.

## Protocol (Unchanged from v3)
- **Outer splits:** 6 stratified suspected-subject-grouped folds (`split_seed=42`, 24 inferred groups; `c05`/`c06` forced duplicate).
- **Inner splits:** 4 grouped inner folds inside each outer training set (for hyperparameter selection, median best epoch, and 2-parameter Platt scaling).
- **Quality gate:** `min_apnea_minutes=30` (exact eligible group count computed from manifest before running).
- **Seeds:** `42, 43, 44` for `M1` and `M2`; `M0` is deterministic (`seed=42`).
- **Context:** ±2 minutes (5-minute window, 600 samples × 3 channels at 2 Hz).

## Models
- **M0:** `rr_baseline` (v3, frozen).
- **M1:** Sequence CNN — 3 depthwise-separable conv blocks (16→32→32), GroupNorm, GELU, dropout 0.3, avg+max pooling, linear head (≤ 30k params).
- **M2:** `M1` embedding concatenated with standardized v3 features, small MLP (≤ 40k params).

## Primary Endpoint & Decision Rules
- **Endpoint:** Paired per-group difference vs. `M0` on within-recording ROC-AUC (paired bootstrap over groups + sign-flip permutation check; Holm correction across H1 and H2).
- **Win:** mean Δ ≥ +0.02 and 95% CI lower bound > 0.
- **Tie:** 95% CI lies entirely within ±0.02.
- **Loss:** 95% CI upper bound < 0.
- **Otherwise:** Inconclusive.

## Negative Controls & Ablations
- Label-permutation control (expect within-recording AUC ≈ 0.50).
- Record-ID probe comparing raw ECG windows vs. 2 Hz RR/EDR sequences.
- Exploratory ablations: drop RR / EDR / mask; context 0, ±2, ±4; learning curve (25%, 50%, 75%, 100% of training groups).
