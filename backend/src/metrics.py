"""Evaluation metrics: min-30 subject-weighted within_record_auc & apnea min/hr."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def within_record_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    record_ids: np.ndarray | list[str],
    quality_ok: np.ndarray | None = None,
    min_apnea_minutes: int = 30,
    record_to_subject: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute subject-group-weighted mean within-recording ROC-AUC and PR-AUC.

    Restricts eligibility to recordings with both classes AND at least
    `min_apnea_minutes` positive apnea minutes. When `record_to_subject` is
    provided, averages across recordings within each subject group first so
    duplicate recordings (e.g., c05/c06) are not double-counted.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    rids = np.asarray(record_ids, dtype=str)
    mask = (
        np.ones(len(y), dtype=bool)
        if quality_ok is None
        else np.asarray(quality_ok, dtype=bool)
    )

    unique_rids = sorted(set(rids.tolist()))
    subj_rocs: dict[str, list[float]] = {}
    subj_prs: dict[str, list[float]] = {}
    n_both_classes = 0
    n_eligible = 0
    per_record: dict[str, dict[str, Any]] = {}

    for rid in unique_rids:
        sel = (rids == rid) & mask
        yr, pr = y[sel], p[sel]
        if len(yr) == 0:
            per_record[rid] = {
                "n_windows": 0,
                "n_apnea": 0,
                "eligible": False,
                "roc_auc": None,
                "pr_auc": None,
            }
            continue
        n_apnea = int((yr == 1).sum())
        has_both = len(np.unique(yr)) == 2
        if has_both:
            n_both_classes += 1
        eligible = has_both and (n_apnea >= min_apnea_minutes)
        if eligible:
            roc = float(roc_auc_score(yr, pr))
            ap = float(average_precision_score(yr, pr))
            n_eligible += 1
            subj = (
                record_to_subject.get(rid, rid)
                if record_to_subject is not None
                else rid
            )
            subj_rocs.setdefault(subj, []).append(roc)
            subj_prs.setdefault(subj, []).append(ap)
        else:
            roc = float(roc_auc_score(yr, pr)) if has_both else None
            ap = float(average_precision_score(yr, pr)) if has_both else None
        per_record[rid] = {
            "n_windows": int(len(yr)),
            "n_apnea": n_apnea,
            "eligible": eligible,
            "prevalence": round(float(yr.mean()), 4),
            "roc_auc": round(roc, 4) if roc is not None else None,
            "pr_auc": round(ap, 4) if ap is not None else None,
        }

    group_roc_means = [float(np.mean(v)) for v in subj_rocs.values()]
    group_pr_means = [float(np.mean(v)) for v in subj_prs.values()]
    return {
        "within_record_auc": (
            round(float(np.mean(group_roc_means)), 4) if group_roc_means else None
        ),
        "within_record_pr_auc": (
            round(float(np.mean(group_pr_means)), 4) if group_pr_means else None
        ),
        "min_apnea_minutes": int(min_apnea_minutes),
        "n_recordings_both_classes": n_both_classes,
        "n_recordings_eligible": n_eligible,
        "n_subject_groups": len(group_roc_means),
        "n_recordings_total": len(unique_rids),
        "per_record": per_record,
    }


def compute_pooled_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute pooled binary classification metrics across all windows."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0:
        return {
            "n_windows": 0,
            "accuracy": None,
            "sensitivity": None,
            "specificity": None,
            "precision": None,
            "f1": None,
            "roc_auc": None,
            "pr_auc": None,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
        }
    preds = (p >= threshold).astype(int)
    tn, fp, fn, tp = (
        int(v) for v in confusion_matrix(y, preds, labels=[0, 1]).ravel()
    )
    has_pos = (tp + fn) > 0
    has_neg = (tn + fp) > 0
    has_both = has_pos and has_neg
    return {
        "n_windows": int(len(y)),
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "sensitivity": (
            round(float(recall_score(y, preds, zero_division=0)), 4)
            if has_pos
            else None
        ),
        "specificity": round(float(tn / (tn + fp)), 4) if has_neg else None,
        "precision": (
            round(float(precision_score(y, preds, zero_division=0)), 4)
            if (tp + fp) > 0
            else None
        ),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 4) if has_pos else None,
        "roc_auc": round(float(roc_auc_score(y, p)), 4) if has_both else None,
        "pr_auc": round(float(average_precision_score(y, p)), 4) if has_both else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def tune_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1",
) -> float:
    """Crash-proof threshold tuning on validation data using np.r_[probs, np.inf]."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5
    candidates = np.unique(np.r_[p, np.inf])
    if len(candidates) > 512:
        q = np.linspace(0.0, 1.0, 256)
        candidates = np.unique(np.r_[np.quantile(p, q), np.inf])

    best_score = -1.0
    best_thr = 0.5
    for t in candidates:
        preds = (p >= t).astype(int)
        if metric == "f1":
            score = float(f1_score(y, preds, zero_division=0))
        else:
            tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            score = float(sens + spec - 1.0)
        if score > best_score:
            best_score = score
            best_thr = float(t)
    return 0.5 if not np.isfinite(best_thr) else best_thr


def estimate_recording_apnea_rate(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    record_ids: np.ndarray | list[str],
    threshold: float = 0.5,
    quality_ok: np.ndarray | None = None,
) -> dict[str, Any]:
    """Estimate minute-level apnea minutes/hour per recording (NOT clinical AHI)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    rids = np.asarray(record_ids, dtype=str)
    mask = (
        np.ones(len(y), dtype=bool)
        if quality_ok is None
        else np.asarray(quality_ok, dtype=bool)
    )

    true_vals: list[float] = []
    pred_vals: list[float] = []
    per_record: dict[str, dict[str, float | int | None]] = {}

    for rid in sorted(set(rids.tolist())):
        sel = (rids == rid) & mask
        yr, pr = y[sel], p[sel]
        hours = len(yr) / 60.0
        if hours <= 0:
            per_record[rid] = {
                "scorable_minutes": 0,
                "true_apnea_min_per_hr": None,
                "pred_apnea_min_per_hr": None,
                "abs_error": None,
            }
            continue
        true_rate = float(yr.sum() / hours)
        pred_rate = float((pr >= threshold).sum() / hours)
        true_vals.append(true_rate)
        pred_vals.append(pred_rate)
        per_record[rid] = {
            "scorable_minutes": int(len(yr)),
            "true_apnea_min_per_hr": round(true_rate, 2),
            "pred_apnea_min_per_hr": round(pred_rate, 2),
            "abs_error": round(abs(pred_rate - true_rate), 2),
        }

    mae = (
        round(float(np.mean(np.abs(np.asarray(pred_vals) - np.asarray(true_vals)))), 3)
        if true_vals
        else None
    )
    pearson_val: float | None = None
    spearman_val: float | None = None
    if len(true_vals) >= 2 and np.std(true_vals) > 0 and np.std(pred_vals) > 0:
        pearson_val = round(float(pearsonr(true_vals, pred_vals).statistic), 4)
        spearman_val = round(float(spearmanr(true_vals, pred_vals).statistic), 4)

    return {
        "apnea_min_per_hr_mae": mae,
        "pearson_r": pearson_val,
        "spearman_rho": spearman_val,
        "n_recordings": len(true_vals),
        "per_record": per_record,
        "note": "Predicted vs true apnea minutes/hour (not clinical PSG AHI).",
    }


def constant_apnea_rate_baseline(
    y_true: np.ndarray,
    record_ids: np.ndarray | list[str],
    train_mean_apnea_min_per_hr: float,
    quality_ok: np.ndarray | None = None,
) -> dict[str, Any]:
    """Predict the training fold's mean apnea min/hr on every test recording."""
    y = np.asarray(y_true, dtype=int)
    rids = np.asarray(record_ids, dtype=str)
    mask = (
        np.ones(len(y), dtype=bool)
        if quality_ok is None
        else np.asarray(quality_ok, dtype=bool)
    )
    errs: list[float] = []
    for rid in sorted(set(rids.tolist())):
        sel = (rids == rid) & mask
        yr = y[sel]
        hours = len(yr) / 60.0
        if hours <= 0:
            continue
        true_rate = float(yr.sum() / hours)
        errs.append(abs(train_mean_apnea_min_per_hr - true_rate))
    return {
        "uses_ecg": False,
        "train_mean_apnea_min_per_hr": round(float(train_mean_apnea_min_per_hr), 3),
        "apnea_min_per_hr_mae": round(float(np.mean(errs)), 3) if errs else None,
        "n_recordings": len(errs),
    }


def record_prevalence_oracle(
    y_true: np.ndarray,
    record_ids: np.ndarray | list[str],
    quality_ok: np.ndarray | None = None,
) -> dict[str, Any]:
    """Pooled prevalence oracle (within_record_auc is 0.500 by construction)."""
    y = np.asarray(y_true, dtype=int)
    rids = np.asarray(record_ids, dtype=str)
    mask = (
        np.ones(len(y), dtype=bool)
        if quality_ok is None
        else np.asarray(quality_ok, dtype=bool)
    )
    ym, rm = y[mask], rids[mask]
    oracle_p = np.zeros(len(ym), dtype=float)
    for rid in set(rm.tolist()):
        sel = rm == rid
        oracle_p[sel] = float(ym[sel].mean())
    pooled = compute_pooled_metrics(ym, oracle_p, threshold=0.5)
    return {
        "uses_ecg": False,
        "within_record_auc": 0.5,
        "pooled_roc_auc": pooled["roc_auc"],
        "pooled_pr_auc": pooled["pr_auc"],
        "note": "Constant score per recording; within_record_auc is 0.5 by construction.",
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    record_ids: np.ndarray | list[str],
    threshold: float = 0.5,
    quality_ok: np.ndarray | None = None,
    min_apnea_minutes: int = 30,
    record_to_subject: dict[str, str] | None = None,
    train_mean_apnea_min_per_hr: float | None = None,
) -> dict[str, Any]:
    """Full v3 evaluation bundle with min-30 subject-weighted within_record_auc."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    rids = np.asarray(record_ids, dtype=str)
    mask = (
        np.ones(len(y), dtype=bool)
        if quality_ok is None
        else np.asarray(quality_ok, dtype=bool)
    )
    yf, pf, rf = y[mask], p[mask], rids[mask]
    within_filt = within_record_auc(
        yf,
        pf,
        rf,
        min_apnea_minutes=min_apnea_minutes,
        record_to_subject=record_to_subject,
    )
    within_all = within_record_auc(
        y,
        p,
        rids,
        min_apnea_minutes=min_apnea_minutes,
        record_to_subject=record_to_subject,
    )
    pooled_filt = compute_pooled_metrics(yf, pf, threshold=threshold)
    pooled_all = compute_pooled_metrics(y, p, threshold=threshold)
    rate_filt = estimate_recording_apnea_rate(yf, pf, rf, threshold=threshold)
    oracle = record_prevalence_oracle(yf, rf)
    const_base = (
        constant_apnea_rate_baseline(yf, rf, train_mean_apnea_min_per_hr)
        if train_mean_apnea_min_per_hr is not None
        else None
    )
    return {
        "threshold": round(float(threshold), 4),
        "min_apnea_minutes": int(min_apnea_minutes),
        "test_prevalence": round(float(yf.mean()), 4) if len(yf) > 0 else None,
        "coverage_pct": round(float(mask.mean() * 100.0), 2) if len(mask) > 0 else 0.0,
        "within_record_auc": within_filt["within_record_auc"],
        "within_record_pr_auc": within_filt["within_record_pr_auc"],
        "n_recordings_both_classes": within_filt["n_recordings_both_classes"],
        "n_recordings_eligible": within_filt["n_recordings_eligible"],
        "n_subject_groups": within_filt["n_subject_groups"],
        "within_record_auc_all_minutes": within_all["within_record_auc"],
        "within_record_pr_auc_all_minutes": within_all["within_record_pr_auc"],
        "pooled": pooled_filt,
        "pooled_all_minutes": pooled_all,
        "apnea_min_per_hr_mae": rate_filt["apnea_min_per_hr_mae"],
        "apnea_min_per_hr_pearson_r": rate_filt["pearson_r"],
        "apnea_min_per_hr_spearman_rho": rate_filt["spearman_rho"],
        "apnea_min_per_hr_estimation": rate_filt,
        "constant_baseline": const_base,
        "record_prevalence_oracle": oracle,
        "per_record": within_filt["per_record"],
    }
