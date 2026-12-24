"""Evaluation helpers: metrics, apnea-minutes/hr, disaggregation, and Grad-CAM."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn

try:
    from .preprocess import get_subject_id, record_group
except ImportError:
    from preprocess import get_subject_id, record_group


def apnea_rate_summary(probabilities, quality_ok=None, threshold=0.5):
    """Report flagged apnea minutes per scorable hour (never fabricates AHI tiers)."""
    probs = np.asarray(probabilities, dtype=float)
    mask = (
        np.ones(len(probs), dtype=bool)
        if quality_ok is None
        else np.asarray(quality_ok, dtype=bool)
    )
    if len(probs) != len(mask):
        raise ValueError("probabilities and quality_ok must have the same length")

    total_minutes = len(probs)
    scorable_minutes = int(mask.sum())
    unscorable_minutes = total_minutes - scorable_minutes
    flagged_minutes = int(np.sum((probs >= threshold) & mask))
    scorable_hours = scorable_minutes / 60.0
    apnea_min_per_hr = (
        round(float(flagged_minutes / scorable_hours), 2)
        if scorable_hours > 0
        else None
    )
    coverage_pct = round(
        (scorable_minutes / total_minutes * 100.0) if total_minutes > 0 else 0.0, 2
    )
    return {
        "apnea_minutes_per_hour": apnea_min_per_hr,
        "flagged_minutes": flagged_minutes,
        "scorable_minutes": scorable_minutes,
        "unscorable_minutes": unscorable_minutes,
        "total_minutes": total_minutes,
        "coverage_pct": coverage_pct,
    }


def compute_classification_report(
    labels, probabilities, threshold=0.5
) -> dict[str, Any]:
    """Compute binary metrics, handling undefined recall/AUC as None (not 0.0)."""
    y_true = np.asarray(labels, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    if len(y_true) == 0:
        return {
            "n_windows": 0,
            "accuracy": None,
            "sensitivity": None,
            "recall": None,
            "specificity": None,
            "false_alarm_rate": None,
            "precision": None,
            "f1": None,
            "roc_auc": None,
            "pr_auc": None,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
        }

    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = (
        int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    )
    has_pos = (tp + fn) > 0
    has_neg = (tn + fp) > 0
    has_both = has_pos and has_neg

    sensitivity = (
        float(recall_score(y_true, preds, zero_division=0)) if has_pos else None
    )
    specificity = float(tn / (tn + fp)) if has_neg else None
    false_alarm_rate = float(fp / (tn + fp)) if has_neg else None
    precision = (
        float(precision_score(y_true, preds, zero_division=0))
        if (tp + fp) > 0
        else None
    )
    f1 = float(f1_score(y_true, preds, zero_division=0)) if has_pos else None

    return {
        "n_windows": len(y_true),
        "accuracy": float(accuracy_score(y_true, preds)),
        "sensitivity": sensitivity,
        "recall": sensitivity,
        "specificity": specificity,
        "false_alarm_rate": false_alarm_rate,
        "precision": precision,
        "f1": f1,
        "roc_auc": float(roc_auc_score(y_true, probs)) if has_both else None,
        "pr_auc": float(average_precision_score(y_true, probs)) if has_both else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _dual_quality_metrics(labels, probs, quality_ok, threshold):
    """Report metrics BOTH with and without rejected quality-gate minutes."""
    y_arr = np.asarray(labels, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    mask = np.asarray(quality_ok, dtype=bool)
    rate = apnea_rate_summary(p_arr, quality_ok=mask, threshold=threshold)
    return {
        **rate,
        "quality_filtered": compute_classification_report(
            y_arr[mask], p_arr[mask], threshold=threshold
        ),
        "all_minutes": compute_classification_report(y_arr, p_arr, threshold=threshold),
    }


def within_recording_aucs(
    recording_outputs,
    quality_filtered: bool = True,
    min_apnea_minutes: int = 0,
) -> dict[str, Any]:
    """Average ROC-AUC and PR-AUC across recordings with both classes.

    When min_apnea_minutes > 0, restricts to recordings with at least that many
    positive apnea minutes (falling back to all both-class recordings if none qualify).
    """
    roc_vals: list[float] = []
    pr_vals: list[float] = []
    all_roc: list[float] = []
    all_pr: list[float] = []
    for labels, probs, quality_ok in recording_outputs.values():
        y_arr = np.asarray(labels, dtype=int)
        p_arr = np.asarray(probs, dtype=float)
        if quality_filtered:
            mask = np.asarray(quality_ok, dtype=bool)
            y_arr, p_arr = y_arr[mask], p_arr[mask]
        if len(np.unique(y_arr)) < 2:
            continue
        roc = float(roc_auc_score(y_arr, p_arr))
        pr = float(average_precision_score(y_arr, p_arr))
        all_roc.append(roc)
        all_pr.append(pr)
        if int((y_arr == 1).sum()) >= min_apnea_minutes:
            roc_vals.append(roc)
            pr_vals.append(pr)

    used_roc = roc_vals if roc_vals else all_roc
    used_pr = pr_vals if pr_vals else all_pr
    used_fallback = bool(min_apnea_minutes > 0 and not roc_vals and all_roc)
    return {
        "n_recordings_both_classes": len(used_roc),
        "min_apnea_minutes": min_apnea_minutes,
        "used_fallback_all_both_classes": used_fallback,
        "roc_auc_mean": round(float(np.mean(used_roc)), 4) if used_roc else None,
        "pr_auc_mean": round(float(np.mean(used_pr)), 4) if used_pr else None,
    }


def within_recording_selection_score(
    recording_outputs,
    min_apnea_minutes: int = 30,
    quality_filtered: bool = True,
) -> tuple[float, dict[str, Any]]:
    """Checkpoint selection metric: mean within-recording ROC-AUC (>=30 apnea min).

    Falls back to PR-AUC if ROC-AUC is unavailable, and never uses pooled ROC-AUC
    for checkpoint selection.
    """
    summary = within_recording_aucs(
        recording_outputs,
        quality_filtered=quality_filtered,
        min_apnea_minutes=min_apnea_minutes,
    )
    if summary["roc_auc_mean"] is not None:
        return float(summary["roc_auc_mean"]), summary
    if summary["pr_auc_mean"] is not None:
        return float(summary["pr_auc_mean"]), summary
    return 0.0, summary


def record_prevalence_oracle_baseline(
    recording_outputs, quality_filtered: bool = True
) -> dict[str, Any]:
    """Oracle baseline scoring every minute with its recording's true apnea rate.

    Uses zero ECG signal; within-recording ROC-AUC is 0.500 (constant score per
    recording) by definition, exposing inter-recording severity confounding in
    pooled metrics.
    """
    all_y: list[int] = []
    oracle_p: list[float] = []
    within_roc: list[float] = []
    within_pr: list[float] = []

    for labels, _probs, quality_ok in recording_outputs.values():
        y_arr = np.asarray(labels, dtype=int)
        if quality_filtered:
            mask = np.asarray(quality_ok, dtype=bool)
            y_arr = y_arr[mask]
        if len(y_arr) == 0:
            continue
        prev = float(np.mean(y_arr))
        const_p = np.full(len(y_arr), prev, dtype=float)
        all_y.extend(y_arr.tolist())
        oracle_p.extend(const_p.tolist())
        if len(np.unique(y_arr)) == 2:
            within_roc.append(float(roc_auc_score(y_arr, const_p)))
            within_pr.append(float(average_precision_score(y_arr, const_p)))

    has_both = len(np.unique(all_y)) == 2 if all_y else False
    return {
        "name": "record_prevalence_oracle",
        "uses_ecg": False,
        "pooled_roc_auc": round(float(roc_auc_score(all_y, oracle_p)), 4)
        if has_both
        else None,
        "pooled_pr_auc": round(float(average_precision_score(all_y, oracle_p)), 4)
        if has_both
        else None,
        "within_recording_roc_auc": round(float(np.mean(within_roc)), 4)
        if within_roc
        else None,
        "within_recording_pr_auc": round(float(np.mean(within_pr)), 4)
        if within_pr
        else None,
        "n_recordings_both_classes": len(within_roc),
    }


def per_recording_apnea_rate_report(
    recording_outputs, threshold: float = 0.5
) -> dict[str, Any]:
    """Per-recording predicted vs true apnea minutes/hr, explicitly including c records."""
    rows: dict[str, Any] = {}
    for rid, (labels, probs, quality_ok) in sorted(recording_outputs.items()):
        y_arr = np.asarray(labels, dtype=int)
        p_arr = np.asarray(probs, dtype=float)
        mask = np.asarray(quality_ok, dtype=bool)
        pred_rate = apnea_rate_summary(p_arr, quality_ok=mask, threshold=threshold)
        true_filt = apnea_rate_summary(
            y_arr.astype(float), quality_ok=mask, threshold=0.5
        )
        true_all = apnea_rate_summary(
            y_arr.astype(float),
            quality_ok=np.ones(len(y_arr), dtype=bool),
            threshold=0.5,
        )
        apnea_total = int((y_arr == 1).sum())
        rejected_apnea = int(((y_arr == 1) & (~mask)).sum())
        accepted_total = int(mask.sum())
        accepted_apnea = int(((y_arr == 1) & mask).sum())
        apnea_pct_accepted = (
            round(accepted_apnea / accepted_total * 100.0, 2)
            if accepted_total > 0
            else None
        )
        rows[str(rid)] = {
            "record_group": record_group(str(rid)),
            "coverage_pct": pred_rate["coverage_pct"],
            "apnea_minutes_total": apnea_total,
            "rejected_apnea_minutes": rejected_apnea,
            "apnea_pct_accepted": apnea_pct_accepted,
            "predicted_apnea_minutes_per_hour": pred_rate["apnea_minutes_per_hour"],
            "true_apnea_minutes_per_hour_filtered": true_filt["apnea_minutes_per_hour"],
            "true_apnea_minutes_per_hour_all": true_all["apnea_minutes_per_hour"],
            "quality_filtered": compute_classification_report(
                y_arr[mask], p_arr[mask], threshold=threshold
            ),
            "all_minutes": compute_classification_report(
                y_arr, p_arr, threshold=threshold
            ),
        }
    return rows


def within_record_topk_report(
    recording_outputs,
    top_k_pct: float = 20.0,
    quality_filtered: bool = True,
) -> dict[str, Any]:
    """Evaluate a per-recording relative top-k% rule alongside pooled thresholding."""
    all_y: list[int] = []
    all_pred: list[int] = []
    per_rec: dict[str, Any] = {}
    frac = max(0.0, min(1.0, top_k_pct / 100.0))

    for rid, (labels, probs, quality_ok) in sorted(recording_outputs.items()):
        y_arr = np.asarray(labels, dtype=int)
        p_arr = np.asarray(probs, dtype=float)
        if quality_filtered:
            mask = np.asarray(quality_ok, dtype=bool)
            y_arr, p_arr = y_arr[mask], p_arr[mask]
        if len(y_arr) == 0:
            continue
        k = max(1, round(len(p_arr) * frac))
        cutoff = float(np.sort(p_arr)[-k])
        preds = (p_arr >= cutoff).astype(int)
        all_y.extend(y_arr.tolist())
        all_pred.extend(preds.tolist())
        per_rec[str(rid)] = {
            "top_k_pct": top_k_pct,
            "record_cutoff": round(cutoff, 4),
            "flagged_minutes": int(preds.sum()),
            "metrics": compute_classification_report(y_arr, preds.astype(float), 0.5),
        }

    return {
        "rule": f"top_{top_k_pct:g}_pct_per_recording",
        "overall": compute_classification_report(
            all_y, np.asarray(all_pred, dtype=float), 0.5
        ),
        "by_recording": per_rec,
    }


def build_data_manifest(
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    output_path: str | None = None,
) -> dict[str, Any]:
    """Build per-record manifest with apnea_pct_accepted and rejected_apnea_minutes."""
    import json
    from pathlib import Path

    records: dict[str, Any] = {}
    for rid in sorted(patients.keys()):
        windows, labels, quality = patients[rid]
        y_arr = np.asarray(labels, dtype=int)
        q_arr = np.asarray(quality, dtype=bool)
        total = len(windows)
        accepted = int(q_arr.sum())
        rejected = total - accepted
        apnea_total = int((y_arr == 1).sum())
        apnea_accepted = int(((y_arr == 1) & q_arr).sum())
        rejected_apnea = apnea_total - apnea_accepted
        records[rid] = {
            "record_group": record_group(rid),
            "total_minutes": total,
            "accepted_minutes": accepted,
            "rejected_minutes": rejected,
            "coverage_pct": round((accepted / total * 100.0) if total > 0 else 0.0, 2),
            "apnea_minutes_total": apnea_total,
            "rejected_apnea_minutes": rejected_apnea,
            "apnea_pct_accepted": round(
                (apnea_accepted / accepted * 100.0) if accepted > 0 else 0.0, 2
            ),
        }
    manifest = {
        "n_records": len(records),
        "quality_gate_caveat": (
            "b03 drops ~58 of 440 windows under the quality gate, including ~42 "
            "apnea minutes, reducing its accepted apnea rate from ~16.5% to ~8.1%."
        ),
        "records": records,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2))
    return manifest


def disaggregated_report(
    recording_outputs, clinic_map=None, subject_map=None, threshold=0.5
) -> dict[str, Any]:
    """Break down metrics overall, by clinic, by a/b/c record group, and by subject.

    Requires an explicit canonical subject_map (from results/subject_map.json).
    Every subgroup includes n_subjects, quality coverage (%), and metrics BOTH
    with rejected minutes excluded (quality_filtered) and included (all_minutes).
    """
    if subject_map is None:
        raise ValueError(
            "subject_map is required for disaggregated_report; pass the canonical "
            "mapping loaded from results/subject_map.json."
        )
    if not recording_outputs:
        empty = _dual_quality_metrics([], [], [], threshold)
        return {
            "overall": {"n_subjects": 0, **empty},
            "by_clinic": {},
            "by_record_group": {},
            "by_subject": {},
        }

    @dataclass
    class _Bucket:
        y: list[int] = field(default_factory=list)
        p: list[float] = field(default_factory=list)
        q: list[bool] = field(default_factory=list)
        subjects: set[str] = field(default_factory=set)

    overall = _Bucket()
    clinic_buckets: dict[str, _Bucket] = {}
    group_buckets: dict[str, _Bucket] = {}
    subject_buckets: dict[str, _Bucket] = {}

    for rid, (labels, probs, quality_ok) in sorted(recording_outputs.items()):
        subj = get_subject_id(str(rid), subject_map)
        group = record_group(str(rid))
        clinic = (clinic_map or {}).get(str(rid), "unassigned")
        y_list = np.asarray(labels, dtype=int).tolist()
        p_list = np.asarray(probs, dtype=float).tolist()
        q_list = np.asarray(quality_ok, dtype=bool).tolist()

        for bucket in (
            overall,
            clinic_buckets.setdefault(clinic, _Bucket()),
            group_buckets.setdefault(group, _Bucket()),
            subject_buckets.setdefault(subj, _Bucket()),
        ):
            bucket.y.extend(y_list)
            bucket.p.extend(p_list)
            bucket.q.extend(q_list)
            bucket.subjects.add(subj)

    def _finalize(bucket: _Bucket):
        return {
            "n_subjects": len(bucket.subjects),
            **_dual_quality_metrics(bucket.y, bucket.p, bucket.q, threshold),
        }

    return {
        "overall": _finalize(overall),
        "by_clinic": {k: _finalize(v) for k, v in sorted(clinic_buckets.items())},
        "by_record_group": {k: _finalize(v) for k, v in sorted(group_buckets.items())},
        "by_subject": {k: _finalize(v) for k, v in sorted(subject_buckets.items())},
    }


def tune_threshold(y_true, probs, max_false_alarm_rate=0.1):
    """Pick highest-sensitivity threshold on validation data respecting max FPR.

    Uses np.r_[probs, np.inf] as candidates so degenerate cases (all-0/all-1 labels
    or identical probabilities like [1, 1, 1]) never raise ValueError.
    """
    labels = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probs, dtype=float)
    if len(labels) == 0 or len(probabilities) == 0:
        return {"threshold": 0.5, "sensitivity": None, "false_alarm_rate": None}

    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    candidates = np.unique(np.r_[probabilities, np.inf])

    valid = []
    for t in candidates:
        preds = probabilities >= t
        far = int((preds & (labels == 0)).sum()) / negatives if negatives > 0 else 0.0
        sens = int((preds & (labels == 1)).sum()) / positives if positives > 0 else 0.0
        if far <= max_false_alarm_rate:
            valid.append((sens, -far, float(t), far))

    if not valid:
        return {
            "threshold": float("inf"),
            "sensitivity": 0.0 if positives > 0 else None,
            "false_alarm_rate": 0.0 if negatives > 0 else None,
        }

    sens, _, best_t, far = max(valid)
    return {
        "threshold": best_t,
        "sensitivity": float(sens) if positives > 0 else None,
        "false_alarm_rate": float(far) if negatives > 0 else None,
    }


def summarize_across_folds(
    reports, keys=("accuracy", "sensitivity", "specificity", "f1", "roc_auc", "pr_auc")
):
    """Compute mean ± std across folds, ignoring undefined (None) values."""
    summary: dict[str, dict[str, float | int | None]] = {}
    for key in keys:
        vals = [float(r[key]) for r in reports if r.get(key) is not None]
        if vals:
            summary[key] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "n": len(vals),
            }
        else:
            summary[key] = {"mean": None, "std": None, "n": 0}
    return summary


def _find_last_conv1d(module):
    last_conv = None
    for layer in module.modules():
        if isinstance(layer, nn.Conv1d):
            last_conv = layer
    if last_conv is None:
        raise ValueError("model does not contain a Conv1d layer for 1D Grad-CAM")
    return last_conv


def gradcam_1d(model, window, device=None):
    """Non-clinical stretch helper: normalized 1D Grad-CAM weights in [0, 1]."""
    if device is None:
        device = next(model.parameters()).device

    target_layer = _find_last_conv1d(getattr(model, "encoder", model))
    activations, gradients = [], []

    def forward_hook(_mod, _inp, out):
        activations.append(out)
        out.register_hook(lambda grad: gradients.append(grad))

    handle = target_layer.register_forward_hook(forward_hook)
    was_training = model.training
    model.eval()
    try:
        x = torch.as_tensor(window, dtype=torch.float32, device=device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        x = x.detach().requires_grad_(True)
        model.zero_grad()
        logit = model(x)
        logit.sum().backward()

        act = activations[0].detach()
        grad = gradients[0].detach()
        weights = grad.mean(dim=-1, keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        upsampled = F.interpolate(
            cam, size=x.shape[-1], mode="linear", align_corners=False
        )
        saliency = upsampled.squeeze().cpu().numpy()
        max_val = float(saliency.max())
        if max_val > 0:
            saliency = saliency / max_val
        return np.clip(saliency, 0.0, 1.0).astype(np.float32)
    finally:
        handle.remove()
        model.train(was_training)
