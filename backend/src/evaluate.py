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


def disaggregated_report(
    recording_outputs, clinic_map=None, subject_map=None, threshold=0.5
) -> dict[str, Any]:
    """Break down metrics overall, by clinic, by a/b/c record group, and by subject.

    Every subgroup includes n_subjects, quality coverage (%), and metrics BOTH
    with rejected minutes excluded (quality_filtered) and included (all_minutes).
    """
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
