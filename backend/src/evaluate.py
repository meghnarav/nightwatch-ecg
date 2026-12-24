"""Evaluation helpers: metrics, disaggregation, threshold tuning, and 1D Grad-CAM."""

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

SEVERITY_ORDER = ("Normal", "Mild", "Moderate", "Severe")


def classify_ahi(ahi_score):
    """Map estimated AHI (flagged apnea minutes per hour) to standard severity tiers."""
    if ahi_score < 5:
        return "Normal"
    if ahi_score < 15:
        return "Mild"
    if ahi_score < 30:
        return "Moderate"
    return "Severe"


def estimate_ahi(probabilities, quality_ok=None, threshold=0.5):
    """Estimate per-patient AHI from minute probabilities and quality flags."""
    probs = np.asarray(probabilities, dtype=float)
    if quality_ok is None:
        mask = np.ones(len(probs), dtype=bool)
    else:
        mask = np.asarray(quality_ok, dtype=bool)
    if len(probs) != len(mask):
        raise ValueError("probabilities and quality_ok must have the same length")

    total_minutes = len(probs)
    scorable_minutes = int(mask.sum())
    unscorable_minutes = total_minutes - scorable_minutes
    flagged_minutes = int(np.sum((probs >= threshold) & mask))
    ahi_score = (
        (flagged_minutes / (scorable_minutes / 60.0)) if scorable_minutes > 0 else 0.0
    )

    return {
        "ahi_score": round(float(ahi_score), 1),
        "severity": classify_ahi(ahi_score),
        "flagged_minutes": flagged_minutes,
        "scorable_minutes": scorable_minutes,
        "unscorable_minutes": unscorable_minutes,
        "total_minutes": total_minutes,
    }


def compute_classification_report(labels, probabilities, threshold=0.5):
    """Compute binary classification metrics, confusion matrix, and AUC scores."""
    y_true = np.asarray(labels, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    if len(y_true) == 0:
        return {
            "accuracy": 0.0,
            "sensitivity": 0.0,
            "recall": 0.0,
            "specificity": 0.0,
            "false_alarm_rate": 0.0,
            "precision": 0.0,
            "f1": 0.0,
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
        }

    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = (
        int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    )
    sensitivity = float(recall_score(y_true, preds, zero_division=0))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    false_alarm_rate = fp / (tn + fp) if (tn + fp) > 0 else 0.0

    has_both_classes = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, probs)) if has_both_classes else float("nan")
    pr_auc = (
        float(average_precision_score(y_true, probs))
        if has_both_classes
        else float("nan")
    )

    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "sensitivity": sensitivity,
        "recall": sensitivity,
        "specificity": float(specificity),
        "false_alarm_rate": float(false_alarm_rate),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def per_recording_report(recording_outputs, threshold=0.5):
    """Compute metrics and AHI estimate per recording.

    recording_outputs maps record_id -> (labels, probabilities, quality_ok).
    """
    report = {}
    for record_id, (labels, probs, quality_ok) in sorted(recording_outputs.items()):
        mask = np.asarray(quality_ok, dtype=bool)
        y_arr = np.asarray(labels, dtype=int)
        p_arr = np.asarray(probs, dtype=float)
        metrics = compute_classification_report(y_arr[mask], p_arr[mask], threshold)
        ahi = estimate_ahi(p_arr, quality_ok=mask, threshold=threshold)
        true_ahi = estimate_ahi(y_arr.astype(float), quality_ok=mask, threshold=0.5)
        report[record_id] = {
            **metrics,
            **ahi,
            "true_ahi_score": true_ahi["ahi_score"],
            "true_severity": true_ahi["severity"],
        }
    return report


def _assign_default_clinics(recording_outputs, client_count=3):
    ordered = sorted(
        recording_outputs.keys(),
        key=lambda rid: float(np.mean(recording_outputs[rid][0])),
    )
    clinic_map = {}
    for idx, group in enumerate(
        np.array_split(ordered, min(client_count, len(ordered)))
    ):
        for rid in group:
            clinic_map[str(rid)] = f"clinic_{idx + 1}"
    return clinic_map


def disaggregated_report(recording_outputs, clinic_map=None, threshold=0.5):
    """Return metrics disaggregated overall, by clinic, by severity, and by record."""
    if not recording_outputs:
        empty = compute_classification_report([], [], threshold)
        return {
            "overall": empty,
            "by_clinic": {},
            "by_severity": {},
            "by_recording": {},
        }

    all_y, all_p = [], []
    by_rec = per_recording_report(recording_outputs, threshold=threshold)
    active_clinic_map = (
        clinic_map if clinic_map else _assign_default_clinics(recording_outputs)
    )

    clinic_buckets: dict[str, tuple[list[int], list[float]]] = {}
    severity_buckets: dict[str, tuple[list[int], list[float]]] = {}

    for rid, (labels, probs, quality_ok) in sorted(recording_outputs.items()):
        mask = np.asarray(quality_ok, dtype=bool)
        y_m = np.asarray(labels, dtype=int)[mask]
        p_m = np.asarray(probs, dtype=float)[mask]
        all_y.extend(y_m.tolist())
        all_p.extend(p_m.tolist())

        clinic = active_clinic_map.get(str(rid), "unassigned")
        cy, cp = clinic_buckets.setdefault(clinic, ([], []))
        cy.extend(y_m.tolist())
        cp.extend(p_m.tolist())

        sev = by_rec[rid]["true_severity"]
        sy, sp = severity_buckets.setdefault(sev, ([], []))
        sy.extend(y_m.tolist())
        sp.extend(p_m.tolist())

    by_clinic = {
        name: compute_classification_report(ys, ps, threshold=threshold)
        for name, (ys, ps) in sorted(clinic_buckets.items())
    }
    by_severity = {
        sev: compute_classification_report(*severity_buckets[sev], threshold=threshold)
        for sev in SEVERITY_ORDER
        if sev in severity_buckets
    }

    return {
        "overall": compute_classification_report(all_y, all_p, threshold=threshold),
        "by_clinic": by_clinic,
        "by_severity": by_severity,
        "by_recording": by_rec,
    }


def threshold_curve(labels, probabilities, thresholds=None):
    """Compute sensitivity (recall) and false-alarm rate (FPR) across thresholds."""
    y_true = np.asarray(labels, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    if thresholds is None:
        thresholds = np.round(np.arange(0.1, 0.91, 0.05), 2)
    positives = int((y_true == 1).sum())
    negatives = int((y_true == 0).sum())
    curve = []
    for t in thresholds:
        preds = probs >= t
        sens = int((preds & (y_true == 1)).sum()) / positives if positives > 0 else 0.0
        far = int((preds & (y_true == 0)).sum()) / negatives if negatives > 0 else 0.0
        curve.append(
            {
                "threshold": float(t),
                "sensitivity": float(sens),
                "false_alarm_rate": float(far),
            }
        )
    return curve


def tune_threshold(y_true, probs, max_false_alarm_rate=0.1):
    """Pick the highest-sensitivity threshold respecting max_false_alarm_rate.

    Uses np.r_[probs, np.inf] as candidate thresholds so degenerate cases
    (e.g. identical probabilities or single-class labels) never raise ValueError.
    """
    labels = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probs, dtype=float)
    if len(labels) == 0 or len(probabilities) == 0:
        return {"threshold": 0.5, "sensitivity": 0.0, "false_alarm_rate": 0.0}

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
            "sensitivity": 0.0,
            "false_alarm_rate": 0.0,
        }

    sens, _, best_t, far = max(valid)
    return {
        "threshold": best_t,
        "sensitivity": float(sens),
        "false_alarm_rate": float(far),
    }


def check_patient_leakage(patients, train_ratio=0.7, seed=42):
    """Compare random window splitting against strict patient-level splitting."""
    patient_ids = sorted(patients.keys())
    if len(patient_ids) < 2:
        raise ValueError("at least two patients are required for a leakage check")

    all_pids = []
    for pid in patient_ids:
        n_windows = len(patients[pid][0])
        all_pids.extend([pid] * n_windows)
    all_pids = np.asarray(all_pids)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(all_pids))
    split_at = max(1, int(len(all_pids) * train_ratio))
    rand_train_pids = set(all_pids[idx[:split_at]])
    rand_test_pids = set(all_pids[idx[split_at:]])
    rand_overlap = rand_train_pids & rand_test_pids

    shuffled_patients = rng.permutation(patient_ids)
    p_split = max(1, int(len(shuffled_patients) * train_ratio))
    pat_train_pids = set(shuffled_patients[:p_split])
    pat_test_pids = set(shuffled_patients[p_split:])
    pat_overlap = pat_train_pids & pat_test_pids

    return {
        "total_patients": len(patient_ids),
        "total_windows": len(all_pids),
        "random_window_split": {
            "train_patients": len(rand_train_pids),
            "test_patients": len(rand_test_pids),
            "overlapping_patients": len(rand_overlap),
            "leakage_fraction": round(
                len(rand_overlap) / max(len(rand_test_pids), 1), 3
            ),
        },
        "patient_level_split": {
            "train_patients": len(pat_train_pids),
            "test_patients": len(pat_test_pids),
            "overlapping_patients": len(pat_overlap),
            "leakage_fraction": 0.0,
        },
    }


def _find_last_conv1d(module):
    last_conv = None
    for layer in module.modules():
        if isinstance(layer, nn.Conv1d):
            last_conv = layer
    if last_conv is None:
        raise ValueError("model does not contain a Conv1d layer for 1D Grad-CAM")
    return last_conv


def gradcam_1d(model, window, device=None):
    """Return normalized 1D Grad-CAM weights in [0, 1] for a 1-minute window."""
    if device is None:
        device = next(model.parameters()).device

    target_layer = _find_last_conv1d(getattr(model, "encoder", model))
    activations = []
    gradients = []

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

        act = activations[0].detach()  # (1, C, T')
        grad = gradients[0].detach()  # (1, C, T')
        weights = grad.mean(dim=-1, keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # (1, 1, T')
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
