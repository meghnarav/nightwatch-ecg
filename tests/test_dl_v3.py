"""Unit tests for v3 audit-remediation fixes (splits_dl, metrics, resume, welch)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.src.metrics import (
    constant_apnea_rate_baseline,
    evaluate_predictions,
    within_record_auc,
)
from backend.src.models_dl import _band_power, build_feature_context
from backend.src.run_dl_cv import _is_fold_complete, _save_fold_artifacts
from backend.src.splits_dl import build_stratified_cv_folds, load_subject_clusters


def test_splits_dl_determinism_no_leakage_and_distinct_val():
    smap_path = Path("results/subject_map.json")
    if not smap_path.is_file():
        pytest.skip("results/subject_map.json not present")
    clusters, _ = load_subject_clusters(smap_path)
    folds_a = build_stratified_cv_folds(clusters, n_folds=6, n_val_groups=4, seed=42)
    folds_b = build_stratified_cv_folds(clusters, n_folds=6, n_val_groups=4, seed=42)
    assert folds_a == folds_b
    assert len(folds_a) == 6

    val_sets = [tuple(f["val_groups"]) for f in folds_a]
    assert len(set(val_sets)) == 6

    for f in folds_a:
        tr, va, te = set(f["train_groups"]), set(f["val_groups"]), set(f["test_groups"])
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        assert len(te) == 4
        assert len(f["test_records"]) >= 2
        cls = f["test_class_breakdown"]
        assert cls["a"] > 0 or cls["b"] > 0


def test_metrics_min30_subject_weighting_and_apnea_rate_naming():
    # r_short has only 5 apnea min (filtered out by min_apnea_minutes=30).
    # c05 and c06 belong to the same subject group -> averaged together as 1 group.
    y = np.array(
        [1] * 35 + [0] * 35  # c05: AUC = 1.0
        + [1] * 35 + [0] * 35  # c06: AUC = 0.0 (same subject as c05 -> group mean 0.5)
        + [1] * 35 + [0] * 35  # a01: AUC = 1.0 (separate subject)
        + [1] * 5 + [0] * 35  # r_short: excluded (<30 apnea min)
    )
    p = np.array(
        [0.9] * 35 + [0.1] * 35
        + [0.1] * 35 + [0.9] * 35
        + [0.9] * 35 + [0.1] * 35
        + [0.9] * 5 + [0.1] * 35
    )
    rids = np.array(
        ["c05"] * 70 + ["c06"] * 70 + ["a01"] * 70 + ["r_short"] * 40
    )
    rts = {"c05": "dup_subj", "c06": "dup_subj", "a01": "subj_a", "r_short": "subj_s"}

    out = within_record_auc(
        y, p, rids, min_apnea_minutes=30, record_to_subject=rts
    )
    assert out["n_recordings_both_classes"] == 4
    assert out["n_recordings_eligible"] == 3
    assert out["n_subject_groups"] == 2
    # Subject-group mean: (mean(1.0, 0.0) + 1.0) / 2 = 0.75 (NOT 2.0 / 3 = 0.6667).
    assert out["within_record_auc"] == pytest.approx(0.75, abs=1e-4)

    bundle = evaluate_predictions(
        y,
        p,
        rids,
        threshold=0.5,
        min_apnea_minutes=30,
        record_to_subject=rts,
        train_mean_apnea_min_per_hr=20.0,
    )
    assert "apnea_min_per_hr_mae" in bundle
    assert "apnea_min_per_hr_pearson_r" in bundle
    assert "apnea_min_per_hr_spearman_rho" in bundle
    assert bundle["constant_baseline"]["train_mean_apnea_min_per_hr"] == 20.0
    assert bundle["record_prevalence_oracle"]["within_record_auc"] == 0.5
    assert "ahi_" not in json.dumps(bundle)

    const_out = constant_apnea_rate_baseline(
        np.array([1] * 30 + [0] * 30), np.array(["x"] * 60), 20.0
    )
    assert const_out["apnea_min_per_hr_mae"] == pytest.approx(10.0, abs=1e-4)


def test_is_fold_complete_config_guard(tmp_path):
    rdir = tmp_path / "fold_1" / "resnet1d_seed_42"
    cfg = {
        "model": "resnet1d",
        "fold": 1,
        "n_folds": 6,
        "seed": 42,
        "split_seed": 42,
        "epochs": 30,
        "batch_size": 64,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "dropout": 0.3,
        "scheduler": "cosine",
        "per_record_norm": False,
        "augment": False,
        "context_minutes": 1,
        "min_apnea_minutes": 30,
        "data_manifest_sha256": "abc123",
    }
    _save_fold_artifacts(
        rdir,
        {"ok": True},
        cfg,
        np.array([0, 1]),
        np.array([0.2, 0.8]),
        np.array(["a01", "a01"]),
        np.array([True, True]),
        {"w": 1},
    )
    assert _is_fold_complete(rdir, expected_config=cfg) is True

    mismatched = dict(cfg, lr=3e-4)
    assert _is_fold_complete(rdir, expected_config=mismatched) is False

    mismatched_ctx = dict(cfg, context_minutes=5)
    assert _is_fold_complete(rdir, expected_config=mismatched_ctx) is False


def test_feature_context_and_cvhr_welch_resolution():
    feats = np.arange(12, dtype=np.float32).reshape(4, 3)
    ctx = build_feature_context(feats, half_context=1)
    assert ctx.shape == (4, 9)
    assert np.all(ctx[0, :3] == 0.0)
    assert np.array_equal(ctx[0, 3:6], feats[0])
    assert np.array_equal(ctx[0, 6:9], feats[1])
    assert np.all(ctx[-1, 6:9] == 0.0)

    # 60s @ 4 Hz with a 0.025 Hz CVHR oscillation should carry clear power in 0.01-0.04 Hz.
    t = np.linspace(0.0, 60.0, 240, endpoint=False)
    sig = np.sin(2.0 * np.pi * 0.025 * t)
    pwr = _band_power(sig, fs=4.0, low=0.01, high=0.04)
    assert pwr > 0.1
