"""Unit tests for v3 audit-remediation fixes (splits, metrics, resume, welch)."""

import json
from pathlib import Path

import numpy as np
import pytest

from backend.src.metrics import (
    constant_predictor_baseline,
    evaluate_predictions,
    within_record_auc,
)
from backend.src.models_dl import _band_power, _stack_feature_context
from backend.src.run_dl_cv import _is_fold_complete, _RESUME_KEYS
from backend.src.splits_dl import build_stratified_cv_folds, load_subject_clusters


def test_splits_dl_determinism_disjoint_and_distinct_val_sets():
    clusters = {f"subj_{i:02d}": [f"a{i:02d}" if i < 12 else f"b{i:02d}" if i < 18 else f"c{i:02d}"] for i in range(24)}
    folds_a = build_stratified_cv_folds(clusters, n_folds=6, n_val_groups=4, split_seed=42)
    folds_b = build_stratified_cv_folds(clusters, n_folds=6, n_val_groups=4, split_seed=42)
    assert folds_a == folds_b

    val_sets = [tuple(f["val_groups"]) for f in folds_a]
    assert len(set(val_sets)) > 1
    for f in folds_a:
        tr, va, te = set(f["train_groups"]), set(f["val_groups"]), set(f["test_groups"])
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        assert len(te) == 4


def test_splits_dl_real_folds_eligible_records_when_available():
    smap_path = Path("results/subject_map.json")
    data_dir = Path("data/processed")
    if not smap_path.is_file() or not any(data_dir.glob("*_y.npy")):
        pytest.skip("real processed data or subject_map.json not available")
    clusters, _ = load_subject_clusters(smap_path)
    patients = {}
    for y_path in sorted(data_dir.glob("*_y.npy")):
        rid = y_path.name[:-6]
        q_path = y_path.with_name(f"{rid}_q.npy")
        y = np.load(y_path).astype(int)
        q = np.load(q_path).astype(bool) if q_path.is_file() else np.ones(len(y), dtype=bool)
        patients[rid] = (np.zeros((len(y), 1), dtype=np.float32), y, q)
    folds = build_stratified_cv_folds(clusters, patients=patients, n_folds=6, split_seed=42)
    for f in folds:
        eligible = 0
        for rid in f["test_records"]:
            _, y, q = patients[rid]
            yf = y[q]
            if len(np.unique(yf)) == 2 and int((yf == 1).sum()) >= 30:
                eligible += 1
        assert eligible >= 1


def test_metrics_min30_subject_weighting_and_naming():
    # r1: 40 apnea / 60 normal (AUC=1.0), r2: 40 apnea / 60 normal (same subj as r1, AUC=1.0)
    # r3: 40 apnea / 60 normal (separate subj, AUC=0.0)
    # r4: only 5 apnea / 55 normal (EXCLUDED by min_apnea_minutes=30)
    y = np.array([1] * 40 + [0] * 60 + [1] * 40 + [0] * 60 + [1] * 40 + [0] * 60 + [1] * 5 + [0] * 55)
    p = np.array(
        [0.9] * 40 + [0.1] * 60
        + [0.9] * 40 + [0.1] * 60
        + [0.1] * 40 + [0.9] * 60
        + [0.9] * 5 + [0.1] * 55
    )
    rids = np.array(["r1"] * 100 + ["r2"] * 100 + ["r3"] * 100 + ["r4"] * 60)
    rts = {"r1": "s1", "r2": "s1", "r3": "s2", "r4": "s3"}

    res = within_record_auc(y, p, rids, min_apnea_minutes=30, record_to_subject=rts)
    assert res["n_recordings_both_classes"] == 3
    assert res["n_subject_groups"] == 2
    assert res["per_record"]["r4"]["eligible"] is False
    # Subject s1 avg = 1.0, s2 avg = 0.0 => unweighted across subjects = 0.5 (not 0.667).
    assert res["within_record_auc"] == pytest.approx(0.5, abs=1e-4)

    bundle = evaluate_predictions(
        y, p, rids, threshold=0.5, min_apnea_minutes=30,
        record_to_subject=rts, train_mean_apnea_min_per_hr=20.0,
    )
    assert "apnea_min_per_hr_mae" in bundle
    assert "ahi_mae" not in bundle
    assert bundle["constant_predictor_baseline"] is not None
    assert bundle["record_prevalence_oracle"]["uses_ecg"] is False

    cb = constant_predictor_baseline(
        np.array([1] * 30 + [0] * 30), np.array(["x"] * 60), train_mean_apnea_min_per_hr=20.0
    )
    assert cb["apnea_min_per_hr_mae"] == pytest.approx(10.0, abs=1e-3)


def test_is_fold_complete_checks_config_match(tmp_path):
    rdir = tmp_path / "fold_1" / "resnet1d_seed_42"
    rdir.mkdir(parents=True)
    for name in ("metrics.json", "predictions.npz", "best_model.pt"):
        (rdir / name).write_bytes(b"ok")
    cfg: dict[str, int | float] = {k: 1 for k in _RESUME_KEYS}
    cfg["lr"] = 3e-4
    (rdir / "config.json").write_text(json.dumps(cfg))

    assert _is_fold_complete(rdir, expected_config=cfg) is True
    changed: dict[str, int | float] = dict(cfg)
    changed["lr"] = 1e-3
    assert _is_fold_complete(rdir, expected_config=changed) is False


def test_welch_resolves_vlf_cvhr_and_feature_context():
    fs = 4.0
    t = np.linspace(0.0, 60.0, 240, endpoint=False)
    sig = np.sin(2.0 * np.pi * 0.025 * t)  # 0.025 Hz CVHR oscillation
    vlf = _band_power(sig, fs=fs, low=0.01, high=0.04)
    hf = _band_power(sig, fs=fs, low=0.15, high=0.4)
    assert vlf > hf * 5.0

    feats = np.arange(20, dtype=np.float32).reshape(4, 5)
    ctx = _stack_feature_context(feats, context_minutes=5)
    assert ctx.shape == (4, 25)
    assert np.all(ctx[0, :10] == 0.0)
