"""Milestone 1 pytest checks: zero leakage, threshold tuning, train-only gate."""

import json

import numpy as np
import pytest

from backend.src.evaluate import tune_threshold
from backend.src.run_milestone1 import (
    _make_synthetic_dataset,
    _parse_metadata_rows,
    apply_quality_gate,
    assert_zero_leakage,
    build_subject_map,
    create_clinic_splits,
    fit_quality_gate,
    run_milestone1,
)


@pytest.mark.parametrize("regime", ["balanced", "skewed"])
def test_zero_subject_overlap_both_regimes(regime):
    patients, meta = _make_synthetic_dataset(n_records=18, minutes=5, seed=7)
    smap = build_subject_map(list(patients.keys()), metadata_override=meta)
    rts = smap["record_to_subject"]

    clinic_splits = create_clinic_splits(
        patients, rts, regime=regime, clinic_count=3, seed=7
    )
    assert_zero_leakage(clinic_splits, rts)

    # Verify assert_zero_leakage fails loudly with AssertionError on injected overlap.
    corrupted = {
        k: {s: list(v) for s, v in parts.items()} for k, parts in clinic_splits.items()
    }
    leaked_rec = corrupted["clinic_1"]["train"][0]
    corrupted["clinic_1"]["test"].append(leaked_rec)
    with pytest.raises(AssertionError):
        assert_zero_leakage(corrupted, rts)


def test_parse_additional_information_columns_exact(tmp_path):
    sample = (
        "Record\tLength\tnon-apn\tapnea\thours\tAI\tHI\tAHI\tAge\tSex\theight\tweight\n"
        "a01\t490\t20\t470\t9\t12.5\t57.1\t69.6\t51\tM\t175\t102\n"
        "a14\t510\t127\t383\t8\t17.3\t37.4\t54.7\t51\tM\t175\t102\n"
        "c05\t467\t464\t3\t0\t0\t0\t0\t28\tF\t169\t57\n"
        "c06\t469\t468\t1\t0\t0\t0.25\t0.25\t28\tF\t171\t65\n"
    )
    (tmp_path / "additional-information.txt").write_text(sample)
    meta, _ = _parse_metadata_rows(tmp_path)
    assert meta["a01"]["age"] == 51.0
    assert meta["a01"]["sex"] == "M"
    assert meta["a01"]["height"] == 175.0
    assert meta["a01"]["weight"] == 102.0
    # Must NOT grab Length / non-apn / apnea columns.
    assert meta["a01"]["age"] != 490.0
    assert meta["a01"]["height"] != 20.0
    assert meta["a01"]["weight"] != 470.0

    smap = build_subject_map(["a01", "a14", "c05", "c06"], data_dir=tmp_path)
    assert smap["record_to_subject"]["c05"] == smap["record_to_subject"]["c06"]
    assert smap["record_to_subject"]["a01"] == smap["record_to_subject"]["a14"]
    labels = {p["label"] for p in smap["ambiguous_pairs"]}
    assert "forced_duplicate_recording" in labels
    assert "suspected_subject_group" in labels


def test_missing_additional_information_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        _parse_metadata_rows(tmp_path)


def test_ambiguous_metadata_pairs_grouped_together():
    meta = {
        "a01": {"age": 50.0, "sex": "M", "height": 175.0, "weight": 80.0, "class": "a"},
        "a02": {"age": 50.0, "sex": "M", "height": 175.0, "weight": 80.5, "class": "a"},
        "b01": {"age": 32.0, "sex": "F", "height": 162.0, "weight": 58.0, "class": "b"},
    }
    smap = build_subject_map(["a01", "a02", "b01"], metadata_override=meta)
    assert smap["record_to_subject"]["a01"] == smap["record_to_subject"]["a02"]
    assert smap["record_to_subject"]["a01"] != smap["record_to_subject"]["b01"]
    assert smap["verification_required"] is True
    assert len(smap["ambiguous_pairs"]) == 1


def test_tune_threshold_degenerate_does_not_crash():
    res = tune_threshold([0, 0, 1], [1, 1, 1])
    assert set(res) == {"threshold", "sensitivity", "false_alarm_rate"}
    assert res["threshold"] == float("inf")
    assert res["false_alarm_rate"] == 0.0


def test_quality_gate_fit_only_on_train():
    rng = np.random.default_rng(123)
    train_windows = rng.normal(0.0, 1.0, size=(30, 6000)).astype(np.float32)
    clean_val = rng.normal(0.0, 1.0, size=(5, 6000)).astype(np.float32)

    corrupted_val = clean_val.copy()
    corrupted_val[0, :] = 0.0  # flatline
    corrupted_val[1, 100] = 25.0  # extreme spike

    # Fitting uses ONLY train_windows, never val/test.
    gate_a = fit_quality_gate(train_windows)
    gate_b = fit_quality_gate(train_windows.copy())
    assert gate_a == gate_b

    val_flags = apply_quality_gate(corrupted_val, gate_a)
    assert bool(val_flags[0]) is False
    assert bool(val_flags[1]) is False
    assert bool(val_flags[2]) is True


def test_run_milestone1_synthetic_writes_artifacts(tmp_path):
    from backend.src.splits import load_folds

    payload = run_milestone1(results_dir=str(tmp_path), seed=42, synthetic=True)
    assert (tmp_path / "subject_map.json").exists()
    assert (tmp_path / "milestone1_logreg.json").exists()
    assert (tmp_path / "folds.json").exists()
    assert set(payload["regimes"].keys()) == {"balanced", "skewed"}

    # Canonical folds.json must match the exact splits run by Milestone 1.
    for regime in ("balanced", "skewed"):
        loaded_clinics, _, _ = load_folds(tmp_path / "folds.json", regime=regime)
        assert loaded_clinics == payload["regimes"][regime]["splits"]

    saved = json.loads((tmp_path / "milestone1_logreg.json").read_text())
    assert "seed" in saved and "runtime_seconds" in saved
    serialized = json.dumps(saved)
    assert "ahi_score" not in serialized
    assert '"severity"' not in serialized


def test_committed_folds_have_zero_suspected_subject_overlap():
    from pathlib import Path

    folds_path = Path("results/folds.json")
    smap_path = Path("results/subject_map.json")
    if not folds_path.exists() or not smap_path.exists():
        pytest.skip("results/folds.json or results/subject_map.json not generated")
    folds_data = json.loads(folds_path.read_text())
    smap_data = json.loads(smap_path.read_text())
    rts = smap_data["record_to_subject"]
    assert folds_data["record_to_subject"] == rts
    for regime in ("balanced", "skewed"):
        assert_zero_leakage(folds_data["regimes"][regime], rts)


def test_6fold_cv_splits_four_groups_each_zero_overlap():
    from pathlib import Path

    from backend.src.run_cv import build_cv_clinic_folds

    smap_path = Path("results/subject_map.json")
    if not smap_path.exists():
        pytest.skip("results/subject_map.json not generated")
    smap = json.loads(smap_path.read_text())
    clusters = smap["subject_clusters"]
    rts = smap["record_to_subject"]

    folds = build_cv_clinic_folds(clusters, n_folds=6, clinic_count=3, seed=42)
    assert len(folds) == 6
    seen_test_subjs: set[str] = set()
    for clinics in folds:
        assert_zero_leakage(clinics, rts)
        fold_test_subjs = {
            rts[r] for parts in clinics.values() for r in parts["test"]
        }
        assert len(fold_test_subjs) == 4
        assert seen_test_subjs.isdisjoint(fold_test_subjs)
        seen_test_subjs.update(fold_test_subjs)
        # c05/c06 duplicate pair must always remain in the same clinic & split.
        loc = {
            r: (clinic, split)
            for clinic, parts in clinics.items()
            for split, rids in parts.items()
            for r in rids
        }
        assert loc["c05"] == loc["c06"]
    assert seen_test_subjs == set(clusters.keys())
