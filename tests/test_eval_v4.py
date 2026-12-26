"""Tests for v4 evaluation statistics, decision rules and resume checks."""

import argparse
import json

import numpy as np
import pytest
import torch

from backend.src.evaluate_v4 import (
    _round,
    rr_variability_control,
    README_ANCHOR,
    README_END,
    README_START,
    bootstrap_ci,
    decide,
    evaluate_auc,
    evaluate_rates,
    holm,
    sign_flip_p,
    update_readme,
)
from backend.src.run_dl_cv_v4 import is_run_complete, run_outer_fold, subset_groups


@pytest.mark.parametrize(
    "mean, ci, verdict",
    [
        (0.05, [0.01, 0.09], "Win"),
        (0.015, [0.001, 0.03], "Inconclusive"),  # CI > 0 but mean below margin
        (0.05, [-0.01, 0.11], "Inconclusive"),
        (0.0, [-0.02, 0.02], "Tie"),
        (-0.05, [-0.09, -0.01], "Loss"),
        (-0.01, [-0.015, -0.005], "Tie"),  # Tie is listed before Loss
    ],
)
def test_decide_follows_preregistered_rules(mean, ci, verdict):
    assert decide(mean, ci) == verdict


def test_sign_flip_is_exact_and_two_sided():
    assert sign_flip_p(np.ones(5)) == pytest.approx(2 / 2**5)
    assert sign_flip_p(-np.ones(5)) == pytest.approx(2 / 2**5)
    assert sign_flip_p(np.array([1.0, -1.0])) == 1.0


def test_holm_is_monotone_and_counts_missing_hypothesis():
    assert holm({"H1": 0.04, "H2": 0.01}) == pytest.approx({"H2": 0.02, "H1": 0.04})
    assert holm({"H1": 0.03, "H2": 0.02}) == pytest.approx({"H2": 0.04, "H1": 0.04})
    assert holm({"H1": 1.0, "H2": 0.01})["H2"] == pytest.approx(0.02)


def test_bootstrap_resamples_clusters_with_their_sizes():
    lo, hi = bootstrap_ci(np.array([3.0, 1.0]), np.array([3.0, 1.0]), 500, 0)
    assert (lo, hi) == (1.0, 1.0)
    lo, hi = bootstrap_ci(np.array([0.0, 3.0]), np.array([1.0, 3.0]), 2000, 0)
    assert (lo, hi) == (0.0, 1.0)


def _toy():
    """Three groups (one with two records); the model is perfect and M0 is inverted."""
    y = np.r_[np.ones(40, int), np.zeros(60, int)]
    recs = ["a01", "a02", "b03", "c01"]
    gmap = {"a01": "g1", "a02": "g1", "b03": "g2", "c01": "g3"}
    m0 = {r: {"y": y, "p": 1.0 - y, "q": np.ones(100, bool)} for r in recs}
    m0["c01"]["y"] = np.zeros(100, int)
    runs = {s: {r: np.clip(m0[r]["y"], 0.01, 0.99).astype(float) for r in recs} for s in (42, 43)}
    folds = [
        {"train_records": ["b03"], "val_records": ["c01"], "test_records": ["a01", "a02"]},
        {"train_records": ["a01"], "val_records": ["a02"], "test_records": ["b03", "c01"]},
    ]
    return {"runs": runs}, m0, folds, gmap


def test_evaluate_auc_weights_groups_and_drops_ineligible_records():
    loaded, m0, _, gmap = _toy()
    res = evaluate_auc(loaded, m0, gmap, 200, 0)
    assert res["primary"]["n_groups"] == 2  # c01 has no apnea minutes
    assert res["primary"]["mean_delta"] == pytest.approx(1.0)
    assert res["excluding_b03_group"]["n_groups"] == 1


def test_evaluate_rates_uses_training_only_constant():
    loaded, m0, folds, gmap = _toy()
    res = evaluate_rates(loaded, m0, folds, gmap, 200, 0)
    assert res["per_record"]["a01"]["constant"] == pytest.approx(12.0)  # mean(24, 0)
    assert res["per_record"]["c01"]["constant"] == pytest.approx(24.0)
    assert res["mae_model"] < 1.0
    assert res["n_records"] == 4


def test_resume_requires_predictions_and_matching_config(tmp_path):
    js, npz = tmp_path / "f.json", tmp_path / "f_preds.npz"
    js.write_text("{}")
    assert not is_run_complete(js, npz, {"epochs": 20})
    np.savez(npz, run_config=json.dumps({"epochs": 5}), y_true=[0, 1], y_prob=[0.1, 0.9])
    assert not is_run_complete(js, npz, {"epochs": 20})
    assert is_run_complete(js, npz, {"epochs": 5})
    npz.write_bytes(npz.read_bytes()[:100])  # cut off by a crash
    assert not is_run_complete(js, npz, {"epochs": 5})


def test_update_readme_inserts_once_then_replaces(tmp_path):
    p = tmp_path / "README.md"
    p.write_text(f"# x\n\n{README_ANCHOR} (old)\n")
    update_readme(p, f"{README_START}\nA\n{README_END}")
    update_readme(p, f"{README_START}\nB\n{README_END}")
    text = p.read_text()
    assert text.count(README_START) == 1 and "\nB\n" in text and "\nA\n" not in text
    assert text.index(README_END) < text.index(README_ANCHOR)


@pytest.mark.parametrize("model, n_feats", [("m1", 0), ("m2", 110)])
def test_outer_fold_runs_on_synthetic_data(model, n_feats):
    rng = np.random.default_rng(0)
    recs = [f"a{i:02d}" for i in range(1, 11)]
    cache = {
        r: {
            "windows": rng.normal(size=(12, 3, 600)).astype(np.float32),
            "features": rng.normal(size=(12, n_feats)).astype(np.float32),
            "labels": np.tile([0, 1], 6),
        }
        for r in recs
    }
    fold = {"train_records": recs[:6], "val_records": recs[6:8], "test_records": recs[8:]}
    args = argparse.Namespace(
        epochs=1, lr=1e-3, weight_decay=1e-2, batch_size=32, min_apnea_minutes=3, label_permutation=False, train_fraction=1.0
    )
    res = run_outer_fold(1, fold, model, 42, cache, {r: r for r in recs}, args, torch.device("cpu"))
    assert res["params"] <= (30_000 if model == "m1" else 40_000)
    assert res["predictions"]["y_prob"].shape == (24,)
    assert np.isfinite(res["predictions"]["y_prob"]).all()
    if model == "m1":
        assert res["params"] == 2108  # M1 is unchanged


def test_summary_values_are_json_serializable():
    raw = {"a": np.float32(0.25), "b": [np.int64(3), np.bool_(True)], "c": {"d": 1.5}}
    assert json.loads(json.dumps(_round(raw))) == {"a": 0.25, "b": [3, True], "c": {"d": 1.5}}


def test_rr_variability_control_scores_each_minute(tmp_path):
    arr = np.zeros((3, 360), dtype=np.float32)
    arr[0, 120:240] = np.tile([-1.0, 1.0], 60)  # only the second minute varies
    np.save(tmp_path / "a01.npy", arr)
    score = rr_variability_control(["a01"], {"a01": 4}, tmp_path)["a01"]
    assert score.tolist() == [0.0, 1.0, 0.0, 0.0]

def test_learning_curve_subsets_are_nested_and_keep_whole_groups():
    recs = [f"a{i:02d}" for i in range(20)]
    gmap = {r: f"g{int(r[1:]) // 2}" for r in recs}
    apnea = {r: int(r[1:]) < 12 for r in recs}
    small, big = (set(subset_groups(recs, gmap, apnea, f, 0)) for f in (0.5, 0.75))
    assert small < big < set(recs)
    for chosen in (small, big):
        assert all(({r for r in recs if gmap[r] == gmap[c]}) <= chosen for c in chosen)
        assert {apnea[r] for r in chosen} == {True, False}
