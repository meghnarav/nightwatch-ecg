"""Interrupting run_cv must cost at most the run in progress, and change no result."""

import json

import numpy as np
import src.run_cv as cv
import torch
from src.preprocess import WINDOW_SAMPLES


def test_rerun_skips_finished_runs_and_gives_the_same_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "select_device", lambda use_dp=False: torch.device("cpu"))
    rng = np.random.default_rng(0)
    clusters = {f"s{i}": [f"a{i:02d}"] for i in range(12)}
    patients = {
        r: (rng.normal(size=(4, WINDOW_SAMPLES)).astype(np.float32), np.array([0, 1, 0, 1]), np.ones(4, bool))
        for recs in clusters.values() for r in recs
    }
    smap = {"subject_clusters": clusters, "record_to_subject": {r: s for s, v in clusters.items() for r in v}}
    trained = []
    real = cv.run_federated_training
    monkeypatch.setattr(cv, "run_federated_training", lambda **kw: trained.append(kw["output_dir"]) or real(**kw))

    def go(**kw):
        trained.clear()
        cv.run_cv(patients, smap, n_folds=2, epochs=1, rounds=1, output_dir=tmp_path / "out", models_dir=tmp_path / "m", **kw)
        meta = json.loads((tmp_path / "m" / "best_model_meta.json").read_text())
        return json.loads((tmp_path / "out" / "summary.json").read_text()), meta, len(trained)

    first = go()
    assert first[2] == 4
    assert go() == (*first[:2], 0)
    ckpt = tmp_path / "out" / "fold_2" / "fedavg_seed_42" / "model.pt"
    ckpt.write_bytes(ckpt.read_bytes()[:200])  # cut off by a crash
    assert go() == (*first[:2], 1)
    assert go(learning_rate=5e-4)[2] == 4  # different settings are never reused
