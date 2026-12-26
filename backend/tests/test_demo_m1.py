"""The demo must score uploads exactly as the study does, and warn when beats are unreliable."""

import json
import uuid

import api.db as api_db
import numpy as np
import pytest
import src.demo_m1 as demo
import torch
from src.run_dl_cv_v4 import minute_windows, predict_logits
from worker.worker import process_next_job


def _ecg(minutes, seed=0):
    """Clean synthetic ECG at 100 Hz whose heart rate drifts slowly."""
    t = np.arange(minutes * 6000) / 100
    phase = np.cumsum(1.05 + 0.1 * np.sin(2 * np.pi * t / 40)) / 100 % 1
    qrs = 2.4 * np.exp(-(((phase - 0.25) / 0.012) ** 2))
    return qrs + np.random.default_rng(seed).normal(0, 0.03, len(t))


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = demo.M1Ensemble().eval()
    m.platt = torch.tensor([1.5, -0.3], dtype=torch.float64)
    return m


def test_ensemble_averages_logits_then_applies_platt(model):
    x = minute_windows(np.random.default_rng(1).normal(size=(3, 480)).astype(np.float32), 4)
    logits = np.mean([predict_logits(m, x, None, torch.device("cpu")) for m in model.members], axis=0)
    assert model.predict_proba(x) == pytest.approx(1 / (1 + np.exp(-(1.5 * logits - 0.3))), abs=1e-6)


def test_clean_night_is_reliable_and_gaps_are_not_scored(model):
    ecg = _ecg(70)
    clean = demo.score_recording(model, ecg, 100)
    assert clean["signal_quality"]["reliable"] and clean["beats_ok"].all() and len(clean["probs"]) == 70
    ecg[20 * 6000 : 50 * 6000] = np.random.default_rng(2).normal(0, 0.001, 30 * 6000)  # electrode off
    gap = demo.score_recording(model, ecg, 100)
    assert not gap["beats_ok"][22:48].any() and gap["beats_ok"][:18].all()
    assert any("of minutes" in w for w in gap["signal_quality"]["warnings"])


def test_warning_catches_every_study_recording_with_poor_beats():
    rows = json.loads(open("results/dl_cv_v4/rr_edr_qc.json").read())["records"]
    warned = {r["record"] for r in rows if not demo.assess_recording(r["detector_agreement"], 1.0, 480)["reliable"]}
    poor = {r["record"] for r in rows if r["status"] == "poor_beat_detection"}
    assert len(poor) == 6 and poor <= warned and len(warned) == 11


def test_short_or_flat_recordings_do_not_crash(model):
    short = demo.score_recording(model, _ecg(2), 100)
    assert len(short["probs"]) == 2 and "2 min" in short["signal_quality"]["warnings"][-1]
    flat = demo.score_recording(model, np.zeros(12000), 100)
    assert not flat["beats_ok"].any() and np.isfinite(flat["probs"]).all()


@pytest.mark.parametrize("signal, scorable", [(_ecg(3), 3), (np.zeros(12000), 0)])
def test_worker_scores_with_m1_and_reports_signal_quality(model, signal, scorable):
    api_db.init_db()
    job_id = uuid.uuid4().hex
    with api_db.SessionLocal() as s:
        s.query(api_db.JobPayload).delete()
        s.query(api_db.AnalysisJob).delete()
        s.add(api_db.AnalysisJob(
            id=job_id, filename="x.npy", sample_rate=100, model_version="m1", locked_threshold=0.5, status="queued"
        ))
        s.flush()
        s.add(api_db.JobPayload(job_id=job_id, signal_bytes=signal.astype(np.float32).tobytes()))
        s.commit()
    assert process_next_job(model=model, worker_id="w") == job_id
    with api_db.SessionLocal() as s:
        job = s.get(api_db.AnalysisJob, job_id)
        assert job.status == "completed", job.error
        result = json.loads(job.result_json)
    assert result["scorable_minutes"] == scorable
    assert result["signal_quality"]["reliable"] is False  # both are far too short
