"""The demo must score uploads exactly as the study does, and warn when beats are unreliable."""

import io
import json
import subprocess
import sys
import uuid
from pathlib import Path

import api.db as api_db
import numpy as np
import pytest
import src.demo_m1 as demo
import src.screening as screening
import torch
from src.run_dl_cv_v4 import predict_logits
from src.screening import minute_windows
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
    clean = screening.score_recording(model, ecg, 100)
    assert clean["signal_quality"]["reliable"] and clean["beats_ok"].all() and len(clean["probs"]) == 70
    ecg[20 * 6000 : 50 * 6000] = np.random.default_rng(2).normal(0, 0.001, 30 * 6000)  # electrode off
    gap = screening.score_recording(model, ecg, 100)
    assert not gap["beats_ok"][22:48].any() and gap["beats_ok"][:18].all()
    assert any("of minutes" in w for w in gap["signal_quality"]["warnings"])


def test_warning_catches_every_study_recording_with_poor_beats():
    rows = json.loads(open("results/dl_cv_v4/rr_edr_qc.json").read())["records"]
    warned = {r["record"] for r in rows if not screening.assess_recording(r["detector_agreement"], 1.0, 480)["reliable"]}
    poor = {r["record"] for r in rows if r["status"] == "poor_beat_detection"}
    assert len(poor) == 6 and poor <= warned and len(warned) == 11


def test_short_or_flat_recordings_do_not_crash(model):
    short = screening.score_recording(model, _ecg(2), 100)
    assert len(short["probs"]) == 2 and "2 min" in short["signal_quality"]["warnings"][-1]
    flat = screening.score_recording(model, np.zeros(12000), 100)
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


ROOT = Path(__file__).parents[2]


def test_numpy_model_matches_the_committed_pytorch_model():
    reference = demo.M1Ensemble().eval()
    reference.load_state_dict(torch.load(ROOT / "models/m1/best_model.pt", weights_only=True))
    signals, _, _ = screening.extract_signals(_ecg(30), 100)
    noise = np.random.default_rng(3).normal(size=(3, 3600)).astype(np.float32)
    for x in (signals, noise):
        x = minute_windows(x, 30)
        ours = screening.M1Numpy.load(ROOT / "models/m1/best_model.npz").predict_proba(x)
        assert ours == pytest.approx(reference.predict_proba(x), abs=2e-6)


def test_browser_code_needs_only_numpy_and_scipy():
    """Run it the way the browser does: copied files, and none of the heavy packages."""
    code = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name in ("torch", "sklearn", "wfdb", "pandas", "sqlalchemy", "fastapi"): raise ImportError(name)
sys.meta_path.insert(0, Block())
sys.path.insert(0, "backend/src")
import json, pathlib
from screening import screen_in_browser
raw = pathlib.Path("frontend/public/examples/b03.npz").read_bytes()
r = json.loads(screen_in_browser("models/m1", "b03.npz", raw, 100))["result"]
assert r["total_minutes"] == 440 and r["scorable_minutes"] == 119 and not r["signal_quality"]["reliable"], r
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_browser_reports_bad_files_instead_of_crashing():
    buf = io.BytesIO()
    np.save(buf, np.zeros(100))
    for name, raw, fs in [("x.npy", b"junk", 100), ("x.txt", b"1", 100), ("x.npy", buf.getvalue(), 100), ("x.npy", buf.getvalue(), 250)]:
        assert json.loads(screening.screen_in_browser(".", name, raw, fs))["error"]


def test_example_shown_on_page_load_is_the_models_real_output():
    raw = (ROOT / "frontend/public/examples/x02.npz").read_bytes()
    fresh = json.loads(screening.screen_in_browser(ROOT / "models/m1", "x02.npz", raw, 100))["result"]
    saved = json.loads((ROOT / "frontend/src/data/night.json").read_text())
    assert fresh["scorable_minutes"] == saved["scorable_minutes"] and fresh["flagged_minutes"] == saved["flagged_minutes"]
    assert [m["apnea_prob"] for m in fresh["minutes"]] == pytest.approx([m["apnea_prob"] for m in saved["minutes"]], abs=2e-4)


def test_report_page_charts_match_the_study_results():
    from backend.src.build_report_data import study_figures

    assert json.loads((ROOT / "frontend/src/data/study.json").read_text()) == study_figures()


def test_test_night_summary_matches_its_saved_predictions():
    s = json.loads((ROOT / "results/test_set/summary.json").read_text())
    with np.load(ROOT / "results/test_set/predictions.npz", allow_pickle=False) as f:
        flagged = (f["prob"] >= s["threshold"]) & f["scored"]
        new = np.isin(f["record"], [r for r, d in s["nights"].items() if d["new_person"]])
        for name, use in [("all", new | True), ("new_people", new)]:
            y, hit = f["y"][use], flagged[use]
            assert s[name]["minutes"]["caught"] == (y & hit).sum()
            assert s[name]["minutes"]["accuracy"] == pytest.approx((y == hit).mean(), abs=1e-4)
