"""Regression tests for upload limits, CORS, payload retention and the demo config."""

import io
import uuid
from pathlib import Path

import api.db as api_db
import api.main as api_main
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from src.model_meta import read_model_threshold
import worker.worker as worker_mod
from sqlalchemy.exc import OperationalError
from worker.worker import load_inference_model, process_next_job


@pytest.fixture
def session_factory():
    api_db.init_db()
    yield api_db.SessionLocal
    # Leave no claimable jobs behind for other tests that share this database.
    with api_db.SessionLocal() as s:
        s.query(api_db.JobPayload).delete()
        s.query(api_db.AnalysisJob).delete()
        s.commit()


def _add_job(factory, **fields):
    job_id = uuid.uuid4().hex
    with factory() as s:
        s.add(
            api_db.AnalysisJob(
                id=job_id, filename="x.npy", sample_rate=100, model_version="t", locked_threshold=0.5, **fields
            )
        )
        s.flush()
        s.add(api_db.JobPayload(job_id=job_id, signal_bytes=np.zeros(10, np.float32).tobytes()))
        s.commit()
    return job_id


def _payloads(factory, job_id):
    with factory() as s:
        return s.query(api_db.JobPayload).filter(api_db.JobPayload.job_id == job_id).count()


def test_failed_job_keeps_payload_for_retries_then_deletes_it(session_factory):
    # A 10-sample signal always fails preprocessing.
    job_id = _add_job(session_factory, status="queued", max_attempts=2)
    model = torch.nn.Identity()
    process_next_job(session_factory=session_factory, model=model, worker_id="w")
    assert _payloads(session_factory, job_id) == 1
    process_next_job(session_factory=session_factory, model=model, worker_id="w")
    with session_factory() as s:
        assert s.get(api_db.AnalysisJob, job_id).status == "failed"
    assert _payloads(session_factory, job_id) == 0


def test_expired_exhausted_job_drops_payload(session_factory):
    past = api_db.utcnow().replace(year=2020)
    job_id = _add_job(session_factory, status="running", attempts=3, max_attempts=3, lease_expires_at=past)
    with session_factory() as s:
        assert api_db.fail_exhausted_jobs(s) == 1
    assert _payloads(session_factory, job_id) == 0


def test_unlisted_origins_are_not_allowed():
    client = TestClient(api_main.app)
    for origin, allowed in (("https://evil.vercel.app", False), ("http://localhost:3000", True)):
        res = client.get("/api/v1/health", headers={"Origin": origin})
        assert ("access-control-allow-origin" in res.headers) is allowed


def test_upload_limit_rejects_oversize_and_fits_a_full_night(monkeypatch):
    night = 9 * 3600 * 100 * 8  # nine hours at 100 Hz as float64
    assert api_main.MAX_UPLOAD_BYTES > night
    monkeypatch.setattr(api_main, "MAX_UPLOAD_BYTES", 1000)
    res = TestClient(api_main.app).post(
        "/api/v1/jobs", files={"file": ("x.npy", io.BytesIO(b"0" * 5000))}, data={"sample_rate": "100"}
    )
    assert res.status_code == 413


def test_compose_loads_the_committed_model():
    compose = (Path(__file__).parents[2] / "docker-compose.yml").read_text()
    archs = {line.split(":")[1].split("#")[0].strip() for line in compose.splitlines() if "MODEL_ARCH" in line}
    paths = {line.split(":")[1].strip() for line in compose.splitlines() if "MODEL_PATH" in line}
    assert archs == {"m1"} and paths == {"/app/models/m1/best_model.pt"}
    ckpt = Path(__file__).parents[2] / paths.pop().removeprefix("/app/")
    load_inference_model(str(ckpt), model_arch=archs.pop())
    assert 0 < read_model_threshold(str(ckpt)) < 1


def test_worker_loop_survives_a_database_outage(monkeypatch):
    calls = []

    def flaky(**_):
        calls.append(1)
        if len(calls) == 1:
            raise OperationalError("select 1", {}, Exception("connection lost"))
        raise KeyboardInterrupt  # stop the endless loop once it has come back

    monkeypatch.setattr(worker_mod, "load_inference_model", lambda: (None, "t"))
    monkeypatch.setattr(worker_mod, "process_next_job", flaky)
    monkeypatch.setattr(worker_mod.time, "sleep", lambda _: None)
    with pytest.raises(KeyboardInterrupt):
        worker_mod.main()
    assert len(calls) == 2


def test_model_threshold_comes_from_the_file_beside_the_checkpoint(tmp_path):
    ckpt, meta = str(tmp_path / "best_model.pt"), tmp_path / "best_model_meta.json"
    assert read_model_threshold(ckpt, 0.5) == 0.5
    meta.write_text('{"locked_threshold": 0.43}')
    assert read_model_threshold(ckpt, 0.5) == 0.43
    meta.write_text('{"validation_operating_point": {"threshold": 0.31}}')
    assert read_model_threshold(ckpt, 0.5) == 0.31
    meta.write_text("{cut off")
    assert read_model_threshold(ckpt, 0.5) == 0.5
