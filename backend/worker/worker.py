"""Standalone worker polling PostgreSQL with SELECT ... FOR UPDATE SKIP LOCKED."""

import json
import logging
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch

if __package__ == "backend.worker":
    from ..api.db import (
        AnalysisJob,
        JobPayload,
        SessionLocal,
        claim_next_job,
        extend_job_lease,
        init_db,
    )
    from ..src.evaluate import apnea_rate_summary
    from ..src.models import MODEL_CLASSES, TemporalContextModel, build_model, build_temporal_windows
    from ..src.preprocess import preprocess_signal
else:
    from api.db import (
        AnalysisJob,
        JobPayload,
        SessionLocal,
        claim_next_job,
        extend_job_lease,
        init_db,
    )
    from src.evaluate import apnea_rate_summary
    from src.models import MODEL_CLASSES, TemporalContextModel, build_model, build_temporal_windows
    from src.preprocess import preprocess_signal

MODEL_ARCH = os.getenv("MODEL_ARCH", "cnn").lower()
MODEL_PATH = os.getenv("MODEL_PATH", "")
MODEL_VERSION = os.getenv("MODEL_VERSION", f"{MODEL_ARCH}-1d-demo")
LEASE_SECONDS = int(os.getenv("WORKER_LEASE_SECONDS", "120"))
POLL_INTERVAL_SECONDS = float(os.getenv("WORKER_POLL_INTERVAL", "1.0"))

logger = logging.getLogger("apnea_ecg_worker")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def _log_json(**fields):
    logger.info(json.dumps(fields, default=str))


def load_inference_model(
    model_path: str | None = None,
    model_arch: str | None = None,
    model_version: str | None = None,
):
    """Load trained checkpoint or FAIL LOUDLY (never fall back to random weights)."""
    path_str = MODEL_PATH if model_path is None else model_path
    if not path_str:
        raise FileNotFoundError(
            "MODEL_PATH is not configured; refusing to fall back to random weights."
        )
    ckpt = Path(path_str)
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found at '{ckpt}'; "
            "refusing to fall back to random weights."
        )

    arch = (model_arch or MODEL_ARCH).lower()
    if arch not in MODEL_CLASSES:
        raise ValueError(
            f"Unsupported MODEL_ARCH '{arch}'; expected {list(MODEL_CLASSES)}"
        )
    model = build_model(arch, use_dp=False)
    try:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model checkpoint '{ckpt}': {exc}") from exc
    model.eval()
    return model, (model_version or MODEL_VERSION)


def run_inference(model: torch.nn.Module, windows: np.ndarray) -> np.ndarray:
    inputs = (
        build_temporal_windows(windows, half_context=2)
        if isinstance(model, TemporalContextModel)
        else windows
    )
    probs = []
    with torch.no_grad():
        for start in range(0, len(inputs), 32):
            batch = torch.from_numpy(inputs[start : start + 32]).float()
            out = torch.sigmoid(model(batch)).cpu().numpy()
            probs.extend(np.atleast_1d(out))
    return np.asarray(probs, dtype=np.float32)


def process_next_job(
    session_factory=SessionLocal,
    model: torch.nn.Module | None = None,
    worker_id: str | None = None,
    lease_seconds: int = LEASE_SECONDS,
) -> str | None:
    """Claim and process a single queued or stale job; returns job_id or None."""
    active_worker = worker_id or f"{socket.gethostname()}-{os.getpid()}"
    if model is None:
        model, _ = load_inference_model()

    session = session_factory()
    try:
        job = claim_next_job(
            session, worker_id=active_worker, lease_seconds=lease_seconds
        )
        if job is None:
            return None

        job_id = job.id
        try:
            payload = (
                session.query(JobPayload).filter(JobPayload.job_id == job_id).first()
            )
            if payload is None:
                raise ValueError("missing ECG payload bytes for job")

            signal = np.frombuffer(payload.signal_bytes, dtype=np.float32)
            # Identical shared preprocessing entrypoint used by training.
            prep = preprocess_signal(signal, labels=None, sample_rate=job.sample_rate)
            extend_job_lease(session, job_id, active_worker, lease_seconds)

            probs = run_inference(model, prep["windows"])
            rate = apnea_rate_summary(
                probs,
                quality_ok=prep["quality_ok"],
                threshold=float(job.locked_threshold),
            )
            minutes = [
                {
                    "minute_index": i,
                    "apnea_prob": round(float(probs[i]), 4),
                    "quality_ok": bool(prep["quality_ok"][i]),
                    "quality_reason": prep["quality_reasons"][i],
                    "flagged": bool(
                        prep["quality_ok"][i] and probs[i] >= job.locked_threshold
                    ),
                }
                for i in range(len(probs))
            ]
            result = {
                "job_id": job_id,
                "model_version": job.model_version,
                "sample_rate": job.sample_rate,
                "locked_threshold": float(job.locked_threshold),
                **rate,
                "minutes": minutes,
                "disclaimer": "Not for clinical use. Research prototype only.",
            }
            refreshed = (
                session.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
            )
            if refreshed is not None:
                refreshed.status = "completed"
                refreshed.result_json = json.dumps(result)
                refreshed.error = None
                refreshed.lease_expires_at = None
            session.delete(payload)
            session.commit()
            _log_json(
                event="job_completed",
                job_id=job_id,
                worker_id=active_worker,
                coverage_pct=rate["coverage_pct"],
                model_version=job.model_version,
            )
            return job_id
        except Exception as exc:
            session.rollback()
            failed = session.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
            if failed is not None:
                if failed.attempts >= failed.max_attempts:
                    failed.status = "failed"
                else:
                    failed.status = "queued"
                failed.error = str(exc)
                failed.lease_expires_at = None
                session.commit()
            _log_json(
                event="job_error",
                job_id=job_id,
                worker_id=active_worker,
                error=str(exc),
            )
            return job_id
    finally:
        session.close()


def main():
    init_db()
    model, version = load_inference_model()
    worker_id = f"{socket.gethostname()}-{os.getpid()}"
    _log_json(event="worker_started", worker_id=worker_id, model_version=version)
    while True:
        processed = process_next_job(model=model, worker_id=worker_id)
        if processed is None:
            time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
