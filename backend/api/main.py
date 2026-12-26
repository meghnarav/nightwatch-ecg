"""FastAPI service: validated ECG uploads, PostgreSQL job queue, and JSON export."""

import io
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

if __package__ == "backend.api":
    from ..src.model_meta import read_model_threshold
    from ..src.models import MODEL_CLASSES
    from ..src.preprocess import SAMPLE_RATE, WINDOW_SAMPLES
    from .db import AnalysisJob, JobPayload, SessionLocal, init_db
else:
    from api.db import AnalysisJob, JobPayload, SessionLocal, init_db
    from src.model_meta import read_model_threshold
    from src.models import MODEL_CLASSES
    from src.preprocess import SAMPLE_RATE, WINDOW_SAMPLES

ALLOWED_EXTENSIONS = {".npy", ".csv"}
# A full night at 100 Hz is about 24 MB as float64 .npy and more as CSV.
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(64 * 1024 * 1024)))
MODEL_ARCH = os.getenv("MODEL_ARCH", "cnn").lower()
MODEL_PATH = os.getenv("MODEL_PATH", "")
MODEL_VERSION = os.getenv(
    "MODEL_VERSION",
    f"{MODEL_ARCH if MODEL_ARCH in MODEL_CLASSES else 'cnn'}-1d-v1",
)
# Locked validation threshold loaded from experiment artifact (never user-tuned).
# The value saved with the model wins, as in the worker; the variable is a fallback.
LOCKED_THRESHOLD = read_model_threshold(
    MODEL_PATH, float(os.getenv("LOCKED_THRESHOLD", "0.50"))
)


def validate_model_checkpoint(model_path: str | None = None) -> Path:
    """Fail loudly if MODEL_PATH is unset, missing, or unreadable."""
    path_str = MODEL_PATH if model_path is None else model_path
    if not path_str:
        raise FileNotFoundError(
            "MODEL_PATH is not configured; refusing to start with random weights."
        )
    ckpt = Path(path_str)
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found at '{ckpt}'; "
            "refusing to start with random weights."
        )
    try:
        with ckpt.open("rb") as f:
            f.read(1)
    except OSError as exc:
        raise RuntimeError(f"Model checkpoint '{ckpt}' is not readable: {exc}") from exc
    return ckpt


logger = logging.getLogger("apnea_ecg_api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False  # a library adds a root handler, which would print every line twice


def _log_json(**fields):
    """Emit structured JSON logs (never log raw ECG arrays or uploaded bytes)."""
    logger.info(json.dumps(fields, default=str))


def parse_uploaded_ecg(filename: str, raw: bytes, sample_rate: int) -> np.ndarray:
    """Validate uploaded .npy/.csv file strictly (allow_pickle=False, size cap, fs)."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = sorted(ALLOWED_EXTENSIONS)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported extension '{ext}'. Allowed: {allowed}",
        )
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
        )
    if sample_rate != SAMPLE_RATE:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported sample_rate {sample_rate} Hz; expected {SAMPLE_RATE} Hz"
            ),
        )

    try:
        if ext == ".npy":
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
        else:
            text = raw.decode("utf-8")
            arr = np.loadtxt(io.StringIO(text), delimiter=",")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not safely parse ECG upload: {exc}",
        ) from exc

    if arr.dtype == object:
        raise HTTPException(
            status_code=400, detail="Object arrays / pickled objects are not allowed"
        )
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        raise HTTPException(
            status_code=400,
            detail=f"ECG upload must be 1D (got shape {list(arr.shape)})",
        )
    if len(arr) < WINDOW_SAMPLES:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least {WINDOW_SAMPLES} samples (1 minute at 100 Hz)",
        )
    if not np.all(np.isfinite(arr)):
        raise HTTPException(
            status_code=400, detail="ECG array contains NaN or infinite values"
        )
    return arr


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    validate_model_checkpoint()
    init_db()
    yield


allowed_origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
extra_origins = os.getenv("ALLOWED_ORIGINS", "")
if extra_origins:
    allowed_origins.extend([o.strip() for o in extra_origins.split(",") if o.strip()])

app = FastAPI(title="nightwatch-ecg API", version="2.0.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    # Opt-in only: a pattern such as *.vercel.app would admit anyone's deployment.
    allow_origin_regex=os.getenv("ALLOWED_ORIGIN_REGEX") or None,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def structured_logging_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    _log_json(
        event="http_request",
        request_id=request_id,
        method=request.method,
        endpoint=request.url.path,
        status_code=response.status_code,
        latency_ms=latency_ms,
        model_version=MODEL_VERSION,
    )
    return response


@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "locked_threshold": LOCKED_THRESHOLD,
        "sample_rate": SAMPLE_RATE,
        "disclaimer": "Not for clinical use. Research prototype only.",
    }


@app.get("/api/v1/sample")
def get_sample_ecg():
    """Return a deterministic 5-minute synthetic 100 Hz ECG CSV for demo upload."""
    rng = np.random.default_rng(2026)
    minutes = 5
    t = np.linspace(0, 60.0 * minutes, minutes * WINDOW_SAMPLES, endpoint=False)
    hr_hz = 1.05 + 0.14 * np.sin(2 * np.pi * t / 28.0)
    phase = np.cumsum(hr_hz) / SAMPLE_RATE
    frac = phase % 1.0
    qrs = 2.4 * np.exp(-(((frac - 0.25) / 0.012) ** 2))
    t_wave = 0.4 * np.exp(-(((frac - 0.52) / 0.045) ** 2))
    signal = qrs + t_wave + 0.15 * np.sin(2 * np.pi * t / 15.0)
    signal += rng.normal(0.0, 0.05, size=signal.shape)
    return {
        "filename": "sample_5min_100hz.csv",
        "sample_rate": SAMPLE_RATE,
        "samples": np.round(signal, 4).tolist(),
    }


@app.post("/api/v1/jobs", status_code=202)
async def create_analysis_job(
    file: Annotated[UploadFile, File()],
    sample_rate: Annotated[int, Form()],
):
    """Validate uploaded ECG (.csv/.npy) and enqueue job in PostgreSQL."""
    filename = file.filename or "upload.npy"
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    signal = parse_uploaded_ecg(filename, raw, sample_rate)

    init_db()
    job_id = uuid.uuid4().hex
    db = SessionLocal()
    try:
        db.add(
            AnalysisJob(
                id=job_id,
                status="queued",
                filename=Path(filename).name,
                sample_rate=sample_rate,
                locked_threshold=LOCKED_THRESHOLD,
                model_version=MODEL_VERSION,
            )
        )
        db.add(JobPayload(job_id=job_id, signal_bytes=signal.tobytes()))
        db.commit()
    finally:
        db.close()

    return {
        "job_id": job_id,
        "status": "queued",
        "model_version": MODEL_VERSION,
        "locked_threshold": LOCKED_THRESHOLD,
    }


@app.get("/api/v1/jobs/{job_id}")
def get_analysis_job(job_id: str):
    """Fetch screening job status, attempts, and JSON results."""
    init_db()
    db = SessionLocal()
    try:
        job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "job_id": job.id,
            "status": job.status,
            "filename": job.filename,
            "sample_rate": job.sample_rate,
            "locked_threshold": job.locked_threshold,
            "attempts": job.attempts,
            "model_version": job.model_version,
            "error": job.error,
            "created_at": job.created_at.isoformat() if job.created_at else None,
            "updated_at": job.updated_at.isoformat() if job.updated_at else None,
            "result": json.loads(job.result_json) if job.result_json else None,
        }
    finally:
        db.close()


@app.get("/api/v1/jobs/{job_id}/export")
def export_analysis_job(job_id: str):
    """Export completed job result as downloadable JSON only."""
    init_db()
    db = SessionLocal()
    try:
        job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status != "completed" or not job.result_json:
            raise HTTPException(
                status_code=409,
                detail=f"Job is not completed (status={job.status})",
            )
        return JSONResponse(
            content=json.loads(job.result_json),
            headers={
                "Content-Disposition": (
                    f'attachment; filename="apnea_job_{job.id[:12]}.json"'
                )
            },
        )
    finally:
        db.close()
