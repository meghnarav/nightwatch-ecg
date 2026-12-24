"""FastAPI backend for minute-by-minute ECG apnea screening and async jobs."""

import hashlib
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
import torch
from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

if __package__ == "backend.api":
    from ..src.evaluate import estimate_ahi, gradcam_1d
    from ..src.models import MODEL_CLASSES, build_model
    from ..src.preprocess import (
        SAMPLE_RATE,
        WINDOW_SAMPLES,
        assess_signal_quality,
        bandpass_filter,
        split_patient_ids,
    )
    from ..src.train_central import load_patients
    from .db import AnalysisJob, SessionLocal, init_db
else:
    from src.evaluate import estimate_ahi, gradcam_1d
    from src.models import MODEL_CLASSES, build_model
    from src.preprocess import (
        SAMPLE_RATE,
        WINDOW_SAMPLES,
        assess_signal_quality,
        bandpass_filter,
        split_patient_ids,
    )
    from src.train_central import load_patients

    from api.db import AnalysisJob, SessionLocal, init_db

BACKEND_ROOT = Path(__file__).resolve().parent.parent
ALLOWED_EXTENSIONS = {".npy", ".csv", ".txt"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

DEFAULT_DATA_DIR = Path(
    os.getenv("PROCESSED_DATA_DIR", str(BACKEND_ROOT.parent / "data" / "processed"))
)
MODEL_ARCH = os.getenv("MODEL_ARCH", "cnn").lower()
MODEL_PATH = os.getenv("MODEL_PATH", "")
MODEL_VERSION = os.getenv("MODEL_VERSION", f"{MODEL_ARCH}-1d-v1")

logger = logging.getLogger("apnea_ecg_api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def _log_json(**fields):
    """Emit structured JSON log line (never pass raw ECG arrays)."""
    logger.info(json.dumps(fields, default=str))


def _synthetic_ecg_minute(
    rng: np.random.Generator, is_apnea: bool, noisy: bool
) -> np.ndarray:
    """Generate a deterministic 6,000-sample ECG-like minute for demo fallback."""
    t = np.linspace(0, 60.0, WINDOW_SAMPLES, endpoint=False)
    hr_hz = 1.05 + (
        0.18 * np.sin(2 * np.pi * t / 30.0)
        if is_apnea
        else 0.04 * np.sin(2 * np.pi * t / 12.0)
    )
    phase = np.cumsum(hr_hz) / SAMPLE_RATE
    frac = phase % 1.0
    qrs = 2.6 * np.exp(-(((frac - 0.25) / 0.012) ** 2)) - 0.6 * np.exp(
        -(((frac - 0.225) / 0.008) ** 2)
    )
    t_wave = 0.45 * np.exp(-(((frac - 0.52) / 0.045) ** 2))
    p_wave = 0.2 * np.exp(-(((frac - 0.12) / 0.025) ** 2))
    drift = (0.35 if is_apnea else 0.12) * np.sin(
        2 * np.pi * t / (18.0 if is_apnea else 4.2)
    )
    ecg = qrs + t_wave + p_wave + drift + rng.normal(0.0, 0.05, WINDOW_SAMPLES)
    if noisy:
        ecg[1200:4600] = ecg[1200]
        ecg[500] = 16.0
    return ecg.astype(np.float32)


def _build_demo_patients():
    """Create 4 synthetic test recordings when data/processed/ is empty."""
    specs = [
        ("demo-severe", 480, 0.58),
        ("demo-moderate", 460, 0.31),
        ("demo-mild", 440, 0.14),
        ("demo-normal", 420, 0.03),
    ]
    patients = {}
    for idx, (tag, minutes, apnea_rate) in enumerate(specs):
        hashed = hashlib.sha256(f"apnea-ecg-fl-demo:{tag}".encode()).hexdigest()
        rng = np.random.default_rng(100 + idx)
        labels = np.zeros(minutes, dtype=np.int64)
        quality = np.ones(minutes, dtype=bool)
        for m in range(minutes):
            wave = np.sin(m / 17.0 + idx) * 0.5 + 0.5
            labels[m] = 1 if (rng.random() < apnea_rate * (0.4 + 1.2 * wave)) else 0
            if rng.random() < 0.035:
                quality[m] = False
        windows = np.stack(
            [
                _synthetic_ecg_minute(rng, bool(labels[m]), not bool(quality[m]))
                for m in range(minutes)
            ]
        )
        patients[hashed] = (windows, labels, quality)
    return patients


def _load_model():
    arch = MODEL_ARCH if MODEL_ARCH in MODEL_CLASSES else "cnn"
    model = build_model(arch, use_dp=False)
    model_loaded = False
    version = f"{arch}-1d-demo"
    if MODEL_PATH and Path(MODEL_PATH).exists():
        state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model_loaded = True
        version = MODEL_VERSION
    model.eval()
    return model, model_loaded, version


def _load_test_patients():
    if DEFAULT_DATA_DIR.exists() and any(DEFAULT_DATA_DIR.glob("*_X.npy")):
        all_patients = load_patients(DEFAULT_DATA_DIR)
        if len(all_patients) >= 3:
            splits = split_patient_ids(list(all_patients), seed=42)
            test_patients = {pid: all_patients[pid] for pid in splits["test"]}
        else:
            test_patients = all_patients
        return test_patients, "processed_physionet"
    return _build_demo_patients(), "synthetic_demo"


def _infer_probabilities(model, windows: np.ndarray) -> np.ndarray:
    probs = []
    with torch.no_grad():
        for start in range(0, len(windows), 32):
            batch = torch.from_numpy(windows[start : start + 32]).float()
            out = torch.sigmoid(model(batch)).cpu().numpy()
            probs.extend(np.atleast_1d(out))
    return np.asarray(probs, dtype=np.float32)


def _demo_probabilities(
    hashed_id: str, labels: np.ndarray, quality: np.ndarray
) -> np.ndarray:
    seed = int(hashed_id[:8], 16)
    rng = np.random.default_rng(seed)
    probs = np.where(
        labels == 1,
        rng.beta(5.5, 1.8, size=len(labels)),
        rng.beta(1.6, 7.0, size=len(labels)),
    )
    probs[~quality] = rng.uniform(0.15, 0.85, size=int((~quality).sum()))
    return np.round(np.clip(probs, 0.01, 0.99), 4).astype(np.float32)


def _parse_uploaded_ecg(filename: str, raw: bytes, sample_rate: int) -> np.ndarray:
    """Validate uploaded ECG file extension, size, sample rate, shape, and values."""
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
            status_code=400, detail=f"Could not parse ECG array: {exc}"
        ) from exc

    arr = np.asarray(arr, dtype=np.float64)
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


def _process_analysis_job(job_id: str, signal: np.ndarray, threshold: float) -> None:
    """Background worker that screens a full-night ECG and stores results in DB."""
    db = SessionLocal()
    try:
        job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
        if job is None:
            return
        job.status = "running"
        db.commit()

        filtered = bandpass_filter(signal)
        mean, std = float(filtered.mean()), float(filtered.std())
        normalized = (filtered - mean) / max(std, np.finfo(float).eps)
        count = len(normalized) // WINDOW_SAMPLES
        windows = (
            normalized[: count * WINDOW_SAMPLES]
            .reshape(count, WINDOW_SAMPLES)
            .astype(np.float32)
        )
        quality_flags = np.asarray(
            [assess_signal_quality(w)[0] for w in windows], dtype=bool
        )
        probs = _infer_probabilities(MODEL, windows)
        ahi = estimate_ahi(probs, quality_ok=quality_flags, threshold=threshold)
        minutes = [
            {
                "minute_index": i,
                "apnea_prob": round(float(probs[i]), 4),
                "quality_ok": bool(quality_flags[i]),
            }
            for i in range(count)
        ]
        result = {
            "model_version": ACTIVE_MODEL_VERSION,
            "threshold": threshold,
            "sample_rate": SAMPLE_RATE,
            **ahi,
            "minutes": minutes,
            "disclaimer": "Not for clinical use. Research prototype only.",
        }
        job.status = "completed"
        job.result_json = json.dumps(result)
        db.commit()
    except Exception as exc:
        job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
        if job is not None:
            job.status = "failed"
            job.error = str(exc)
            db.commit()
        _log_json(event="job_failed", job_id=job_id, error=str(exc))
    finally:
        db.close()


MODEL, MODEL_LOADED, ACTIVE_MODEL_VERSION = _load_model()
TEST_PATIENTS, DATA_SOURCE = _load_test_patients()
SUMMARY_CACHE: dict[str, np.ndarray] = {}


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    init_db()
    yield


allowed_origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
extra_origins = os.getenv("ALLOWED_ORIGINS", "")
if extra_origins:
    allowed_origins.extend([o.strip() for o in extra_origins.split(",") if o.strip()])

app = FastAPI(title="apnea-ecg-fl API", version="1.1.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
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
        model_version=ACTIVE_MODEL_VERSION,
    )
    return response


class AnalyzeRequest(BaseModel):
    ecg: list[float] | None = Field(
        default=None,
        description="1-minute ECG samples (6,000 floats at 100 Hz)",
    )
    hashed_id: str | None = Field(
        default=None,
        description="Anonymized patient ID",
    )
    minute_index: int | None = Field(
        default=None,
        ge=0,
        description="Zero-based minute index for stored patient",
    )


@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "model_version": ACTIVE_MODEL_VERSION,
        "model_loaded": MODEL_LOADED,
        "data_source": DATA_SOURCE,
        "patient_count": len(TEST_PATIENTS),
    }


@app.get("/api/v1/patients")
def list_patients():
    items = []
    for hashed_id, (windows, _, quality) in TEST_PATIENTS.items():
        items.append(
            {
                "hashed_id": hashed_id,
                "short_id": hashed_id[:12],
                "total_minutes": len(windows),
                "scorable_minutes": int(quality.sum()),
                "unscorable_minutes": int((~quality).sum()),
            }
        )
    return {"data_source": DATA_SOURCE, "patients": items}


def _get_patient_probabilities(hashed_id: str) -> np.ndarray:
    if hashed_id not in SUMMARY_CACHE:
        windows, labels, quality = TEST_PATIENTS[hashed_id]
        if MODEL_LOADED or DATA_SOURCE == "processed_physionet":
            probs = _infer_probabilities(MODEL, windows)
        else:
            probs = _demo_probabilities(hashed_id, labels, quality)
        SUMMARY_CACHE[hashed_id] = probs
    return SUMMARY_CACHE[hashed_id]


@app.get("/api/v1/patients/{hashed_id}/summary")
def patient_summary(
    hashed_id: str, threshold: float = Query(default=0.5, ge=0.05, le=0.95)
):
    if hashed_id not in TEST_PATIENTS:
        raise HTTPException(status_code=404, detail="Patient not found")
    _, labels, quality = TEST_PATIENTS[hashed_id]
    probs = _get_patient_probabilities(hashed_id)
    ahi = estimate_ahi(probs, quality_ok=quality, threshold=threshold)
    minutes = [
        {
            "minute_index": i,
            "apnea_prob": round(float(probs[i]), 4),
            "quality_ok": bool(quality[i]),
            "label": int(labels[i]),
        }
        for i in range(len(probs))
    ]
    return {
        "hashed_id": hashed_id,
        "model_version": ACTIVE_MODEL_VERSION,
        "data_source": DATA_SOURCE,
        "default_threshold": threshold,
        **ahi,
        "minutes": minutes,
    }


@app.post("/api/v1/analyze")
def analyze_window(payload: AnalyzeRequest):
    minute_index = payload.minute_index
    hashed_id = payload.hashed_id

    if payload.ecg is not None:
        if len(payload.ecg) < 100:
            raise HTTPException(
                status_code=400, detail="ECG array must contain at least 100 samples"
            )
        window = np.asarray(payload.ecg, dtype=np.float32)
        hashed_id = hashed_id or hashlib.sha256(window[:32].tobytes()).hexdigest()
        stored_prob = None
    elif hashed_id is not None and minute_index is not None:
        if hashed_id not in TEST_PATIENTS:
            raise HTTPException(status_code=404, detail="Patient not found")
        windows, _, _ = TEST_PATIENTS[hashed_id]
        if minute_index >= len(windows):
            raise HTTPException(status_code=400, detail="minute_index out of range")
        window = windows[minute_index]
        stored_prob = float(_get_patient_probabilities(hashed_id)[minute_index])
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'ecg' array or both 'hashed_id' and 'minute_index'",
        )

    quality_ok, quality_reason = assess_signal_quality(window)

    if stored_prob is not None and not MODEL_LOADED and DATA_SOURCE == "synthetic_demo":
        apnea_prob = stored_prob
        t = np.linspace(0, 1, len(window), endpoint=False)
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t + (minute_index or 0) * 0.7)
        qrs_emphasis = np.clip(
            np.abs(window) / max(float(np.abs(window).max()), 1e-6), 0.0, 1.0
        )
        weights = np.clip(
            (0.35 * envelope + 0.65 * qrs_emphasis) * (0.3 + 0.7 * apnea_prob), 0.0, 1.0
        )
        gradcam_weights = np.round(weights / max(float(weights.max()), 1e-6), 4).astype(
            np.float32
        )
    else:
        with torch.no_grad():
            tensor = torch.from_numpy(window).float().unsqueeze(0)
            apnea_prob = float(torch.sigmoid(MODEL(tensor)).item())
        gradcam_weights = np.round(gradcam_1d(MODEL, window), 4)

    if not quality_ok:
        gradcam_weights = np.zeros_like(gradcam_weights)

    return {
        "hashed_id": hashed_id,
        "minute_index": minute_index,
        "apnea_prob": round(apnea_prob, 4),
        "quality_ok": bool(quality_ok),
        "quality_reason": quality_reason,
        "model_version": ACTIVE_MODEL_VERSION,
        "gradcam_weights": gradcam_weights.tolist(),
        "ecg_window": np.round(window, 4).tolist(),
    }


@app.post("/api/v1/jobs", status_code=202)
async def create_analysis_job(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File()],
    sample_rate: Annotated[int, Form()] = SAMPLE_RATE,
    threshold: Annotated[float, Form()] = 0.5,
):
    """Upload a full-night ECG (.npy/.csv/.txt) and run screening asynchronously."""
    if not (0.05 <= threshold <= 0.95):
        raise HTTPException(
            status_code=400, detail="threshold must be between 0.05 and 0.95"
        )
    filename = file.filename or "upload.npy"
    raw = await file.read()
    signal = _parse_uploaded_ecg(filename, raw, sample_rate)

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
                model_version=ACTIVE_MODEL_VERSION,
            )
        )
        db.commit()
    finally:
        db.close()

    background_tasks.add_task(_process_analysis_job, job_id, signal, threshold)
    return {
        "job_id": job_id,
        "status": "queued",
        "model_version": ACTIVE_MODEL_VERSION,
    }


@app.get("/api/v1/jobs/{job_id}")
def get_analysis_job(job_id: str):
    """Fetch background screening job status and results."""
    init_db()
    db = SessionLocal()
    try:
        job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        payload = {
            "job_id": job.id,
            "status": job.status,
            "filename": job.filename,
            "sample_rate": job.sample_rate,
            "model_version": job.model_version,
            "error": job.error,
            "created_at": job.created_at.isoformat() if job.created_at else None,
            "updated_at": job.updated_at.isoformat() if job.updated_at else None,
            "result": json.loads(job.result_json) if job.result_json else None,
        }
        return payload
    finally:
        db.close()
