"""Pytest suite for preprocessing, models, FL/DP strategies, and FastAPI jobs."""

import io
import json
from typing import Any, cast

import api.main as api_main
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from opacus import PrivacyEngine
from src.baseline_hrv import extract_window_features, run_hrv_group_kfold
from src.evaluate import (
    compute_classification_report,
    disaggregated_report,
    tune_threshold,
)
from src.models import DP_SCOPE_MESSAGE, build_model, build_temporal_windows
from src.preprocess import (
    WINDOW_SAMPLES,
    clear_processed_dir,
    segment_record,
    split_patient_ids,
)
from src.train_federated import run_dp_sweep, run_federated_training
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _synthetic_ecg(minutes=3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 60.0 * minutes, minutes * WINDOW_SAMPLES, endpoint=False)
    sig = np.sin(2 * np.pi * 1.1 * t) + 0.05 * rng.normal(size=t.shape)
    labels = np.array([i % 2 for i in range(minutes)], dtype=np.int64)
    return sig, labels


def _synthetic_patients(count=6, minutes=4):
    patients = {}
    for i in range(count):
        sig, labels = _synthetic_ecg(minutes=minutes, seed=10 + i)
        windows, trimmed, q = segment_record(sig, labels)
        patients[f"rec_{i}"] = (windows, trimmed, q)
    return patients


def test_subject_grouped_split_has_zero_overlap():
    record_ids = [f"r{i:02d}" for i in range(10)]
    subject_map = {f"r{i:02d}": f"subj_{i // 2}" for i in range(10)}
    splits = split_patient_ids(record_ids, seed=7, subject_map=subject_map)

    subj_sets = {name: {subject_map[r] for r in recs} for name, recs in splits.items()}
    assert subj_sets["train"].isdisjoint(subj_sets["test"])
    assert subj_sets["train"].isdisjoint(subj_sets["val"])
    assert subj_sets["val"].isdisjoint(subj_sets["test"])
    assert set().union(*splits.values()) == set(record_ids)


def test_segment_record_produces_n_by_6000_windows():
    sig, labels = _synthetic_ecg(minutes=4, seed=1)
    windows, trimmed_labels, quality = segment_record(sig, labels)
    assert windows.shape == (4, WINDOW_SAMPLES)
    assert windows.dtype == np.float32
    assert trimmed_labels.shape == (4,)
    assert quality.shape == (4,)
    assert quality.dtype == bool


def test_temporal_context_windows_and_model():
    sig, labels = _synthetic_ecg(minutes=4, seed=2)
    windows, _, _ = segment_record(sig, labels)
    ctx = build_temporal_windows(windows, half_context=2)
    assert ctx.shape == (4, 5, WINDOW_SAMPLES)
    model = build_model("temporal", use_dp=False)
    out = model(torch.from_numpy(ctx))
    assert out.shape == (4,)


def test_clear_processed_dir_removes_stale_files(tmp_path):
    stale = tmp_path / "old_X.npy"
    np.save(stale, np.zeros((1, 10)))
    clear_processed_dir(tmp_path)
    assert not stale.exists()


@pytest.mark.parametrize(
    ("labels", "probs"),
    [
        ([0, 0, 1], [1.0, 1.0, 1.0]),
        ([0, 0, 0], [0.2, 0.5, 0.9]),
        ([1, 1, 1], [0.1, 0.4, 0.8]),
        ([], []),
    ],
)
def test_tune_threshold_handles_degenerate_inputs(labels, probs):
    result = tune_threshold(labels, probs)
    assert set(result) == {"threshold", "sensitivity", "false_alarm_rate"}
    assert 0.0 <= result["sensitivity"] <= 1.0
    assert 0.0 <= result["false_alarm_rate"] <= 1.0


def test_classification_and_disaggregated_report_keys():
    report = compute_classification_report([0, 0, 1, 1], [0.1, 0.4, 0.7, 0.9], 0.5)
    for key in (
        "accuracy",
        "sensitivity",
        "specificity",
        "false_alarm_rate",
        "f1",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
    ):
        assert key in report
    assert report["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}

    disagg = disaggregated_report(
        {
            "rec_a": ([0, 0, 0, 0], [0.1, 0.2, 0.1, 0.3], [True] * 4),
            "rec_b": ([1, 1, 1, 0], [0.8, 0.9, 0.7, 0.2], [True] * 4),
        }
    )
    assert set(disagg) == {"overall", "by_clinic", "by_severity", "by_recording"}
    assert "Normal" in disagg["by_severity"]
    assert "Severe" in disagg["by_severity"]


@pytest.mark.parametrize("model_name", ["cnn", "rnn", "lstm", "bilstm"])
@pytest.mark.parametrize("use_dp", [False, True])
def test_one_epoch_smoke_all_models(model_name, use_dp):
    torch.manual_seed(0)
    x = torch.randn(8, WINDOW_SAMPLES)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.float32)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=True)

    model = build_model(model_name, use_dp=use_dp)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    privacy_engine = None
    if use_dp:
        privacy_engine = PrivacyEngine()
        raw = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=loader,
            noise_multiplier=1.0,
            max_grad_norm=1.0,
        )
        model = cast(nn.Module, raw[0])
        optimizer = cast(torch.optim.Optimizer, raw[1])
        loader = cast(DataLoader[Any], raw[-1])

    model.train()
    for xb, yb in loader:
        if len(xb) == 0:
            continue
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

    if use_dp:
        assert privacy_engine is not None
        assert privacy_engine.get_epsilon(delta=1e-5) > 0.0


def test_hrv_feature_extractor_and_group_kfold():
    sig, _ = _synthetic_ecg(minutes=1, seed=3)
    feats = extract_window_features(sig)
    assert feats.ndim == 1 and len(feats) == 16
    assert np.all(np.isfinite(feats))

    patients = _synthetic_patients(count=6, minutes=4)
    cv = run_hrv_group_kfold(patients, n_splits=3, seed=42)
    assert len(cv["folds"]) == 3
    assert "f1" in cv["summary"]


@pytest.mark.parametrize(
    "strategy",
    ["centralized", "local_only", "fedavg", "fedprox", "fedavg_personalized"],
)
def test_federated_strategies_smoke(strategy):
    patients = _synthetic_patients(count=6, minutes=4)
    _, payload = run_federated_training(
        patients=patients,
        model_name="cnn",
        strategy=strategy,
        rounds=1,
        local_epochs=1,
        batch_size=2,
        mu=0.05,
        seed=42,
    )
    assert payload["strategy"] == strategy
    assert "disaggregated" in payload
    assert "by_severity" in payload["disaggregated"]


def test_federated_dp_persistent_accountant_and_sweep(tmp_path):
    patients = _synthetic_patients(count=6, minutes=4)
    _, payload = run_federated_training(
        patients=patients,
        model_name="cnn",
        strategy="fedavg",
        rounds=2,
        local_epochs=1,
        batch_size=2,
        use_dp=True,
        noise_multiplier=1.0,
        max_grad_norm=1.0,
        delta=1e-5,
        seed=42,
        output_dir=str(tmp_path),
    )

    assert payload["dp_scope"] == DP_SCOPE_MESSAGE
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "model.pt").exists()
    cfg = json.loads((tmp_path / "config.json").read_text())
    client_records = set().union(*cfg["clients"].values())
    assert client_records.isdisjoint(set(cfg["test_records"]))
    eps_r1 = payload["history"][0]["privacy"]["overall_epsilon"]
    eps_r2 = payload["history"][1]["privacy"]["overall_epsilon"]
    assert eps_r1 > 0.0 and eps_r2 >= eps_r1

    plot_path = tmp_path / "privacy_vs_utility.png"
    sweep = run_dp_sweep(
        patients=patients,
        noise_multipliers=(0.0, 1.0),
        rounds=1,
        batch_size=2,
        plot_path=str(plot_path),
    )
    assert len(sweep) == 2
    assert plot_path.exists() and plot_path.stat().st_size > 1000


def test_fastapi_endpoints_and_async_job():
    with TestClient(api_main.app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert "X-Request-ID" in h.headers

        pts = client.get("/api/v1/patients")
        assert pts.status_code == 200
        pid = pts.json()["patients"][0]["hashed_id"]

        summary = client.get(f"/api/v1/patients/{pid}/summary")
        assert summary.status_code == 200
        assert "model_version" in summary.json()

        bad = client.post(
            "/api/v1/jobs",
            files={"file": ("bad.exe", b"123", "application/octet-stream")},
            data={"sample_rate": "100"},
        )
        assert bad.status_code == 400

        bad_sr = client.post(
            "/api/v1/jobs",
            files={"file": ("ecg.npy", b"123", "application/octet-stream")},
            data={"sample_rate": "250"},
        )
        assert bad_sr.status_code == 400

        sig, _ = _synthetic_ecg(minutes=2, seed=5)
        buf = io.BytesIO()
        np.save(buf, sig.astype(np.float32))
        buf.seek(0)
        created = client.post(
            "/api/v1/jobs",
            files={"file": ("night.npy", buf.read(), "application/octet-stream")},
            data={"sample_rate": "100", "threshold": "0.5"},
        )
        assert created.status_code == 202
        job_id = created.json()["job_id"]

        polled = client.get(f"/api/v1/jobs/{job_id}")
        assert polled.status_code == 200
        body = polled.json()
        assert body["status"] == "completed"
        assert body["result"]["total_minutes"] == 2
        assert "ahi_score" in body["result"]
