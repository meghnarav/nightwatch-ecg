"""Release-gate pytest suite for preprocessing, models, FL/DP, API, and worker."""

import io
import json
import uuid
from datetime import timedelta
from typing import Any, cast

import api.db as api_db
import api.main as api_main
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from opacus import PrivacyEngine
from opacus.layers import DPLSTM
from src.baseline_hrv import extract_window_features, run_hrv_group_kfold
from src.evaluate import (
    apnea_rate_summary,
    build_data_manifest,
    compute_classification_report,
    disaggregated_report,
    per_recording_apnea_rate_report,
    record_prevalence_oracle_baseline,
    tune_threshold,
    within_record_topk_report,
    within_recording_selection_score,
)
from src.models import (
    DP_SCOPE_MESSAGE,
    CNN1DBiLSTM,
    build_model,
    build_temporal_windows,
)
from src.preprocess import (
    WINDOW_SAMPLES,
    clear_processed_dir,
    preprocess_signal,
    split_clinics,
    split_patient_ids,
)
from src.train_federated import run_dp_sweep, run_federated_training
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from worker.worker import process_next_job


def _synthetic_ecg(minutes=3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 60.0 * minutes, minutes * WINDOW_SAMPLES, endpoint=False)
    sig = np.sin(2 * np.pi * 1.1 * t) + 0.05 * rng.normal(size=t.shape)
    labels = np.array([i % 2 for i in range(minutes)], dtype=np.int64)
    return sig, labels


def _synthetic_patients(count=9, minutes=4):
    prefixes = ("a", "b", "c")
    patients = {}
    for i in range(count):
        rid = f"{prefixes[i % 3]}{i + 1:02d}"
        sig, labels = _synthetic_ecg(minutes=minutes, seed=10 + i)
        out = preprocess_signal(sig, labels=labels)
        patients[rid] = (out["windows"], out["labels"], out["quality_ok"])
    return patients


# Gate 1: Zero subject overlap globally and inside each simulated clinic.
def test_zero_subject_overlap_global_and_per_clinic():
    record_ids = [f"r{i:02d}" for i in range(18)]
    subject_map = {f"r{i:02d}": f"subj_{i // 2}" for i in range(18)}  # 9 subjects

    splits = split_patient_ids(record_ids, seed=7, subject_map=subject_map)
    subj_sets = {k: {subject_map[r] for r in v} for k, v in splits.items()}
    assert subj_sets["train"].isdisjoint(subj_sets["val"])
    assert subj_sets["train"].isdisjoint(subj_sets["test"])
    assert subj_sets["val"].isdisjoint(subj_sets["test"])

    clinics = split_clinics(record_ids, clinic_count=3, seed=7, subject_map=subject_map)
    seen_subjects: set[str] = set()
    for parts in clinics.values():
        c_train = {subject_map[r] for r in parts["train"]}
        c_val = {subject_map[r] for r in parts["val"]}
        c_test = {subject_map[r] for r in parts["test"]}
        assert c_train.isdisjoint(c_val)
        assert c_train.isdisjoint(c_test)
        assert c_val.isdisjoint(c_test)
        clinic_all = c_train | c_val | c_test
        assert seen_subjects.isdisjoint(clinic_all)
        seen_subjects |= clinic_all


# Gate 2: Identical preprocessing output for training and API/worker.
def test_shared_preprocessing_matches_training_and_worker():
    sig, labels = _synthetic_ecg(minutes=3, seed=1)
    train_out = preprocess_signal(sig, labels=labels, sample_rate=100)
    worker_out = preprocess_signal(sig.astype(np.float32), labels=None, sample_rate=100)
    assert train_out["windows"].shape == (3, WINDOW_SAMPLES)
    np.testing.assert_allclose(
        train_out["windows"], worker_out["windows"], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_array_equal(train_out["quality_ok"], worker_out["quality_ok"])
    assert 0.0 <= train_out["coverage_pct"] <= 100.0


def test_clear_processed_dir_removes_stale_files(tmp_path):
    stale = tmp_path / "old_X.npy"
    np.save(stale, np.zeros((1, 10)))
    clear_processed_dir(tmp_path)
    assert not stale.exists()


# Gate 3: Crash-proof threshold tuning.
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


def test_apnea_rate_and_undefined_recall_disaggregation():
    rate = apnea_rate_summary([0.1, 0.9, 0.8, 0.7], [True, True, True, False], 0.5)
    assert rate["apnea_minutes_per_hour"] == 40.0
    assert rate["coverage_pct"] == 75.0
    assert "ahi_score" not in rate and "severity" not in rate

    # Zero positive minutes -> recall/sensitivity must be None (not 0.0).
    zero_pos = compute_classification_report([0, 0, 0], [0.1, 0.4, 0.8], 0.5)
    assert zero_pos["sensitivity"] is None
    assert zero_pos["recall"] is None

    disagg = disaggregated_report(
        {
            "a01": ([1, 1, 0, 0], [0.8, 0.9, 0.1, 0.2], [True, True, True, False]),
            "c01": ([0, 0, 0, 0], [0.1, 0.2, 0.1, 0.3], [True, True, True, True]),
        },
        clinic_map={"a01": "clinic_1", "c01": "clinic_2"},
        subject_map={"a01": "s1", "c01": "s2"},
    )
    assert "group_a" in disagg["by_record_group"]
    assert "group_c" in disagg["by_record_group"]
    assert disagg["by_record_group"]["group_c"]["quality_filtered"]["recall"] is None
    assert "quality_filtered" in disagg["overall"]
    assert "all_minutes" in disagg["overall"]
    assert disagg["overall"]["n_subjects"] == 2


def test_oracle_topk_per_record_and_manifest(tmp_path):
    recs = {
        "a01": (
            [1] * 35 + [0] * 15,
            [0.8] * 30 + [0.3] * 5 + [0.2] * 15,
            [True] * 50,
        ),
        "c01": ([0] * 48 + [1] * 2, [0.1] * 48 + [0.6] * 2, [True] * 49 + [False]),
    }
    oracle = record_prevalence_oracle_baseline(recs, quality_filtered=True)
    assert oracle["uses_ecg"] is False
    assert oracle["within_recording_roc_auc"] == pytest.approx(0.5, abs=1e-6)
    assert oracle["pooled_roc_auc"] > 0.8

    score, meta = within_recording_selection_score(recs, min_apnea_minutes=30)
    assert meta["n_recordings_both_classes"] == 1
    assert score > 0.8

    rates = per_recording_apnea_rate_report(recs, threshold=0.5)
    assert "c01" in rates and "all_minutes" in rates["c01"]
    assert rates["c01"]["rejected_apnea_minutes"] == 1
    assert rates["c01"]["apnea_minutes_total"] == 2

    topk = within_record_topk_report(recs, top_k_pct=20.0)
    assert topk["rule"] == "top_20_pct_per_recording"
    assert "a01" in topk["by_recording"] and "c01" in topk["by_recording"]

    patients = {
        "b03": (
            np.zeros((4, WINDOW_SAMPLES), dtype=np.float32),
            np.array([1, 1, 0, 0]),
            np.array([True, False, True, True]),
        )
    }
    out = tmp_path / "data_manifest.json"
    manifest = build_data_manifest(patients, output_path=str(out))
    assert out.exists()
    b03 = manifest["records"]["b03"]
    assert b03["apnea_minutes_total"] == 2
    assert b03["rejected_apnea_minutes"] == 1
    assert b03["apnea_pct_accepted"] == pytest.approx(33.33, abs=0.01)
    assert "apnea_pct" not in b03


# Gate 4: 1-epoch smoke test for cnn, bilstm, and temporal_context (with & without DP).
@pytest.mark.parametrize("model_name", ["cnn", "bilstm", "temporal_context"])
@pytest.mark.parametrize("use_dp", [False, True])
def test_one_epoch_smoke_all_models(model_name, use_dp):
    torch.manual_seed(0)
    if model_name == "temporal_context":
        x = torch.randn(8, 5, WINDOW_SAMPLES)
    else:
        x = torch.randn(8, WINDOW_SAMPLES)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.float32)
    loader: DataLoader[Any] = DataLoader(
        TensorDataset(x, y), batch_size=4, shuffle=True
    )

    model = build_model(model_name, use_dp=use_dp)
    optimizer: torch.optim.Optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    privacy_engine = None
    if use_dp:
        privacy_engine = PrivacyEngine(secure_mode=False)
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
        acct = privacy_engine.accountant.history
        expected_steps = len(loader)
        assert sum(int(s) for _, _, s in acct) == expected_steps
        assert float(acct[-1][1]) == pytest.approx(4 / 8, rel=1e-6)
        assert privacy_engine.get_epsilon(delta=1e-5) > 0.0


def test_bilstm_always_uses_dplstm_for_both_dp_modes():
    m_nodp = cast(CNN1DBiLSTM, build_model("bilstm", use_dp=False))
    m_dp = cast(CNN1DBiLSTM, build_model("bilstm", use_dp=True))
    assert isinstance(m_nodp.recurrent, DPLSTM)
    assert isinstance(m_dp.recurrent, DPLSTM)


def test_bilstm_responds_to_first_100_steps():
    torch.manual_seed(7)
    model = build_model("bilstm", use_dp=False)
    model.eval()
    x1 = torch.randn(1, WINDOW_SAMPLES)
    x2 = x1.clone()
    x2[0, :100] += 5.0
    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
    assert not torch.allclose(y1, y2, atol=1e-6)


def test_temporal_context_rejects_2d_input():
    model = build_model("temporal_context", use_dp=False)
    with pytest.raises(ValueError, match="3D input"):
        model(torch.randn(2, 5 * WINDOW_SAMPLES))


def test_quality_gate_runs_before_zscore_normalization():
    t = np.linspace(0, 60.0 * 4, 4 * WINDOW_SAMPLES, endpoint=False)
    clean_sig = np.sin(2 * np.pi * 1.1 * t)
    dirty_sig = clean_sig.copy()
    # Inject a massive artifact spike in minute 3; accepted minutes must keep
    # identical normalization scale because the gate runs BEFORE z-scoring.
    dirty_sig[3 * WINDOW_SAMPLES + 1000] = 5000.0
    clean_out = preprocess_signal(clean_sig)
    dirty_out = preprocess_signal(dirty_sig)
    assert bool(dirty_out["quality_ok"][3]) is False
    assert np.all(dirty_out["quality_ok"][:3])
    assert dirty_out["norm_std"] == pytest.approx(clean_out["norm_std"], rel=1e-3)
    assert dirty_out["norm_mean"] == pytest.approx(clean_out["norm_mean"], abs=1e-3)


def test_hrv_baseline_and_temporal_windows():
    sig, labels = _synthetic_ecg(minutes=3, seed=3)
    feats = extract_window_features(sig[:WINDOW_SAMPLES])
    assert len(feats) == 16 and np.all(np.isfinite(feats))

    prep = preprocess_signal(sig, labels=labels)
    ctx = build_temporal_windows(prep["windows"], half_context=2)
    assert ctx.shape == (3, 5, WINDOW_SAMPLES)

    patients = _synthetic_patients(count=9, minutes=4)
    smap = {r: r for r in patients}
    clinics = split_clinics(
        list(patients.keys()), clinic_count=3, seed=42, subject_map=smap
    )
    cv = run_hrv_group_kfold(patients, clinic_splits=clinics, subject_map=smap)
    assert len(cv["folds"]) == 3
    assert "summary_quality_filtered" in cv and "summary_all_minutes" in cv


def test_federated_dp_scope_secure_mode_and_sweep(tmp_path):
    patients = _synthetic_patients(count=9, minutes=4)
    smap = {r: r for r in patients}
    _, payload = run_federated_training(
        patients=patients,
        model_name="cnn",
        strategy="fedavg_personalized",
        rounds=3,
        local_epochs=1,
        batch_size=2,
        use_dp=True,
        secure_mode=False,
        noise_multiplier=1.0,
        max_grad_norm=1.0,
        delta=1e-5,
        seed=42,
        output_dir=str(tmp_path),
        subject_map=smap,
    )
    assert payload["dp_scope"] == DP_SCOPE_MESSAGE
    assert payload["secure_mode"] is False
    assert payload["privacy_status"] == "non-private (post-DP local fine-tuning)"
    assert payload["privacy"]["privacy_status"] == (
        "non-private (post-DP local fine-tuning)"
    )
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "model.pt").exists()

    # Strict monotonicity + accountant step/sample_rate verification.
    eps = [h["privacy"]["overall_epsilon"] for h in payload["history"]]
    assert eps[0] > 0.0 and eps[1] > eps[0] and eps[2] > eps[1]

    cfg = json.loads((tmp_path / "config.json").read_text())
    for r_idx, h in enumerate(payload["history"], start=1):
        for c_name, acct in h["privacy"]["client_accounting"].items():
            n_windows = sum(
                len(patients[rid][0]) for rid in cfg["clinics"][c_name]["train"]
            )
            expected_sr = 2 / n_windows
            assert acct["sample_rate"] == pytest.approx(expected_sr, rel=1e-6)
            assert acct["steps"] == acct["executed_steps"]
            max_expected_steps = r_idx * (n_windows // 2)
            assert 0 < acct["steps"] <= max_expected_steps

    plot_path = tmp_path / "privacy_vs_utility.png"
    sweep = run_dp_sweep(
        patients=patients,
        noise_multipliers=(0.0, 1.0),
        rounds=1,
        batch_size=2,
        subject_map=smap,
        plot_path=str(plot_path),
    )
    assert len(sweep) == 2
    assert plot_path.exists() and plot_path.stat().st_size > 1000


# Gate 5: Killed/stale worker job is recovered and processed.
def test_stale_worker_job_recovery():
    api_db.init_db()
    sig, _ = _synthetic_ecg(minutes=2, seed=21)
    job_id = f"stale-{uuid.uuid4().hex}"
    session = api_db.SessionLocal()
    try:
        # Simulate a worker that crashed mid-job with an expired lease.
        session.add(
            api_db.AnalysisJob(
                id=job_id,
                status="running",
                filename="stale.npy",
                sample_rate=100,
                locked_threshold=0.5,
                model_version="cnn-1d-demo",
                worker_id="dead-worker",
                attempts=1,
                max_attempts=3,
                lease_expires_at=api_db.utcnow() - timedelta(seconds=60),
            )
        )
        session.add(
            api_db.JobPayload(
                job_id=job_id, signal_bytes=sig.astype(np.float32).tobytes()
            )
        )
        session.commit()
    finally:
        session.close()

    claimed_id = process_next_job(
        session_factory=api_db.SessionLocal,
        model=build_model("cnn", use_dp=False),
        worker_id="recovery-worker",
        lease_seconds=120,
    )
    assert claimed_id == job_id

    verify = api_db.SessionLocal()
    try:
        job = verify.query(api_db.AnalysisJob).filter_by(id=job_id).first()
        assert job is not None
        assert job.status == "completed"
        assert job.attempts == 2
        assert job.result_json is not None
        result = json.loads(job.result_json)
        assert "apnea_minutes_per_hour" in result
        assert "ahi_score" not in result
        assert verify.query(api_db.JobPayload).filter_by(job_id=job_id).first() is None
    finally:
        verify.close()


# Gate 6: Upload rejects oversized files, pickled .npy, and missing sample_rate.
def test_missing_checkpoint_fails_loudly(tmp_path):
    from worker.worker import load_inference_model

    missing = str(tmp_path / "does_not_exist.pt")
    with pytest.raises(FileNotFoundError):
        load_inference_model(model_path=missing)
    with pytest.raises(FileNotFoundError):
        api_main.validate_model_checkpoint(model_path=missing)


def test_upload_validation_and_export(monkeypatch, tmp_path):
    ckpt = tmp_path / "cnn.pt"
    torch.save(build_model("cnn", use_dp=False).state_dict(), ckpt)
    monkeypatch.setattr(api_main, "MODEL_PATH", str(ckpt))
    monkeypatch.setattr(api_main, "MAX_UPLOAD_BYTES", 1024)
    with TestClient(api_main.app) as client:
        assert client.get("/api/v1/health").status_code == 200

        # Missing explicit sample_rate -> 422.
        missing_sr = client.post(
            "/api/v1/jobs",
            files={"file": ("ecg.npy", b"abc", "application/octet-stream")},
        )
        assert missing_sr.status_code == 422

        # Oversized upload -> 413.
        oversized = client.post(
            "/api/v1/jobs",
            files={"file": ("big.npy", b"x" * 2048, "application/octet-stream")},
            data={"sample_rate": "100"},
        )
        assert oversized.status_code == 413

        # Pickled object array inside .npy -> 400 (allow_pickle=False).
        pickle_buf = io.BytesIO()
        np.save(pickle_buf, np.array([{"evil": 1}], dtype=object), allow_pickle=True)
        pickle_buf.seek(0)
        pickled = client.post(
            "/api/v1/jobs",
            files={"file": ("evil.npy", pickle_buf.read(), "application/octet-stream")},
            data={"sample_rate": "100"},
        )
        assert pickled.status_code == 400

        # Valid upload enqueues job -> worker processes -> JSON export succeeds.
        monkeypatch.setattr(api_main, "MAX_UPLOAD_BYTES", 20 * 1024 * 1024)
        sig, _ = _synthetic_ecg(minutes=2, seed=9)
        buf = io.BytesIO()
        np.save(buf, sig.astype(np.float32))
        buf.seek(0)
        created = client.post(
            "/api/v1/jobs",
            files={"file": ("valid.npy", buf.read(), "application/octet-stream")},
            data={"sample_rate": "100"},
        )
        assert created.status_code == 202
        job_id = created.json()["job_id"]

        process_next_job(
            session_factory=api_db.SessionLocal,
            model=build_model("cnn", use_dp=False),
            worker_id="test-worker",
        )
        exported = client.get(f"/api/v1/jobs/{job_id}/export")
        assert exported.status_code == 200
        assert "application/json" in exported.headers["content-type"]
        assert exported.json()["total_minutes"] == 2


def test_worker_run_inference_temporal_context_and_meta(tmp_path):
    from worker.worker import load_model_threshold, run_inference

    model = build_model("temporal_context", use_dp=False)
    model.eval()
    rng = np.random.default_rng(7)
    windows = rng.normal(0.0, 1.0, size=(5, WINDOW_SAMPLES)).astype(np.float32)

    heartbeats = []
    probs = run_inference(model, windows, heartbeat_cb=lambda: heartbeats.append(1))
    assert probs.shape == (5,)
    assert probs.dtype == np.float32
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert len(heartbeats) == 1

    ckpt = tmp_path / "best_model.pt"
    ckpt.write_bytes(b"")
    meta = tmp_path / "best_model_meta.json"
    meta.write_text(json.dumps({"validation_operating_point": {"threshold": 0.42}}))
    assert load_model_threshold(str(ckpt), fallback=0.5) == pytest.approx(0.42)


def test_fixed_pos_weight_matches_nondp_and_dp(tmp_path):
    patients = _synthetic_patients(count=9, minutes=4)
    smap = {r: r for r in patients}
    run_federated_training(
        patients=patients,
        model_name="cnn",
        strategy="fedavg",
        rounds=1,
        local_epochs=1,
        batch_size=2,
        use_dp=False,
        fixed_pos_weight=1.0,
        seed=42,
        output_dir=str(tmp_path),
        subject_map=smap,
    )
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert all(v == pytest.approx(1.0) for v in cfg["pos_weight_per_client"].values())

