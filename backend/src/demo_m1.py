"""The study's M1 model packaged for the demo app: train it, save it, score an upload.

    python -m backend.src.demo_m1      # retrain models/m1 (a few minutes on 4 cores)

Same recipe as the study (4 inner models averaged, then Platt scaling), but trained on
all 35 labeled recordings. It therefore has no held-out test score of its own: the
study's cross-validated results are the evidence for this recipe, and scoring any of
the PhysioNet a/b/c recordings with it is scoring its own training data.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

try:
    from .evaluate import tune_threshold
    from .extract_rr_edr_v4 import extract_signals
    from .run_dl_cv_v4 import (
        SeqCNN, build_dataset_index, minute_windows, predict_logits, stack_records, train_one_model, within_record_auc_mean,
    )
except ImportError:
    from evaluate import tune_threshold
    from extract_rr_edr_v4 import extract_signals
    from run_dl_cv_v4 import (
        SeqCNN, build_dataset_index, minute_windows, predict_logits, stack_records, train_one_model, within_record_auc_mean,
    )

# Two independent beat detectors disagree when beats are missed or invented. This
# limit was chosen on the study's 35 recordings: it catches all 6 with poor beat
# detection, and also 5 of the 29 others.
MIN_DETECTOR_AGREEMENT = 0.95
MIN_USABLE_MINUTES = 0.80
MIN_RECORDING_MINUTES = 60
MIN_MINUTE_BEAT_COVERAGE = 0.5


class M1Ensemble(torch.nn.Module):
    """The averaged logits of several M1 networks, Platt-scaled to a probability."""

    def __init__(self, n_members: int = 4) -> None:
        super().__init__()
        self.members = torch.nn.ModuleList(SeqCNN() for _ in range(n_members))
        self.register_buffer("platt", torch.tensor([1.0, 0.0], dtype=torch.float64))

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        cpu = torch.device("cpu")
        logits = np.mean([predict_logits(m, windows, None, cpu) for m in self.members], axis=0)
        slope, intercept = self.platt.tolist()
        return 1.0 / (1.0 + np.exp(-(slope * logits.astype(np.float64) + intercept)))


def score_recording(model: M1Ensemble, ecg: np.ndarray, fs: float) -> dict:
    """Per-minute apnea probabilities, which minutes had usable beats, and warnings."""
    signals, qc, _ = extract_signals(ecg, fs)
    n_min = min(int(len(ecg) // (60 * fs)), signals.shape[1] // 120)
    beat_coverage = signals[2, : n_min * 120].reshape(n_min, 120).mean(axis=1)
    beats_ok = beat_coverage >= MIN_MINUTE_BEAT_COVERAGE
    return {
        "probs": model.predict_proba(minute_windows(signals, n_min)),
        "beats_ok": beats_ok,
        "signal_quality": assess_recording(qc["detector_agreement"], float(beats_ok.mean()), n_min),
    }


def assess_recording(agreement: float, usable_fraction: float, n_minutes: int) -> dict:
    """Plain-language reasons not to trust the result for a whole recording."""
    warnings = []
    if agreement < MIN_DETECTOR_AGREEMENT:
        warnings.append(
            f"Two heartbeat detectors agree on only {agreement:.0%} of beats, so heartbeats may be missed or invented."
        )
    if usable_fraction < MIN_USABLE_MINUTES:
        warnings.append(f"Heartbeats could be followed in only {usable_fraction:.0%} of minutes.")
    if n_minutes < MIN_RECORDING_MINUTES:
        warnings.append(
            f"The recording is only {n_minutes} min long. The model compares each minute with the whole night, "
            "so short recordings are unreliable."
        )
    return {
        "reliable": not warnings,
        "warnings": warnings,
        "detector_agreement": round(agreement, 4),
        "minutes_with_beats_pct": round(100 * usable_fraction, 2),
    }


# --- training ----------------------------------------------------------------

_JOB: dict = {}


def _train_member(i: int) -> tuple[int, dict, np.ndarray]:
    torch.set_num_threads(1)
    j = _JOB
    tr, va = j["splits"][i]
    x_tr, _, y_tr, w_tr, _ = stack_records(j["cache"], tr, j["groups"])
    x_va, _, y_va, _, rec_va = stack_records(j["cache"], va, j["groups"])
    model, _, logits = train_one_model(
        "m1", x_tr, None, y_tr, w_tr, x_va, None, y_va, rec_va, j["groups"], torch.device("cpu"),
        epochs=j["epochs"], lr=1e-3, wd=1e-2, batch_size=64, seed=j["seed"] * 10 + i, min_apnea_minutes=30,
    )
    print(f"member {i + 1} of {len(j['splits'])} trained", flush=True)
    return i, {k: v.numpy() for k, v in model.state_dict().items()}, logits


def train(out: Path, epochs: int = 20, seed: int = 42) -> dict:
    groups = json.loads(Path("results/subject_map.json").read_text())["record_to_subject"]
    recs = sorted(groups)
    cache = build_dataset_index(Path("data/rr_edr_v4"), Path("data/raw"), recs, with_features=False)
    has_apnea = np.array([int(cache[r]["labels"].sum() >= 30) for r in recs])
    folds = StratifiedGroupKFold(n_splits=4).split(recs, has_apnea, np.array([groups[r] for r in recs]))
    splits = [([recs[i] for i in tr], [recs[i] for i in va]) for tr, va in folds]
    _JOB.update(cache=cache, groups=groups, splits=splits, epochs=epochs, seed=seed)
    # fork shares the loaded recordings with the workers instead of copying them
    with mp.get_context("fork").Pool(min(4, os.cpu_count() or 1)) as pool:
        members = sorted(pool.map(_train_member, range(len(splits)), chunksize=1), key=lambda m: m[0])

    # Each recording is judged only by the member that did not train on it.
    logits = np.concatenate([m[2] for m in members])
    y = np.concatenate([cache[r]["labels"] for _, va in splits for r in va])
    rec_ids = [r for _, va in splits for r in va for _ in cache[r]["labels"]]
    platt = LogisticRegression().fit(logits.reshape(-1, 1), y)
    probs = platt.predict_proba(logits.reshape(-1, 1))[:, 1]
    op = tune_threshold(y, probs)

    model = M1Ensemble(len(members))
    for net, (_, state, _) in zip(model.members, members):
        net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    model.platt = torch.tensor([platt.coef_[0, 0], platt.intercept_[0]], dtype=torch.float64)
    meta = {
        "model_arch": "m1",
        "trained_on": f"all {len(recs)} labeled PhysioNet Apnea-ECG recordings",
        "seed": seed,
        "epochs": epochs,
        "locked_threshold": op["threshold"],
        "validation_operating_point": op,
        "inner_cv_within_record_auc": round(within_record_auc_mean(y, logits, rec_ids, groups, 30), 4),
        "inner_cv_note": "Each recording scored by the one member not trained on it; Platt scaling and threshold are fit on these same scores.",
        "note": "Not for clinical use. Research prototype only.",
    }
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "best_model.tmp")
    os.replace(out / "best_model.tmp", out / "best_model.pt")
    (out / "best_model_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=Path("models/m1"))
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    print(json.dumps(train(args.output_dir, args.epochs), indent=2))


if __name__ == "__main__":
    main()
