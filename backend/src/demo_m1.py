"""Train and save the study's M1 model for the demo app (screening.py scores uploads).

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
    from .run_dl_cv_v4 import (
        SeqCNN, build_dataset_index, predict_logits, stack_records, train_one_model, within_record_auc_mean,
    )
except ImportError:
    from evaluate import tune_threshold
    from run_dl_cv_v4 import (
        SeqCNN, build_dataset_index, predict_logits, stack_records, train_one_model, within_record_auc_mean,
    )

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


def save_numpy_weights(model: M1Ensemble, path: Path) -> None:
    """The same weights for screening.M1Numpy, which the browser demo uses."""
    np.savez_compressed(path, **{k: v.numpy() for k, v in model.state_dict().items()})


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
    save_numpy_weights(model, out / "best_model.npz")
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
