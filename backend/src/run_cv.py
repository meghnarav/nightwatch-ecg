"""6-fold subject-grouped CV runner for bilstm (centralized, fedavg, optional DP)."""

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from .evaluate import summarize_across_folds, within_recording_aucs
    from .models import DP_SCOPE_MESSAGE, build_model
    from .train_central import json_safe, load_patients, predict_recordings, select_device
    from .train_federated import run_dp_sweep, run_federated_training
except ImportError:
    from evaluate import summarize_across_folds, within_recording_aucs
    from models import DP_SCOPE_MESSAGE, build_model
    from train_central import json_safe, load_patients, predict_recordings, select_device
    from train_federated import run_dp_sweep, run_federated_training


def load_subject_map(path: str | Path = "results/subject_map.json") -> dict[str, Any]:
    """Load canonical suspected subject clustering produced by run_milestone1."""
    smap_path = Path(path)
    if not smap_path.is_file():
        raise FileNotFoundError(
            f"Subject map not found at '{smap_path}'. "
            "Run `python -m backend.src.run_milestone1` first."
        )
    return json.loads(smap_path.read_text())


def build_cv_clinic_folds(
    subject_clusters: dict[str, list[str]],
    n_folds: int = 6,
    clinic_count: int = 3,
    seed: int = 42,
) -> list[dict[str, dict[str, list[str]]]]:
    """Split suspected subject groups into n_folds disjoint test folds of equal size.

    For each fold, the remaining groups are split into train/val and distributed
    across `clinic_count` simulated clinics with zero suspected-subject overlap
    across train/val/test or across clinics.
    """
    subjects = sorted(subject_clusters.keys())
    if len(subjects) < n_folds:
        raise ValueError(f"need at least {n_folds} subject groups, got {len(subjects)}")
    if len(subjects) % n_folds != 0:
        raise ValueError(
            f"{len(subjects)} subject groups cannot be split evenly into {n_folds} folds"
        )

    rng = np.random.default_rng(seed)
    shuffled = [str(s) for s in rng.permutation(subjects)]
    fold_size = len(shuffled) // n_folds
    fold_chunks = [shuffled[i * fold_size : (i + 1) * fold_size] for i in range(n_folds)]

    folds: list[dict[str, dict[str, list[str]]]] = []
    for fold_idx in range(n_folds):
        test_subjs = sorted(fold_chunks[fold_idx])
        remaining = [
            s for j, chunk in enumerate(fold_chunks) if j != fold_idx for s in chunk
        ]
        # Hold out ~25% of remaining groups for validation (5 of 20 in 6-fold CV).
        n_val = max(clinic_count, round(len(remaining) * 0.25))
        val_subjs = sorted(remaining[:n_val])
        train_subjs = sorted(remaining[n_val:])

        assert set(train_subjs).isdisjoint(val_subjs)
        assert set(train_subjs).isdisjoint(test_subjs)
        assert set(val_subjs).isdisjoint(test_subjs)

        clinics: dict[str, dict[str, list[str]]] = {
            f"clinic_{c + 1}": {"train": [], "val": [], "test": []}
            for c in range(clinic_count)
        }
        for split_name, split_subjs in (
            ("train", train_subjs),
            ("val", val_subjs),
            ("test", test_subjs),
        ):
            for idx, subj in enumerate(split_subjs):
                clinic_key = f"clinic_{(idx % clinic_count) + 1}"
                clinics[clinic_key][split_name].extend(subject_clusters[subj])

        for parts in clinics.values():
            for split_name in ("train", "val", "test"):
                parts[split_name] = sorted(parts[split_name])
        folds.append(clinics)

    return folds


def load_finished_run(
    run_dir: Path, expected: dict[str, Any], fixed_pos_weight: float, device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]] | None:
    """Return (model, metrics) of a finished run with the same settings, else None."""
    try:
        config = json.loads((run_dir / "config.json").read_text())
        payload = json.loads((run_dir / "metrics.json").read_text())
        if any(config[k] != v for k, v in expected.items()):
            return None
        if any(w != fixed_pos_weight for w in config["pos_weight_per_client"].values()):
            return None
        model = build_model(expected["model"], use_dp=False).to(device)
        model.load_state_dict(
            torch.load(run_dir / "model.pt", map_location=device, weights_only=True)
        )
    except Exception:  # missing, cut off mid-write or incompatible: train it again
        return None
    op = payload["validation_operating_point"]
    if op.get("threshold") is None:
        op["threshold"] = float("inf")  # JSON stores infinity as null
    return model, payload


def _fold_within_rec_summary(
    model: torch.nn.Module,
    patients: dict[str, Any],
    test_ids: list[str],
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rec_out = predict_recordings(
        model, patients, test_ids, device=device, batch_size=batch_size, temporal=False
    )
    return (
        within_recording_aucs(rec_out, quality_filtered=True),
        within_recording_aucs(rec_out, quality_filtered=False),
    )


def _summarize_scalar(values: list[float | None]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": round(float(np.mean(clean)), 4),
        "std": round(float(np.std(clean)), 4),
        "n": len(clean),
    }


def _aggregate_strategy_folds(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_runs": len(rows),
        "pooled_quality_filtered": summarize_across_folds(
            [r["test_quality_filtered"] for r in rows]
        ),
        "pooled_all_minutes": summarize_across_folds(
            [r["test_all_minutes"] for r in rows]
        ),
        "within_recording_quality_filtered": {
            "roc_auc": _summarize_scalar(
                [r["within_rec_filtered"]["roc_auc_mean"] for r in rows]
            ),
            "pr_auc": _summarize_scalar(
                [r["within_rec_filtered"]["pr_auc_mean"] for r in rows]
            ),
        },
        "within_recording_all_minutes": {
            "roc_auc": _summarize_scalar(
                [r["within_rec_all"]["roc_auc_mean"] for r in rows]
            ),
            "pr_auc": _summarize_scalar(
                [r["within_rec_all"]["pr_auc_mean"] for r in rows]
            ),
        },
        "apnea_minutes_per_hour": _summarize_scalar(
            [r["apnea_minutes_per_hour"] for r in rows]
        ),
        "coverage_pct": _summarize_scalar([r["coverage_pct"] for r in rows]),
    }


def run_cv(
    patients: dict[str, Any],
    subject_map_data: dict[str, Any],
    n_folds: int = 6,
    epochs: int = 5,
    rounds: int = 3,
    local_epochs: int = 1,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seeds: tuple[int, ...] = (42,),
    noise_multipliers: tuple[float, ...] | None = None,
    fixed_pos_weight: float = 1.0,
    output_dir: str | Path = "results/cv_6fold",
    models_dir: str | Path = "models",
    split_seed: int = 42,
) -> dict[str, Any]:
    """Run n_folds subject-grouped CV for bilstm (centralized, fedavg, optional DP)."""
    subject_clusters: dict[str, list[str]] = subject_map_data["subject_clusters"]
    record_to_subject: dict[str, str] = subject_map_data["record_to_subject"]
    folds = build_cv_clinic_folds(
        subject_clusters, n_folds=n_folds, clinic_count=3, seed=split_seed
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = select_device(use_dp=False)

    strategy_rows: dict[str, list[dict[str, Any]]] = {
        "centralized": [],
        "fedavg": [],
    }
    dp_sweep_by_fold: list[dict[str, Any]] = []

    best_val_score = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_meta: dict[str, Any] = {}

    for fold_idx, clinic_splits in enumerate(folds, start=1):
        test_ids = sorted(r for p in clinic_splits.values() for r in p["test"])
        for seed in seeds:
            for strategy in ("centralized", "fedavg"):
                st_rounds = 1 if strategy == "centralized" else rounds
                st_local = epochs if strategy == "centralized" else local_epochs
                run_dir = out / f"fold_{fold_idx}" / f"{strategy}_seed_{seed}"
                expected = {
                    "model": "bilstm",
                    "strategy": strategy,
                    "rounds": st_rounds,
                    "local_epochs": st_local,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "seed": seed,
                    "clinics": clinic_splits,
                }
                finished = load_finished_run(run_dir, expected, fixed_pos_weight, device)
                if finished is not None:
                    print(f"[skip] {run_dir} is already finished", flush=True)
                model, payload = finished or run_federated_training(
                    patients=patients,
                    model_name="bilstm",
                    strategy=strategy,
                    rounds=st_rounds,
                    local_epochs=st_local,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    use_dp=False,
                    seed=seed,
                    device=device,
                    clinics=clinic_splits,
                    subject_map=record_to_subject,
                    fixed_pos_weight=fixed_pos_weight,
                    output_dir=str(run_dir),
                )
                within_filt, within_all = _fold_within_rec_summary(
                    model, patients, test_ids, device=device, batch_size=batch_size
                )
                overall_disagg = payload["disaggregated"]["overall"]
                row = {
                    "fold": fold_idx,
                    "seed": seed,
                    "test_records": test_ids,
                    "val_selection_score": payload["val_selection_score"],
                    "validation_operating_point": payload["validation_operating_point"],
                    "coverage_pct": payload["coverage_pct"],
                    "apnea_minutes_per_hour": overall_disagg["apnea_minutes_per_hour"],
                    "test_quality_filtered": payload["test"],
                    "test_all_minutes": payload["test_all_minutes"],
                    "within_rec_filtered": within_filt,
                    "within_rec_all": within_all,
                }
                strategy_rows[strategy].append(row)

                if payload["val_selection_score"] > best_val_score:
                    best_val_score = float(payload["val_selection_score"])
                    best_state = copy.deepcopy(model.state_dict())
                    op = payload["validation_operating_point"]
                    best_meta = {
                        "model_arch": "bilstm",
                        "strategy": strategy,
                        "fold": fold_idx,
                        "seed": seed,
                        "fixed_pos_weight": fixed_pos_weight,
                        "val_selection_score": best_val_score,
                        "locked_threshold": (
                            float(op["threshold"])
                            if op.get("threshold") is not None
                            else 0.5
                        ),
                        "validation_operating_point": op,
                        "note": "Not for clinical use. Research prototype only.",
                    }

            if noise_multipliers is not None:
                sweep = run_dp_sweep(
                    patients=patients,
                    noise_multipliers=noise_multipliers,
                    model_name="bilstm",
                    rounds=rounds,
                    local_epochs=local_epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    seed=seed,
                    clinics=clinic_splits,
                    subject_map=record_to_subject,
                    fixed_pos_weight=fixed_pos_weight,
                    output_dir=str(out / f"fold_{fold_idx}" / f"dp_sweep_seed_{seed}"),
                    plot_path=str(
                        out / f"fold_{fold_idx}" / f"privacy_vs_utility_s{seed}.png"
                    ),
                )
                dp_sweep_by_fold.append({"fold": fold_idx, "seed": seed, "sweep": sweep})

    if best_state is not None:
        mdir = Path(models_dir)
        mdir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, mdir / "best_model.pt")
        (mdir / "best_model_meta.json").write_text(
            json.dumps(json_safe(best_meta), indent=2)
        )

    summary: dict[str, Any] = {
        "n_folds": n_folds,
        "n_subject_groups": len(subject_clusters),
        "model": "bilstm",
        "seeds": list(seeds),
        "epochs_centralized": epochs,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "fixed_pos_weight": fixed_pos_weight,
        "dp_scope": DP_SCOPE_MESSAGE if noise_multipliers is not None else "none",
        "strategies": {
            name: {
                "summary": _aggregate_strategy_folds(rows),
                "folds": rows,
            }
            for name, rows in strategy_rows.items()
        },
        "dp_sweep_by_fold": dp_sweep_by_fold,
        "best_model_meta": best_meta,
    }
    (out / "summary.json").write_text(json.dumps(json_safe(summary), indent=2))
    print(f"cv_summary_saved={out / 'summary.json'}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--subject-map", default="results/subject_map.json")
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fixed-pos-weight", type=float, default=1.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--noise_multipliers", nargs="+", type=float, default=None)
    parser.add_argument("--output-dir", default="results/cv_6fold")
    parser.add_argument("--models-dir", default="models")
    args = parser.parse_args()

    patients = load_patients(args.data_dir)
    smap = load_subject_map(args.subject_map)
    run_cv(
        patients=patients,
        subject_map_data=smap,
        n_folds=args.folds,
        epochs=args.epochs,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seeds=tuple(args.seeds),
        noise_multipliers=(
            tuple(args.noise_multipliers) if args.noise_multipliers is not None else None
        ),
        fixed_pos_weight=args.fixed_pos_weight,
        output_dir=args.output_dir,
        models_dir=args.models_dir,
    )


if __name__ == "__main__":
    main()
