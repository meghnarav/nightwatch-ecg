"""Run validation-selected centralized comparison, FL study, and DP sweep."""

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .baseline_hrv import run_hrv_group_kfold
    from .evaluate import summarize_across_folds
    from .models import DP_SCOPE_MESSAGE, MODEL_CLASSES
    from .preprocess import WINDOW_SAMPLES, preprocess_signal, split_patient_ids
    from .splits import DEFAULT_FOLDS_PATH, load_folds
    from .train_central import json_safe, load_patients, train_central_model
    from .train_federated import run_dp_sweep, run_federated_training
except ImportError:
    from baseline_hrv import run_hrv_group_kfold
    from evaluate import summarize_across_folds
    from models import DP_SCOPE_MESSAGE, MODEL_CLASSES
    from preprocess import WINDOW_SAMPLES, preprocess_signal, split_patient_ids
    from splits import DEFAULT_FOLDS_PATH, load_folds
    from train_central import json_safe, load_patients, train_central_model
    from train_federated import run_dp_sweep, run_federated_training


def _make_synthetic_cohort(n_records=9, minutes=6, seed=42):
    rng = np.random.default_rng(seed)
    prefixes = ("a", "b", "c")
    patients = {}
    for i in range(n_records):
        rid = f"{prefixes[i % 3]}{i + 1:02d}"
        rate = 0.15 + 0.7 * (i / max(n_records - 1, 1))
        t = np.linspace(0, 60.0 * minutes, minutes * WINDOW_SAMPLES, endpoint=False)
        sig = np.sin(2 * np.pi * 1.1 * t) + 0.08 * rng.normal(size=t.shape)
        labels = (rng.random(minutes) < rate).astype(np.int64)
        labels[0], labels[-1] = 0, 1
        out = preprocess_signal(sig, labels=labels)
        patients[rid] = (out["windows"], out["labels"], out["quality_ok"])
    return patients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument(
        "--noise_multipliers", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0]
    )
    parser.add_argument("--folds-path", default=str(DEFAULT_FOLDS_PATH))
    parser.add_argument("--regime", choices=("balanced", "skewed"), default="balanced")
    parser.add_argument("--secure_mode", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    patients = (
        _make_synthetic_cohort() if args.synthetic else load_patients(args.data_dir)
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    clinic_splits = None
    if not args.synthetic and args.folds_path and Path(args.folds_path).exists():
        clinic_splits, splits, _ = load_folds(args.folds_path, regime=args.regime)
    else:
        splits = split_patient_ids(list(patients), seed=args.seeds[0])

    # 1. HRV baseline across subject-grouped folds.
    hrv = run_hrv_group_kfold(
        patients, n_splits=min(3, len(patients)), seed=args.seeds[0]
    )

    # 2. Centralized comparison: pick the single best model STRICTLY on validation.
    central_comparison = {}
    best_model = "cnn"
    best_val_score = -float("inf")
    for model_name in MODEL_CLASSES:
        _, payload = train_central_model(
            patients=patients,
            splits=splits,
            model_name=model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seeds[0],
            output_dir=str(out / f"central_{model_name}"),
        )
        central_comparison[model_name] = {
            "val_selection_score": payload["val_selection_score"],
            "coverage_pct": payload["test_coverage_pct"],
            "test_quality_filtered": payload["test_disaggregated"]["overall"][
                "quality_filtered"
            ],
            "test_all_minutes": payload["test_disaggregated"]["overall"]["all_minutes"],
        }
        if payload["val_selection_score"] > best_val_score:
            best_val_score = payload["val_selection_score"]
            best_model = model_name

    # 3. Federated & personalization study using the single validation-selected model.
    strategies = ("centralized", "local_only", "fedavg", "fedavg_personalized")
    fl_summary = {}
    for strategy in strategies:
        filtered_runs, all_runs = [], []
        for seed in args.seeds:
            _, payload = run_federated_training(
                patients=patients,
                model_name=best_model,
                strategy=strategy,
                rounds=args.rounds,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                seed=seed,
                clinics=clinic_splits,
            )
            filtered_runs.append(payload["test"])
            all_runs.append(payload["test_all_minutes"])
        fl_summary[strategy] = {
            "quality_filtered": summarize_across_folds(filtered_runs),
            "all_minutes": summarize_across_folds(all_runs),
        }

    # 4. DP sweep on fedavg with persistent per-client accountant.
    plot_path = out / "privacy_vs_utility.png"
    dp_sweep = run_dp_sweep(
        patients=patients,
        noise_multipliers=args.noise_multipliers,
        model_name=best_model,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        secure_mode=args.secure_mode,
        seed=args.seeds[0],
        plot_path=str(plot_path),
    )

    summary = {
        "dp_scope": DP_SCOPE_MESSAGE,
        "secure_mode": args.secure_mode,
        "synthetic": args.synthetic,
        "seeds": args.seeds,
        "selected_model_on_val": best_model,
        "hrv_baseline_group_kfold": hrv,
        "central_comparison": central_comparison,
        "federated_study": fl_summary,
        "dp_sweep": dp_sweep,
        "privacy_vs_utility_plot": str(plot_path),
    }
    (out / "summary.json").write_text(json.dumps(json_safe(summary), indent=2))
    print(f"best_model={best_model} saved_summary={out / 'summary.json'}")


if __name__ == "__main__":
    main()
