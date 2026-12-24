"""Run empirical 'Who pays for privacy?' benchmark across strategies and DP sweep."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

try:
    from .baseline_hrv import run_hrv_group_kfold
    from .models import DP_SCOPE_MESSAGE
    from .preprocess import WINDOW_SAMPLES, segment_record
    from .train_central import json_safe, load_patients
    from .train_federated import STRATEGIES, run_dp_sweep, run_federated_training
except ImportError:
    from baseline_hrv import run_hrv_group_kfold
    from models import DP_SCOPE_MESSAGE
    from preprocess import WINDOW_SAMPLES, segment_record
    from train_central import json_safe, load_patients
    from train_federated import STRATEGIES, run_dp_sweep, run_federated_training


def _make_synthetic_cohort(n_records=8, minutes=8, seed=42):
    rng = np.random.default_rng(seed)
    patients = {}
    for i in range(n_records):
        rate = 0.1 + 0.75 * (i / max(n_records - 1, 1))
        t = np.linspace(0, 60.0 * minutes, minutes * WINDOW_SAMPLES, endpoint=False)
        sig = np.sin(2 * np.pi * 1.1 * t) + 0.08 * rng.normal(size=t.shape)
        labels = (rng.random(minutes) < rate).astype(np.int64)
        labels[0], labels[-1] = 0, 1
        windows, trimmed, q = segment_record(sig, labels)
        patients[f"syn_{i:02d}"] = (windows, trimmed, q)
    return patients


def _mean_std(reports, key):
    vals = [
        float(r[key])
        for r in reports
        if r.get(key) is not None and not math.isnan(float(r[key]))
    ]
    if not vals:
        return {"mean": None, "std": None}
    return {
        "mean": round(float(np.mean(vals)), 4),
        "std": round(float(np.std(vals)), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--model", default="cnn")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument(
        "--noise_multipliers", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0]
    )
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    patients = (
        _make_synthetic_cohort() if args.synthetic else load_patients(args.data_dir)
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    hrv = run_hrv_group_kfold(
        patients, n_splits=min(3, len(patients)), seed=args.seeds[0]
    )

    strategy_summary = {}
    for strategy in STRATEGIES:
        runs = []
        for seed in args.seeds:
            _, payload = run_federated_training(
                patients=patients,
                model_name=args.model,
                strategy=strategy,
                rounds=args.rounds,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                mu=args.mu,
                seed=seed,
            )
            runs.append(payload["test"])
        strategy_summary[strategy] = {
            k: _mean_std(runs, k)
            for k in (
                "accuracy",
                "sensitivity",
                "specificity",
                "f1",
                "roc_auc",
                "pr_auc",
            )
        }

    plot_path = out / "privacy_vs_utility.png"
    dp_sweep = run_dp_sweep(
        patients=patients,
        noise_multipliers=args.noise_multipliers,
        model_name=args.model,
        strategy="fedavg",
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        seed=args.seeds[0],
        plot_path=str(plot_path),
    )

    summary = {
        "dp_scope": DP_SCOPE_MESSAGE,
        "synthetic": args.synthetic,
        "model": args.model,
        "seeds": args.seeds,
        "hrv_baseline_group_kfold": hrv["summary"],
        "strategies": strategy_summary,
        "dp_sweep": dp_sweep,
        "privacy_vs_utility_plot": str(plot_path),
    }
    (out / "summary.json").write_text(json.dumps(json_safe(summary), indent=2))
    print(f"saved_summary={out / 'summary.json'} plot={plot_path}")


if __name__ == "__main__":
    main()
