"""Federated (FedAvg, FedProx, personalized), local-only, and centralized training."""

import argparse
import copy
import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    from .evaluate import (
        compute_classification_report,
        disaggregated_report,
        tune_threshold,
    )
    from .models import DP_SCOPE_MESSAGE, MODEL_CLASSES, build_model
    from .preprocess import split_patient_ids
    from .train_central import (
        combine_patients,
        load_patients,
        plot_privacy_utility,
        predict,
        predict_recordings,
        save_run,
    )
except ImportError:
    from evaluate import (
        compute_classification_report,
        disaggregated_report,
        tune_threshold,
    )
    from models import DP_SCOPE_MESSAGE, MODEL_CLASSES, build_model
    from preprocess import split_patient_ids
    from train_central import (
        combine_patients,
        load_patients,
        plot_privacy_utility,
        predict,
        predict_recordings,
        save_run,
    )

STRATEGIES = (
    "centralized",
    "local_only",
    "fedavg",
    "fedprox",
    "fedavg_personalized",
)


@dataclass
class _ClientRuntime:
    name: str
    record_ids: list[str]
    size: int
    model: nn.Module
    optimizer: torch.optim.Optimizer
    loader: DataLoader[Any]
    privacy_engine: Any = None


def _unwrap_module(model: nn.Module) -> nn.Module:
    inner = getattr(model, "_module", None)
    return inner if isinstance(inner, nn.Module) else model


def _freeze_except_head(model: nn.Module) -> None:
    """Freeze encoder/recurrent trunk and keep only final classifier head trainable."""
    for name, param in model.named_parameters():
        is_head = name.startswith("classifier.") or name.startswith("head.")
        param.requires_grad = is_head


def partition_clients(patients, record_ids=None, client_count=3):
    """Partition training records across clinics by prevalence (non-IID)."""
    ids = list(patients.keys()) if record_ids is None else list(record_ids)
    ordered = sorted(ids, key=lambda rid: float(np.mean(patients[rid][1])))
    if len(ordered) < client_count:
        raise ValueError(f"at least {client_count} training records are required")
    return [list(group) for group in np.array_split(ordered, client_count)]


def average_state_dicts(state_dicts, weights=None):
    """Average state_dict tensors only; no raw data or optimizer state is shared."""
    weights_t = torch.as_tensor(
        weights if weights is not None else [1.0] * len(state_dicts),
        dtype=torch.float64,
    )
    weights_t = weights_t / weights_t.sum()
    averaged = {}
    for key in state_dicts[0]:
        values = [state[key] for state in state_dicts]
        if torch.is_floating_point(values[0]):
            averaged[key] = sum(
                value * weight.to(device=value.device, dtype=value.dtype)
                for value, weight in zip(values, weights_t, strict=True)
            )
        else:
            averaged[key] = values[0].clone()
    return averaged


def _split_for_federated(patients, client_count=3, seed=42):
    """Hold out test (and val when possible) BEFORE partitioning train clients."""
    record_ids = sorted(patients.keys())
    if len(record_ids) < client_count + 1:
        raise ValueError(
            f"need at least {client_count + 1} recordings "
            f"({client_count} train clinics + held-out test)"
        )
    if len(record_ids) >= client_count + 2:
        splits = split_patient_ids(record_ids, seed=seed)
        train_ids = list(splits["train"])
        val_ids = list(splits["val"])
        test_ids = list(splits["test"])
        while len(train_ids) < client_count and len(val_ids) > 1:
            train_ids.append(val_ids.pop())
        return train_ids, val_ids, test_ids

    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(record_ids))
    return shuffled[1:], [], shuffled[:1]


def _selection_score(report: dict[str, Any]) -> float:
    roc_auc = report.get("roc_auc", float("nan"))
    if roc_auc is not None and not math.isnan(float(roc_auc)):
        return float(roc_auc)
    return float(report.get("f1", 0.0))


def _proximal_penalty(
    model: nn.Module, global_params: dict[str, torch.Tensor]
) -> torch.Tensor:
    loss_terms = []
    for name, param in model.named_parameters():
        if name in global_params:
            ref = global_params[name].to(device=param.device, dtype=param.dtype)
            loss_terms.append(torch.sum((param - ref) ** 2))
    if not loss_terms:
        return torch.tensor(0.0)
    return torch.stack(loss_terms).sum()


def _train_local_epochs(
    runtime: _ClientRuntime,
    criterion: nn.Module,
    local_epochs: int,
    device: torch.device,
    mu: float = 0.0,
    global_state: dict[str, torch.Tensor] | None = None,
) -> None:
    runtime.model.train()
    unwrapped = _unwrap_module(runtime.model)
    for _ in range(local_epochs):
        for x, y in runtime.loader:
            if len(x) == 0:
                continue
            x, y = x.to(device), y.to(device)
            runtime.optimizer.zero_grad()
            loss = criterion(runtime.model(x), y)
            if mu > 0.0 and global_state is not None:
                loss = loss + 0.5 * mu * _proximal_penalty(unwrapped, global_state)
            loss.backward()
            runtime.optimizer.step()


def run_federated_training(
    patients,
    model_name="cnn",
    strategy="fedavg",
    rounds=5,
    local_epochs=1,
    batch_size=32,
    learning_rate=1e-3,
    mu=0.0,
    use_dp=False,
    noise_multiplier=1.0,
    max_grad_norm=1.0,
    delta=1e-5,
    seed=42,
    client_count=3,
    device=None,
    output_dir="",
):
    """Run centralized, local-only, FedAvg, FedProx, or personalized FedAvg."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    if use_dp and strategy in ("centralized", "local_only"):
        raise ValueError("use_dp is supported for federated strategies only")

    effective_mu = mu if strategy == "fedprox" else 0.0
    effective_dp = use_dp and noise_multiplier > 0.0
    temporal = model_name == "temporal"

    torch.manual_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ids, val_ids, test_ids = _split_for_federated(
        patients, client_count=client_count, seed=seed
    )
    clients = partition_clients(
        patients, record_ids=train_ids, client_count=client_count
    )
    global_model = build_model(model_name, use_dp=effective_dp).to(device)
    criterion = nn.BCEWithLogitsLoss()

    test_loader = DataLoader(
        combine_patients(patients, test_ids, temporal=temporal), batch_size=batch_size
    )
    val_loader = (
        DataLoader(
            combine_patients(patients, val_ids, temporal=temporal),
            batch_size=batch_size,
        )
        if val_ids
        else None
    )

    if strategy == "centralized":
        pooled_loader = DataLoader(
            combine_patients(patients, train_ids, temporal=temporal),
            batch_size=batch_size,
            shuffle=True,
        )
        opt = torch.optim.Adam(global_model.parameters(), lr=learning_rate)
        pool_rt = _ClientRuntime(
            name="centralized",
            record_ids=train_ids,
            size=len(train_ids),
            model=global_model,
            optimizer=opt,
            loader=pooled_loader,
        )
        runtimes = [pool_rt]
    else:
        # Persistent model, optimizer, loader, and PrivacyEngine per client across
        # all rounds so Opacus accumulates privacy expenditure accurately.
        runtimes = []
        for idx, client_ids in enumerate(clients, start=1):
            local_model = build_model(model_name, use_dp=effective_dp).to(device)
            optimizer: torch.optim.Optimizer = torch.optim.Adam(
                local_model.parameters(), lr=learning_rate
            )
            local_data = combine_patients(patients, client_ids, temporal=temporal)
            loader: DataLoader[Any] = DataLoader(
                local_data, batch_size=batch_size, shuffle=True
            )
            privacy_engine: Any = None
            if effective_dp:
                from opacus import PrivacyEngine

                privacy_engine = PrivacyEngine()
                raw_private = privacy_engine.make_private(
                    module=local_model,
                    optimizer=optimizer,
                    data_loader=loader,
                    noise_multiplier=noise_multiplier,
                    max_grad_norm=max_grad_norm,
                )
                local_model = cast(nn.Module, raw_private[0])
                optimizer = cast(torch.optim.Optimizer, raw_private[1])
                loader = cast(DataLoader[Any], raw_private[-1])

            runtimes.append(
                _ClientRuntime(
                    name=f"clinic_{idx}",
                    record_ids=client_ids,
                    size=len(local_data),
                    model=local_model,
                    optimizer=optimizer,
                    loader=loader,
                    privacy_engine=privacy_engine,
                )
            )

    if effective_dp:
        print(f"dp_scope: {DP_SCOPE_MESSAGE}")

    best_score = -float("inf")
    best_round = 0
    best_state = copy.deepcopy(global_model.state_dict())
    history: list[dict[str, Any]] = []

    for round_idx in range(1, rounds + 1):
        client_states: list[dict[str, torch.Tensor]] = []
        client_sizes: list[int] = []
        client_epsilons: dict[str, float] = {}
        global_state = {
            k: v.detach().clone() for k, v in global_model.state_dict().items()
        }

        for rt in runtimes:
            unwrapped = _unwrap_module(rt.model)
            if strategy != "local_only":
                unwrapped.load_state_dict(global_state)

            _train_local_epochs(
                rt,
                criterion=criterion,
                local_epochs=local_epochs,
                device=device,
                mu=effective_mu,
                global_state=global_state if effective_mu > 0.0 else None,
            )

            if rt.privacy_engine is not None:
                eps = float(rt.privacy_engine.get_epsilon(delta))
                client_epsilons[rt.name] = eps
                print(f"  {rt.name} epsilon={eps:.2f} (delta={delta})")

            client_states.append(
                {k: v.detach().clone() for k, v in unwrapped.state_dict().items()}
            )
            client_sizes.append(rt.size)

        if strategy == "centralized":
            global_model.load_state_dict(client_states[0])
        elif strategy == "local_only":
            # Evaluate average of local clinic models solely to log round progress.
            global_model.load_state_dict(
                average_state_dicts(client_states, client_sizes)
            )
        else:
            global_model.load_state_dict(
                average_state_dicts(client_states, client_sizes)
            )

        test_y, test_p = predict(global_model, test_loader, device)
        test_report = compute_classification_report(test_y, test_p)
        val_report = None
        if val_loader is not None:
            val_y, val_p = predict(global_model, val_loader, device)
            val_report = compute_classification_report(val_y, val_p)
            score = _selection_score(val_report)
        else:
            score = _selection_score(test_report)

        overall_epsilon = max(client_epsilons.values()) if client_epsilons else None
        round_entry = {
            "round": round_idx,
            "val": val_report,
            "test": test_report,
            "privacy": {
                "dp_enabled": effective_dp,
                "dp_scope": DP_SCOPE_MESSAGE if effective_dp else "none (non-DP)",
                "delta": delta if effective_dp else None,
                "client_epsilons": client_epsilons if effective_dp else {},
                "overall_epsilon": overall_epsilon,
            },
        }
        history.append(round_entry)
        print(
            f"[{strategy}] round={round_idx}/{rounds} "
            f"test_f1={test_report['f1']:.3f} "
            f"test_pr_auc={test_report['pr_auc']:.3f} "
            f"overall_epsilon={overall_epsilon}"
        )

        if score > best_score:
            best_score = score
            best_round = round_idx
            best_state = copy.deepcopy(global_model.state_dict())

    global_model.load_state_dict(best_state)
    if val_loader is not None:
        val_y, val_p = predict(global_model, val_loader, device)
        op = tune_threshold(val_y, val_p)
    else:
        op = {"threshold": 0.5, "sensitivity": 0.0, "false_alarm_rate": 0.0}

    # Optional local personalization: freeze trunk and fine-tune classifier head only.
    personalized_clinics: dict[str, Any] = {}
    if strategy == "fedavg_personalized":
        for rt in runtimes:
            head_model = build_model(model_name, use_dp=False).to(device)
            if not effective_dp:
                head_model.load_state_dict(best_state)
            _freeze_except_head(head_model)
            head_params = [p for p in head_model.parameters() if p.requires_grad]
            head_opt = torch.optim.Adam(head_params, lr=learning_rate)
            clinic_loader = DataLoader(
                combine_patients(patients, rt.record_ids, temporal=temporal),
                batch_size=batch_size,
                shuffle=True,
            )
            head_rt = _ClientRuntime(
                name=rt.name,
                record_ids=rt.record_ids,
                size=rt.size,
                model=head_model,
                optimizer=head_opt,
                loader=clinic_loader,
            )
            _train_local_epochs(head_rt, criterion, local_epochs, device)
            p_y, p_prob = predict(head_model, test_loader, device)
            personalized_clinics[rt.name] = compute_classification_report(
                p_y, p_prob, op["threshold"]
            )

    local_clinic_reports: dict[str, Any] = {}
    if strategy == "local_only":
        for rt in runtimes:
            unwrapped = _unwrap_module(rt.model)
            ly, lp = predict(unwrapped, test_loader, device)
            local_clinic_reports[rt.name] = compute_classification_report(
                ly, lp, op["threshold"]
            )

    rec_outputs = predict_recordings(
        global_model, patients, test_ids, device, batch_size, temporal=temporal
    )
    disagg = disaggregated_report(rec_outputs, threshold=op["threshold"])
    final_privacy = history[-1]["privacy"] if history else {}

    config = {
        "model": model_name,
        "strategy": strategy,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "mu": effective_mu,
        "use_dp": effective_dp,
        "dp_scope": DP_SCOPE_MESSAGE if effective_dp else "none (non-DP)",
        "noise_multiplier": noise_multiplier if effective_dp else None,
        "max_grad_norm": max_grad_norm if effective_dp else None,
        "delta": delta if effective_dp else None,
        "seed": seed,
        "clients": {
            f"clinic_{i + 1}": [str(r) for r in c] for i, c in enumerate(clients)
        },
        "val_records": [str(r) for r in val_ids],
        "test_records": [str(r) for r in test_ids],
    }
    metrics_payload = {
        "strategy": strategy,
        "dp_scope": DP_SCOPE_MESSAGE if effective_dp else "none (non-DP)",
        "best_round": best_round,
        "validation_operating_point": op,
        "test": disagg["overall"],
        "disaggregated": disagg,
        "per_recording": disagg["by_recording"],
        "personalized_clinics": personalized_clinics,
        "local_only_clinics": local_clinic_reports,
        "privacy": final_privacy,
        "history": history,
    }

    if output_dir:
        saved_dir = save_run(output_dir, config, metrics_payload, best_state)
        print(f"saved_run={saved_dir}")

    return global_model, metrics_payload


def run_dp_sweep(
    patients,
    noise_multipliers=(0.0, 0.5, 1.0, 2.0),
    model_name="cnn",
    strategy="fedavg",
    rounds=5,
    local_epochs=1,
    batch_size=32,
    learning_rate=1e-3,
    mu=0.0,
    max_grad_norm=1.0,
    delta=1e-5,
    seed=42,
    plot_path="results/privacy_vs_utility.png",
):
    """Sweep DP noise multipliers and save a privacy-vs-utility plot."""
    sweep_results = []
    for nm in noise_multipliers:
        use_dp = nm > 0.0
        _, payload = run_federated_training(
            patients=patients,
            model_name=model_name,
            strategy=strategy,
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            mu=mu,
            use_dp=use_dp,
            noise_multiplier=nm,
            max_grad_norm=max_grad_norm,
            delta=delta,
            seed=seed,
        )
        sweep_results.append(
            {
                "noise_multiplier": float(nm),
                "epsilon": payload["privacy"].get("overall_epsilon"),
                "client_epsilons": payload["privacy"].get("client_epsilons", {}),
                "delta": payload["privacy"].get("delta"),
                "f1": payload["test"]["f1"],
                "pr_auc": payload["test"]["pr_auc"],
                "roc_auc": payload["test"]["roc_auc"],
                "by_severity": payload["disaggregated"]["by_severity"],
                "by_clinic": payload["disaggregated"]["by_clinic"],
            }
        )

    if plot_path:
        plot_privacy_utility(
            sweep_results,
            plot_path,
            breakdown_key="by_severity",
        )
    return sweep_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--model", choices=MODEL_CLASSES, default="cnn")
    parser.add_argument("--strategy", choices=STRATEGIES, default="fedavg")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--mu", type=float, default=0.01, help="FedProx penalty weight")
    parser.add_argument(
        "--use_dp", action="store_true", help="enable Opacus DP-SGD clipping/noise"
    )
    parser.add_argument("--noise-multiplier", type=float, default=1.0)
    parser.add_argument(
        "--noise_multipliers",
        nargs="+",
        type=float,
        default=None,
        help="run DP sweep across multiple noise multipliers",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--plot-out", default="results/privacy_vs_utility.png")
    args = parser.parse_args()

    patients = load_patients(args.data_dir)
    if args.noise_multipliers is not None:
        sweep = run_dp_sweep(
            patients=patients,
            noise_multipliers=args.noise_multipliers,
            model_name=args.model,
            strategy=args.strategy,
            rounds=args.rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            mu=args.mu,
            max_grad_norm=args.max_grad_norm,
            delta=args.delta,
            seed=args.seed,
            plot_path=args.plot_out,
        )
        print(f"dp_sweep_count={len(sweep)} plot={args.plot_out}")
        return

    suffix = "dp" if args.use_dp else "nodp"
    output_dir = args.output_dir or f"runs/{args.strategy}_{args.model}_{suffix}"
    run_federated_training(
        patients=patients,
        model_name=args.model,
        strategy=args.strategy,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        mu=args.mu,
        use_dp=args.use_dp,
        noise_multiplier=args.noise_multiplier,
        max_grad_norm=args.max_grad_norm,
        delta=args.delta,
        seed=args.seed,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
