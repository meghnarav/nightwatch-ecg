"""Federated, local-only, and personalized training with validation-only selection."""

import argparse
import copy
import time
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
        per_recording_apnea_rate_report,
        record_prevalence_oracle_baseline,
        tune_threshold,
        within_record_topk_report,
        within_recording_selection_score,
    )
    from .models import DP_SCOPE_MESSAGE, MODEL_CLASSES, build_model
    from .preprocess import split_clinics
    from .splits import load_folds
    from .train_central import (
        combine_patients,
        compute_pos_weight,
        load_patients,
        plot_privacy_utility,
        predict,
        predict_recordings,
        save_run,
        select_device,
    )
except ImportError:
    from evaluate import (
        compute_classification_report,
        disaggregated_report,
        per_recording_apnea_rate_report,
        record_prevalence_oracle_baseline,
        tune_threshold,
        within_record_topk_report,
        within_recording_selection_score,
    )
    from models import DP_SCOPE_MESSAGE, MODEL_CLASSES, build_model
    from preprocess import split_clinics
    from splits import load_folds
    from train_central import (
        combine_patients,
        compute_pos_weight,
        load_patients,
        plot_privacy_utility,
        predict,
        predict_recordings,
        save_run,
        select_device,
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
    train_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]
    size: int
    model: nn.Module
    optimizer: torch.optim.Optimizer
    loader: DataLoader[Any]
    criterion: nn.Module
    pos_weight: float
    privacy_engine: Any = None


def _unwrap_module(model: nn.Module) -> nn.Module:
    inner = getattr(model, "_module", None)
    return inner if isinstance(inner, nn.Module) else model


def _freeze_except_head(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("classifier.") or name.startswith("head.")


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
) -> tuple[int, int]:
    """Train local epochs and return (executed_steps, skipped_empty_batches)."""
    runtime.model.train()
    unwrapped = _unwrap_module(runtime.model)
    executed_steps = 0
    skipped_empty = 0
    for _ in range(local_epochs):
        for x, y in runtime.loader:
            if len(x) == 0:
                skipped_empty += 1
                continue
            x, y = x.to(device), y.to(device)
            runtime.optimizer.zero_grad()
            loss = criterion(runtime.model(x), y)
            if mu > 0.0 and global_state is not None:
                loss = loss + 0.5 * mu * _proximal_penalty(unwrapped, global_state)
            loss.backward()
            runtime.optimizer.step()
            executed_steps += 1
    return executed_steps, skipped_empty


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
    secure_mode=False,
    seed=42,
    client_count=3,
    device=None,
    output_dir="",
    clinics=None,
    subject_map=None,
    fixed_pos_weight: float | None = None,
):
    """Compare centralized, local_only, fedavg, fedprox, and fedavg_personalized.

    Checkpoints and decision thresholds are selected STRICTLY on validation data
    (never on test data). Each clinic owns disjoint train/val/test subjects.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    if use_dp and strategy in ("centralized", "local_only"):
        raise ValueError("use_dp is supported for federated strategies only")

    effective_mu = mu if strategy == "fedprox" else 0.0
    effective_dp = use_dp and noise_multiplier > 0.0
    temporal = model_name == "temporal_context"

    torch.manual_seed(seed)
    if device is None:
        device = select_device(use_dp=effective_dp)

    clinic_splits = (
        clinics
        if clinics is not None
        else split_clinics(
            list(patients.keys()),
            clinic_count=client_count,
            seed=seed,
            subject_map=subject_map,
        )
    )
    active_subject_map = subject_map
    if active_subject_map is None:
        raise ValueError(
            "subject_map is required; load it from results/subject_map.json "
            "or results/folds.json."
        )
    clinic_map = {
        rid: name
        for name, parts in clinic_splits.items()
        for recs in parts.values()
        for rid in recs
    }
    train_ids = [r for p in clinic_splits.values() for r in p["train"]]
    val_ids = [r for p in clinic_splits.values() for r in p["val"]]
    test_ids = [r for p in clinic_splits.values() for r in p["test"]]

    global_model = build_model(model_name, use_dp=effective_dp).to(device)
    val_loader = DataLoader(
        combine_patients(patients, val_ids, temporal=temporal), batch_size=batch_size
    )

    if strategy == "centralized":
        pooled_data = combine_patients(patients, train_ids, temporal=temporal)
        pw = (
            torch.tensor(float(fixed_pos_weight), dtype=torch.float32, device=device)
            if fixed_pos_weight is not None
            else compute_pos_weight(pooled_data, device)
        )
        pooled_loader = DataLoader(pooled_data, batch_size=batch_size, shuffle=True)
        opt = torch.optim.Adam(global_model.parameters(), lr=learning_rate)
        runtimes = [
            _ClientRuntime(
                name="centralized",
                train_ids=train_ids,
                val_ids=val_ids,
                test_ids=test_ids,
                size=len(pooled_data),
                model=global_model,
                optimizer=opt,
                loader=pooled_loader,
                criterion=nn.BCEWithLogitsLoss(pos_weight=pw),
                pos_weight=float(pw.item()),
            )
        ]
    else:
        # One persistent PrivacyEngine/accountant per clinic across ALL rounds.
        # Compute pos_weight per client (never pooled across clinics); fix to 1.0
        # under DP (or --fixed-pos-weight for matched non-DP vs DP comparisons).
        runtimes = []
        if fixed_pos_weight is not None:
            print(
                f"pos_weight: fixed to {float(fixed_pos_weight)} (explicit override)",
                flush=True,
            )
        elif effective_dp:
            print(
                "pos_weight: fixed to 1.0 under DP (avoids leaking client label counts "
                "outside DP accounting)",
                flush=True,
            )
        for name, parts in sorted(clinic_splits.items()):
            local_model = build_model(model_name, use_dp=effective_dp).to(device)
            optimizer: torch.optim.Optimizer = torch.optim.Adam(
                local_model.parameters(), lr=learning_rate
            )
            local_data = combine_patients(patients, parts["train"], temporal=temporal)
            if fixed_pos_weight is not None:
                client_pw = torch.tensor(
                    float(fixed_pos_weight), dtype=torch.float32, device=device
                )
            elif effective_dp:
                client_pw = torch.tensor(1.0, dtype=torch.float32, device=device)
            else:
                client_pw = compute_pos_weight(local_data, device)
            loader: DataLoader[Any] = DataLoader(
                local_data, batch_size=batch_size, shuffle=True
            )
            privacy_engine: Any = None
            if effective_dp:
                from opacus import PrivacyEngine

                privacy_engine = PrivacyEngine(secure_mode=secure_mode)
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
                    name=name,
                    train_ids=parts["train"],
                    val_ids=parts["val"],
                    test_ids=parts["test"],
                    size=len(local_data),
                    model=local_model,
                    optimizer=optimizer,
                    loader=loader,
                    criterion=nn.BCEWithLogitsLoss(pos_weight=client_pw),
                    pos_weight=float(client_pw.item()),
                    privacy_engine=privacy_engine,
                )
            )

    if effective_dp:
        print(
            f"dp_scope: {DP_SCOPE_MESSAGE} | secure_mode={secure_mode} | "
            f"noise_multiplier={noise_multiplier}"
        )

    best_val_score = -float("inf")
    best_round = 0
    best_state = copy.deepcopy(global_model.state_dict())
    history: list[dict[str, Any]] = []

    cumulative_steps: dict[str, int] = {rt.name: 0 for rt in runtimes}
    for round_idx in range(1, rounds + 1):
        round_start = time.perf_counter()
        client_states: list[dict[str, torch.Tensor]] = []
        client_sizes: list[int] = []
        client_epsilons: dict[str, float] = {}
        client_accounting: dict[str, dict[str, Any]] = {}
        global_state = {
            k: v.detach().clone() for k, v in global_model.state_dict().items()
        }

        for rt in runtimes:
            unwrapped = _unwrap_module(rt.model)
            if strategy != "local_only":
                unwrapped.load_state_dict(global_state)

            exec_steps, skipped = _train_local_epochs(
                rt,
                criterion=rt.criterion,
                local_epochs=local_epochs,
                device=device,
                mu=effective_mu,
                global_state=global_state if effective_mu > 0.0 else None,
            )
            cumulative_steps[rt.name] += exec_steps

            if rt.privacy_engine is not None:
                eps = float(rt.privacy_engine.get_epsilon(delta))
                client_epsilons[rt.name] = eps
                acct_hist = rt.privacy_engine.accountant.history
                total_steps = sum(int(s) for _, _, s in acct_hist)
                last_sr = float(acct_hist[-1][1]) if acct_hist else 0.0
                client_accounting[rt.name] = {
                    "steps": total_steps,
                    "executed_steps": cumulative_steps[rt.name],
                    "skipped_empty_batches": skipped,
                    "sample_rate": last_sr,
                }
                print(
                    f"  {rt.name} epsilon={eps:.2f} (delta={delta}, "
                    f"steps={total_steps}, sample_rate={last_sr:.4f}, "
                    f"secure_mode={secure_mode})"
                )

            client_states.append(
                {k: v.detach().clone() for k, v in unwrapped.state_dict().items()}
            )
            client_sizes.append(rt.size)

        if strategy == "centralized":
            global_model.load_state_dict(client_states[0])
        else:
            global_model.load_state_dict(
                average_state_dicts(client_states, client_sizes)
            )

        # Select checkpoint strictly on mean WITHIN-RECORDING ROC-AUC on val
        # (recordings with >=30 apnea min; pooled ROC-AUC kept strictly for reporting).
        val_y, val_p = predict(global_model, val_loader, device)
        val_report = compute_classification_report(val_y, val_p)
        val_recs_round = predict_recordings(
            global_model, patients, val_ids, device, batch_size, temporal=temporal
        )
        val_score, val_within_sel = within_recording_selection_score(
            val_recs_round, min_apnea_minutes=30, quality_filtered=True
        )
        overall_epsilon = max(client_epsilons.values()) if client_epsilons else None

        history.append(
            {
                "round": round_idx,
                "val": val_report,
                "val_within_recording": val_within_sel,
                "val_selection_score": val_score,
                "privacy": {
                    "dp_enabled": effective_dp,
                    "dp_scope": DP_SCOPE_MESSAGE if effective_dp else "none (non-DP)",
                    "secure_mode": secure_mode if effective_dp else False,
                    "delta": delta if effective_dp else None,
                    "client_epsilons": client_epsilons if effective_dp else {},
                    "client_accounting": client_accounting if effective_dp else {},
                    "overall_epsilon": overall_epsilon,
                },
            }
        )
        elapsed = time.perf_counter() - round_start
        val_f1 = val_report["f1"]
        val_f1_str = f"{val_f1:.3f}" if val_f1 is not None else "N/A"
        eps_str = f"{overall_epsilon:.2f}" if overall_epsilon is not None else "none"
        print(
            f"Epoch {round_idx}/{rounds} | strategy={strategy} | "
            f"val_f1={val_f1_str} | val_score={val_score:.3f} | "
            f"epsilon={eps_str} | elapsed={elapsed:.1f}s",
            flush=True,
        )

        if val_score > best_val_score:
            best_val_score = val_score
            best_round = round_idx
            best_state = copy.deepcopy(global_model.state_dict())

    global_model.load_state_dict(best_state)

    # Select, threshold, and evaluate the EXACT same model(s) that are tested.
    val_rec_outputs: dict[str, Any] = {}
    saved_state: Any = best_state
    reported_best_round = best_round
    if strategy == "fedavg_personalized":
        privacy_status = (
            "non-private (post-DP local fine-tuning)"
            if effective_dp
            else "non-private (local fine-tuning)"
        )
        print(f"privacy_status: {privacy_status}", flush=True)
        rec_outputs = {}
        pers_states: dict[str, dict[str, torch.Tensor]] = {}
        for rt in runtimes:
            head_model = build_model(model_name, use_dp=effective_dp).to(device)
            head_model.load_state_dict(best_state)
            _freeze_except_head(head_model)
            head_opt = torch.optim.Adam(
                [p for p in head_model.parameters() if p.requires_grad],
                lr=learning_rate,
            )
            clinic_loader = DataLoader(
                combine_patients(patients, rt.train_ids, temporal=temporal),
                batch_size=batch_size,
                shuffle=True,
            )
            head_rt = _ClientRuntime(
                name=rt.name,
                train_ids=rt.train_ids,
                val_ids=rt.val_ids,
                test_ids=rt.test_ids,
                size=rt.size,
                model=head_model,
                optimizer=head_opt,
                loader=clinic_loader,
                criterion=rt.criterion,
                pos_weight=rt.pos_weight,
            )
            _train_local_epochs(head_rt, rt.criterion, local_epochs, device)
            pers_states[rt.name] = copy.deepcopy(head_model.state_dict())
            val_rec_outputs.update(
                predict_recordings(
                    head_model,
                    patients,
                    rt.val_ids,
                    device,
                    batch_size,
                    temporal=temporal,
                )
            )
            rec_outputs.update(
                predict_recordings(
                    head_model,
                    patients,
                    rt.test_ids,
                    device,
                    batch_size,
                    temporal=temporal,
                )
            )
        all_val_y = [
            int(v)
            for lbls, _, q in val_rec_outputs.values()
            for v in np.asarray(lbls)[np.asarray(q, dtype=bool)]
        ]
        all_val_p = [
            float(v)
            for _, prbs, q in val_rec_outputs.values()
            for v in np.asarray(prbs)[np.asarray(q, dtype=bool)]
        ]
        op = tune_threshold(all_val_y, all_val_p)
        saved_state = pers_states
    elif strategy == "local_only":
        privacy_status = "non-private"
        # Save and report the EXACT final local clinic models (never averaged state).
        reported_best_round = rounds
        rec_outputs = {}
        local_states: dict[str, dict[str, torch.Tensor]] = {}
        for rt in runtimes:
            local_eval_model = _unwrap_module(rt.model)
            local_states[rt.name] = copy.deepcopy(local_eval_model.state_dict())
            val_rec_outputs.update(
                predict_recordings(
                    local_eval_model,
                    patients,
                    rt.val_ids,
                    device,
                    batch_size,
                    temporal=temporal,
                )
            )
            rec_outputs.update(
                predict_recordings(
                    local_eval_model,
                    patients,
                    rt.test_ids,
                    device,
                    batch_size,
                    temporal=temporal,
                )
            )
        all_val_y = [
            int(v)
            for lbls, _, q in val_rec_outputs.values()
            for v in np.asarray(lbls)[np.asarray(q, dtype=bool)]
        ]
        all_val_p = [
            float(v)
            for _, prbs, q in val_rec_outputs.values()
            for v in np.asarray(prbs)[np.asarray(q, dtype=bool)]
        ]
        op = tune_threshold(all_val_y, all_val_p)
        saved_state = local_states
    else:
        privacy_status = "window-level DP-SGD" if effective_dp else "non-private"
        val_y, val_p = predict(global_model, val_loader, device)
        op = tune_threshold(val_y, val_p)
        rec_outputs = predict_recordings(
            global_model, patients, test_ids, device, batch_size, temporal=temporal
        )

    if val_rec_outputs:
        # These strategies test per-clinic models, so score those rather than the average.
        best_val_score, _ = within_recording_selection_score(
            val_rec_outputs, min_apnea_minutes=30, quality_filtered=True
        )

    thr = op["threshold"] if op["threshold"] is not None else 0.5
    disagg = disaggregated_report(
        rec_outputs,
        clinic_map=clinic_map,
        subject_map=active_subject_map,
        threshold=thr,
    )
    final_privacy = {
        **(history[-1]["privacy"] if history else {}),
        "privacy_status": privacy_status,
    }

    config = {
        "model": model_name,
        "strategy": strategy,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "pos_weight_per_client": {rt.name: rt.pos_weight for rt in runtimes},
        "mu": effective_mu,
        "use_dp": effective_dp,
        "secure_mode": secure_mode if effective_dp else False,
        "dp_scope": DP_SCOPE_MESSAGE if effective_dp else "none (non-DP)",
        "privacy_status": privacy_status,
        "noise_multiplier": noise_multiplier if effective_dp else None,
        "max_grad_norm": max_grad_norm if effective_dp else None,
        "delta": delta if effective_dp else None,
        "seed": seed,
        "clinics": clinic_splits,
    }
    metrics_payload = {
        "seed": seed,
        "strategy": strategy,
        "dp_scope": DP_SCOPE_MESSAGE if effective_dp else "none (non-DP)",
        "privacy_status": privacy_status,
        "secure_mode": secure_mode if effective_dp else False,
        "best_round": reported_best_round,
        "selection_metric": "mean_within_recording_roc_auc_min30_apnea",
        "val_selection_score": best_val_score,
        "validation_operating_point": op,
        "coverage_pct": disagg["overall"]["coverage_pct"],
        "test": disagg["overall"]["quality_filtered"],
        "test_all_minutes": disagg["overall"]["all_minutes"],
        "test_per_recording_rates": per_recording_apnea_rate_report(
            rec_outputs, threshold=thr
        ),
        "test_record_prevalence_oracle": record_prevalence_oracle_baseline(
            rec_outputs, quality_filtered=True
        ),
        "test_within_record_topk": within_record_topk_report(
            rec_outputs, top_k_pct=20.0, quality_filtered=True
        ),
        "disaggregated": disagg,
        "privacy": final_privacy,
        "history": history,
    }
    if output_dir:
        save_run(output_dir, config, metrics_payload, saved_state)
        print(f"saved_run={output_dir}")

    return global_model, metrics_payload


def run_dp_sweep(
    patients,
    noise_multipliers=(0.0, 0.5, 1.0, 2.0),
    model_name="cnn",
    rounds=5,
    local_epochs=1,
    batch_size=32,
    learning_rate=1e-3,
    max_grad_norm=1.0,
    delta=1e-5,
    secure_mode=False,
    seed=42,
    clinics=None,
    subject_map=None,
    fixed_pos_weight: float | None = 1.0,
    output_dir="",
    plot_path="results/privacy_vs_utility.png",
):
    """Run DP sweep on fedavg with identical clinics, test records, and pos_weight."""
    sweep_results = []
    for nm in noise_multipliers:
        use_dp = nm > 0.0
        run_dir = f"{output_dir}/dp_nm_{nm}" if output_dir else ""
        _, payload = run_federated_training(
            patients=patients,
            model_name=model_name,
            strategy="fedavg",
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            use_dp=use_dp,
            noise_multiplier=nm,
            max_grad_norm=max_grad_norm,
            delta=delta,
            secure_mode=secure_mode,
            seed=seed,
            clinics=clinics,
            subject_map=subject_map,
            fixed_pos_weight=fixed_pos_weight,
            output_dir=run_dir,
        )
        sweep_results.append(
            {
                "noise_multiplier": float(nm),
                "dp_scope": payload["dp_scope"],
                "secure_mode": payload["secure_mode"],
                "epsilon": payload["privacy"].get("overall_epsilon"),
                "client_epsilons": payload["privacy"].get("client_epsilons", {}),
                "client_accounting": payload["privacy"].get("client_accounting", {}),
                "delta": payload["privacy"].get("delta"),
                "val_selection_score": payload["val_selection_score"],
                "f1": payload["test"]["f1"],
                "pr_auc": payload["test"]["pr_auc"],
                "roc_auc": payload["test"]["roc_auc"],
                "coverage_pct": payload["coverage_pct"],
                "by_record_group": payload["disaggregated"]["by_record_group"],
                "by_clinic": payload["disaggregated"]["by_clinic"],
            }
        )

    if plot_path:
        plot_privacy_utility(sweep_results, plot_path, breakdown_key="by_record_group")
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
    parser.add_argument("--use_dp", action="store_true")
    parser.add_argument("--secure_mode", action="store_true")
    parser.add_argument("--noise-multiplier", type=float, default=1.0)
    parser.add_argument("--noise_multipliers", nargs="+", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--folds-path", required=True)
    parser.add_argument("--regime", choices=("balanced", "skewed"), default="balanced")
    parser.add_argument(
        "--fixed-pos-weight",
        type=float,
        default=None,
        help="Fix pos_weight across clients (e.g. 1.0 to match DP vs non-DP fedavg)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--plot-out", default="results/privacy_vs_utility.png")
    args = parser.parse_args()

    patients = load_patients(args.data_dir)
    clinic_splits, _, subject_map = load_folds(args.folds_path, regime=args.regime)
    if args.noise_multipliers is not None:
        sweep_pw = 1.0 if args.fixed_pos_weight is None else args.fixed_pos_weight
        sweep = run_dp_sweep(
            patients=patients,
            noise_multipliers=args.noise_multipliers,
            model_name=args.model,
            rounds=args.rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            max_grad_norm=args.max_grad_norm,
            delta=args.delta,
            secure_mode=args.secure_mode,
            seed=args.seed,
            clinics=clinic_splits,
            subject_map=subject_map,
            fixed_pos_weight=sweep_pw,
            output_dir=args.output_dir or "runs/dp_sweep",
            plot_path=args.plot_out,
        )
        print(f"dp_sweep_count={len(sweep)} plot={args.plot_out}")
        return

    suffix = "dp" if args.use_dp else "nodp"
    out_dir = args.output_dir or f"runs/{args.strategy}_{args.model}_{suffix}"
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
        secure_mode=args.secure_mode,
        seed=args.seed,
        output_dir=out_dir,
        clinics=clinic_splits,
        subject_map=subject_map,
        fixed_pos_weight=args.fixed_pos_weight,
    )


if __name__ == "__main__":
    main()
