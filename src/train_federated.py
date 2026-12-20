"""Simulate three-clinic patient-partitioned FedAvg training."""

import argparse

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_central import MODEL_CLASSES, load_patients


def partition_clients(patients, client_count=3):
    """Keep each patient's windows together and make prevalence-skewed clients."""
    ordered = sorted(
        patients,
        key=lambda patient: float(np.mean(patients[patient][1])),
    )
    if len(ordered) < client_count:
        raise ValueError(f"at least {client_count} patients are required")
    return [list(group) for group in np.array_split(ordered, client_count)]


def average_state_dicts(state_dicts, weights=None):
    """FedAvg model state only; no examples or optimizer state is exchanged."""
    weights = torch.as_tensor(
        weights if weights is not None else [1] * len(state_dicts),
        dtype=torch.float64,
    )
    weights /= weights.sum()
    averaged = {}
    for key in state_dicts[0]:
        values = [state[key] for state in state_dicts]
        if torch.is_floating_point(values[0]):
            averaged[key] = sum(
                value * weight.to(device=value.device, dtype=value.dtype)
                for value, weight in zip(values, weights)
            )
        else:
            averaged[key] = values[0].clone()
    return averaged


def patient_dataset(patients, patient_ids):
    x = np.concatenate([patients[p][0] for p in patient_ids])
    y = np.concatenate([patients[p][1] for p in patient_ids])
    return TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).float())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--model", choices=MODEL_CLASSES, default="cnn")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--use_dp", action="store_true")
    parser.add_argument("--noise-multiplier", type=float, default=1.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    patients = load_patients(args.data_dir)
    clients = partition_clients(patients)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_model = MODEL_CLASSES[args.model]().to(device)
    criterion = nn.BCEWithLogitsLoss()
    for round_number in range(args.rounds):
        client_states = []
        client_sizes = []
        for client_ids in clients:
            local_model = MODEL_CLASSES[args.model]().to(device)
            local_model.load_state_dict(global_model.state_dict())
            optimizer = torch.optim.Adam(local_model.parameters(), lr=args.learning_rate)
            local_data = patient_dataset(patients, client_ids)
            client_sizes.append(len(local_data))
            loader = DataLoader(
                local_data,
                batch_size=args.batch_size,
                shuffle=True,
            )
            if args.use_dp:
                from opacus import PrivacyEngine

                privacy_engine = PrivacyEngine()
                local_model, optimizer, loader = privacy_engine.make_private(
                    module=local_model,
                    optimizer=optimizer,
                    data_loader=loader,
                    noise_multiplier=args.noise_multiplier,
                    max_grad_norm=args.max_grad_norm,
                )
            local_model.train()
            for _ in range(args.local_epochs):
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad()
                    loss = criterion(local_model(x), y)
                    loss.backward()
                    optimizer.step()
            client_model = getattr(local_model, "_module", local_model)
            client_states.append(client_model.state_dict())
        global_model.load_state_dict(average_state_dicts(client_states, client_sizes))
        print(f"completed round {round_number + 1}/{args.rounds}")


if __name__ == "__main__":
    main()
