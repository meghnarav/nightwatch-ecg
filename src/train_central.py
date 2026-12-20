"""Train and evaluate minute-level models with patient-level data splits."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models import CNN1DBaseline, CNN1DBiLSTM, CNN1DLSTM, CNN1DRNN
from preprocess import split_patient_ids


MODEL_CLASSES = {
    "cnn": CNN1DBaseline,
    "rnn": CNN1DRNN,
    "lstm": CNN1DLSTM,
    "bilstm": CNN1DBiLSTM,
}
OPTIMIZERS = {"sgd": torch.optim.SGD, "rmsprop": torch.optim.RMSprop, "adam": torch.optim.Adam}


def load_patients(data_dir):
    patients = {}
    for x_path in sorted(Path(data_dir).glob("*_X.npy")):
        patient_id = x_path.name[:-6]
        y_path = x_path.with_name(f"{patient_id}_y.npy")
        if not y_path.exists():
            raise FileNotFoundError(f"missing labels for {patient_id}")
        x, y = np.load(x_path), np.load(y_path)
        if len(x) != len(y):
            raise ValueError(f"window/label count mismatch for {patient_id}")
        patients[patient_id] = (x, y)
    if len(patients) < 3:
        raise ValueError("processed data must contain at least three patients")
    return patients


def combine_patients(patients, patient_ids):
    x = np.concatenate([patients[p][0] for p in patient_ids])
    y = np.concatenate([patients[p][1] for p in patient_ids])
    return TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).float())


def tune_threshold(labels, probabilities, max_false_alarm_rate=0.1):
    """Choose the most sensitive threshold that respects the allowed false-alarm rate."""
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    negatives = max(int((labels == 0).sum()), 1)
    candidates = np.unique(np.r_[0.0, probabilities, 1.0])
    valid = []
    for threshold in candidates:
        predictions = probabilities >= threshold
        false_alarm_rate = int(((predictions) & (labels == 0)).sum()) / negatives
        sensitivity = int(((predictions) & (labels == 1)).sum()) / max(int((labels == 1).sum()), 1)
        if false_alarm_rate <= max_false_alarm_rate:
            valid.append((sensitivity, -false_alarm_rate, float(threshold), false_alarm_rate))
    sensitivity, _, threshold, false_alarm_rate = max(valid)
    return {
        "threshold": threshold,
        "sensitivity": sensitivity,
        "false_alarm_rate": false_alarm_rate,
    }


def metrics(labels, probabilities, threshold=0.5):
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(probabilities) >= threshold
    try:
        auc = roc_auc_score(labels, probabilities)
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "roc_auc": auc,
    }


def predict(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    with torch.no_grad():
        for x, y in loader:
            probabilities.extend(torch.sigmoid(model(x.to(device))).cpu().numpy())
            labels.extend(y.numpy())
    return np.asarray(labels, dtype=int), np.asarray(probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--model", choices=MODEL_CLASSES, default="cnn")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="adam")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    patients = load_patients(args.data_dir)
    splits = split_patient_ids(list(patients), seed=args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = combine_patients(patients, splits["train"])
    val_data = combine_patients(patients, splits["val"])
    test_data = combine_patients(patients, splits["test"])
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
    test_loader = DataLoader(test_data, batch_size=args.batch_size)
    model = MODEL_CLASSES[args.model]().to(device)
    optimizer = OPTIMIZERS[args.optimizer](model.parameters(), lr=args.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        labels, probabilities = predict(model, val_loader, device)
        print(f"epoch={epoch + 1} val={metrics(labels, probabilities)}")
    val_labels, val_probabilities = predict(model, val_loader, device)
    operating_point = tune_threshold(val_labels, val_probabilities)
    labels, probabilities = predict(model, test_loader, device)
    print(f"test={metrics(labels, probabilities, operating_point['threshold'])}")
    print(f"validation operating point={operating_point}")


if __name__ == "__main__":
    main()
