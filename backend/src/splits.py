"""Shared persistence and loading for canonical subject-grouped fold assignments."""

import json
from pathlib import Path
from typing import Any

DEFAULT_FOLDS_PATH = Path("results/folds.json")


def save_folds(
    path: str | Path,
    regimes: dict[str, dict[str, dict[str, list[str]]]],
    record_to_subject: dict[str, str],
    seed: int,
) -> Path:
    """Persist balanced and skewed clinic-first splits so all models reuse them."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "seed": seed,
        "record_to_subject": record_to_subject,
        "regimes": regimes,
    }
    out.write_text(json.dumps(payload, indent=2))
    return out


def load_folds(
    path: str | Path = DEFAULT_FOLDS_PATH,
    regime: str = "balanced",
) -> tuple[
    dict[str, dict[str, list[str]]],
    dict[str, list[str]],
    dict[str, str],
]:
    """Load clinic splits, global train/val/test union, and record_to_subject."""
    fold_path = Path(path)
    if not fold_path.exists():
        raise FileNotFoundError(
            f"Canonical folds file not found: {fold_path}. "
            "Run `python -m backend.src.run_milestone1` first."
        )
    data = json.loads(fold_path.read_text())
    regimes = data["regimes"]
    if regime not in regimes:
        raise ValueError(
            f"regime {regime!r} not in {fold_path}; available: {sorted(regimes)}"
        )
    clinic_splits: dict[str, dict[str, list[str]]] = regimes[regime]
    global_splits = {
        split: sorted(r for parts in clinic_splits.values() for r in parts[split])
        for split in ("train", "val", "test")
    }
    return clinic_splits, global_splits, dict(data["record_to_subject"])
