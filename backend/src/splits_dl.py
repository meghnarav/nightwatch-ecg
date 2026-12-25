"""Stratified suspected-subject-grouped 6-fold CV splits (fixed split_seed)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

# Highest-severity class wins when a suspected cluster spans two prefixes (e.g. b04/c08).
_CLASS_PRIORITY = {"a": 0, "b": 1, "c": 2}


def load_subject_clusters(
    subject_map_path: str | Path = "results/subject_map.json",
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Load canonical subject_clusters and record_to_subject mapping."""
    path = Path(subject_map_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Subject map not found at '{path}'. "
            "Run `python -m backend.src.run_milestone1` first."
        )
    data = json.loads(path.read_text())
    return dict(data["subject_clusters"]), dict(data["record_to_subject"])


def group_record_class(records: list[str]) -> str:
    """Assign a/b/c class to a subject group using its highest-severity record."""
    prefixes = [r[0].lower() for r in records if r]
    if not prefixes:
        return "c"
    return min(prefixes, key=lambda p: _CLASS_PRIORITY.get(p, 9))


def _class_breakdown(records: list[str]) -> dict[str, int]:
    counts = {"a": 0, "b": 0, "c": 0}
    for r in records:
        p = r[0].lower()
        if p in counts:
            counts[p] += 1
    return counts


def _stratified_assign_groups(
    groups: list[str],
    group_classes: dict[str, str],
    n_buckets: int,
    rng: np.random.Generator,
) -> list[list[str]]:
    """Round-robin stratified assignment of subject groups into n_buckets."""
    by_class: dict[str, list[str]] = {"a": [], "b": [], "c": []}
    for g in sorted(groups):
        by_class.setdefault(group_classes[g], []).append(g)

    ordered: list[str] = []
    for cls in ("a", "b", "c"):
        bucket = by_class.get(cls, [])
        if bucket:
            ordered.extend(str(x) for x in rng.permutation(bucket))

    buckets: list[list[str]] = [[] for _ in range(n_buckets)]
    for idx, g in enumerate(ordered):
        buckets[idx % n_buckets].append(g)
    return [sorted(b) for b in buckets]


def build_stratified_cv_folds(
    subject_clusters: dict[str, list[str]],
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    n_folds: int = 6,
    n_val_groups: int = 4,
    seed: int = 42,
    split_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Build stratified suspected-subject-grouped CV folds with disjoint val/test.

    Use `split_seed` (fixed across multi-seed training runs) so seeds share
    identical folds for paired comparisons.
    """
    eff_seed = seed if split_seed is None else split_seed
    groups = sorted(subject_clusters.keys())
    if len(groups) % n_folds != 0:
        raise ValueError(
            f"{len(groups)} subject groups cannot be divided evenly into {n_folds} folds"
        )
    group_classes = {g: group_record_class(subject_clusters[g]) for g in groups}
    rng = np.random.default_rng(eff_seed)

    test_buckets = _stratified_assign_groups(groups, group_classes, n_folds, rng)
    folds: list[dict[str, Any]] = []

    for fold_idx in range(n_folds):
        test_groups = test_buckets[fold_idx]
        remaining = sorted(g for g in groups if g not in set(test_groups))

        val_rng = np.random.default_rng(eff_seed + 100 + fold_idx)
        by_cls: dict[str, list[str]] = {"a": [], "b": [], "c": []}
        for g in remaining:
            by_cls[group_classes[g]].append(g)
        val_pool: list[str] = []
        shuffled_cls = {
            c: [str(x) for x in val_rng.permutation(v)] for c, v in by_cls.items()
        }
        max_len = max((len(v) for v in shuffled_cls.values()), default=0)
        for i in range(max_len):
            for c in ("a", "b", "c"):
                if i < len(shuffled_cls[c]):
                    val_pool.append(shuffled_cls[c][i])

        val_groups = sorted(val_pool[:n_val_groups])
        train_groups = sorted(g for g in remaining if g not in set(val_groups))

        assert set(train_groups).isdisjoint(val_groups)
        assert set(train_groups).isdisjoint(test_groups)
        assert set(val_groups).isdisjoint(test_groups)
        assert len(train_groups) + len(val_groups) + len(test_groups) == len(groups)

        def _expand(glist: list[str]) -> list[str]:
            return sorted(r for g in glist for r in subject_clusters[g])

        train_records = _expand(train_groups)
        val_records = _expand(val_groups)
        test_records = _expand(test_groups)

        test_classes = _class_breakdown(test_records)
        if test_classes["a"] == 0 and test_classes["b"] == 0:
            raise ValueError(f"Fold {fold_idx + 1} ended up with class-c-only test set")

        test_prevalence: float | None = None
        if patients is not None:
            ys = [
                np.asarray(patients[r][1], dtype=int)
                for r in test_records
                if r in patients
            ]
            if ys:
                cat = np.concatenate(ys)
                test_prevalence = round(float(cat.mean()), 4) if len(cat) > 0 else None

        folds.append(
            {
                "fold": fold_idx + 1,
                "split_seed": eff_seed,
                "train_groups": train_groups,
                "val_groups": val_groups,
                "test_groups": test_groups,
                "train_records": train_records,
                "val_records": val_records,
                "test_records": test_records,
                "test_class_breakdown": test_classes,
                "val_class_breakdown": _class_breakdown(val_records),
                "test_prevalence": test_prevalence,
            }
        )
    return folds


def save_cv_folds(
    folds: list[dict[str, Any]], path: str | Path, split_seed: int
) -> Path:
    """Persist CV folds to JSON so multi-seed runs reuse identical splits."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split_seed": split_seed, "folds": folds}, indent=2))
    return out


def print_fold_summary(folds: list[dict[str, Any]]) -> None:
    """Print concise per-fold breakdown of classes, prevalence, and val groups."""
    for f in folds:
        prev = f["test_prevalence"]
        prev_str = f"{prev:.4f}" if prev is not None else "N/A"
        print(
            f"Fold {f['fold']}: test_groups={f['test_groups']} "
            f"classes={f['test_class_breakdown']} test_prev={prev_str} | "
            f"val_groups={f['val_groups']}",
            flush=True,
        )
