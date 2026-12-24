"""Milestone 1 end-to-end runner: subject map, clinic splits, leak check, LogReg.

Run from repo root:
    python -m backend.src.run_milestone1 [--synthetic]
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .baseline_hrv import extract_window_features
from .evaluate import (
    apnea_rate_summary,
    compute_classification_report,
    summarize_across_folds,
    tune_threshold,
    within_recording_aucs,
)
from .preprocess import (
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    clear_processed_dir,
    discover_records,
    preprocess_record,
    preprocess_signal,
    record_group,
)
from .splits import DEFAULT_FOLDS_PATH, save_folds
from .train_central import load_patients


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


# ---------------------------------------------------------------------------
# 1. Build & document RECORD_TO_SUBJECT map from PhysioNet metadata
# ---------------------------------------------------------------------------


def _parse_metadata_rows(data_dir: Path) -> tuple[dict[str, dict[str, Any]], str]:
    """Parse Age, Sex, Height, and Weight strictly by column from PhysioNet metadata.

    PhysioNet additional-information.txt columns (whitespace-separated):
        0: Record  1: Length  2: non-apn  3: apnea  4: hours
        5: AI      6: HI      7: AHI      8: Age    9: Sex
        10: height(cm)        11: weight(kg)

    Fails loudly if additional-information.txt (and metadata.csv) are missing.
    """
    meta: dict[str, dict[str, Any]] = {}

    csv_path = data_dir / "metadata.csv"
    if csv_path.exists():
        import csv

        with csv_path.open(newline="") as f:
            for row in csv.DictReader(f):
                rid = str(row.get("record_id") or row.get("record") or "").strip()
                if not rid:
                    continue
                meta[rid] = {
                    "age": _safe_float(row.get("age")),
                    "sex": (row.get("sex") or "").strip().upper() or None,
                    "height": _safe_float(row.get("height")),
                    "weight": _safe_float(row.get("weight")),
                    "class": (row.get("class") or rid[0]).strip().lower(),
                }
        if meta:
            return meta, str(csv_path)

    txt_path = data_dir / "additional-information.txt"
    if not txt_path.is_file():
        raise FileNotFoundError(
            f"Required metadata file missing: '{txt_path}'. "
            "Download additional-information.txt from PhysioNet Apnea-ECG v1.0.0; "
            "refusing to silently assume all recordings are distinct subjects."
        )

    for line in txt_path.read_text(errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) < 12:
            continue
        rid = parts[0]
        if not (rid[0] in ("a", "b", "c") and len(rid) == 3 and rid[1:].isdigit()):
            continue
        sex = parts[9].upper()
        if sex not in ("M", "F"):
            raise ValueError(
                f"Unexpected Sex column value {parts[9]!r} in row for {rid}: {line!r}"
            )
        age = _safe_float(parts[8])
        height = _safe_float(parts[10])
        weight = _safe_float(parts[11])
        if age is None or height is None or weight is None:
            raise ValueError(
                f"Could not parse Age/Height/Weight columns for {rid}: {line!r}"
            )
        meta[rid] = {
            "age": age,
            "sex": sex,
            "height": height,
            "weight": weight,
            "class": rid[0],
        }
    if not meta:
        raise ValueError(f"No valid a/b/c metadata rows parsed from '{txt_path}'")
    return meta, str(txt_path)


def _safe_float(val: Any) -> float | None:
    try:
        if val is None or str(val).strip() == "":
            return None
        return float(val)
    except ValueError:
        return None


def _records_possibly_same_subject(m1: dict[str, Any], m2: dict[str, Any]) -> bool:
    """Conservative heuristic: group ambiguous records with matching demographics."""
    if not m1 or not m2:
        return False
    if m1.get("sex") and m2.get("sex") and m1["sex"] != m2["sex"]:
        return False
    checks = [("age", 1.0), ("height", 1.0), ("weight", 1.0)]
    matched = 0
    for key, tol in checks:
        v1, v2 = m1.get(key), m2.get(key)
        if v1 is None or v2 is None:
            continue
        if abs(v1 - v2) > tol:
            return False
        matched += 1
    return matched >= 2


def build_subject_map(
    record_ids: list[str],
    data_dir: str | Path = "data/raw",
    metadata_override: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build documented RECORD_TO_SUBJECT map clustering ambiguous records together."""
    records = sorted(set(record_ids))
    if metadata_override is not None:
        meta, source = metadata_override, "provided_metadata"
    else:
        meta, source = _parse_metadata_rows(Path(data_dir))

    # Union-Find to cluster any ambiguous demographic pairs into one subject ID.
    parent = {r: r for r in records}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    ambiguous_pairs: list[dict[str, Any]] = []
    # Known duplicate recording pair in PhysioNet Apnea-ECG (c05 / c06).
    if "c05" in parent and "c06" in parent:
        union("c05", "c06")
        ambiguous_pairs.append(
            {
                "pair": ["c05", "c06"],
                "label": "forced_duplicate_recording",
                "reason": "known duplicate recording pair in PhysioNet Apnea-ECG",
            }
        )

    if meta:
        for i, r1 in enumerate(records):
            for r2 in records[i + 1 :]:
                if [r1, r2] == ["c05", "c06"]:
                    continue
                if _records_possibly_same_subject(meta.get(r1, {}), meta.get(r2, {})):
                    union(r1, r2)
                    ambiguous_pairs.append(
                        {
                            "pair": [r1, r2],
                            "label": "suspected_subject_group",
                            "reason": "matching sex and age/height/weight within ±1",
                        }
                    )

    clusters: dict[str, list[str]] = {}
    for r in records:
        clusters.setdefault(find(r), []).append(r)

    record_to_subject: dict[str, str] = {}
    subject_clusters: dict[str, list[str]] = {}
    cluster_labels: dict[str, str] = {}
    for idx, (_root, members) in enumerate(sorted(clusters.items()), start=1):
        sid = f"subj_{idx:03d}"
        subject_clusters[sid] = members
        if set(members) == {"c05", "c06"}:
            cluster_labels[sid] = "forced_duplicate_recording"
        elif len(members) > 1:
            cluster_labels[sid] = "suspected_subject_group"
        else:
            cluster_labels[sid] = "single_record"
        for r in members:
            record_to_subject[r] = sid

    verification_required = len(ambiguous_pairs) > 0
    return {
        "metadata_source": source,
        "rules": (
            "c05 and c06 are forced into the same subject group (known duplicate "
            "recording). Other records sharing sex and age/height/weight within ±1 "
            "unit (at least 2 numeric fields) are merged via union-find and labeled "
            "suspected_subject_group so ambiguous repeat nights cannot cross splits."
        ),
        "verification_required": verification_required,
        "n_records": len(records),
        "n_subjects": len(subject_clusters),
        "record_to_subject": record_to_subject,
        "subject_clusters": subject_clusters,
        "cluster_labels": cluster_labels,
        "ambiguous_pairs": ambiguous_pairs,
    }


# ---------------------------------------------------------------------------
# 2. Clinic-first subject-grouped splits (balanced & skewed)
# ---------------------------------------------------------------------------


def _assign_subjects_to_clinics(
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    record_to_subject: dict[str, str],
    regime: str,
    clinic_count: int = 3,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Assign each DISTINCT subject to one of 3 simulated clinics."""
    subj_to_recs: dict[str, list[str]] = {}
    for rid in sorted(patients.keys()):
        subj_to_recs.setdefault(record_to_subject[rid], []).append(rid)

    rng = np.random.default_rng(seed)
    clinics: dict[str, list[str]] = {f"clinic_{i + 1}": [] for i in range(clinic_count)}
    clinic_names = list(clinics.keys())

    if regime == "balanced":
        # Stratified round-robin by dominant a/b/c record group.
        by_group: dict[str, list[str]] = {}
        for subj, recs in sorted(subj_to_recs.items()):
            grp = record_group(recs[0])
            by_group.setdefault(grp, []).append(subj)
        cursor = 0
        for grp in sorted(by_group.keys()):
            shuffled = list(rng.permutation(by_group[grp]))
            for subj in shuffled:
                clinics[clinic_names[cursor % clinic_count]].append(str(subj))
                cursor += 1
    elif regime == "skewed":
        # Non-IID prevalence control: sort subjects by mean apnea prevalence.
        def subj_prev(subj: str) -> float:
            ys = np.concatenate([patients[r][1] for r in subj_to_recs[subj]])
            return float(np.mean(ys))

        ordered = sorted(subj_to_recs.keys(), key=subj_prev)
        groups = np.array_split(ordered, clinic_count)
        for name, grp in zip(clinic_names, groups, strict=True):
            clinics[name] = [str(s) for s in grp]
    else:
        raise ValueError(f"unknown regime {regime!r}; expected 'balanced' or 'skewed'")

    return clinics


def create_clinic_splits(
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    record_to_subject: dict[str, str],
    regime: str,
    clinic_count: int = 3,
    seed: int = 42,
) -> dict[str, dict[str, list[str]]]:
    """Create subject-grouped train/val/test folds inside each simulated clinic."""
    subj_to_recs: dict[str, list[str]] = {}
    for rid in sorted(patients.keys()):
        subj_to_recs.setdefault(record_to_subject[rid], []).append(rid)

    clinic_subjects = _assign_subjects_to_clinics(
        patients, record_to_subject, regime=regime, clinic_count=clinic_count, seed=seed
    )
    rng = np.random.default_rng(seed)
    clinic_splits: dict[str, dict[str, list[str]]] = {}

    for clinic_name, subjects in sorted(clinic_subjects.items()):
        records = sorted([r for s in subjects for r in subj_to_recs[s]])
        if len(subjects) < 3:
            raise ValueError(
                f"{clinic_name} ({regime}) has only {len(subjects)} subjects; "
                "need at least 3 for separate train/val/test folds"
            )
        perm = rng.permutation(sorted(subjects))
        rank = {str(s): i for i, s in enumerate(perm)}
        groups = np.asarray([rank[record_to_subject[r]] for r in records], dtype=int)
        # Stratify by record group (a/b/c) when StratifiedGroupKFold has support.
        y_strat = np.asarray([record_group(r) for r in records], dtype=str)
        n_splits = min(len(subjects), 5)
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits)
            folds = [te for _, te in sgkf.split(records, y_strat, groups=groups)]
            # Verify no empty fold.
            if any(len(f) == 0 for f in folds):
                raise ValueError("empty stratified fold")
        except ValueError:
            gkf = GroupKFold(n_splits=n_splits)
            folds = [te for _, te in gkf.split(records, groups=groups)]

        test_idx = folds[0]
        val_idx = folds[1]
        train_idx = np.concatenate(folds[2:])
        clinic_splits[clinic_name] = {
            "train": sorted([records[i] for i in train_idx]),
            "val": sorted([records[i] for i in val_idx]),
            "test": sorted([records[i] for i in test_idx]),
        }

    return clinic_splits


# ---------------------------------------------------------------------------
# 3. Strict zero-leakage assertion
# ---------------------------------------------------------------------------


def assert_zero_leakage(
    clinic_splits: dict[str, dict[str, list[str]]],
    record_to_subject: dict[str, str],
) -> None:
    """Fail loudly with AssertionError if any subject overlaps across splits/clinics."""
    seen_clinic_subjects: set[str] = set()
    global_train: set[str] = set()
    global_val: set[str] = set()
    global_test: set[str] = set()

    for clinic_name, parts in sorted(clinic_splits.items()):
        c_train = {record_to_subject[r] for r in parts["train"]}
        c_val = {record_to_subject[r] for r in parts["val"]}
        c_test = {record_to_subject[r] for r in parts["test"]}

        assert c_train.isdisjoint(c_val), (
            f"Leakage in {clinic_name}: train/val overlap {c_train & c_val}"
        )
        assert c_train.isdisjoint(c_test), (
            f"Leakage in {clinic_name}: train/test overlap {c_train & c_test}"
        )
        assert c_val.isdisjoint(c_test), (
            f"Leakage in {clinic_name}: val/test overlap {c_val & c_test}"
        )
        clinic_all = c_train | c_val | c_test
        assert seen_clinic_subjects.isdisjoint(clinic_all), (
            f"Cross-clinic leakage in {clinic_name}: "
            f"{seen_clinic_subjects & clinic_all}"
        )
        seen_clinic_subjects |= clinic_all
        global_train |= c_train
        global_val |= c_val
        global_test |= c_test

    assert global_train.isdisjoint(global_val), "Global train/val subject leakage"
    assert global_train.isdisjoint(global_test), "Global train/test subject leakage"
    assert global_val.isdisjoint(global_test), "Global val/test subject leakage"


def _print_split_table(
    regime: str,
    clinic_splits: dict[str, dict[str, list[str]]],
    record_to_subject: dict[str, str],
) -> dict[str, Any]:
    counts: dict[str, Any] = {}
    print(f"\n[{regime}] Clinic-first subject-grouped splits:")
    print(f"  {'Clinic':<10} {'Split':<6} {'n_subjects':>10} {'n_recordings':>12}")
    print(f"  {'-' * 42}")
    for clinic_name, parts in sorted(clinic_splits.items()):
        counts[clinic_name] = {}
        for split in ("train", "val", "test"):
            recs = parts[split]
            n_sub = len({record_to_subject[r] for r in recs})
            counts[clinic_name][split] = {
                "n_subjects": n_sub,
                "n_recordings": len(recs),
            }
            print(f"  {clinic_name:<10} {split:<6} {n_sub:>10} {len(recs):>12}")
    return counts


# ---------------------------------------------------------------------------
# 4. Train-only signal quality gate + HRV Logistic Regression baseline
# ---------------------------------------------------------------------------


def _window_quality_stats(windows: np.ndarray) -> dict[str, np.ndarray]:
    arr = np.asarray(windows, dtype=np.float64)
    finite = np.all(np.isfinite(arr), axis=1)
    safe = np.where(finite[:, None], arr, 0.0)
    stds = safe.std(axis=1)
    flat_ratios = np.mean(np.abs(np.diff(safe, axis=1)) < 1e-4, axis=1)
    max_abs = np.max(np.abs(safe), axis=1)
    spike_ratios = np.mean(np.abs(safe) > 6.0, axis=1)
    return {
        "finite": finite,
        "std": stds,
        "flat_ratio": flat_ratios,
        "max_abs": max_abs,
        "spike_ratio": spike_ratios,
    }


def fit_quality_gate(train_windows: np.ndarray) -> dict[str, float]:
    """Fit quality-gate thresholds STRICTLY on training windows only."""
    stats = _window_quality_stats(train_windows)
    finite = stats["finite"]
    if not np.any(finite):
        return {
            "min_std": 0.1,
            "max_flatline_ratio": 0.5,
            "max_abs_z": 12.0,
            "max_spike_ratio": 0.02,
        }
    return {
        "min_std": float(max(0.05, np.percentile(stats["std"][finite], 1))),
        "max_flatline_ratio": float(
            min(0.5, max(0.1, np.percentile(stats["flat_ratio"][finite], 99)))
        ),
        "max_abs_z": float(max(6.0, np.percentile(stats["max_abs"][finite], 99.5))),
        "max_spike_ratio": float(
            min(0.05, max(0.005, np.percentile(stats["spike_ratio"][finite], 99)))
        ),
    }


def apply_quality_gate(windows: np.ndarray, gate: dict[str, float]) -> np.ndarray:
    """Apply frozen train-fit quality-gate thresholds to any split."""
    stats = _window_quality_stats(windows)
    return (
        stats["finite"]
        & (stats["std"] >= gate["min_std"])
        & (stats["flat_ratio"] <= gate["max_flatline_ratio"])
        & (stats["max_abs"] <= gate["max_abs_z"])
        & (stats["spike_ratio"] <= gate["max_spike_ratio"])
    ).astype(bool)


def _extract_records_features(
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    record_ids: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract within-recording features and reuse saved quality masks from preprocess."""
    all_feats, all_labels, all_quality = [], [], []
    for rid in record_ids:
        windows, labels, quality = patients[rid]
        feats = np.stack([extract_window_features(w, SAMPLE_RATE) for w in windows])
        all_feats.append(feats)
        all_labels.append(labels)
        all_quality.append(np.asarray(quality, dtype=bool))
    return (
        np.concatenate(all_feats),
        np.concatenate(all_labels),
        np.concatenate(all_quality),
    )


def _evaluate_regime_logreg(
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    clinic_splits: dict[str, dict[str, list[str]]],
    seed: int,
) -> dict[str, Any]:
    fold_filtered: list[dict[str, Any]] = []
    fold_all: list[dict[str, Any]] = []
    per_clinic: dict[str, Any] = {}

    for c_idx, (clinic_name, parts) in enumerate(
        sorted(clinic_splits.items()), start=1
    ):
        tr_x, tr_y, tr_q = _extract_records_features(patients, parts["train"])
        va_x, va_y, va_q = _extract_records_features(patients, parts["val"])
        te_x, te_y, te_q = _extract_records_features(patients, parts["test"])

        # Reuse the pre-normalization quality mask saved in data/processed/.
        coverage = {
            "train_pct": round(float(tr_q.mean() * 100.0), 2),
            "val_pct": round(float(va_q.mean() * 100.0), 2),
            "test_pct": round(float(te_q.mean() * 100.0), 2),
        }

        if not np.any(tr_q):
            tr_q = np.ones(len(tr_y), dtype=bool)
        if not np.any(va_q):
            va_q = np.ones(len(va_y), dtype=bool)

        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(tr_x[tr_q])
        clf = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=seed + c_idx
        )
        clf.fit(x_tr_s, tr_y[tr_q])

        va_probs = clf.predict_proba(scaler.transform(va_x[va_q]))[:, 1]
        op = tune_threshold(va_y[va_q], va_probs)

        te_probs = clf.predict_proba(scaler.transform(te_x))[:, 1]
        filtered_metrics = compute_classification_report(
            te_y[te_q], te_probs[te_q], threshold=op["threshold"]
        )
        all_metrics = compute_classification_report(
            te_y, te_probs, threshold=op["threshold"]
        )
        rate = apnea_rate_summary(te_probs, quality_ok=te_q, threshold=op["threshold"])

        # Per-recording outputs for within-recording ROC-AUC / PR-AUC (both classes).
        rec_outputs = {}
        for rid in parts["test"]:
            r_win, r_y, r_q = patients[rid]
            r_feats = np.stack([extract_window_features(w, SAMPLE_RATE) for w in r_win])
            r_p = clf.predict_proba(scaler.transform(r_feats))[:, 1]
            rec_outputs[rid] = (r_y, r_p, np.asarray(r_q, dtype=bool))
        within_filt = within_recording_aucs(rec_outputs, quality_filtered=True)
        within_all = within_recording_aucs(rec_outputs, quality_filtered=False)

        fold_filtered.append(filtered_metrics)
        fold_all.append(all_metrics)
        per_clinic[clinic_name] = {
            "quality_mask_source": "data/processed/*_q.npy (pre-normalization gate)",
            "coverage": coverage,
            "validation_operating_point": op,
            "apnea_minutes_per_hour": rate["apnea_minutes_per_hour"],
            "test_quality_filtered": filtered_metrics,
            "test_all_minutes": all_metrics,
            "within_recording_quality_filtered": within_filt,
            "within_recording_all_minutes": within_all,
        }
        print(
            f"  {clinic_name}: cov={coverage['train_pct']}/{coverage['val_pct']}/"
            f"{coverage['test_pct']}% thr={op['threshold']} "
            f"pooled(roc={filtered_metrics['roc_auc']}, pr={filtered_metrics['pr_auc']}) "
            f"within_rec(roc={within_filt['roc_auc_mean']}, "
            f"pr={within_filt['pr_auc_mean']}, "
            f"n={within_filt['n_recordings_both_classes']}) "
            f"f1_filt={filtered_metrics['f1']} f1_all={all_metrics['f1']}"
        )

    return {
        "per_clinic": per_clinic,
        "summary_quality_filtered": summarize_across_folds(fold_filtered),
        "summary_all_minutes": summarize_across_folds(fold_all),
    }


def _make_synthetic_dataset(n_records: int = 18, minutes: int = 6, seed: int = 42):
    """Deterministic synthetic cohort (18 records across a/b/c) for offline runs."""
    rng = np.random.default_rng(seed)
    prefixes = ("a", "b", "c")
    patients = {}
    metadata = {}
    for i in range(n_records):
        rid = f"{prefixes[i % 3]}{i + 1:02d}"
        rate = 0.1 + 0.8 * (i / max(n_records - 1, 1))
        t = np.linspace(0, 60.0 * minutes, minutes * WINDOW_SAMPLES, endpoint=False)
        freq = 1.0 + 0.25 * (i % 3)
        sig = np.sin(2 * np.pi * freq * t) + 0.08 * rng.normal(size=t.shape)
        labels = (rng.random(minutes) < rate).astype(np.int64)
        labels[0], labels[-1] = 0, 1
        out = preprocess_signal(sig, labels=labels)
        patients[rid] = (out["windows"], out["labels"], out["quality_ok"])
        metadata[rid] = {
            "age": float(40 + (i // 2) * 3),
            "sex": "M" if i % 2 == 0 else "F",
            "height": float(165 + (i % 5) * 3),
            "weight": float(70 + (i % 6) * 4),
            "class": prefixes[i % 3],
        }
    return patients, metadata


def run_milestone1(
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    results_dir: str = "results",
    seed: int = 42,
    synthetic: bool = False,
) -> dict[str, Any]:
    start = time.perf_counter()
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    if synthetic:
        patients, meta_override = _make_synthetic_dataset(seed=seed)
    else:
        raw_path = Path(raw_dir)
        record_ids = discover_records(raw_path)
        if record_ids:
            clear_processed_dir(processed_dir)
            for rid in record_ids:
                preprocess_record(rid, raw_dir, processed_dir)
        patients = load_patients(processed_dir)
        meta_override = None

    # Step 1: Build & save documented RECORD_TO_SUBJECT map.
    subject_map_payload = build_subject_map(
        list(patients.keys()), data_dir=raw_dir, metadata_override=meta_override
    )
    subject_map_path = results_path / "subject_map.json"
    subject_map_path.write_text(json.dumps(_json_safe(subject_map_payload), indent=2))
    record_to_subject = subject_map_payload["record_to_subject"]
    print(
        f"Saved {subject_map_path}: n_records={subject_map_payload['n_records']} "
        f"n_subjects={subject_map_payload['n_subjects']} "
        f"ambiguous_pairs={len(subject_map_payload['ambiguous_pairs'])} "
        f"verification_required={subject_map_payload['verification_required']}"
    )

    # Steps 2, 3, 4: Clinic-first splits, strict leakage assertion, LogReg baseline.
    regimes_output: dict[str, Any] = {}
    canonical_regimes: dict[str, dict[str, dict[str, list[str]]]] = {}
    for regime in ("balanced", "skewed"):
        clinic_splits = create_clinic_splits(
            patients, record_to_subject, regime=regime, clinic_count=3, seed=seed
        )
        split_counts = _print_split_table(regime, clinic_splits, record_to_subject)
        assert_zero_leakage(clinic_splits, record_to_subject)
        print(f"  [PASS] Zero subject leakage asserted for regime={regime}")
        canonical_regimes[regime] = clinic_splits
        eval_res = _evaluate_regime_logreg(patients, clinic_splits, seed=seed)
        regimes_output[regime] = {
            "counts": split_counts,
            "splits": clinic_splits,
            **eval_res,
        }

    folds_path = save_folds(
        results_path / DEFAULT_FOLDS_PATH.name,
        regimes=canonical_regimes,
        record_to_subject=record_to_subject,
        seed=seed,
    )
    print(f"Saved canonical folds: {folds_path}")

    runtime_seconds = round(time.perf_counter() - start, 3)
    output_payload = {
        "milestone": 1,
        "model": "logistic_regression_hrv_proxy",
        "config": {
            "raw_dir": raw_dir,
            "processed_dir": processed_dir,
            "folds_path": str(folds_path),
            "synthetic": synthetic,
            "clinic_count": 3,
            "class_weight": "balanced",
            "max_iter": 1000,
        },
        "seed": seed,
        "runtime_seconds": runtime_seconds,
        "subject_counts": {
            "n_records": subject_map_payload["n_records"],
            "n_subjects": subject_map_payload["n_subjects"],
            "metadata_source": subject_map_payload["metadata_source"],
            "verification_required": subject_map_payload["verification_required"],
        },
        "regimes": regimes_output,
        "note": (
            "Reports apnea minutes per scorable hour only; "
            "no AHI or severity tiers computed."
        ),
    }
    out_path = results_path / "milestone1_logreg.json"
    out_path.write_text(json.dumps(_json_safe(output_payload), indent=2))
    print(f"\nSaved {out_path} in {runtime_seconds:.3f}s")
    return output_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="run on a deterministic synthetic cohort when data/raw is absent",
    )
    args = parser.parse_args()
    run_milestone1(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        synthetic=args.synthetic,
    )


if __name__ == "__main__":
    main()
