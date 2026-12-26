"""v4 preregistered evaluation: H1/H2 paired within-record AUC, H3 rate MAE.

Reads the per-minute ``*_preds.npz`` sidecars written by run_dl_cv_v4, rebuilds
M0 through the frozen v3 code (aborting if it does not reproduce the committed
v3 summary), and writes one JSON summary plus an optional README section.

Choices the preregistration left open are listed in ``ANALYSIS_NOTES`` and are
copied into the JSON so that they are never mistaken for preregistered ones.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy import stats
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import models_dl
from .metrics import evaluate_predictions, within_record_auc
from .splits_dl import load_subject_clusters

SEEDS = (42, 43, 44)
N_FOLDS = 6
MARGIN = 0.02
MIN_APNEA = 30
HYPOTHESES = {"H1": "m2", "H2": "m1"}
PREREG_M2_FEATURES = "v3_rr_edr"
README_START, README_END = "<!-- v4-results:start -->", "<!-- v4-results:end -->"
README_ANCHOR = "## Historical Exploratory Runs"

ANALYSIS_NOTES = [
    "Primary AUC scores only quality_ok minutes for every model, as in v3's headline metric; all-minutes is a sensitivity analysis.",
    "Seeds are combined by averaging each record's AUC (H1/H2) or predicted rate (H3) over seeds.",
    "The sign-flip test is two-sided and enumerates all sign patterns.",
    "Holm always uses a family of 2 (H1, H2); a hypothesis that has not been run counts as p=1.",
    "Rules are checked in the preregistered order Win, Tie, Loss; they use the CI, so Holm p-values are reported alongside.",
    "H3 has no preregistered decision rule or named model: each model is reported, and 'beats' means the 95% CI of the MAE reduction excludes 0.",
    "The H3 constant is the mean rate of the outer training records (train + val), the same data v4 models see.",
    "Linear controls and all control/ablation comparisons are exploratory and outside the Holm family; ablations use seed 42 only.",
    "Intervals treat groups as independent and ignore overlap between the folds' training sets, so they are somewhat too narrow.",
]


# --- statistics -------------------------------------------------------------


def bootstrap_ci(num: np.ndarray, den: np.ndarray, n_boot: int, seed: int) -> list[float]:
    """Percentile 95% CI for sum(num)/sum(den), resampling clusters (rows)."""
    idx = np.random.default_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    draws = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]


def sign_flip_p(d: np.ndarray) -> float:
    """Exact two-sided sign-flip p-value for sum(d) = 0 (up to 24 clusters)."""
    if len(d) > 24:
        raise ValueError("exact enumeration supports at most 24 clusters")
    sums = np.zeros(1)
    for v in d:
        sums = np.concatenate([sums + v, sums - v])
    return float(np.mean(np.abs(sums) >= abs(d.sum()) - 1e-12))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(sorted(pvals.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(pvals) - i) * p))
        out[k] = running
    return out


def decide(mean: float, ci: list[float], margin: float = MARGIN) -> str:
    """Preregistered Win / Tie / Loss / Inconclusive rule."""
    lo, hi = ci
    if mean >= margin and lo > 0:
        return "Win"
    if lo >= -margin and hi <= margin:
        return "Tie"
    if hi < 0:
        return "Loss"
    return "Inconclusive"


def paired_test(d_by_group: dict[str, float], n_boot: int, seed: int) -> dict[str, Any]:
    d = np.array([d_by_group[g] for g in sorted(d_by_group)])
    mean = float(d.mean())
    ci = bootstrap_ci(d, np.ones_like(d), n_boot, seed)
    half = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    loo = [float(np.delete(d, i).mean()) for i in range(len(d))]
    return {
        "n_groups": len(d),
        "mean_delta": mean,
        "ci95_bootstrap": ci,
        "ci95_t": [mean - half, mean + half],
        "p_sign_flip": sign_flip_p(d),
        "groups_improved": int((d > 0).sum()),
        "leave_one_group_out_range": [min(loo), max(loo)],
        "verdict": decide(mean, ci),
    }


# --- predictions ------------------------------------------------------------


def _m0_features(path: str) -> np.ndarray:
    return np.stack([models_dl.extract_rr_edr_features(w, 100) for w in np.load(path)])


def load_v3_patients(processed: Path, group_map: dict[str, str], workers: int) -> dict[str, tuple]:
    """Per record: v3 per-minute features, labels and quality flags."""
    recs = sorted(group_map)
    with ProcessPoolExecutor(workers) as ex:
        feats = dict(zip(recs, ex.map(_m0_features, [str(processed / f"{r}_X.npy") for r in recs])))
    return {
        r: (feats[r], np.load(processed / f"{r}_y.npy"), np.load(processed / f"{r}_q.npy").astype(bool))
        for r in recs
    }


def build_m0(
    patients: dict[str, tuple], folds: list[dict], group_map: dict[str, str], v3_summary: Path
) -> dict[str, dict[str, np.ndarray]]:
    """Refit frozen v3 rr_baseline per fold and return per-record test predictions."""
    out: dict[str, dict[str, np.ndarray]] = {}
    fold_auc, fold_mae = [], []
    for f in folds:
        # Rows are precomputed features, so v3's per-window extractor becomes identity.
        with patch.object(models_dl, "extract_rr_edr_features", lambda w, sample_rate=100: w):
            res = models_dl.fit_predict_rr_baseline(
                patients, f["train_records"], f["val_records"], f["test_records"],
                seed=42, context_minutes=5, min_apnea_minutes=MIN_APNEA, record_to_subject=group_map,
            )
        m = evaluate_predictions(
            res["y_true"], res["y_prob"], res["record_ids"], threshold=res["threshold"],
            quality_ok=res["quality_ok"], min_apnea_minutes=MIN_APNEA, record_to_subject=group_map,
        )
        fold_auc.append(m["within_record_auc"])
        fold_mae.append(m["apnea_min_per_hr_mae"])
        for r in f["test_records"]:
            sel = res["record_ids"] == r
            out[r] = {"y": res["y_true"][sel], "p": res["y_prob"][sel], "q": res["quality_ok"][sel]}

    want = json.loads(v3_summary.read_text())
    for name, got, ref, tol in (
        ("within_record_auc", np.mean(fold_auc), want["within_record_auc"]["mean"], 0.002),
        ("apnea_min_per_hr_mae", np.mean(fold_mae), want["apnea_min_per_hr_mae"]["mean"], 0.5),
    ):
        print(f"M0 reproduction {name}: rebuilt={got:.4f} committed={ref:.4f}")
        if abs(got - ref) > tol:
            raise RuntimeError(f"rebuilt M0 {name}={got:.4f} does not reproduce committed {ref:.4f}")
    return out


def window_summary(rr: np.ndarray, edr: np.ndarray, fs: float = 2.0) -> np.ndarray:
    """20 hand-made features of one 5-minute RR/EDR window (no quality mask)."""
    mid = slice(len(rr) // 2 - int(30 * fs), len(rr) // 2 + int(30 * fs))
    feats: list[float] = []
    for x in (rr, edr, rr[mid], edr[mid]):
        q25, q50, q75 = np.percentile(x, [25, 50, 75])
        feats += [x.mean(), x.std(), q50, q75 - q25]
    freqs, psd = welch(rr, fs=fs, nperseg=min(len(rr), 256))
    vlf, lf, hf = (
        np.trapezoid(psd[m], freqs[m])
        for m in (
            (freqs >= 0.01) & (freqs <= 0.04), (freqs > 0.04) & (freqs <= 0.15), (freqs > 0.15) & (freqs <= 0.4)
        )
    )
    total = vlf + lf + hf + 1e-8
    return np.array([*feats, vlf / total, lf / total, hf / total, np.log1p(vlf)])


def rr_variability_control(records: list[str], n_minutes: dict[str, int], rr_edr_dir: Path) -> dict[str, np.ndarray]:
    """No training at all: score each minute by the SD of its own 2 Hz RR signal."""
    out = {}
    for r in records:
        rr = np.load(rr_edr_dir / f"{r}.npy")[0].astype(float)
        n = min(n_minutes[r], len(rr) // 120)
        score = rr[: n * 120].reshape(n, 120).std(axis=1)
        out[r] = np.pad(score, (0, n_minutes[r] - n), mode="edge")
    return out


def linear_controls(patients: dict[str, tuple], folds: list[dict], rr_edr_dir: Path) -> dict[str, dict]:
    """Logistic regressions trained on the same outer records (train + val) as M1/M2."""
    v4 = {}
    for r, (_, y, _) in patients.items():
        x = np.pad(np.load(rr_edr_dir / f"{r}.npy")[:2], ((0, 0), (240, 240)), mode="edge")
        v4[r] = np.stack([window_summary(*x[:, m * 120 : m * 120 + 600]) for m in range(len(y))])
    v3 = {r: models_dl._stack_feature_context(p[0], 5) for r, p in patients.items()}
    out: dict[str, dict] = {}
    for name, feats in (("linear_v3_features", v3), ("linear_v4_features", v4)):
        out[name] = {}
        for f in folds:
            train = f["train_records"] + f["val_records"]
            clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
            clf.fit(np.concatenate([feats[r] for r in train]), np.concatenate([patients[r][1] for r in train]))
            out[name] |= {r: clf.predict_proba(feats[r])[:, 1] for r in f["test_records"]}
    return out


def load_model_runs(
    model_dir: Path, folds: list[dict], m0: dict, seeds: tuple[int, ...] = SEEDS, permuted: bool = False
) -> dict[str, Any]:
    """Load sidecars into runs[seed][record]; check records, labels and JSON agreement."""
    runs: dict[int, dict[str, np.ndarray]] = {}
    missing, mismatched, feature_sets, configs = [], [], set(), set()
    for seed in seeds:
        for k, f in enumerate(folds, start=1):
            stem = f"fold_{k}_seed_{seed}"
            path = model_dir / f"{stem}_preds.npz"
            if not path.is_file():
                missing.append(stem)
                continue
            with np.load(path) as d:
                y, p, rid = d["y_true"], d["y_prob"], d["record_ids"]
                feature_sets.add(str(d["feature_set"]))
                configs.add(str(d["run_config"]))
            if set(rid.tolist()) != set(f["test_records"]):
                raise ValueError(f"{path}: records differ from outer fold {k}'s test records")
            for r in f["test_records"]:
                if not np.array_equal(y[rid == r], m0[r]["y"]):
                    raise ValueError(f"{path}: labels for {r} do not align with M0")
                runs.setdefault(seed, {})[r] = p[rid == r]
            js = path.with_name(f"{stem}.json")
            if js.is_file():
                saved = {r: v["pred_min_per_hr"] for r, v in json.loads(js.read_text())["record_rates"].items()}
                if any(abs(saved[r] - 60 * runs[seed][r].mean()) > 0.01 for r in f["test_records"]):
                    mismatched.append(stem)
    if len(configs) > 1:
        raise ValueError(f"{model_dir}: runs mix different configs: {sorted(configs)}")
    if configs and json.loads(next(iter(configs)))["label_permutation"] != permuted:
        raise ValueError(f"{model_dir}: expected label_permutation={permuted}")
    return {
        "runs": runs, "missing": missing, "json_mismatch": mismatched,
        "feature_set": next(iter(feature_sets), None),
        "run_config": json.loads(next(iter(configs))) if configs else None,
    }


def record_aucs(probs: dict[str, np.ndarray], m0: dict, only_quality_ok: bool) -> dict[str, float]:
    out = {}
    for r, p in probs.items():
        res = within_record_auc(
            m0[r]["y"], p, [r] * len(p), quality_ok=m0[r]["q"] if only_quality_ok else None,
            min_apnea_minutes=MIN_APNEA,
        )
        if res["n_recordings_both_classes"]:
            out[r] = res["within_record_auc"]
    return out


def seed_mean_aucs(runs: dict[int, dict], m0: dict, only_quality_ok: bool) -> dict[str, float]:
    per_seed = [record_aucs(runs[s], m0, only_quality_ok) for s in sorted(runs)]
    return {r: float(np.mean([a[r] for a in per_seed if r in a])) for r in sorted(set().union(*per_seed))}


def group_means(per_record: dict[str, float], group_map: dict[str, str]) -> dict[str, float]:
    by_group: dict[str, list[float]] = {}
    for r, v in per_record.items():
        by_group.setdefault(group_map[r], []).append(v)
    return {g: float(np.mean(v)) for g, v in sorted(by_group.items())}


# --- hypotheses -------------------------------------------------------------


def evaluate_auc(loaded: dict, m0: dict, group_map: dict, n_boot: int, seed: int) -> dict[str, Any]:
    runs = loaded["runs"]
    covered = set.intersection(*(set(v) for v in runs.values()))
    runs = {s: {r: v[r] for r in covered} for s, v in runs.items()}
    result: dict[str, Any] = {}
    for label, only_q in (("primary", True), ("all_minutes", False)):
        model = group_means(seed_mean_aucs(runs, m0, only_q), group_map)
        base = group_means(record_aucs({r: m0[r]["p"] for r in covered}, m0, only_q), group_map)
        delta = {g: model[g] - base[g] for g in base}
        test = paired_test(delta, n_boot, seed)
        test["model_mean_auc"] = float(np.mean(list(model.values())))
        test["m0_mean_auc"] = float(np.mean(list(base.values())))
        if label == "primary":
            test["per_group"] = {
                g: {"m0": round(base[g], 4), "model": round(model[g], 4), "delta": round(delta[g], 4)} for g in base
            }
            test["per_seed_mean_auc"] = {
                str(s): float(np.mean(list(group_means(record_aucs(runs[s], m0, True), group_map).values())))
                for s in sorted(runs)
            }
            # b03 loses about 60% of its beats, and its mask alone separates the classes.
            no_b03 = {g: v for g, v in delta.items() if g != group_map["b03"]}
            result["excluding_b03_group"] = paired_test(no_b03, n_boot, seed)
        result[label] = test
    return result


def evaluate_rates(loaded: dict, m0: dict, folds: list[dict], group_map: dict, n_boot: int, seed: int) -> dict[str, Any]:
    runs = loaded["runs"]
    recs = sorted(set.intersection(*(set(v) for v in runs.values())))
    true = {r: 60.0 * float(m0[r]["y"].mean()) for r in m0}
    t = np.array([true[r] for r in recs])
    pred = np.array([np.mean([60.0 * runs[s][r].mean() for s in runs]) for r in recs])
    const_mean, const_median = {}, {}
    for f in folds:
        train = [true[r] for r in f["train_records"] + f["val_records"]]
        for r in f["test_records"]:
            const_mean[r], const_median[r] = float(np.mean(train)), float(np.median(train))
    err = np.abs(pred - t)
    err_c = np.abs(np.array([const_mean[r] for r in recs]) - t)
    err_m = np.abs(np.array([const_median[r] for r in recs]) - t)

    groups = sorted({group_map[r] for r in recs})
    rows = [np.array([group_map[r] == g for r in recs]) for g in groups]
    gain = np.array([(err_c - err)[s].sum() for s in rows])
    size = np.array([s.sum() for s in rows], dtype=float)
    ci = bootstrap_ci(gain, size, n_boot, seed)
    lin = stats.linregress(pred, t)

    # Minute-level calibration: logistic slope/intercept of y on logit(p); ideal is 1/0.
    slopes = []
    for s in runs:
        p = np.clip(np.concatenate([runs[s][r] for r in recs]), 1e-6, 1 - 1e-6)
        fit = LogisticRegression(C=1e6, max_iter=1000).fit(
            np.log(p / (1 - p)).reshape(-1, 1), np.concatenate([m0[r]["y"] for r in recs])
        )
        slopes.append((float(fit.coef_[0, 0]), float(fit.intercept_[0])))

    return {
        "n_records": len(recs),
        "n_groups": len(groups),
        "mae_model": float(err.mean()),
        "mae_constant_mean": float(err_c.mean()),
        "mae_constant_median": float(err_m.mean()),
        "mae_reduction": float((err_c - err).mean()),
        "mae_reduction_ci95": ci,
        "p_sign_flip": sign_flip_p(gain),
        "result": "beats constant" if ci[0] > 0 else "worse than constant" if ci[1] < 0 else "Inconclusive",
        "spearman_rho": float(stats.spearmanr(t, pred).statistic),
        "mean_bias_pred_minus_true": float((pred - t).mean()),
        "recording_calibration": {"slope": float(lin.slope), "intercept": float(lin.intercept)},
        "minute_calibration": {
            "slope": float(np.mean([s for s, _ in slopes])),
            "intercept": float(np.mean([i for _, i in slopes])),
        },
        "by_record_class": {
            c: {
                "n": int(sel.sum()), "mae_model": float(err[sel].mean()),
                "mae_constant_mean": float(err_c[sel].mean()), "bias": float((pred - t)[sel].mean()),
            }
            for c in "abc"
            if (sel := np.array([r[0] == c for r in recs])).any()
        },
        "per_record": {
            r: {"true": round(a, 2), "pred": round(float(b), 2), "constant": round(const_mean[r], 2)}
            for r, a, b in zip(recs, t, pred)
        },
    }


def compare_groups(a: dict[str, float], b: dict[str, float], n_boot: int, seed: int) -> dict[str, Any]:
    t = paired_test({g: a[g] - b[g] for g in b}, n_boot, seed)
    return {k: t[k] for k in ("mean_delta", "ci95_bootstrap", "p_sign_flip", "groups_improved", "n_groups")}


def evaluate_controls(
    loaded: dict, controls: dict, ablation_root: Path, m0: dict, folds: list[dict], group_map: dict,
    n_boot: int, seed: int,
) -> dict[str, Any]:
    """Exploratory: linear controls, M1 vs. M2, and any M1 runs under ablation_root/<name>/.

    Ablations use seed 42; the label-permutation control uses all three seeds, because
    test recordings in a fold share one model and a single seed is a very noisy null.
    """
    models = {
        m: group_means(seed_mean_aucs(ld["runs"], m0, True), group_map)
        for m, ld in loaded.items() if ld["runs"] and not ld["missing"]
    }
    base = group_means(record_aucs({r: m0[r]["p"] for r in m0}, m0, True), group_map)
    out: dict[str, Any] = {"linear": {}, "ablations": {}}
    for name, probs in controls.items():
        g = group_means(record_aucs(probs, m0, True), group_map)
        out["linear"][name] = {
            "mean_auc": float(np.mean(list(g.values()))),
            "vs_m0": compare_groups(g, base, n_boot, seed),
            **{f"{m}_vs_this": compare_groups(v, g, n_boot, seed) for m, v in models.items()},
        }
    if "m1" not in models:
        return out
    if "m2" in models:
        out["m1_vs_m2"] = compare_groups(models["m1"], models["m2"], n_boot, seed)
    for d in sorted(p for p in ablation_root.glob("*") if p.is_dir()):
        permuted = (d / "m1_perm").is_dir()
        seeds = SEEDS if permuted else (42,)
        ld = load_model_runs(d / ("m1_perm" if permuted else "m1"), folds, m0, seeds=seeds, permuted=permuted)
        if ld["missing"]:
            out["ablations"][d.name] = {"status": f"partial: missing {len(ld['missing'])} folds"}
            continue
        g = group_means(seed_mean_aucs(ld["runs"], m0, True), group_map)
        full = group_means(seed_mean_aucs({s: loaded["m1"]["runs"][s] for s in seeds}, m0, True), group_map)
        out["ablations"][d.name] = {
            "mean_auc": float(np.mean(list(g.values()))),
            "per_seed_mean_auc": {
                str(s): float(np.mean(list(group_means(record_aucs(ld["runs"][s], m0, True), group_map).values())))
                for s in seeds
            },
            "vs_full_m1": compare_groups(g, full, n_boot, seed),
        }
    return out


# --- reporting --------------------------------------------------------------


def _ci(ci: list[float], digits: int) -> str:
    return f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


def render_readme(summary: dict) -> str:
    n = next((f"{h['primary']['n_groups']} " for h in summary["hypotheses"].values() if "primary" in h), "")
    lines = [
        README_START,
        "## v4 Results: RR/EDR Sequence Models",
        "",
        "Generated by `python -m backend.src.evaluate_v4 --update-readme`. Hypotheses and decision rules are in "
        "`PREREGISTRATION.md`; full numbers and analysis notes are in `results/dl_cv_v4/summary_v4.json`.",
        "",
        "| Hypothesis | Model AUC | M0 AUC | Mean Δ | 95% CI | Holm p | Verdict |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    names = {"H1": "**H1 (primary):** M2 vs. M0", "H2": "**H2 (exploratory):** M1 vs. M0"}
    for h, label in names.items():
        r = summary["hypotheses"][h]
        if "primary" not in r:
            lines.append(f"| {label} | – | – | – | – | – | Not run |")
            continue
        p = r["primary"]
        verdict = f"**{p['verdict']}**" if r["status"] == "complete" else f"{p['verdict']} ({r['status']})"
        lines.append(
            f"| {label} | {p['model_mean_auc']:.4f} | {p['m0_mean_auc']:.4f} | {p['mean_delta']:+.4f} | "
            f"{_ci(p['ci95_bootstrap'], 4)} | {r['p_holm']:.4f} | {verdict} |"
        )
    lines += [
        "",
        "| H3 (apnea min/hr) | MAE | Constant-mean MAE | MAE reduction | 95% CI | Spearman ρ | Calibration slope | Result |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in ("m1", "m2"):
        r = summary["H3"][m]
        if "mae_model" not in r:
            lines.append(f"| {m.upper()} | – | – | – | – | – | – | Not run |")
            continue
        result = r["result"] if r["status"] == "complete" else f"{r['result']} ({r['status']})"
        lines.append(
            f"| {m.upper()} | {r['mae_model']:.2f} | {r['mae_constant_mean']:.2f} | {r['mae_reduction']:+.2f} | "
            f"{_ci(r['mae_reduction_ci95'], 2)} | {r['spearman_rho']:.3f} | "
            f"{r['recording_calibration']['slope']:.2f} | {result} |"
        )
    lines += [
        "",
        f"- **Endpoint:** within-record ROC-AUC, averaged over the {n}subject groups with at least one eligible "
        "recording (≥30 apnea minutes), not all 24. These are means over groups, so M0 differs slightly from its "
        "v3 mean over folds (0.7670).",
        "- **Baseline:** M0 trains without the validation records and has no 5-minute spectral features, so a win "
        "over M0 does not isolate the CNN's contribution.",
        "- **H3:** the preregistration set no decision rule for H3; here \"beats\" means the 95% CI of the MAE "
        "reduction excludes 0.",
        "- **Data quality:** beat detection is poor in 6 of 35 recordings (`rr_edr_qc.json`). The R-peak detector finds only about 39% of reference beats in `b03`; the JSON "
        "includes H1/H2 without its subject group.",
    ]
    if summary["hypotheses"]["H1"].get("status") == "protocol deviation":
        lines.append(
            "- **H1 deviation:** M2 was run with new 2 Hz window features instead of the preregistered v3 "
            "features, so its result is not confirmatory."
        )
    lines += _render_controls(summary["exploratory_controls"])
    return "\n".join([*lines, README_END])


def _render_controls(c: dict) -> list[str]:
    lines = [
        "",
        "### Exploratory Controls (not part of the preregistered tests)",
        "",
        "| Simple control (same test records as M1/M2) | Mean AUC | M1 − control | M2 − control |",
        "| --- | :---: | :---: | :---: |",
    ]
    names = {"linear_v3_features": "Logistic regression, v3 features", "linear_v4_features": "Logistic regression, 2 Hz RR/EDR summaries",
             "rr_sd_1min_untrained": "RR variability in that minute alone (one number, no training)"}
    for key, label in names.items():
        r = c["linear"][key]
        cells = [
            f"{t['mean_delta']:+.4f} {_ci(t['ci95_bootstrap'], 4)}" if (t := r.get(f"{m}_vs_this")) else "–"
            for m in ("m1", "m2")
        ]
        lines.append(f"| {label} | {r['mean_auc']:.4f} | {cells[0]} | {cells[1]} |")
    if t := c.get("m1_vs_m2"):
        lines += ["", f"M1 minus M2, paired by subject group: {t['mean_delta']:+.4f} {_ci(t['ci95_bootstrap'], 4)}."]
    done = {k: v for k, v in c["ablations"].items() if "mean_auc" in v}
    if done:
        lines += ["", "| M1 ablation (seed 42; `label_permutation` averages seeds 42–44) | Mean AUC | Change vs. full M1 | 95% CI |", "| --- | :---: | :---: | :---: |"]
        for k, v in done.items():
            t = v["vs_full_m1"]
            lines.append(f"| `{k}` | {v['mean_auc']:.4f} | {t['mean_delta']:+.4f} | {_ci(t['ci95_bootstrap'], 4)} |")
    if perm := done.get("label_permutation"):
        seeds = ", ".join(f"{v:.3f} (seed {s})" for s, v in perm["per_seed_mean_auc"].items())
        lines += ["", f"Label-permutation control by seed, 0.5 expected: {seeds}."]
    return lines


def update_readme(path: Path, section: str) -> None:
    text = path.read_text()
    if README_START in text and README_END in text:
        head, rest = text.split(README_START, 1)
        text = head + section + rest.split(README_END, 1)[1]
    elif text.count(README_ANCHOR) == 1:
        text = text.replace(README_ANCHOR, f"{section}\n\n{README_ANCHOR}")
    else:
        raise ValueError(f"{path}: no v4 markers and no unique '{README_ANCHOR}' heading")
    path.write_text(text)


def _round(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return round(obj, 6) if isinstance(obj, float) else obj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v4-dir", type=Path, default=Path("results/dl_cv_v4"))
    ap.add_argument("--v3-dir", type=Path, default=Path("results/dl_cv_v3"))
    ap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--rr-edr-dir", type=Path, default=Path("data/rr_edr_v4"))
    ap.add_argument("--subject-map", type=Path, default=Path("results/subject_map.json"))
    ap.add_argument("--output", type=Path, default=None, help="Default: <v4-dir>/summary_v4.json")
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--boot-seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--readme", type=Path, default=Path("README.md"))
    ap.add_argument("--update-readme", action="store_true")
    args = ap.parse_args()

    folds = json.loads((args.v3_dir / "folds.json").read_text())["folds"]
    if len(folds) != N_FOLDS:
        raise ValueError(f"expected {N_FOLDS} outer folds, found {len(folds)}")
    _, group_map = load_subject_clusters(args.subject_map)
    patients = load_v3_patients(args.processed_dir, group_map, args.workers)
    m0 = build_m0(patients, folds, group_map, args.v3_dir / "summary_rr_baseline_seed_42.json")

    loaded = {m: load_model_runs(args.v4_dir / m, folds, m0) for m in ("m1", "m2")}
    status = {}
    for m, ld in loaded.items():
        if not ld["runs"]:
            status[m] = "not run"
        elif ld["missing"]:
            status[m] = f"partial: {N_FOLDS * len(SEEDS) - len(ld['missing'])}/{N_FOLDS * len(SEEDS)} runs"
        else:
            status[m] = "complete"
        if ld["json_mismatch"]:
            print(f"WARNING {m}: predictions disagree with fold JSON for {ld['json_mismatch']}")

    hyp: dict[str, Any] = {}
    for h, m in HYPOTHESES.items():
        hyp[h] = {"model": m, "status": status[m]}
        if status[m] != "not run":
            hyp[h] |= evaluate_auc(loaded[m], m0, group_map, args.n_boot, args.boot_seed)
        if h == "H1" and status[m] == "complete" and loaded[m]["feature_set"] != PREREG_M2_FEATURES:
            hyp[h]["status"] = "protocol deviation"
    adjusted = holm({h: r["primary"]["p_sign_flip"] if "primary" in r else 1.0 for h, r in hyp.items()})
    for h, r in hyp.items():
        if "primary" in r:
            r["p_holm"] = adjusted[h]

    h3 = {}
    for m, ld in loaded.items():
        h3[m] = {"status": status[m]}
        if status[m] != "not run":
            h3[m] |= evaluate_rates(ld, m0, folds, group_map, args.n_boot, args.boot_seed)

    controls = evaluate_controls(
        loaded,
        linear_controls(patients, folds, args.rr_edr_dir)
        | {"rr_sd_1min_untrained": rr_variability_control(sorted(m0), {r: len(m0[r]["y"]) for r in m0}, args.rr_edr_dir)},
        args.v4_dir / "ablations",
        m0, folds, group_map, args.n_boot, args.boot_seed,
    )

    summary = _round({
        "decision_rules": {"win": f"mean>=+{MARGIN} and CI lower>0", "tie": f"CI within +/-{MARGIN}", "loss": "CI upper<0"},
        "analysis_notes": ANALYSIS_NOTES,
        "n_boot": args.n_boot,
        "boot_seed": args.boot_seed,
        "runs": {
            m: {k: ld[k] for k in ("run_config", "feature_set", "missing", "json_mismatch")} for m, ld in loaded.items()
        },
        "hypotheses": hyp,
        "H3": h3,
        "exploratory_controls": controls,
    })
    out = args.output or args.v4_dir / "summary_v4.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    section = render_readme(summary)
    print(section)
    print(f"\nSaved {out}")
    if args.update_readme:
        update_readme(args.readme, section)
        print(f"Updated {args.readme}")


if __name__ == "__main__":
    main()
