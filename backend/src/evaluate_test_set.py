"""Scores the saved M1 model on PhysioNet's 35 test nights (x01-x35). Nothing is trained or tuned.

    curl -o data/raw/event-2-answers https://physionet.org/files/challenge-2000/1.0.0/event-2-answers
    python -m backend.src.evaluate_test_set

Rules, written before any of these scores were computed. Known beforehand: x02 had already been
compared with the experts' answers for the report page (427 of 469 minutes agree), and the browser
scores of x01, x02 and x03 had been checked against PyTorch without looking at answers.

1. A night is from a "new" person if the study's own matching rule (same sex; age, height and
   weight within 1) links it to no training recording. Nights are grouped into people by the
   same rule. Results for new people are the headline; "seen" people are reported separately,
   because the model learned from another night of theirs.
2. Main measure, as in the study: within-night ROC-AUC on quality_ok minutes, for nights with at
   least 30 apnea minutes, averaged per person and then over people.
3. The same measure for the no-training control: the variability of heartbeat timing in a minute.
4. At the saved cutoff, over every labeled minute: sensitivity, specificity and accuracy. Minutes
   the app refuses to score count as not flagged.
5. Apnea minutes per hour, 60 * mean(probability), against always answering the training mean.
6. Telling apnea nights (100 or more apnea minutes) from healthy ones (under 5), the contest's
   own classes, by that same estimate. No cutoff was ever set for this, so only AUC is reported.
7. Everything again without the nights the app would mark unreliable.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import roc_auc_score

from backend.src.build_report_data import RAW, ROOT, expert_minutes
from backend.src.evaluate_v4 import bootstrap_ci, sign_flip_p
from backend.src.extract_rr_edr_v4 import extract_signals
from backend.src.preprocess import preprocess_signal
from backend.src.run_milestone1 import _parse_metadata_rows, _records_possibly_same_subject
from backend.src.screening import M1Numpy, score_recording

OUT = ROOT / "results/test_set"
RECORDS = [f"x{i:02d}" for i in range(1, 36)]
MIN_APNEA = 30
FS = 100


def group_people(meta: dict) -> tuple[dict[str, str], set[str]]:
    """Person of each test night (named by their first one), and the nights of new people."""
    person: dict[str, str] = {}
    for r in RECORDS:
        same = [p for q, p in person.items() if _records_possibly_same_subject(meta[r], meta[q])]
        person[r] = same[0] if same else r
    training = [r for r in meta if r[0] in "abc"]
    seen = {person[r] for r in RECORDS if any(_records_possibly_same_subject(meta[r], meta[t]) for t in training)}
    return person, {r for r in RECORDS if person[r] not in seen}


def read_patients() -> dict[str, dict]:
    """Age, sex, height and weight of all 70 nights (the study's own reader skips the test nights)."""
    patients, _ = _parse_metadata_rows(RAW)
    for line in (RAW / "additional-information.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 12 and parts[0] in RECORDS:
            patients[parts[0]] = {
                "sex": parts[9], "age": float(parts[8]), "height": float(parts[10]), "weight": float(parts[11]),
            }
    if len(patients) != 70:
        raise ValueError(f"expected 70 nights in additional-information.txt, found {len(patients)}")
    return patients


def score(record: str) -> dict:
    import wfdb

    model = M1Numpy.load(ROOT / "models/m1/best_model.npz")

    header = wfdb.rdheader(str(RAW / record))
    ecg = np.fromfile(RAW / f"{record}.dat", dtype="<i2")[: header.sig_len] / float(header.adc_gain[0])
    ecg = ecg.astype(np.float32)
    scored = score_recording(model, ecg, FS)
    prep = preprocess_signal(ecg, labels=None, sample_rate=FS)
    rr = extract_signals(ecg, FS)[0][0].astype(float)
    y = np.array([c == "A" for c in expert_minutes(record)])
    n = min(len(y), len(scored["probs"]))
    return {
        "y": y[:n],
        "prob": scored["probs"][:n],
        "quality_ok": prep["quality_ok"][:n],
        "scored": (prep["quality_ok"] & scored["beats_ok"])[:n],
        "rr_sd": rr[: n * 120].reshape(n, 120).std(axis=1),
        "reliable": scored["signal_quality"]["reliable"],
        "unmatched_labels": len(y) - n,
    }


def summarize(nights: dict[str, dict], person: dict[str, str], threshold: float, constant: float) -> dict:
    def per_person(values: dict[str, float]) -> dict[str, float]:
        names = sorted({person[r] for r in values})
        return {p: float(np.mean([v for r, v in values.items() if person[r] == p])) for p in names}

    def auc(key: str) -> dict[str, float]:
        return per_person({
            r: roc_auc_score(d["y"][d["quality_ok"]], d[key][d["quality_ok"]])
            for r, d in nights.items()
            if d["y"].sum() >= MIN_APNEA and len(set(d["y"][d["quality_ok"]])) == 2
        })

    out: dict = {"n_nights": len(nights), "n_people": len({person[r] for r in nights})}
    m1, control = auc("prob"), auc("rr_sd")
    if m1:
        delta = np.array([m1[p] - control[p] for p in m1])
        out["within_night_auc"] = {
            "n_people": len(m1),
            "m1": float(np.mean(list(m1.values()))),
            "m1_ci95": bootstrap_ci(np.array(list(m1.values())), np.ones(len(m1)), 20000, 42),
            "rr_variability": float(np.mean(list(control.values()))),
            "m1_minus_control": float(delta.mean()),
            "m1_minus_control_ci95": bootstrap_ci(delta, np.ones(len(delta)), 20000, 42),
            "p_sign_flip": sign_flip_p(delta),
            "per_person": {p: {"m1": m1[p], "rr_variability": control[p]} for p in m1},
        }
    y = np.concatenate([d["y"] for d in nights.values()])
    flagged = np.concatenate([(d["prob"] >= threshold) & d["scored"] for d in nights.values()])
    out["minutes"] = {
        "n": len(y), "apnea": int(y.sum()),
        "caught": int((flagged & y).sum()), "false_alarms": int((flagged & ~y).sum()),
        "sensitivity": float(flagged[y].mean()), "specificity": float((~flagged[~y]).mean()),
        "accuracy": float((flagged == y).mean()),
        "accuracy_always_normal": float((~y).mean()),
    }
    true = {r: 60 * float(d["y"].mean()) for r, d in nights.items()}
    pred = {r: 60 * float(d["prob"].mean()) for r, d in nights.items()}
    out["minutes_per_hour"] = {
        "error": float(np.mean([abs(true[r] - pred[r]) for r in nights])),
        "error_constant": float(np.mean([abs(true[r] - constant) for r in nights])),
        "bias": float(np.mean([pred[r] - true[r] for r in nights])),
    }
    apnea = [r for r, d in nights.items() if d["y"].sum() >= 100]
    healthy = [r for r, d in nights.items() if d["y"].sum() < 5]
    if apnea and healthy:
        out["apnea_vs_healthy_nights"] = {
            "n_apnea": len(apnea), "n_healthy": len(healthy),
            "auc": float(roc_auc_score([1] * len(apnea) + [0] * len(healthy), [pred[r] for r in apnea + healthy])),
            "lowest_apnea": min(pred[r] for r in apnea), "highest_healthy": max(pred[r] for r in healthy),
        }
    return out


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return round(obj, 4) if isinstance(obj, float) else obj


def main() -> None:
    meta = read_patients()
    person, new = group_people(meta)
    threshold = json.loads((ROOT / "models/m1/best_model_meta.json").read_text())["locked_threshold"]
    study = json.loads((ROOT / "results/dl_cv_v4/summary_v4.json").read_text())
    constant = float(np.mean([v["true"] for v in study["H3"]["m1"]["per_record"].values()]))

    with ProcessPoolExecutor(4) as pool:
        nights = dict(zip(RECORDS, pool.map(score, RECORDS)))
    groups = {
        "new_people": [r for r in RECORDS if r in new],
        "seen_people": [r for r in RECORDS if r not in new],
        "all": RECORDS,
    }
    summary = {"threshold": threshold, "training_mean_minutes_per_hour": constant}
    for name, records in groups.items():
        chosen = {r: nights[r] for r in records}
        summary[name] = summarize(chosen, person, threshold, constant)
        reliable = {r: d for r, d in chosen.items() if d["reliable"]}
        summary[f"{name}_reliable_only"] = summarize(reliable, person, threshold, constant)
    summary["nights"] = {
        r: {
            "person": person[r], "new_person": r in new, "reliable": d["reliable"], "minutes": len(d["y"]),
            "apnea_minutes": int(d["y"].sum()), "minutes_not_scored": int((~d["scored"]).sum()),
            "caught": int((d["y"] & d["scored"] & (d["prob"] >= threshold)).sum()),
            "false_alarms": int((~d["y"] & d["scored"] & (d["prob"] >= threshold)).sum()),
            "true_min_per_hr": 60 * float(d["y"].mean()), "pred_min_per_hr": 60 * float(d["prob"].mean()),
            "unmatched_labels": d["unmatched_labels"],
        }
        for r, d in nights.items()
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(rounded(summary), indent=1) + "\n")
    np.savez_compressed(
        OUT / "predictions.npz",
        record=np.concatenate([[r] * len(d["y"]) for r, d in nights.items()]),
        **{k: np.concatenate([d[k] for d in nights.values()]) for k in ("y", "prob", "quality_ok", "scored", "rr_sd")},
    )


if __name__ == "__main__":
    main()
