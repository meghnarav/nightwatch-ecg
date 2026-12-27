"""Builds the data behind the public report page (frontend/src/data and public/examples).

Every chart on the page is drawn from these files, so no number is typed in twice.
Needs the raw PhysioNet records and the experts' answers for the test nights:

    curl -o data/raw/event-2-answers https://physionet.org/files/challenge-2000/1.0.0/event-2-answers
    python -m backend.src.build_report_data
"""

import json
import re
from pathlib import Path

import numpy as np

from backend.src.extract_rr_edr_v4 import _detect_rpeaks_primary, _parabolic_refine
from backend.src.screening import screen_in_browser

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "results/dl_cv_v4/summary_v4.json"
TEST_SET = ROOT / "results/test_set/summary.json"
V3 = ROOT / "results/dl_cv_v3"
RAW = ROOT / "data/raw"
DATA = ROOT / "frontend/src/data"
EXAMPLES = ROOT / "frontend/public/examples"
# The first test recording whose age, sex, height and weight match nobody in the training set
# (moody-challenge.physionet.org/2000/additional-information.txt). x01 matches a07 and a16.
EXAMPLE = "x02"
FS = 100


def test_night_figures() -> dict:
    """The 35 test nights, from evaluate_test_set.py."""
    s = json.loads(TEST_SET.read_text())
    return {
        name: {
            "nights": s[name]["n_nights"],
            "people": s[name]["n_people"],
            "auc": s[name]["within_night_auc"]["m1"],
            "rr_variability": s[name]["within_night_auc"]["rr_variability"],
            "sensitivity": s[name]["minutes"]["sensitivity"],
            "specificity": s[name]["minutes"]["specificity"],
        }
        for name in ("new_people", "seen_people", "all")
    }


def study_figures() -> dict:
    """Chart data taken straight from the committed study results."""
    s = json.loads(SUMMARY.read_text())
    h1, h2 = s["hypotheses"]["H1"]["primary"], s["hypotheses"]["H2"]["primary"]
    controls, h3 = s["exploratory_controls"], s["H3"]["m1"]

    def raw_ecg(model: str) -> float:
        aucs = [
            json.loads(p.read_text())["within_record_auc"]
            for p in sorted(V3.glob(f"summary_{model}_seed_*.json"))
        ]
        return round(float(np.mean([a["mean"] if isinstance(a, dict) else a for a in aucs])), 6)

    return {
        "auc": {
            "m1": h2["model_mean_auc"],
            "m2": h1["model_mean_auc"],
            "rr_variability": controls["linear"]["rr_sd_1min_untrained"]["mean_auc"],
            "m0": h2["m0_mean_auc"],
            "resnet1d": raw_ecg("resnet1d"),
            "cnn_bilstm": raw_ecg("cnn_bilstm"),
        },
        "groups": [
            {"m0": g["m0"], "m1": g["model"]}
            for g in sorted(h2["per_group"].values(), key=lambda g: -g["model"])
        ],
        "ablations": {k: v["mean_auc"] for k, v in controls["ablations"].items()},
        "full_m1_seed_42": h2["per_seed_mean_auc"]["42"],
        "rates": [{"record": k, "true": v["true"], "pred": v["pred"]} for k, v in h3["per_record"].items()],
        "test_nights": test_night_figures(),
        "rate_error": h3["mae_model"],
        "rate_error_constant": h3["mae_constant_mean"],
    }


def expert_minutes(record: str) -> str:
    """The experts' answer for each minute of a test night: A (apnea) or N."""
    out, current = "", None
    for line in (RAW / "event-2-answers").read_text().splitlines():
        if re.fullmatch(r"x\d\d", line.strip()):
            current = line.strip()
        elif current == record and (m := re.fullmatch(r"\s*\d+ ([AN]+)\s*", line)):
            out += m.group(1)
    return out


def longest_run(minutes: str, letter: str) -> int:
    """Middle minute of the longest unbroken run of one answer."""
    start, end = max((m.span() for m in re.finditer(f"{letter}+", minutes)), key=lambda s: s[1] - s[0])
    return (start + end) // 2


def heart_rate(beats: np.ndarray, start_min: int, length_min: int = 4) -> list[list[float]]:
    """[seconds, beats per minute] for each heartbeat in a stretch."""
    t, rr = beats[1:], np.diff(beats)
    # Same rule as the study: drop beats over 20% away from the typical gap around them.
    typical = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(rr, 5, mode="edge"), 11), axis=1)
    keep = (t >= start_min * 60) & (t < (start_min + length_min) * 60)
    keep &= (rr >= 0.3) & (rr <= 2.0) & (np.abs(rr - typical) <= 0.2 * typical)
    return [[round(float(a) - start_min * 60, 2), round(60 / float(b), 1)] for a, b in zip(t[keep], rr[keep])]


def main() -> None:
    import wfdb

    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "study.json").write_text(json.dumps(study_figures(), indent=1) + "\n")

    header = wfdb.rdheader(str(RAW / EXAMPLE))
    adc = np.fromfile(RAW / f"{EXAMPLE}.dat", dtype="<i2")[: header.sig_len]
    packed = EXAMPLES / f"{EXAMPLE}.npz"
    np.savez_compressed(packed, delta=np.diff(adc.astype(np.int32), prepend=0).astype(np.int16), gain=float(header.adc_gain[0]))
    reply = json.loads(screen_in_browser(str(ROOT / "models/m1"), packed.name, packed.read_bytes(), FS))
    experts = expert_minutes(EXAMPLE)
    (DATA / "night.json").write_text(json.dumps(reply["result"], separators=(",", ":")) + "\n")

    ecg = adc / float(header.adc_gain[0])
    peaks = _detect_rpeaks_primary(ecg, FS)
    beats = _parabolic_refine(ecg, peaks) / FS
    calm, apnea = longest_run(experts, "N") - 2, longest_run(experts, "A") - 2
    example = {
        "record": EXAMPLE,
        "experts": experts,
        "calm": {"minute": calm, "beats": heart_rate(beats, calm)},
        "apnea": {"minute": apnea, "beats": heart_rate(beats, apnea)},
        "ecg": [round(float(v), 3) for v in ecg[apnea * 60 * FS : apnea * 60 * FS + 8 * FS]],
    }
    (DATA / "example.json").write_text(json.dumps(example, separators=(",", ":")) + "\n")

    flags = [m["flagged"] for m in reply["result"]["minutes"]][: len(experts)]
    truth = [c == "A" for c in experts][: len(flags)]
    pairs = list(zip(flags, truth))
    print({k: pairs.count(v) for k, v in {"both": (True, True), "model only": (True, False), "experts only": (False, True), "neither": (False, False)}.items()})


if __name__ == "__main__":
    main()
