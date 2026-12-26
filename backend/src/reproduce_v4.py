"""Run the whole v4 study with one command, safely and as often as you like.

    python -m backend.src.reproduce_v4 --check   # what is done, what is left; changes nothing
    python -m backend.src.reproduce_v4           # do whatever is left, then evaluate

Finished folds are skipped, so after a crash, reboot or Ctrl-C just run it again:
at most the folds in progress are lost. Use --output-dir runs/my_rerun to repeat the
study from scratch without touching the committed results.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .run_dl_cv_v4 import is_run_complete

RESULTS = Path("results/dl_cv_v4")
LOGS = Path("runs/reproduce_v4")
FOLDS = range(1, 7)
MINUTES_PER_FOLD = 11  # M1 or M2 on one core of an Apple M-series Mac
BASE_CONFIG = {
    "epochs": 20, "lr": 1e-3, "weight_decay": 1e-2, "batch_size": 64,
    "context_minutes": 2, "min_apnea_minutes": 30, "label_permutation": False,
}
# name -> (config changes, seeds); every one of these is an M1 run
ABLATIONS: dict[str, tuple[dict, tuple[int, ...]]] = {
    "label_permutation": ({"label_permutation": True}, (42, 43, 44)),
    "drop_mask": ({"drop_channel": "mask"}, (42,)),
    "drop_edr": ({"drop_channel": "edr"}, (42,)),
    "drop_rr": ({"drop_channel": "rr"}, (42,)),
    "context_1min": ({"context_minutes": 0}, (42,)),
    "context_9min": ({"context_minutes": 4}, (42,)),
    "train_groups_25pct": ({"train_fraction": 0.25}, (42,)),
    "train_groups_50pct": ({"train_fraction": 0.5}, (42,)),
    "train_groups_75pct": ({"train_fraction": 0.75}, (42,)),
}


def study_runs(out: Path) -> list[dict]:
    """Every (model, settings, seed) in the study, main runs first."""
    runs = [
        {"name": m, "model": m, "changes": {}, "seed": s, "root": out, "dir": out / m}
        for m in ("m1", "m2") for s in (42, 43, 44)
    ]
    for name, (changes, seeds) in ABLATIONS.items():
        root = out / "ablations" / name
        tag = "m1_perm" if changes.get("label_permutation") else "m1"
        runs += [{"name": name, "model": "m1", "changes": changes, "seed": s, "root": root, "dir": root / tag} for s in seeds]
    return runs


def missing_folds(run: dict) -> list[int]:
    config = BASE_CONFIG | run["changes"]
    stem = "fold_{}_seed_" + str(run["seed"])
    return [
        k for k in FOLDS
        if not is_run_complete(run["dir"] / f"{stem.format(k)}.json", run["dir"] / f"{stem.format(k)}_preds.npz", config)
    ]


def run_command(run: dict, folds: list[int]) -> list[str]:
    cmd = [
        sys.executable, "-W", "ignore", "-m", "backend.src.run_dl_cv_v4", "--model", run["model"],
        "--seeds", str(run["seed"]), "--fold-indices", *map(str, folds), "--output-dir", str(run["root"]),
    ]
    for key, value in run["changes"].items():
        cmd += [f"--{key.replace('_', '-')}"] + ([] if value is True else [str(value)])
    return cmd


def _readable(path: Path) -> bool:
    try:
        np.load(path, mmap_mode="r")
        return True
    except (OSError, ValueError, EOFError):
        return False


def study_records() -> list[str]:
    return sorted(json.loads(Path("results/subject_map.json").read_text())["record_to_subject"])


def setup_problems(raw: Path = Path("data/raw")) -> list[str]:
    """Anything that would make the study fail later, each with its fix."""
    problems = []
    if absent := [m for m in ("torch", "sklearn", "scipy", "wfdb") if importlib.util.find_spec(m) is None]:
        problems.append(f"missing packages {absent}: run `pip install -r requirements.txt` in the virtual environment")
    for p in (Path("results/subject_map.json"), Path("results/dl_cv_v3/folds.json")):
        if not p.is_file():
            return [*problems, f"{p} not found: run this from the repository root, or restore it with `git checkout {p}`"]
    absent = [f"{r}.{ext}" for r in study_records() for ext in ("hea", "dat", "apn", "qrs") if not (raw / f"{r}.{ext}").is_file()]
    if absent:
        problems.append(f"{len(absent)} raw files missing from {raw} (e.g. {absent[0]}): see 'Dataset Download' in README.md")
    if shutil.disk_usage(".").free < 5e9:
        problems.append("less than 5 GB of free disk space")
    return problems


def _call(cmd: list[str], log: Path, children: set[subprocess.Popen]) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    with log.open("a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        children.add(proc)
        try:
            return proc.wait()
        finally:
            children.discard(proc)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="Report progress and problems, then stop")
    ap.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)), help="Folds trained at once")
    ap.add_argument("--output-dir", type=Path, default=RESULTS)
    args = ap.parse_args()

    if problems := setup_problems():
        print("Fix these first:\n" + "\n".join(f"  - {p}" for p in problems))
        return 2

    todo = [(run, folds) for run in study_runs(args.output_dir) if (folds := missing_folds(run))]
    left, total = sum(len(f) for _, f in todo), len(study_runs(args.output_dir)) * len(FOLDS)
    print(f"Setup OK. {total - left} of {total} folds done, {left} left.")
    for run, folds in todo:
        print(f"  {run['name']} seed {run['seed']}: folds {folds}")
    if left:
        print(f"Rough time with --jobs {args.jobs}: {left * MINUTES_PER_FOLD / args.jobs / 60:.1f} hours")
    if args.check:
        return 0

    LOGS.mkdir(parents=True, exist_ok=True)
    lock = (LOGS / "lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another reproduce_v4 is already running; not starting a second one.")
        return 3
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # no idle sleep until we exit

    children: set[subprocess.Popen] = set()
    stop = threading.Event()

    def step(label: str, cmd: list[str]) -> None:
        print(label, flush=True)
        log = LOGS / "setup.log"
        if _call(cmd, log, children):
            raise SystemExit(f"Failed; see {log}")

    module = [sys.executable, "-W", "ignore", "-m"]
    recs = study_records()
    if not all(_readable(Path(f"data/processed/{r}_{k}.npy")) for r in recs for k in "Xyq"):
        step("Preprocessing raw ECG...", [*module, "backend.src.preprocess", "--all"])
    if not all(_readable(Path(f"data/rr_edr_v4/{r}.npy")) for r in recs):
        step("Extracting RR/EDR signals...", [*module, "backend.src.extract_rr_edr_v4"])

    def train(job: tuple[dict, list[int]]) -> bool:
        run, folds = job
        name = f"{run['name']} seed {run['seed']} folds {folds}"
        log = LOGS / f"{run['name']}_seed_{run['seed']}_folds_{folds[0]}-{folds[-1]}.log"
        for attempt in (1, 2):
            if stop.is_set():
                return False
            start = time.time()
            # Re-list on each attempt, so that a retry keeps the folds that did finish.
            remaining = [k for k in missing_folds(run) if k in folds]
            if not remaining or _call(run_command(run, remaining), log, children) == 0:
                print(f"done    {name} ({(time.time() - start) / 60:.0f} min)", flush=True)
                return True
            if not stop.is_set():
                print(f"{'retry ' if attempt == 1 else 'FAILED'}  {name}; see {log}", flush=True)
        return False

    batches = [(run, folds[i : i + 3]) for run, folds in todo for i in range(0, len(folds), 3)]
    pool = ThreadPoolExecutor(args.jobs)
    try:
        ok = list(pool.map(train, batches))
    except KeyboardInterrupt:
        stop.set()
        for proc in list(children):
            proc.terminate()
        print("\nStopped. Finished folds are saved; run the same command to continue.")
        return 130
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if not all(ok):
        print(f"{ok.count(False)} batches failed. Fix the cause and run the same command; finished folds are kept.")
        return 1

    print("Evaluating...", flush=True)
    cmd = [*module, "backend.src.evaluate_v4", "--v4-dir", str(args.output_dir)]
    if args.output_dir.resolve() == RESULTS.resolve():
        cmd.append("--update-readme")
    if _call(cmd, LOGS / "evaluate.log", children):
        print(f"Evaluation failed; see {LOGS / 'evaluate.log'}")
        return 1
    print(f"All done. Results: {args.output_dir / 'summary_v4.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
