"""The one-command runner must skip finished work, resume, retry and never run twice."""

import json
import sys

import numpy as np
import pytest

from backend.src import reproduce_v4 as rep


def _finish(run, fold):
    run["dir"].mkdir(parents=True, exist_ok=True)
    stem = run["dir"] / f"fold_{fold}_seed_{run['seed']}"
    stem.with_suffix(".json").write_text("{}")
    np.savez(f"{stem}_preds.npz", run_config=json.dumps(rep.BASE_CONFIG | run["changes"]), y_true=[1], y_prob=[0.5])


def test_committed_study_is_complete():
    runs = rep.study_runs(rep.RESULTS)
    assert len(runs) == 17
    assert [(r["name"], r["seed"]) for r in runs if rep.missing_folds(r)] == []


def test_commands_match_the_recorded_settings(tmp_path):
    cmds = {r["name"]: " ".join(rep.run_command(r, [1, 2])) for r in rep.study_runs(tmp_path)}
    assert "--label-permutation --" not in cmds["label_permutation"] and cmds["label_permutation"].endswith("--label-permutation")
    assert cmds["drop_rr"].endswith("--drop-channel rr")
    assert cmds["context_1min"].endswith("--context-minutes 0")
    assert cmds["train_groups_25pct"].endswith("--train-fraction 0.25")


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Real scheduler, fake training: one tiny run, with inputs reported as present."""
    run = {"name": "m1", "model": "m1", "changes": {}, "seed": 42, "root": tmp_path, "dir": tmp_path / "m1"}
    monkeypatch.setattr(rep, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(rep, "study_runs", lambda out: [run])
    monkeypatch.setattr(rep, "setup_problems", lambda: [])
    monkeypatch.setattr(rep, "_readable", lambda p: True)
    monkeypatch.setattr(sys, "argv", ["x", "--output-dir", str(tmp_path), "--jobs", "1"])
    return run


def test_resumes_retries_and_then_evaluates(sandbox, monkeypatch):
    _finish(sandbox, 1)
    calls = []

    def fake_call(cmd, log, children):
        if "backend.src.evaluate_v4" in cmd:
            calls.append("evaluate")
            return 0
        i = cmd.index("--fold-indices") + 1
        folds = [int(c) for c in cmd[i : cmd.index("--output-dir")]]
        calls.append(folds)
        if len(calls) == 1:  # crash after one fold of the batch
            _finish(sandbox, folds[0])
            return 1
        for k in folds:
            _finish(sandbox, k)
        return 0

    monkeypatch.setattr(rep, "_call", fake_call)
    assert rep.main() == 0
    assert calls == [[2, 3, 4], [3, 4], [5, 6], "evaluate"]


def test_failure_is_reported_and_skips_evaluation(sandbox, monkeypatch):
    calls = []
    monkeypatch.setattr(rep, "_call", lambda cmd, log, children: calls.append(cmd) or 1)
    assert rep.main() == 1
    assert not any("backend.src.evaluate_v4" in c for c in calls)


def test_second_copy_refuses_to_start(sandbox):
    import fcntl

    rep.LOGS.mkdir(parents=True)
    with (rep.LOGS / "lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert rep.main() == 3
