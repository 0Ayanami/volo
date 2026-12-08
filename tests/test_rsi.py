# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from vlm_orchestrator.rsi import RSILoop, Score, SequentialRSILoop, apply_edits, is_better, score_run

SEEDS = [1, 2, 3]


def fake_run(base: Path, name: str, outcomes: list[tuple[bool, int]], elapsed=100.0) -> Path:
    run = base / name
    (run / "eval").mkdir(parents=True)
    episodes = [{"seed": seed, "success": ok, "steps": steps, "step_budget": 400,
                 "elapsed_s": elapsed, "termination": "task_success" if ok else "task_horizon_exhausted",
                 "inferences": []}
                for seed, (ok, steps) in zip(SEEDS, outcomes)]
    (run / "eval" / "summary.json").write_text(json.dumps({"episodes": episodes}))
    return run


def reply(*edits, hypothesis="h"):
    return json.dumps({"diagnosis": "d", "hypothesis": hypothesis,
                       "edits": [{"file": f, "content": c} for f, c in edits]})


def make_loop(tmp_path, results, replies, **kwargs):
    results, replies, seen = list(results), list(replies), []

    def evaluate(version, version_dir, eval_dir):
        seen.append((version, json.loads((version_dir / "policy.json").read_text())))
        return fake_run(tmp_path / "runs", version, results.pop(0))

    def reflect(system, text, images):
        seen.append(("prompt", text))
        return replies.pop(0)

    loop = RSILoop(experiment_dir=tmp_path / "exp", task="lift_pot", instruction="Lift", seeds=SEEDS,
                   evaluate=evaluate, reflect=reflect, log=lambda m: None, **kwargs)
    return loop, seen


def test_score_counts_successes_and_steps(tmp_path):
    run = fake_run(tmp_path, "r", [(True, 100), (False, 400), (True, 200)])
    score = score_run(run, SEEDS)
    assert (score.successes, score.valid, score.mean_steps) == (2, True, pytest.approx(233.33, abs=0.01))
    assert score.mean_success_steps == 150


def test_score_is_invalid_for_wrong_seeds(tmp_path):
    assert not score_run(fake_run(tmp_path, "r", [(True, 1)] * 3), [1, 2, 9]).valid


def test_ties_are_broken_by_steps_then_time():
    best = Score(episodes=3, successes=2, valid=True, mean_steps=300, mean_elapsed_s=100)
    faster = Score(episodes=3, successes=2, valid=True, mean_steps=250, mean_elapsed_s=100)
    slower = Score(episodes=3, successes=2, valid=True, mean_steps=340, mean_elapsed_s=100)
    same_but_quicker = Score(episodes=3, successes=2, valid=True, mean_steps=302, mean_elapsed_s=80)
    assert is_better(faster, best, 0.05)[0]
    assert not is_better(slower, best, 0.05)[0]
    assert is_better(same_but_quicker, best, 0.05)[0]
    assert not is_better(Score(episodes=3, successes=1, valid=True, mean_steps=1), best, 0.05)[0]
    assert not is_better(Score(), best, 0.05)[0]


def test_edits_are_whitelisted_bounded_and_do_not_touch_the_parent(tmp_path):
    parent = tmp_path / "v0"
    (parent / "prompts").mkdir(parents=True)
    (parent / "policy.json").write_text("{}")
    applied, errors = apply_edits(parent, tmp_path / "v1", [
        {"file": "prompts/check.md", "content": "new"},
        {"file": "../evil.md", "content": "x"},
        {"file": "policy.json", "content": json.dumps({"check_interval": 1, "bogus": 1})},
    ], "lift_pot")
    assert applied == ["prompts/check.md", "policy.json"]
    assert len(errors) == 3
    too_long, errors = apply_edits(parent, tmp_path / "v2", [
        {"file": "memory/lift_pot.md", "content": "x" * 5000}], "lift_pot")
    assert too_long == [] and "exceeds" in errors[0]
    assert json.loads((tmp_path / "v1/policy.json").read_text())["check_interval"] == 20
    assert not (parent / "prompts/check.md").exists()
    with pytest.raises(FileExistsError):
        apply_edits(parent, tmp_path / "v1", [], "lift_pot")


def test_policy_edit_accepts_dict_and_merges_with_parent(tmp_path):
    v0 = tmp_path / "v0"
    v0.mkdir()
    (v0 / "policy.json").write_text(json.dumps({
        "check_interval": 50, "context": {"robot_state": True, "progress": True}}))
    applied, errors = apply_edits(v0, tmp_path / "v1", [
        {"file": "policy.json", "content": {"reason": True, "context": {"history": 3}}}], "lift_pot")
    assert applied == ["policy.json"] and errors == []
    merged = json.loads((tmp_path / "v1/policy.json").read_text())
    assert merged["check_interval"] == 50
    assert merged["reason"] is True
    assert merged["context"] == {"progress": True, "robot_state": True,
                                 "previous_image": False, "history": 3}


def test_better_version_is_accepted_and_worse_one_is_rolled_back(tmp_path):
    loop, seen = make_loop(
        tmp_path,
        results=[[(True, 100), (False, 400), (False, 400)],      # v0: 1/3
                 [(False, 400)] * 3,                              # v1: worse
                 [(True, 100), (True, 150), (False, 400)]],       # v2: better than v0
        replies=[reply(("prompts/check.md", "bad edit")),
                 reply(("policy.json", json.dumps({"check_interval": 50})))],
        max_rounds=2)
    state = loop.run()
    statuses = {r["version"]: r["status"] for r in state["rounds"]}
    assert statuses == {"v0": "baseline", "v1": "rejected", "v2": "accepted"}
    assert state["best"] == "v2"
    # v2 was forked from v0, not from the rejected v1.
    v2 = tmp_path / "exp/versions/v2"
    assert not (v2 / "prompts/check.md").read_text().startswith("bad edit")
    assert json.loads((v2 / "policy.json").read_text())["check_interval"] == 50
    assert (tmp_path / "exp/versions/v1/prompts/check.md").read_text().startswith("bad edit")
    prompts = [text for kind, text in seen if kind == "prompt"]
    assert "tried and REJECTED" in prompts[1] and "v1" in prompts[1]
    assert (tmp_path / "exp/best_version.txt").read_text().strip() == "v2"
    assert "| v1 |" in (tmp_path / "exp/rsi_report.md").read_text()


def test_stops_when_every_seed_succeeds_and_respects_the_round_limit(tmp_path):
    loop, _ = make_loop(tmp_path, results=[[(False, 400)] * 3, [(True, 100)] * 3],
                        replies=[reply(("skills/general.md", "tip"))], max_rounds=5)
    assert loop.run()["stopped"] == "all seeds succeeded"

    loop2, _ = make_loop(tmp_path / "again", results=[[(False, 400)] * 3] * 3,
                         replies=[reply(("skills/general.md", "a")), reply(("skills/general.md", "b"))],
                         max_rounds=2)
    state = loop2.run()
    assert state["stopped"] == "reached the round limit" and len(state["rounds"]) == 3


def test_an_unusable_reply_ends_the_loop_without_evaluating(tmp_path):
    loop, seen = make_loop(tmp_path, results=[[(False, 400)] * 3],
                           replies=["not json", reply(("README.md", "x"))])
    state = loop.run()
    assert state["stopped"] == "reflection produced no applicable edit"
    assert [v for v, _ in seen if v.startswith("v")] == ["v0"]


def test_reflect_only_writes_the_next_version_and_resume_continues(tmp_path):
    loop, _ = make_loop(tmp_path, results=[[(False, 400)] * 3],
                        replies=[reply(("memory/lift_pot.md", "lesson"))], reflect_only=True)
    state = loop.run()
    assert "reflect-only" in state["stopped"] and len(state["rounds"]) == 1
    assert (tmp_path / "exp/versions/v1/memory/lift_pot.md").read_text().strip() == "lesson"
    assert (tmp_path / "exp/versions/v1/patch.json").is_file()

    resumed, _ = make_loop(tmp_path, results=[[(True, 50)] * 3],
                           replies=[reply(("memory/lift_pot.md", "lesson2"))], max_rounds=1)
    assert resumed.run()["best"] == "v1"


def test_sequential_rsi_runs_one_seed_per_round_and_rolls_back(tmp_path):
    seeds = [10, 20, 30, 40, 50]
    outcomes = [(False, 400), (True, 200), (False, 400), (True, 150), (True, 180)]
    replies = [
        reply(("prompts/check.md", "good edit")),     # v1 (for seed 20) -> succeeds, becomes best
        reply(("prompts/check.md", "bad edit")),      # v2 (for seed 30) -> fails, rolled back to v1
        reply(("skills/general.md", "faster tip")),   # v3 (from v1, for seed 40) -> succeeds faster, becomes best
        reply(("memory/lift_pot.md", "final note")),  # v4 (from v3, for seed 50) -> succeeds slower, best stays v3
    ]
    seen_seeds = []

    def evaluate_seed(version, seed, version_dir, eval_dir):
        seen_seeds.append((version, seed))
        ok, steps = outcomes[len(seen_seeds) - 1]
        run = tmp_path / "seq_runs" / version
        (run / "eval").mkdir(parents=True)
        ep = {"seed": seed, "success": ok, "steps": steps, "step_budget": 400,
              "elapsed_s": 50.0, "termination": "task_success" if ok else "task_horizon_exhausted",
              "inferences": []}
        (run / "eval" / "summary.json").write_text(json.dumps({"episodes": [ep]}))
        return run

    loop = SequentialRSILoop(
        experiment_dir=tmp_path / "seq_exp", task="lift_pot", instruction="Lift", seeds=seeds,
        evaluate_seed=evaluate_seed, reflect=lambda *_: replies.pop(0), log=lambda m: None)
    state = loop.run()
    assert seen_seeds == [("v0", 10), ("v1", 20), ("v2", 30), ("v3", 40), ("v4", 50)]
    assert [r["status"] for r in state["rounds"]] == ["baseline", "accepted", "rejected", "accepted", "rejected"]
    assert state["best"] == "v3"
    # v3 branched from v1 (good edit), NOT from rejected v2 (bad edit)
    assert (tmp_path / "seq_exp/versions/v3/prompts/check.md").read_text().strip() == "good edit"
    assert "Total: **3/5**" in loop.report()
