"""Frozen trial selection, physical routing and paired statistics."""

import itertools
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from application.behavioral_eval import completed_group, group_identity, read_rows
from application.behavioral_trials import catalog, panels
from hierarchical.behavioral_selector import BehavioralSelector
from hierarchical.selectors import RandomSelector
from marl_race.analysis.behavioral import comparisons, continuation
from utils.artifacts import json_digest


def test_relative_lap_results_require_current_scorer(tmp_path):
    protocol = {"trials": []}
    folder = tmp_path / "evaluation"
    folder.mkdir()
    for group in ("C", "D-P1", "E-P0", "F", "G0-1-P1", "A-P0", "B-P1"):
        legacy = {"protocol": json_digest(protocol), "seed": 42, "group": group}
        current = group_identity(protocol, group, 42)
        if group in ("A-P0", "B-P1"):
            assert current == legacy
        else:
            assert current != legacy
    path = folder / "C.json"
    info = group_identity(protocol, "C", 42)
    path.write_text(json.dumps(info))
    assert completed_group(tmp_path, protocol, "C", 42) == {}
    del info["relative_lap_version"]
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Incompatible group C"):
        completed_group(tmp_path, protocol, "C", 42)


def test_physical_routing():
    def obs(speed, curve):
        x = np.zeros(158)
        x[108] = speed / 20
        x[118 : 118 + len(curve)] = curve
        x[138:] = 2
        return x

    router = BehavioralSelector()
    assert router.select(observation=obs(9, [])) == 0
    assert router.select(observation=obs(4, [])) == 1
    assert router.select(observation=obs(4, [0] * 14 + [0.25] * 6)) == 1
    assert router.select(observation=obs(4, [0.08] * 4)) == 3
    assert router.select(observation=obs(4, [0.16] * 12)) == 4
    assert router.select(observation=obs(4, [0.21, 0.21])) == 4
    assert router.select(observation=obs(4, [0.13, 0.13, 0, -0.13, -0.13])) == 5
    assert router.select(observation=obs(4, [0.08, -0.08] * 5)) == 1
    assert router.select(observation=obs(9, [0] * 13 + [0.32] * 2)) == 2
    assert router.braking_distance == 7
    assert router.select(observation=obs(5.3, [0.32] * 2)) == 2
    assert router.select(observation=obs(5.1, [0.32] * 2)) == 4
    assert router.select(observation=obs(7, [0] * 12 + [0.5] * 2)) == 0
    with pytest.raises(TypeError):
        router.select(metadata={})


def test_random_routing():
    def draw(seed):
        router = RandomSelector(6, seed)
        return [router.select() for _ in range(100)]

    stream = draw(42)
    assert stream == draw(42) and stream != draw(43)
    assert set(stream) == set(range(6)) and any(x == y for x, y in itertools.pairwise(stream))


def test_panels():
    rows = list(panels(catalog(), False))
    assert all(m["split"] == "final_test" for _, _, (m, *_) in rows)
    sections = [s for group, _, (_, s, _, _) in rows if group == "A"]
    assert len({s["section_id"] for s in sections}) == 150
    assert set(Counter((s["skill"], s["severity_bin"]) for s in sections).values()) == {10}
    pairs = [(a["section_id"], b["section_id"]) for g, _, (_, a, b, d) in rows if g == "B"]
    assert len(set(pairs)) == len(pairs) == 176


def test_matched_inference():
    rows = []
    for policy in ["H1-P0", "P2"]:
        for seed in (42, 43):
            for m in (0, 1):
                for start in range(3):
                    success = policy == "H1-P0" or m == 0
                    rows.append(
                        {
                            "policy": policy,
                            "training_seed": seed,
                            "map": m,
                            "trial": start,
                            "initial": str(start),
                            "label": "balanced",
                            "success": success,
                            "time": (9 if policy == "H1-P0" else 10) if success else None,
                        }
                    )
    result = next(comparisons(pd.DataFrame(rows)))
    assert result["difference_pp"] == 50 and result["seed_sd_pp"] == 0
    assert result["map_lower_pp"] == 0 and result["map_upper_pp"] == 100
    assert result["paired_successes"] == 6 and result["relative_time_pct"] == pytest.approx(-10)
    assert result["improvement_vs_p2_pct"] == pytest.approx(10)
    rows[0]["initial"] = "different"
    with pytest.raises(ValueError, match="Unpaired"):
        next(comparisons(pd.DataFrame(rows)))
    rows = pd.DataFrame(
        [
            {
                "label": "AB",
                "policy": "pair",
                "reached": r,
                "valid": v,
                "success": s,
                "first": r,
                "second": s,
                "failure": None if s else 2 if r else 1,
            }
            for r, v, s in [(False, None, False), (True, False, True), (True, True, False)]
        ]
    )
    row = next(continuation(rows))
    assert row["conditional"] == 0.5 and row["joint"] == pytest.approx(1 / 3)
    assert row["valid_0_success_1"] == row["valid_1_success_0"] == 1


def test_journal(tmp_path):
    row = {"trial": "a", "policy": "P0", "initial": "same"}
    line = json.dumps(dict(row, checksum=json_digest([{}, row]))) + "\n"
    path = tmp_path / "progress"
    jobs = {("a", "P0"): row}
    path.write_text(line + '{"trial":')
    assert read_rows(path, jobs, {}, partial=True) == jobs and path.read_text() == line
    with pytest.raises(ValueError):
        read_rows(path, jobs, {"seed": 44})
    path.write_text(line * 2)
    with pytest.raises(ValueError):
        read_rows(path, jobs, {})
    path.write_text("")
    with pytest.raises(ValueError):
        read_rows(path, jobs, {})


def test_independent_laps(tmp_path, monkeypatch):
    from application.behavioral_eval import POLICIES, expected
    from marl_race.analysis import behavioral

    trial = dict(id="lap", suite="C", initial="start", label="blend", map="track")
    protocol = {"trials": [trial, dict(trial, id="section", suite="A")]}
    assert list(expected(protocol, "E")) == [("lap", f"L{i}") for i in range(1, 6)]
    assert POLICIES["E"] == POLICIES["A"][1:]

    def completed(root, panel, group, seed, backbone):
        return {
            key: dict(t, trial=t["id"], training_seed=seed, policy=policy, success=True,
                      progress=1., time=12. if group == "E" else 9., pace=1., collision=False, timeout=False)
            for key, t in expected(panel, group).items()
            for policy in [key[1]]
        }

    monkeypatch.setattr(behavioral, "completed_group", completed)
    out = behavioral.adapter_report(tmp_path, 42, protocol)
    assert not (tmp_path / "analysis").exists()
    assert len(pd.read_csv(out / "by_map.csv")) == 21
    pairs = pd.read_csv(out / "comparisons.csv")
    pair = pairs.query("a == 'H1-P1' and b == 'L5-P1'").iloc[0]
    assert pair.paired_successes == 1 and pair.relative_time_pct == -25


def test_matched_ppo(tmp_path):
    from application.behavioral_eval import MATCHED_STEPS, expected, matched_path, validate_matched
    from application.behavioral_trials import scenario
    from hierarchical.behavioral import training_allocation

    trial = {"suite": "C", "id": "start"}
    jobs = expected({"trials": [trial, dict(trial, suite="A")]}, "F")
    assert list(jobs) == [("start", f"P{i}-matched") for i in range(3)]
    for _, key in jobs:
        name = key[:2].lower()
        cfg = scenario(name, "behavioral.total_steps=2703360", "checkpoint.milestones=[2703360]",
                       "experiment.seed=42", f"experiment.name={key}-s42")
        assert cfg["experiment"]["total_steps"] == MATCHED_STEPS
        assert training_allocation(cfg, None) == (0, 0)
        budget = cfg["behavioral"]
        assert budget["backbone_steps"] + budget["specialist_steps"]["T"] == MATCHED_STEPS
        metadata = dict(configuration=cfg, algorithm="ppo", adaptation={"lora": None},
                        provenance={"seed": 42}, progress={"environment_steps": MATCHED_STEPS})
        validate_matched(metadata, key, 42)
        with pytest.raises(ValueError):
            validate_matched(metadata, key, 43)
        metadata["progress"]["environment_steps"] += 1
        with pytest.raises(ValueError):
            validate_matched(metadata, key, 42)
        assert matched_path(tmp_path, key) == tmp_path / key / "train/step_2703360.pt"
        milestone = tmp_path / key[:2] / "train/step_2703360.pt"
        milestone.parent.mkdir(parents=True)
        milestone.touch()
        assert matched_path(tmp_path, key) == milestone
