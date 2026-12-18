"""Frozen trial selection, physical routing and paired statistics."""

import itertools
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from application.behavioral_eval import read_rows
from application.behavioral_trials import catalog, design_digest, panels, verify_protocol
from hierarchical.behavioral_selector import BehavioralSelector
from hierarchical.selectors import RandomSelector
from marl_race.analysis.behavioral import comparisons, continuation
from utils.artifacts import json_digest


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
    for policy in ["H1", "G0", "G1", "P0", "P1-18M", "P1-37M"]:
        for seed in (42, 43):
            for m in (0, 1):
                for start in range(3):
                    success = policy == "H1" or m == 0
                    rows.append(
                        {
                            "policy": policy,
                            "training_seed": seed,
                            "map": m,
                            "trial": start,
                            "label": "balanced",
                            "success": success,
                            "time": (9 if policy == "H1" else 10) if success else None,
                        }
                    )
    result = next(comparisons(pd.DataFrame(rows)))
    assert result["difference_pp"] == 50 and result["seed_sd_pp"] == 0
    assert result["map_lower_pp"] == 0 and result["map_upper_pp"] == 100
    assert result["paired_successes"] == 6 and result["relative_time_pct"] == pytest.approx(-10)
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


def test_trial_design_and_exact_reset_are_independent():
    row = dict(map="track", seed=9, third=0, initial="abc", spawn=0.25, id="one")
    original = {"trials": [row]}
    verify_protocol(original, original)
    for field, value in (("spawn", 0.25000000000000006), ("initial", "def"), ("id", "two")):
        changed = {"trials": [{**row, field: value}]}
        assert design_digest(original) == design_digest(changed)
        with pytest.raises(ValueError, match="Reset mismatch on track seed=9"):
            verify_protocol(original, changed)
    for field, value in (("seed", 10), ("third", 1), ("map", "other")):
        with pytest.raises(ValueError, match="Trial design changed"):
            verify_protocol(original, {"trials": [{**row, field: value}]})
