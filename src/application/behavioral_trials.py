"""Freeze controller-independent reset identities and geometric continuation pairs."""

from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from core.configuration import PROJECT_ROOT
from core.scenario import load_and_expand_scenario
from core.task_builder import create_race_task
from env.sections import inventory
from hierarchical.behavioral import SKILLS
from hierarchical.behavioral_selector import Thresholds
from marl_race.analysis.statistics import F110_MAPS
from utils.artifacts import json_digest

PAIRS = ["AB", "BS", "BT", "BR", "SA", "SB", "TA", "RA", "RB"]
DATASETS = {"balanced": "skill_balanced", "single": "skill_f110_single", "original": "solo_transfer"}


def scenario(name, *settings):
    return load_and_expand_scenario(f"configs/scenarios/ppo_behavioral_{name}.yaml", overrides=list(settings))


def catalog():
    return inventory(scenario("section")["environment"]["section"]["manifest"])


def candidates(inv):
    """Earliest following onset with substantial remaining core, on the same unwrapped lap."""
    groups = {pair: [] for pair in PAIRS}
    for m, a in inv.ids.values():
        if m["split"] != "final_test":
            continue
        following = []
        for b in m["sections"]:
            offset = (b["start_m"] - a["start_m"]) % m["length_m"]
            gap = offset - a["length_m"]
            # Allow overlapping labels. Budget one full K at vmax plus a metre.
            if (
                offset > 0
                and gap <= 10
                and gap + b["length_m"] >= max(3.32, b["length_m"] / 2)
                and offset + b["length_m"] + 6 < m["length_m"]
            ):
                following.append((offset, b["section_id"], b))
        if following:
            offset, _, b = min(following)
            pair = a["skill"] + b["skill"]
            if pair in groups:
                groups[pair].append((m, a, b, offset))
    return groups


def diverse(pool, n):
    used = Counter()
    directions, levels, gaps = Counter(), Counter(), Counter()
    pool = list(pool)

    def strata(row):
        m, a, b, offset = row
        return (
            m["map_path"],
            a["direction"] or (b and b["direction"]),
            a["severity_bin"],
            int((offset - a["length_m"]) // 2) if b else 0,
        )

    counts = (used, directions, levels, gaps)
    for _ in range(min(n, len(pool))):
        row = min(pool, key=lambda r: (*[c[k] for c, k in zip(counts, strata(r))], r[1]["section_id"]))
        pool.remove(row)
        for c, k in zip(counts, strata(row)):
            c[k] += 1
        yield row


def sections(inv, skill):
    """Match the 30 direction/difficulty slots to distinct maps where possible."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    pool = sorted(
        (k, m["map_path"], s["severity_bin"], s["direction"])
        for k, (m, s) in inv.ids.items()
        if m["split"] == "final_test" and s["skill"] == skill
    )
    maps = sorted({m for _, m, _, _ in pool})
    directions = [None] if skill in "AB" else ["left", "right"]
    slots = [
        (level, d)
        for level in ("low", "medium", "high")
        for d in directions
        for _ in range(10 // len(directions))
    ]
    # A primary column per map, plus costly fallback columns for unmatched slots.
    costs = np.full((30, len(maps) + 30), 2)
    for i, (level, d) in enumerate(slots):
        for _, m, level_name, direction in pool:
            if (level_name, direction) == (level, d):
                costs[i, maps.index(m)] = 0
        costs[i, len(maps) + i] = 1
    used = set()
    for i, j in zip(*linear_sum_assignment(costs)):
        key = next(
            k
            for k, m, level_name, d in pool
            if k not in used and (level_name, d) == slots[i] and (j >= len(maps) or m == maps[j])
        )
        used.add(key)
        yield (*inv.ids[key], None, 0)


def panels(inv, smoke):
    for skill in SKILLS:
        for i, row in enumerate(sections(inv, skill)):
            if not smoke or i % 10 == 0:
                yield "A", skill, row
    for pair, pool in candidates(inv).items():
        if smoke and pair == "AB":
            yield "B", pair, min(pool, key=lambda r: r[1]["length_m"])
            continue
        for row in diverse(pool, 1 if smoke else 20):
            yield "B", pair, row


def task_for(panel):
    if panel in DATASETS:
        cfg = scenario("p1", "maps=" + DATASETS[panel])
        maps = sorted(F110_MAPS) if panel == "original" else cfg["maps"]["final_test"]
        if len(set(maps)) != {"balanced": 89, "single": 12, "original": 8}[panel] or not set(maps) <= set(
            cfg["maps"]["final_test"]
        ):
            raise ValueError(f"Unexpected {panel} membership")
    else:
        cfg = scenario("section", "environment.section.skill=" + panel)
        maps = cfg["maps"]["final_test"]
        cfg["environment"]["section"]["split"] = "final_test"
    cfg["environment"].update(map_bundles_eval=maps, epoch_shuffle=False, map_pick="round_robin")
    return create_race_task(cfg, mode="eval"), maps


def reset(task, trial):
    snap = task.reset(seed=trial["seed"], options=trial["options"])
    return snap, initial_digest(task, trial)


def initial_digest(task, trial):
    env = task.env
    car = env.sim.agents[0]
    # Freeze the actual simulator and actuator state, independent of inference.
    state = {
        "physics": car.physics_state.tolist(),
        "mu": float(env.params["mu"]),
        "controls": car.control_reference.tolist(),
        "map": str(env.yaml_path.resolve().relative_to(PROJECT_ROOT)),
    }
    digest = json_digest(state)
    if Path(state["map"]).stem != Path(trial["map"]).stem or trial.get("initial", digest) != digest:
        raise ValueError(f"Initial state mismatch on {trial}")
    return digest


def protocol(smoke=False):
    inv = catalog()
    trials = []
    rows = list(panels(inv, smoke))
    for skill in SKILLS:
        with closing(task_for(skill)[0]) as task:
            for suite, label, (m, a, b, offset) in rows:
                if label[0] != skill:
                    continue
                trial = {
                    "suite": suite,
                    "panel": skill,
                    "label": label,
                    "map": m["map_path"],
                    "severity": a["severity_bin"],
                    "options": {"section_id": a["section_id"]},
                    "seed": 30042 + len(trials),
                }
                if b:
                    trial.update(second=b["section_id"], offset=offset)
                for _ in range(50):
                    try:
                        _, trial["initial"] = reset(task, trial)
                        break
                    except RuntimeError as exc:
                        if "Exhausted rolling starts" not in str(exc):
                            raise
                        trial["seed"] += 1000
                else:
                    raise ValueError(f"No valid reset for {trial}")
                trials.append(trial)
    for dataset, kind in enumerate(DATASETS):
        task, maps = task_for(kind)
        with closing(task):
            for index, bundle in enumerate(maps[:1] if smoke else maps):
                found = set()
                for attempt in range(100):
                    trial = {
                        "suite": "C",
                        "panel": kind,
                        "label": kind,
                        "map": bundle,
                        "options": {"map_episode_index": index},
                        "seed": 100000 + dataset * 100000 + index * 100 + attempt,
                    }
                    _, trial["initial"] = reset(task, trial)
                    lap = task.env.relative_lap
                    third = int(3 * lap.spawn_s / lap.length)
                    if third in found:
                        continue
                    found.add(third)
                    trial.update(
                        third=third,
                        spawn=lap.spawn_s,
                        representative=kind == "balanced" and index in (0, 30, 60) and third == 1,
                    )
                    trials.append(trial)
                    if len(found) == 3:
                        break
                if found != {0, 1, 2}:
                    raise ValueError(f"Incomplete thirds for {bundle}")
    for t in trials:
        t["id"] = json_digest(t)[:20]
    return {
        "version": "behavioral-final.v1",
        "smoke": smoke,
        "inventory": inv.digest,
        "eligible": {k: len(v) for k, v in candidates(inv).items()},
        "g1": asdict(Thresholds()),
        "trials": trials,
    }


# Independent of the runtime's floating point reset values. Includes ordered
# map IDs, reset options, seeds, thirds, transitions, inventory and G1 settings.
DESIGN_V1 = "764378e9b56fbcaee00db3a023b15f1e8cc453beb51cadbe76139da537f7c0b0"


def design_digest(p):
    trials = [
        {key: value for key, value in t.items() if key not in ("initial", "spawn", "id")}
        for t in p["trials"]
    ]
    return json_digest({**p, "trials": trials})


def verify_protocol(expected, actual):
    if design_digest(expected) != design_digest(actual):
        raise ValueError("Trial design changed: check maps, seeds, options, thirds and settings")
    for old, new in zip(expected["trials"], actual["trials"], strict=True):
        if old != new:
            fields = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
            raise ValueError(
                f"Reset mismatch on {old['map']} seed={old['seed']} fields={fields} "
                f"spawn={old.get('spawn')} vs {new.get('spawn')}"
            )
    if json_digest(expected) != json_digest(actual):
        raise ValueError("Exact protocol digest changed")


def describe(p):
    return {
        "digest": json_digest(p),
        "design": design_digest(p),
        "inventory": p["inventory"],
        "lap_spawns": json_digest([t["spawn"] for t in p["trials"] if t["suite"] == "C"]),
        "lap_states": json_digest([t["initial"] for t in p["trials"] if t["suite"] == "C"]),
        "eligible": p["eligible"],
        "g1": json_digest(p["g1"]),
        "counts": dict(Counter(t["label"] for t in p["trials"])),
        "suites": {s: json_digest([t for t in p["trials"] if t["suite"] == s]) for s in "ABC"},
    }


def diagnose(split="train"):
    """Matched reflected inputs offline only. Labels are joined after routing."""
    import numpy as np

    from hierarchical.behavioral_selector import BehavioralSelector
    from utils.centerline import project_to_centerline

    cfg = scenario("p1")
    inv = catalog()
    bundles = cfg["maps"][split]
    # Include linked maneuvers as well as the early single-family map blocks.
    maps = [bundles[i] for i in np.linspace(0, len(bundles) - 1, 24 if split == "train" else 6, dtype=int)]
    cfg["environment"].update(map_bundles_eval=maps, epoch_shuffle=False, map_pick="round_robin")
    counts = Counter()
    by = {k: Counter() for k in SKILLS + "-"}
    distances = []
    activations = []
    switches = negative = inconsistent = 0
    with closing(create_race_task(cfg, mode="eval")) as task:
        for i, bundle in enumerate(maps):
            snap = task.reset(seed=900 + i, options={"map_episode_index": i})
            obs = snap.observations["car_0"].copy()
            geometry = task.env._track_preview_geometry
            m = inv.maps[bundle]
            for speed in (2.0, 6.0, 9.28):
                router, mirror = BehavioralSelector(), BehavioralSelector()
                obs[108:118] = [speed / 20, 0, 0, 0, 0, 0, 0, 0, speed / (400 * 0.058), speed / (400 * 0.058)]
                for pos in geometry.points[:: max(1, round(speed * 0.25 / 0.3))]:
                    preview = geometry.preview(pos, 20, spacing=0.5)
                    obs[118:138] = preview["curvature"]
                    obs[138:] = preview["width"]
                    previous = router.previous
                    choice = router.select(observation=obs)
                    reflected = obs.copy()
                    reflected[118:138] *= -1
                    reflected[:108] = obs[107::-1]
                    inconsistent += int(mirror.select(observation=reflected) != choice)
                    counts[choice] += 1
                    if choice == 2:
                        distances.append(router.braking_distance)
                        if previous != 2:
                            activations.append(router.braking_distance)
                    negative += int(router.margin < 0)
                    switches += int(previous is not None and previous != choice)

                    s = project_to_centerline(geometry.projection_geometry, pos, 0.0).arc_length
                    families = {
                        a["skill"] for a in m["sections"] if (s - a["start_m"]) % m["length_m"] < a["length_m"]
                    }
                    for k in families or {"-"}:
                        by[k][choice] += 1
    n = sum(counts.values())
    return {
        "samples": n,
        "counts": dict(counts),
        "by_family": {k: dict(v) for k, v in by.items()},
        "braking_onsets": len(activations),
        "braking_activation_m": float(np.mean(activations)) if activations else None,
        "braking_distance_m": float(np.mean(distances)) if distances else None,
        "negative_fraction": negative / n,
        "switches_per_decision": switches / (n - 3 * len(maps)),
        "backbone": counts[0] / n,
        "mirror_disagreements": inconsistent,
        "fingerprint": json_digest(asdict(Thresholds())),
    }
