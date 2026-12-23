"""Compact matched trials using the standard evaluation loop and frozen actors."""

import json
from collections import Counter

import numpy as np
import torch

from application.behavioral_trials import initial_digest, scenario
from env.rolling import RELATIVE_LAP_VERSION
from env.sections import extension, handoff
from hierarchical.behavioral import SKILLS, short_checkpoint
from hierarchical.policy import CategoricalActor
from hierarchical.task import HierarchicalTask
from training.evaluation import run_evaluation_episode
from utils.artifacts import file_sha256, json_digest

MATCHED_STEPS = 2_703_360
FLAT_GROUPS = ("C", "F")
SPECIALISTS = [f"L{i}" for i in range(1, len(SKILLS) + 1)]
POLICIES = {
    "A": ["base", *SPECIALISTS],
    "B": ["base", "pair"],
    "C": ["P0-short", "P1-short", "P0", "P1", "P2"],
    "D": ["G0", "G1", "H1"],
    "E": SPECIALISTS,
    "F": ["P0-matched", "P1-matched", "P2-matched"],
}
AID = "car_0"


def setup_pair(sec, trial, inv):
    """Use the original coordinate throughout. Delay terminal evaluation to the second exit."""
    m, b = inv.ids[trial["second"]]
    first = sec.end
    sec.end = trial["offset"] + b["length_m"]
    sec.goal = sec.end + extension(m, b, sec.cfg["exit_m"][b["skill"]])
    sec.distance = sec.goal - sec.initial
    sec.reference = sec.profile.duration(sec.s, sec.distance)
    sec.timeout = (
        max(
            sec.cfg["timeout"]["minimum_s"],
            sec.cfg["timeout"]["multiplier"] * sec.profile.duration(sec.s, first - sec.initial),
        )
        + 0.25
    )
    return first


def switch(sec):
    _, _, vx, vy, heading = sec.previous
    p = sec.profile
    checks = handoff(sec.cfg["handoff"], sec.skill, heading, vx, vy, p.at(sec.s, p.speed), sec.limit)
    sec.timeout = sec.elapsed + max(
        sec.cfg["timeout"]["minimum_s"], sec.cfg["timeout"]["multiplier"] * p.duration(sec.s, sec.goal - sec.x)
    )
    return all(checks["checks"].values())


def labels(m, s):
    if not m:
        return ["unannotated"]
    return sorted(
        {a["skill"] for a in m["sections"] if (s - a["start_m"]) % m["length_m"] < a["length_m"]}
    ) or ["other"]


@torch.no_grad()
def episode(task, t, policy, bank, actors, inv, seed, g1, trace=None, routing_rep=0):
    pair = t["suite"] == "B"
    sec = task.env.section
    if sec:
        sec.skill = t["panel"]
    row = {
        "trial": t["id"],
        "suite": t["suite"],
        "map": t["map"],
        "label": t["label"],
        "policy": policy,
        "training_seed": seed,
        "initial": t["initial"],
        "seed": t["seed"],
    }
    routed = policy in POLICIES["D"]
    if routed:
        kind = {"G0": "random", "G1": "behavioral", "H1": "learned"}[policy]
        task = HierarchicalTask(
            task,
            bank,
            {"interval": 5, "gamma": 0.9995, "selector": {"type": kind, "thresholds": g1}},
            evaluation=True,
        )
    usage = Counter()
    first = None
    handoff_state = None

    def start(_snapshot):
        nonlocal first
        initial_digest(task, t)
        if policy == "G0":
            row["routing_seed"] = int(json_digest([seed, t["id"], routing_rep])[:16], 16)
            task.selector_seed = row["routing_seed"]
            task.selector = task._make_selector(task.selector_seed)
        if pair:
            first = setup_pair(sec, t, inv)
            row.update(first=False, reached=False, valid=None, actual=None, nominal=first, switch_step=None)

    def actions(ids, obs):
        nonlocal handoff_state
        if handoff_state is not None:
            car = task.env.sim.agents[0]
            if not np.array_equal(handoff_state, np.r_[car.physics_state, car.control_reference]):
                raise RuntimeError("Vehicle or actuator state changed between stages")
            handoff_state = None
        if policy in ("G0", "G1"):
            return {AID: np.zeros(1, dtype=np.int64)}
        if policy == "pair":
            skill = t["label"][int(row["reached"])]
            actor = bank.actors[SKILLS.index(skill) + 1]
        elif policy in actors:
            actor = actors[policy]
        else:
            actor = bank.actors[POLICIES["A"].index(policy)]
        return {AID: actor.get_action(torch.as_tensor(obs[AID])[None], deterministic=True)[0][0].numpy()}

    def observe(step):
        nonlocal handoff_state
        active = task.executor.state.active if routed else -1
        if routed:
            s = step.before.infos[AID]["centerline"]["s"]
            for key in labels(inv.maps.get(t["map"]), s):
                usage[key, active] += 1
        if trace is not None:
            state = task.env.sim.agents[0].physics_state
            trace.append([step.after.physics_steps, *state[:2], state[3], active])
        if pair and sec.x >= first:
            row["first"] = True
            n = step.after.physics_steps
            if not row["reached"] and n % 5 == 0 and not step.after.episode_done and sec.x < sec.end:
                car = task.env.sim.agents[0]
                handoff_state = np.r_[car.physics_state, car.control_reference]
                row.update(reached=True, valid=switch(sec), actual=sec.x, switch_step=n)
                sec.skill = t["label"][1]
                sec.prepare_quality()
        return False

    try:
        result = run_evaluation_episode(
            task,
            actions,
            episode=0,
            seed=t["seed"],
            reset_options=t["options"],
            on_reset=start,
            stop_after_ll=observe,
            include_rewards=False,
        )
    finally:
        if sec:
            sec.skill = t["panel"]
    record = result.record
    if sec:
        row.update(
            reason=sec.reason or "truncated",
            success=sec.reason == "success",
            completed=sec.exit is not None,
            progress=sec.progress,
            traversal_s=sec.arrival if sec.reason == "success" else None,
        )
        if pair:
            row["success"] &= row["reached"]
            row.update(
                second=row["completed"] and row["reached"],
                failure=None if row["success"] else (2 if row["reached"] else 1),
            )
            if sec.arrival is not None and not row["reached"]:
                row["reason"] = "missed_handoff"
    else:
        lap = task.env.relative_lap
        clean = record["strict_clean_finish"]
        row.update(
            reason=record["agents"][AID]["terminal_reason"],
            success=clean,
            progress=lap.distance / lap.length,
            time=task.env.current_time if clean else None,
            pace=record["reference_relative_pace"],
            timeout=record["agents"][AID]["timeout"],
            collision=record["collision_observed"],
        )
        if routed:
            row.update(
                counts=task.execution_counts.tolist(),
                switches=task.executor.state.switches,
                distance=task.distance,
                macros=task.episode_hl,
                exposure={k: [usage[k, i] for i in range(6)] for k in sorted({k for k, _ in usage})},
            )
            if sum(row["counts"]) != task.episode_ll or task.episode_hl != (task.episode_ll + 4) // 5:
                raise ValueError("K=5 routing accounting error")
    return row


def matched_path(root, policy):
    # Prefer the full run's milestone. Older V4 seeds may require an isolated rerun.
    step = f"step_{MATCHED_STEPS}.pt"
    path = root / policy.removesuffix("-matched") / "train" / step
    return path if path.exists() else root / policy / "train" / step


def matched_identity(root):
    return {key: file_sha256(matched_path(root, key)) for key in POLICIES["F"]}


def validate_matched(metadata, key, seed):
    config = metadata["configuration"]
    base = key.removesuffix("-matched")
    if (metadata["progress"]["environment_steps"] != MATCHED_STEPS
            or metadata["provenance"]["seed"] != seed or config["experiment"]["seed"] != seed
            or metadata["algorithm"] != "ppo" or metadata["adaptation"]["lora"] is not None
            or config["maps"]["train"] != scenario(base.lower())["maps"]["train"]):
        raise ValueError(f"Wrong policy, distribution, seed or budget for {key}")


def endpoints(root, group, backbone, seed=None, identities=None):
    """Share the two backbone milestones and three flat validation winners across banks."""
    from contextlib import closing

    from agents.common.checkpoints import read_checkpoint, solo_evaluation_actor
    from core.task_builder import create_race_task
    from training.algorithms import resolve_training_params

    actors = {}
    if group in FLAT_GROUPS:
        cfg = scenario("p0")
        params = resolve_training_params(cfg["agents"][AID], cfg)
        params["device"] = "cpu"
        with closing(create_race_task(cfg)) as task:
            for key in POLICIES[group]:
                run = root / key.removesuffix("-short") / "train"
                if group == "F":
                    cp = read_checkpoint(matched_path(root, key), expected_sha256=identities[key])
                    validate_matched(cp["metadata"], key, seed)
                else:
                    cp = short_checkpoint(run)[1] if key.endswith("-short") else read_checkpoint(run / "best.pt")
                actors[key] = solo_evaluation_actor(cp, task.spec, params, AID).actor
    elif group == "D":
        cp = read_checkpoint(root / f"H1-{backbone}/train/best.pt")
        actor = CategoricalActor(167, 6, cp["metadata"]["network"])
        actor.load_state_dict(cp["models"]["actor"])
        actors["H1"] = actor.eval()
    return actors


def expected(protocol, group):
    cases = [t for t in protocol["trials"] if t["suite"] == ("C" if group in ("D", "E", "F") else group)]
    jobs = {(t["id"], policy): t for t in cases for policy in POLICIES[group]}
    if len(jobs) != len(cases) * len(POLICIES[group]):
        raise ValueError("Duplicate protocol trial")
    return jobs


def read_rows(path, jobs, identity, *, partial=False):
    rows = {}
    if path.exists():
        with path.open("rb+" if partial else "rb") as f:
            while line := f.readline():
                if partial and not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
                row = json.loads(line)
                key = (row["trial"], row["policy"])
                checksum = row.pop("checksum")
                if (
                    key in rows
                    or key not in jobs
                    or row["initial"] != jobs[key]["initial"]
                    or checksum != json_digest([identity, row])
                ):
                    raise ValueError(f"Duplicate, changed or incompatible row {key}")
                if "trace" in row and file_sha256(path.parent / row["trace"]) != row["trace_sha256"]:
                    raise ValueError(f"Changed trajectory {key}")
                rows[key] = row
    if not partial and rows.keys() != jobs.keys():
        raise ValueError(f"{path}: missing {len(jobs) - len(rows)} trials")
    return rows


def group_identity(protocol, name, seed):
    info = {"protocol": json_digest(protocol), "seed": seed, "group": name}
    # Full laps, including routing repeats, share the same scoring contract.
    # Section and handoff trials do not use RelativeLap.
    if name.split("-", 1)[0] not in ("A", "B"):
        info["relative_lap_version"] = RELATIVE_LAP_VERSION
    return info


def completed_group(root, protocol, group, seed, backbone=None):
    name = f"{group}-{backbone}" if backbone else group
    meta = root / "evaluation" / f"{name}.json"
    info = json.loads(meta.read_text())
    expected_info = group_identity(protocol, name, seed)
    if any(info.get(key) != value for key, value in expected_info.items()):
        raise ValueError(f"Incompatible group {name}. Re-evaluate in a fresh output directory.")
    if group == "F" and info["checkpoints"] != matched_identity(root):
        raise ValueError("Changed matched PPO checkpoints")
    if group == "E":
        from hierarchical.behavioral import load_bank

        if info["bank"] != load_bank(root / f"bank-{backbone}/manifest.json", seed)["digest"]:
            raise ValueError(f"Changed bank for {name}")
    return read_rows(meta.with_suffix(".jsonl"), expected(protocol, group), info)


def evaluate(root, protocol, group, seed, *, backbone="P0", traces=False, routing_rep=0):
    import fcntl
    from contextlib import closing
    from itertools import groupby

    from application.behavioral_trials import catalog, task_for
    from hierarchical.bank import AdapterBank
    from hierarchical.behavioral import load_bank
    from training.routing_export import _default
    from utils.artifacts import atomic_json

    independent = group == "E"
    if independent or group == "F":
        # Fail before simulation if the existing V4 panel cannot be paired.
        completed_group(root, protocol, "C", seed)
        if independent:
            completed_group(root, protocol, "D", seed, backbone)
    inv = catalog()
    bank = None
    if group not in FLAT_GROUPS:
        manifest = load_bank(root / f"bank-{backbone}/manifest.json", seed)
        bank = AdapterBank(manifest)
    identities = matched_identity(root) if group == "F" else None
    actors = endpoints(root, group, backbone, seed, identities)
    folder = root / "evaluation"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = expected(protocol, group)
    if routing_rep:
        if group != "D":
            raise ValueError("Routing repeats require D")
        jobs = {k: v for k, v in jobs.items() if k[1] == "G0"}
        group = f"G0-{routing_rep}"
    if bank is not None:
        group = f"{group}-{backbone}"
    info = group_identity(protocol, group, seed)
    info["traces"] = traces
    if identities:
        info["checkpoints"] = identities
    if independent:
        info["bank"] = manifest["digest"]
    path = folder / f"{group}.jsonl"
    meta = path.with_suffix(".json")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not meta.exists():
            atomic_json(meta, info, freeze=True)
        if info != json.loads(meta.read_text()):
            raise ValueError(f"Incompatible result group {group}. Use a fresh output directory.")
        prior = read_rows(path, jobs, info, partial=True)
        pending = [k for k in jobs if k not in prior]
        with path.open("a") as out:
            for panel, keys in groupby(pending, key=lambda k: jobs[k]["panel"]):
                with closing(task_for(panel)[0]) as task:
                    for key in keys:
                        t, policy = jobs[key], key[1]
                        trace = (
                            []
                            if traces and t.get("representative") and policy in ("P2", "G1", "H1")
                            else None
                        )
                        row = episode(
                            task, t, policy, bank, actors, inv, seed, protocol["g1"], trace, routing_rep
                        )
                        if trace is not None:
                            row["trace"] = f"{t['id']}-{group}-{policy}.npz"
                            np.savez_compressed(folder / row["trace"], trajectory=np.array(trace))
                            row["trace_sha256"] = file_sha256(folder / row["trace"])
                        row = json.loads(json.dumps(row, default=_default, allow_nan=False))
                        row["checksum"] = json_digest([info, row])
                        print(json.dumps(row), file=out, flush=True)
        read_rows(path, jobs, info)
    return {"group": group, "completed": len(pending), "skipped": len(prior)}
