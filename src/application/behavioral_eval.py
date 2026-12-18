"""Compact matched trials using the standard evaluation loop and frozen actors."""

import json
from collections import Counter

import numpy as np
import torch

from application.behavioral_trials import initial_digest, scenario
from env.sections import extension, handoff
from hierarchical.behavioral import SKILLS
from hierarchical.policy import CategoricalActor
from hierarchical.task import HierarchicalTask
from training.evaluation import run_evaluation_episode
from utils.artifacts import file_sha256, json_digest

POLICIES = {
    "A": ["P0", "L1", "L2", "L3", "L4", "L5"],
    "B": ["P0", "pair"],
    "C": ["P0", "P1-18M", "P1-37M"],
    "D": ["G0", "G1", "H1"],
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
            {"interval": 5, "gamma": 0.999, "selector": {"type": kind, "thresholds": g1}},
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


def endpoints(root, bank, group, smoke):
    from contextlib import closing

    from agents.common.checkpoints import read_checkpoint, solo_evaluation_actor
    from core.task_builder import create_race_task
    from training.algorithms import resolve_training_params
    from training.selection import verify_selected_checkpoint

    actors, identity = {}, {}
    if group in ("A", "B"):
        return actors, identity
    run = root / ("P1" if group == "C" else "H1") / "train"
    midpoint = 16 if smoke else 18432000
    files = {"P1-18M": f"step_{midpoint}.pt", "P1-37M": "final.pt"} if group == "C" else {"H1": "final.pt"}

    winner = read_checkpoint(run / "best.pt")["metadata"]
    if not smoke:
        from hierarchical.behavioral_revision import training_checker

        check_revision = training_checker()
        check_revision(winner["provenance"], run)
    verify_selected_checkpoint(
        run, {**winner["configuration"], "_launch": {"run_id": winner["provenance"]["run_id"]}}
    )
    identity["validation_best"] = file_sha256(run / "best.pt")
    for key, file in files.items():
        cp = read_checkpoint(run / file)
        m = cp["metadata"]
        cfg = m["configuration"]
        prov = m["provenance"]
        steps = m["progress"]["environment_steps"]
        if prov["run_id"] != winner["provenance"]["run_id"] or m["selection"]:
            raise ValueError(f"Expected a training milestone from the validation run for {key}")
        if not smoke:
            check_revision(prov, run)
        if prov["seed"] != bank["seed"] or prov["git"]["commit"] != bank["commit"]:
            raise ValueError(f"Incompatible {key} seed or revision")
        identity[key] = {"sha256": cp["_identity"]["sha256"], "steps": steps}
        if not smoke:
            reference = scenario("p1")
            if (
                cfg["maps"]["train"] != reference["maps"]["train"]
                or not cfg["environment"]["epoch_shuffle"]
                or cfg["evaluation"]["map_bundles"] != reference["evaluation"]["map_bundles"]
                or cfg["evaluation"]["selection_strategy"] != "clean_progress_time"
                or cfg["evaluation"]["episodes"] != 24
                or cfg["reward"] != reference["reward"]
            ):
                raise ValueError(f"{key}: mismatched training distribution, reward or selection panel")
        if key == "H1":
            budget = 80 if smoke else 12288000
            h = cfg["hierarchical"]
            if (
                h["bank"] != bank
                or h["interval"] != 5
                or h["gamma"] != 0.999
                or h["preview"]["enabled"]
                or not budget <= steps < budget + 5 * prov["collector"]["effective_frames_per_batch"]
                or cfg["experiment"]["total_steps"] != budget
            ):
                raise ValueError(
                    "H1 requires the first completed collection boundary at budget and the original bank"
                )
            actor = CategoricalActor(167, 6, m["network"])
            actor.load_state_dict(cp["models"]["actor"])
            actors[key] = actor.eval()
        else:
            if (
                steps != midpoint * (1 if key == "P1-18M" else 2)
                or cfg["experiment"]["total_steps"] != 2 * midpoint
            ):
                raise ValueError(f"Not exact P1 milestone {key}")
            base = scenario("p1")
            params = resolve_training_params(base["agents"][AID], base)
            params["device"] = "cpu"
            with closing(create_race_task(base)) as task:
                actors[key] = solo_evaluation_actor(cp, task.spec, params, AID).actor
    return actors, identity


def expected(protocol, group):
    cases = [t for t in protocol["trials"] if t["suite"] == ("C" if group == "D" else group)]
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


def evaluate(root, protocol, group, seed, *, traces=False, routing_rep=0):
    import fcntl
    from contextlib import closing
    from itertools import groupby

    from application.behavioral_trials import catalog, task_for
    from core.configuration import PROJECT_ROOT
    from core.provenance import source_revision
    from hierarchical.bank import AdapterBank
    from hierarchical.behavioral import load_bank
    from training.routing_export import _default
    from utils.artifacts import atomic_json

    inv = catalog()
    manifest = load_bank(root / "bank/manifest.json", seed)
    smoke = protocol["smoke"]
    revision = source_revision(PROJECT_ROOT, require_clean=not smoke)
    if (
        manifest["smoke"] != smoke
        or manifest["commit"] != revision["commit"]
        or inv.digest != protocol["inventory"]
        or manifest["inventory"] != inv.digest
    ):
        raise ValueError("Revision, manifest or smoke namespace changed")
    bank = AdapterBank(manifest)
    before = {k: v.clone() for k, v in bank.state_dict().items()}
    actors, files = endpoints(root, manifest, group, smoke)
    folder = root / "evaluation"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = expected(protocol, group)
    if routing_rep:
        if group != "D":
            raise ValueError("Routing repeats require D")
        jobs = {k: v for k, v in jobs.items() if k[1] == "G0"}
        group = f"G0-{routing_rep}"
    info = {
        "protocol": json_digest(protocol),
        "bank": manifest["digest"],
        "revision": manifest["commit"],
        "seed": seed,
        "files": files,
        "group": group,
        "traces": traces,
    }
    path = folder / f"{group}.jsonl"
    meta = path.with_suffix(".json")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not meta.exists():
            atomic_json(meta, info, freeze=True)
        if info != json.loads(meta.read_text()):
            raise ValueError("Incompatible result group")
        prior = read_rows(path, jobs, info, partial=True)
        pending = [k for k in jobs if k not in prior]
        with path.open("a") as out:
            for panel, keys in groupby(pending, key=lambda k: jobs[k]["panel"]):
                with closing(task_for(panel)[0]) as task:
                    for key in keys:
                        t, policy = jobs[key], key[1]
                        trace = (
                            []
                            if traces and t.get("representative") and policy in ("P1-37M", "G1", "H1")
                            else None
                        )
                        row = episode(
                            task, t, policy, bank, actors, inv, seed, protocol["g1"], trace, routing_rep
                        )
                        if trace is not None:
                            row["trace"] = f"{t['id']}-{policy}.npz"
                            np.savez_compressed(folder / row["trace"], trajectory=np.array(trace))
                            row["trace_sha256"] = file_sha256(folder / row["trace"])
                        row = json.loads(json.dumps(row, default=_default, allow_nan=False))
                        row["checksum"] = json_digest([info, row])
                        print(json.dumps(row), file=out, flush=True)
        read_rows(path, jobs, info)
    if any(not torch.equal(before[k], v) for k, v in bank.state_dict().items()):
        raise RuntimeError("Evaluation mutated the bank")
    return {"group": group, "completed": len(pending), "skipped": len(prior)}
