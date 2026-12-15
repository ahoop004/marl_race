"""Offline P1 selection benchmark. One array task owns all three repetitions."""
import argparse
import csv
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import sys
import time
import traceback

import launch_experiment as native

SCENARIO = Path("scenarios/ppo_p1.yaml")
COUNTS = (1, 2, 4, 8, 12, 16)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def scenario(smoke):
    from training.evaluation_config import resolve_evaluation_protocol
    config = native.load_and_expand_scenario(str(SCENARIO))
    config["environment"]["render"] = False
    config["wandb"]["enabled"] = False
    protocol = resolve_evaluation_protocol(config, "selection")
    maps = protocol["map_bundles"]
    if ((protocol["seed"], protocol["episodes"], protocol["max_steps"]) != (10042, 80, 8000)
            or len(set(maps)) != 8 or len(maps) != 8 or set(maps) & set(config["maps"]["final_test"])
            or config["_configuration"]["choices"]["reward"] != "unified"):
        raise ValueError("Unexpected P1 validation protocol")
    config["environment"]["map_bundles_eval"] = maps
    if smoke:
        config["evaluation"].update(episodes=8, max_steps=4)
    return config


def inputs(config):
    from core.task_builder import create_race_task
    from training.algorithms import learner_params
    from training.evaluation_pool import configure_cpu
    configure_cpu()
    task = create_race_task(config, scenario_dir=SCENARIO.parent, mode="eval")
    try:
        params = learner_params(config, task.spec, "ppo")
        params.update(device="cpu", compile_networks=False)
        return "ppo", config, SCENARIO.parent, task.spec, params
    finally:
        task.close()


def inspect(path, policy):
    from agents.common.checkpoints import read_checkpoint
    if path.name == "latest.pt" or path.resolve().name == "latest.pt":
        raise ValueError("Choose a final, best or milestone file, never latest.pt")
    snapshot = read_checkpoint(path)
    meta = snapshot["metadata"]
    info = dict(source=str(path.resolve()), sha256=snapshot["_identity"]["sha256"],
                algorithm=meta["algorithm"], adaptation=meta["adaptation"]["method"],
                progress=meta["progress"], run_id=meta["provenance"].get("run_id"))
    try:
        policy.load_for_evaluation(snapshot)
        info["version"] = meta["progress"]["updates"]
    except Exception as exc:
        info["incompatible"] = str(exc)
    return info


def prepare(args):
    from training.algorithms import create_learner
    config = scenario(args.smoke)
    policy = create_learner("ppo", *inputs(config)[-2:], training=False)
    if args.action == "inspect":
        for name in args.paths:
            path = Path(name)
            for file in sorted(path.rglob("*.pt")) if path.is_dir() else [path]:
                if file.name == "latest.pt":
                    continue
                try:
                    print(json.dumps(inspect(file, policy)))
                except Exception as exc:
                    print(file, str(exc), file=sys.stderr)
        return
    counts = args.workers
    if 1 not in counts or len(counts) != len(set(counts)) or not args.checkpoint:
        raise ValueError("Provide --checkpoint LABEL=FILE and unique worker counts including 1")
    pins = {}
    for item in args.checkpoint:
        label, name = item.split("=", 1)
        if not re.fullmatch("[a-zA-Z0-9_-]+", label) or label in pins:
            raise ValueError("Invalid or duplicate label")
        pin = inspect(Path(name).expanduser(), policy)
        if "incompatible" in pin:
            raise ValueError(pin)
        pins[label] = pin
    plan = dict(smoke=args.smoke, hash_trajectory=args.hash_trajectory, pins=pins, config_sha256=digest(config),
                source=native.source_code_sha256(), script=native.sha256(Path(__file__)),
                git=native.source_revision(native.REPO),
                jobs=[dict(label=k, workers=w) for k in pins for w in counts])
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        return
    args.root.mkdir(parents=True, exist_ok=False)
    for label, pin in pins.items():
        dest = args.root / f"{label}.pt"
        shutil.copyfile(pin["source"], dest)
        if native.sha256(dest) != pin["sha256"]:
            raise ValueError(f"Source changed during copy: {label}")
        dest.chmod(0o444)
    write(args.root / "manifest.json", dict(plan=plan, sha256=digest(plan)))


def manifest(root, verify=True):
    data = json.loads((root / "manifest.json").read_text())
    plan = data["plan"]
    if digest(plan) != data["sha256"]:
        raise ValueError("Manifest checksum failed")
    if verify:
        if (plan["source"] != native.source_code_sha256() or plan["script"] != native.sha256(Path(__file__))
                or plan["config_sha256"] != digest(scenario(plan["smoke"]))):
            raise ValueError("Benchmark source or P1 configuration changed")
        for label, pin in plan["pins"].items():
            if native.sha256(root / f"{label}.pt") != pin["sha256"]:
                raise ValueError(f"Pin hash mismatch: {label}")
    return plan


def measure(root, plan, job):
    from training.evaluation_pool import EvaluationPool
    from training.hooks import EvaluationCheckpointHook
    workers, label = job["workers"], job["label"]
    pin = plan["pins"][label]
    affinity = sorted(os.sched_getaffinity(0))
    if min(len(affinity), int(os.getenv("SLURM_CPUS_PER_TASK", len(affinity)))) < workers + 1:
        raise ValueError("Need one CPU per worker plus a coordinator")
    config = scenario(plan["smoke"])
    config["_benchmark_hash_trajectory"] = plan["hash_trajectory"]
    params = inputs(config)
    start = time.perf_counter()
    pool = EvaluationPool(params, workers, rewards=True)
    startup = time.perf_counter()-start
    runs = []
    try:
        for rep in range(3):
            summary, stats = pool.evaluate(root / f"{label}.pt", (pin["sha256"], pin["version"]),
                                           startup if not rep else 0.)
            maps = config["maps"]["selection"]
            rows = summary["episode_results"]
            if ([r["map_id"] for r in rows] != maps * (1 if plan["smoke"] else 10)
                    or [(r["environment_episode"], r["seed"]) for r in rows] !=
                    [(i, 10042+i) for i in range(config["evaluation"]["episodes"])]):
                raise ValueError("Unexpected P1 schedule")
            summary.update(sha256=pin["sha256"], policy_version=pin["version"],
                           score=EvaluationCheckpointHook.selection_score(summary, "clean_progress"))
            runs.append(dict(science=summary, timing=stats))
            print(label, workers, rep, stats)
    finally:
        pool.close()
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")
    return dict(job=job, manifest=digest(plan), runs=runs, node=platform.node(), cpu=cpu, affinity=affinity,
                system=platform.platform(), python=sys.version,
                software={k: version(k) for k in ("torch", "torchrl", "numpy", "numba")},
                slurm={k: v for k, v in os.environ.items() if k.startswith("SLURM_JOB_") or k.startswith("SLURM_ARRAY_")})


def result_path(root, index):
    return root / f"task-{index:03d}" / "result.json"


def run(args, plan):
    if args.index is None or not 0 <= args.index < len(plan["jobs"]):
        raise ValueError("Select a valid --index")
    job = plan["jobs"][args.index]
    path = result_path(args.root, args.index)
    print(path, job)
    if args.dry_run:
        return
    path.parent.mkdir(exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = path.with_name("status.json")
        if status.exists() and not args.resume:
            raise ValueError("Existing task, use --resume")
        if path.exists():
            completed(path, plan, job)
            print("Already complete")
            return
        state = dict(job=job, node=platform.node(), slurm=os.getenv("SLURM_JOB_ID"), start=time.time())
        write(status, dict(state, state="running"))
        try:
            write(path, measure(args.root, plan, job))
        except BaseException:
            write(status, dict(state, state="failed", error=traceback.format_exc()))
            raise
        write(status, dict(state, state="completed"))


def completed(path, plan, job):
    data = json.loads(path.read_text())
    if data["manifest"] != digest(plan) or data["job"] != job or len(data["runs"]) != 3:
        raise ValueError(f"Wrong or incomplete task: {path}")
    return data["runs"]


def differences(a, b, path=""):
    """Exact discrete values, 1e-9 absolute and relative tolerance for floats."""
    if type(a) is type(b) and isinstance(a, dict):
        for key in a.keys() | b.keys():
            if key not in a or key not in b:
                yield f"{path}.{key} missing"
            else:
                yield from differences(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            yield f"{path} lengths {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            yield from differences(x, y, f"{path}[{i}]")
    elif type(a) is not type(b) or (not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
                                   if type(a) is float else a != b):
        yield f"{path}: {a!r} != {b!r}"


def summarize(label, workers, runs, reference):
    times = [run["timing"]["evaluation_wall_seconds"] for run in runs]
    warm = statistics.mean(times[1:])
    speed = statistics.mean(r["timing"]["evaluation_wall_seconds"] for r in reference[1:])/warm
    steps = sum(r["timing"]["evaluation_steps"] for r in runs[1:])
    episodes = sum(r["science"]["episodes"] for r in runs[1:])
    return dict(label=label, workers=workers, mean=statistics.mean(times), median=statistics.median(times),
                std=statistics.stdev(times), cold=times[0], warm=warm, speedup=speed, efficiency=speed/workers,
                steps_per_s=steps/sum(times[1:]), episodes_per_s=episodes/sum(times[1:]),
                **{k: statistics.mean(r["timing"]["evaluation_"+k] for r in runs[1:])
                   for k in ("cpu_seconds", "imbalance", "peak_rss_kib")},
                **{k: runs[0]["science"][k] for k in ("clean_completion_rate", "collision_rate", "timeout_rate")},
                **{f"estimated_excess_s_{rate}": max(0., warm-rate) for rate in (240, 300)})


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plots(root, rows):
    import matplotlib.pyplot as plt
    plt.rcParams["svg.fonttype"] = "none"
    for field, title in (("warm", "Warm wall time (s)"), ("speedup", "Warm speedup"),
                         ("efficiency", "Parallel efficiency"), ("episodes_per_s", "Episodes / s"),
                         ("steps_per_s", "Physics steps / s"), ("peak_rss_kib", "Sum of peak RSS (KiB)"),
                         ("cold", "Cold and warm wall time (s)"), ("behavior", "Episode fraction")):
        fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
        labels = sorted({r["label"] for r in rows})
        if field == "behavior":
            for i, key in enumerate(("clean_completion_rate", "collision_rate", "timeout_rate")):
                ax.bar([j+.25*(i-1) for j in range(len(labels))],
                       [next(r[key] for r in rows if r["label"] == label) for label in labels], .25, label=key)
            ax.set_xticks(range(len(labels)), labels)
        else:
            for label in labels:
                group = sorted((r for r in rows if r["label"] == label), key=lambda r: r["workers"])
                x = [r["workers"] for r in group]
                line, = ax.plot(x, [r[field] for r in group], "o-", label=label)
                if field == "cold":
                    ax.plot(x, [r["warm"] for r in group], "o--", color=line.get_color(), label=label+" warm")
            if field == "speedup":
                counts = sorted({r["workers"] for r in rows})
                ax.plot(counts, counts, "k:", label="Ideal")
            ax.set_xlabel("Evaluation workers")
        ax.set_ylabel(title)
        ax.legend()
        for ext in ("svg", "png"):
            fig.savefig(root / f"{field}.{ext}")
        plt.close(fig)


def analyze(root, plan):
    runs, rows, errors, measurements = {}, [], [], []
    for i, job in enumerate(plan["jobs"]):
        runs[job["label"], job["workers"]] = completed(result_path(root, i), plan, job)
    for (label, workers), group in runs.items():
        ref = runs[label, 1]
        for rep, run in enumerate(group):
            errors.extend(differences(ref[0]["science"], run["science"], f"{label}/{workers}/{rep}"))
            measurements.append(dict(label=label, repetition=rep, **{k: v for k, v in run["timing"].items()
                                                                  if k != "evaluation_workloads"}))
        rows.append(summarize(label, workers, group, ref))
    write(root / "differences.json", errors)
    if errors:
        raise ValueError(f"{len(errors)} discrepancies, see differences.json")
    table(root / "measurements.csv", measurements)
    table(root / "summary.csv", rows)
    write(root / "minimum_workers.json", {label: {rate: min((r["workers"] for r in rows if r["label"] == label
        and r["warm"] <= rate), default=None) for rate in (240, 300)} for label in plan["pins"]})
    plots(root, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inspect", "prepare", "validate", "run", "status", "analyze"])
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--root", type=Path, default=Path("outputs/evaluation-scaling-v1"))
    parser.add_argument("--checkpoint", action="append")
    parser.add_argument("--workers", nargs="+", type=int, choices=COUNTS, default=COUNTS)
    parser.add_argument("--index", type=int)
    parser.add_argument("--cpus", type=int)
    for option in ("hash-trajectory", "smoke", "resume", "dry-run"):
        parser.add_argument("--"+option, action="store_true")
    args = parser.parse_args()
    if args.action != "prepare" and (args.smoke or args.hash_trajectory or args.checkpoint):
        parser.error("Benchmark settings are frozen by prepare")
    if args.action in ("inspect", "prepare"):
        return prepare(args)
    plan = manifest(args.root, verify=args.action in ("validate", "run"))
    if args.action == "validate":
        if args.cpus is not None and args.cpus <= max(j["workers"] for j in plan["jobs"]):
            raise ValueError("Need one CPU per worker plus a coordinator")
        print(len(plan["jobs"]))
    elif args.action == "run":
        run(args, plan)
    elif args.action == "analyze":
        analyze(args.root, plan)
    else:
        for i, job in enumerate(plan["jobs"]):
            path = result_path(args.root, i)
            status = path.with_name("status.json")
            print(i, job, "complete" if path.exists() else status.read_text() if status.exists() else "pending")


if __name__ == "__main__":
    main()
