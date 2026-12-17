"""Freeze a Ray Tune sample once, then execute independent native P1 trials."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import time
from types import SimpleNamespace

import yaml
from marl_race.experiments import launch_experiment as native
from marl_race.experiments.ray_tune_trials import exclusive
from marl_race.experiments.p1_sweep_analysis import collect, rank, history, analyze
from marl_race.experiments.ray_tune_sweeps import generate_plan, select_path, validate_search_effect
from utils.artifacts import atomic_json, file_sha256, json_digest as digest

SPEC = yaml.safe_load((native.REPO / "scripts/sweeps/p1_hparams.yaml").read_text())
NAME = SPEC["name"]
INTERVAL = SPEC["evaluation_interval"]
DOMAINS = SPEC["search"]["parameters"]


def compose(row, workers, envs, cpus, *, extra=(), group=NAME):
    overrides = [f"{key}={value}" for key, value in row["parameters"].items() if value is not None]
    device = "cpu" if row["profile"] == "main" else "cuda"
    config = native.load_and_expand_scenario(SPEC["scenario"], overrides=overrides + [*extra,
        f"experiment.name={row['run_id']}", f"experiment.seed={row['seed']}",
        f"experiment.total_steps={row['budget']}", f"evaluation.every_steps={INTERVAL}",
        f"execution.params.device={device}", f"execution.collector.workers={workers}",
        f"execution.collector.envs_per_worker={envs}", f"wandb.group={group}",
    ])
    # Provenance hashes all available bundles, including otherwise unused ones.
    maps = config["maps"]
    maps["available"] = config["environment"]["map_bundles"] = maps["train"] + maps["selection"]
    config["environment"]["render"] = False
    config["wandb"].update(id=row["wandb_id"], name=row["run_id"])
    for key in ("project", "entity"):
        if value := os.getenv("SWEEP_WANDB_" + key.upper()):
            config["wandb"][key] = value
    config["_launch"] = dict(run_id=row["run_id"], configuration_hash=row.get("configuration_hash"))
    native.resolve_collectors(config, cpus)
    validate_search_effect(config, row["parameters"])
    p, e, v = config["training_defaults"], config["experiment"], config["evaluation"]
    if (workers * envs < 2 or row["budget"] % INTERVAL or INTERVAL % p["n_steps"]
            or p["frames_per_batch"] != 6144 or p["device"] != device or p["collection_device"] != "cpu"
            or p["gamma"] != .999 or p["lr_schedule"] != "constant"
            or p["log_std_init"] != row["parameters"].get("algorithm.params.log_std_init", 0)
            or p["target_kl"] is not None or e["collection_backend"] != "process"
            or not e["async_evaluation"] or not v["enabled"] or v["final_test"] is not None
            or v["selection_strategy"] != "clean_progress" or (v["episodes"], v["seed"]) != (80, 10042)
            or len(maps["train"]) != 40 or len(maps["selection"]) != 8
            or config["adaptation"]["mode"] != "scratch" or config["checkpoint"]["resume"]
            or config["_configuration"]["choices"]["reward"] != "unified"):
        raise ValueError("Incompatible P1 protocol or update dimensions")
    return config


def check_learner(config, spec):
    """Instantiate the actual CPU learner without collecting data or updating it."""
    from training.algorithms import learner_params, create_learner
    params = learner_params(config, spec, "ppo")
    learner = create_learner("ppo", spec, dict(params, device="cpu"))
    actual = {key: getattr(learner, key) for key in
              ("n_steps", "batch_size", "n_epochs", "ent_coef", "frames_per_batch")}
    actual.update(learning_rate=learner.optimizer.param_groups[0]["lr"],
                  clip_range=float(learner.loss_module.clip_epsilon), gae_lambda=float(learner.gae.lmbda))
    for key, value in actual.items():
        if not math.isclose(value, params[key], rel_tol=1e-6):
            raise ValueError(f"Ineffective {key}: {value} vs {params[key]}")
    return learner


def read_manifest(directory):
    data = json.loads((directory / "manifest.json").read_text())
    if digest(data["plan"]) != data["sha256"] or data["plan"]["stage"] != directory.name:
        raise ValueError("Manifest changed or misplaced")
    return data["plan"]


def candidates(directory, count):
    if directory.name == "A":
        from ray import tune
        return [item["parameters"] for item in generate_plan(SPEC, tune)]
    previous = directory.parent / ("A" if directory.name == "B" else "B")
    plan = read_manifest(previous)
    check_source(plan)
    reference = plan["trials"][0]
    if digest(compose(reference, 24, 8, 30)) != reference["resolved_sha256"]:
        raise ValueError("Previous stage used a different P1 configuration")
    results, _, statuses = collect(previous, plan)
    if any(s["status"] != "completed" for s in statuses):
        raise ValueError("Complete all previous trials and controls before promotion")
    winners = [r for r in rank(results, DOMAINS) if r["configuration_id"] != "control"][:count]
    return [{key: r[key.split(".")[-1]] for key in DOMAINS} for r in winners]


def generate(directory, main_count):
    stage = directory.name
    settings = SPEC["stages"][stage]
    count = settings["candidates"]
    if main_count is None:
        main_count = 20 if stage == "A" else count // 2
    if not 0 <= main_count <= count:
        raise ValueError("Invalid --main-count")
    baseline = native.load_and_expand_scenario(SPEC["scenario"])
    control = {key: select_path(baseline, key) for key in DOMAINS}
    points = candidates(directory, count)
    if len(points) != count or len({digest(p) for p in [*points, control]}) != count + 1:
        raise ValueError("Expected distinct candidates and a separate control")
    rows = []
    for i, params in enumerate([*points, control]):
        sha = digest(params)
        name = "control" if i == count else sha[:16]
        profiles = ["main" if i < main_count else "gpu"]
        if name == "control":
            profiles = ["main", "gpu"] if stage == "A" else ["main"]
        for profile in profiles:
            for seed in settings["seeds"]:
                run_id = f"{NAME}-{stage}-{name}-{profile}-s{seed}"
                row = dict(index=len(rows), configuration_id=name, configuration_hash=sha,
                           profile=profile, seed=seed, evaluation_seed=10042, budget=settings["budget"],
                           parameters=params, run_id=run_id, path=f"{name}/{profile}/s{seed}",
                           wandb_id=digest([str(directory), run_id])[:32])
                row["resolved_sha256"] = digest(compose(row, 24, 8, 30))
                rows.append(row)
    for key in ("path", "run_id", "wandb_id"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key}")
    plan = dict(stage=stage, name=NAME, search_seed=SPEC["sweep_seed"], interval=INTERVAL, domains=DOMAINS,
                spec_sha256=digest(SPEC), source_code_sha256=native.source_code_sha256(),
                git=native.source_revision(native.REPO), trials=rows)
    atomic_json(directory / "manifest.json", dict(plan=plan, sha256=digest(plan)))
    print(f"{directory}: {len(rows)} trials")


def check_source(plan):
    if plan["spec_sha256"] != digest(SPEC) or plan["source_code_sha256"] != native.source_code_sha256():
        raise ValueError("Sweep specification or training code changed")


def resolve(row, args):
    config = compose(row, 24, 8, 30)
    if digest(config) != row["resolved_sha256"]:
        raise ValueError("P1 composition differs from the generated manifest")
    if (args.workers, args.envs) != (24, 8):
        config = compose(row, args.workers, args.envs, args.cpus)
    if getattr(args, "evaluation_workers", None) is not None:
        config["evaluation"]["workers"] = args.evaluation_workers
    return native.resolve_collectors(config, args.cpus, frozen=True)


def check_device(config):
    import torch
    if config["training_defaults"]["device"] == "cpu":
        native.verify_cpu_item(config, os.sched_getaffinity(0))
    else:
        if torch.cuda.device_count() != 1:
            raise ValueError("Expected exactly one Slurm-visible GPU")
        # Exercise the installed PyTorch kernels, without a production model allowlist.
        torch.ones(1, device="cuda").sum().item()


def execute(directory, row, args, *, resolver=None):
    if (os.environ.get("SLURM_JOB_PARTITION") != row["profile"]
            or int(os.environ["SLURM_CPUS_PER_TASK"]) != args.cpus):
        raise ValueError("Slurm allocation does not match this trial")
    identity = native.task_identity()
    out = directory / row["path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    status = out.with_suffix(".json")
    with exclusive(out.with_suffix(".lock")):
        previous = json.loads(status.read_text()) if status.exists() else {}
        if previous and previous["trial"] != row:
            raise ValueError("Existing trial differs from manifest")
        if previous.get("status") == "completed":
            if args.resume:
                return
            raise ValueError("Already completed")
        if (previous or out.exists()) and not args.resume:
            raise ValueError("Existing trial requires explicit --resume")
        attempts = previous.get("attempts", [])
        attempt = dict(start=time.time(), job=os.environ["SLURM_JOB_ID"], node=socket.gethostname(),
                       partition=row["profile"], affinity=identity[2], cpus=args.cpus,
                       collectors=args.workers, envs_per_collector=args.envs,
                       evaluation_workers=getattr(args, "evaluation_workers", None),
                       git=native.source_revision(native.REPO))
        if resolver:
            attempt.update(array_job=os.getenv("SLURM_ARRAY_JOB_ID"), array_task=os.getenv("SLURM_ARRAY_TASK_ID"))
        attempts.append(attempt)
        state = dict(status="running", attempts=attempts, trial=row)
        atomic_json(status, state)
        try:
            if len(identity[2]) < args.cpus:
                raise ValueError("Insufficient Slurm CPU affinity")
            config = (resolver or resolve)(row, args)
            attempt["cpu"] = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                                   if s.startswith("model name")), "unknown")
            if row["profile"] != "main":
                import torch
                attempt["gpu"] = torch.cuda.get_device_name(0)
            atomic_json(status, state)
            os.environ["WANDB_DIR"] = str(out)
            native.run_item(SimpleNamespace(root=out.parent, resume=args.resume, prepare_only=False), out.name,
                            config, identity, device_check=check_device)
            history(out, row, INTERVAL)
            if resolver:
                state["checkpoint_sha256"] = {p.name: file_sha256(p) for p in out.glob("*.pt")}
            state["status"] = "completed"
        except BaseException as exc:
            state.update(status="failed", reason=str(exc))
            attempt["failure"] = str(exc)
            raise
        finally:
            attempt["end"] = time.time()
            atomic_json(status, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("action", choices=["generate", "validate", "indices", "run", "analyze"])
    parser.add_argument("--root", type=Path, default=f"outputs/{NAME}")
    parser.add_argument("--stage", choices=list(SPEC["stages"]), default="A")
    parser.add_argument("--main-count", type=int)
    parser.add_argument("--profile", choices=["main", "gpu"])
    parser.add_argument("--subset", help="Comma-separated manifest indices")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--evaluation-workers", type=int)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--cpus", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    directory = args.root.resolve() / args.stage
    if args.action == "generate":
        directory.mkdir(parents=True, exist_ok=True)
        with exclusive(directory / ".generate.lock"):
            if any(p.name != ".generate.lock" for p in directory.iterdir()):
                raise ValueError("Stage directory already in use")
            return generate(directory, args.main_count)
    plan = read_manifest(directory)
    if args.action == "analyze":
        return analyze(directory, plan, figures=args.figures)
    check_source(plan)
    rows = [r for r in plan["trials"] if not args.profile or r["profile"] == args.profile]
    if args.subset:
        indices = list(map(int, args.subset.split(",")))
        rows = [r for r in rows if r["index"] in indices]
        if len(rows) != len(indices):
            parser.error("Unknown, repeated or wrong-partition trial")
    if not rows:
        parser.error("Empty subset")
    if args.action == "run":
        if len(rows) != 1 or int(os.environ["SLURM_ARRAY_TASK_ID"]) != rows[0]["index"]:
            parser.error("Expected one matching Slurm array task")
        def interrupted(signum, frame):
            raise InterruptedError(f"Slurm task received signal {signum}")

        signal.signal(signal.SIGTERM, interrupted)
        return execute(directory, rows[0], args)
    if args.action == "indices":
        for row in rows:
            resolve(row, args)
            out = directory / row["path"]
            if not args.resume and (out.exists() or out.with_suffix(".json").exists()):
                parser.error(f"{out} already exists. Select fresh indices or use --resume")
        print(",".join(str(r["index"]) for r in rows))
        return
    from core.task_builder import create_race_task
    import torch
    torch.set_num_threads(1)
    task = create_race_task(resolve(rows[0], args))
    try:
        for row in rows:
            check_learner(resolve(row, args), task.spec)
    finally:
        task.close()
    print(f"Validated {len(rows)} P1 trials")
