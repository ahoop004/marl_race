"""Offline P1 factorial design and independent Wahab array tasks."""
import argparse
from collections import Counter
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import signal

import yaml

from marl_race.experiments import p1_sweep as p1
from marl_race.experiments.p1_sweep import native, exclusive, INTERVAL
from marl_race.analysis.tables import table
from training.evaluation_config import resolve_evaluation_protocol
from utils.artifacts import atomic_json, json_digest as digest

SPEC = yaml.safe_load((native.REPO / "scripts/sweeps").joinpath("p1_factorial_v2.yaml").read_text())
NAME = SPEC["name"]
PROFILES = SPEC["profiles"]
FACTORS = SPEC["factors"]
PROJECT = "marl-f110-hparam-v2"
ENTITY = "ahoop004-old-dominion-university"


# Dashboard only. Native CSV and JSONL keep the complete diagnostics.
WANDB_METRICS = [
    "episode/completion_index", "episode/reward", "episode/steps", "episode/net_progress_laps",
    "episode/lap_time_s", "episode/mean_speed_m_s", "episode/completed", "episode/collision",
    "episode/track_limit", "episode/timeout", "episode/no_progress",
    "train/policy_loss", "train/value_loss", "train/entropy", "train/approx_kl",
    "train/clip_fraction", "train/action_std", "train/explained_variance",
    "perf/environment_steps_per_second", "perf/elapsed_seconds", "perf/update_seconds",
    "eval/policy_version", "eval/clean_completion_rate", "eval/earned_normalized_progress",
    "eval/successful_lap_time_s", "eval/collision_rate", "eval/timeout_rate",
    "eval/evaluation_workers", "eval/evaluation_wall_seconds", "eval/evaluation_steps_per_second",
    "eval/evaluation_queue_depth", "eval/evaluation_lag_steps", "eval/evaluation_blocked_fraction",
]


def allocation():
    usage = Counter()
    for hw in PROFILES.values():
        for resource in ("cpus", "gpus"):
            usage[hw["qos"], resource] += hw["limit"] * hw[resource]
    for qos, limits in SPEC["qos_limits"].items():
        if any(usage[qos, key] > cap for key, cap in limits.items()):
            raise ValueError(f"Combined array limits exceed {qos} allocation")
    return {qos: {key: usage[qos, key] for key in ("cpus", "gpus")} for qos in SPEC["qos_limits"]}


def design():
    # Each complementary pair balances all binary PPO factors. Cross each
    # member with both rewards before moving to the next pair.
    rng = random.Random(SPEC["assignment_seed"])
    binary = [FACTORS[k] for k in ("learning_rate", "gae_lambda", "batch_size")]
    points = []
    for std in FACTORS["log_std_init"]:
        pairs = list(product([0], range(2), range(2)))
        rng.shuffle(pairs)
        for bits, profile in zip(pairs, ("main", "main", "gpu", "reserved-q1wang"), strict=True):
            for flip in (0, 1):
                lr, gae, batch = [choices[i ^ flip] for choices, i in zip(binary, bits)]
                params = dict(learning_rate=lr, gae_lambda=gae, batch_size=batch, log_std_init=std)
                for variant in SPEC["rewards"]:
                    scale = {0.: "S0", -.5: "S05", -1.: "S10"}[std]
                    name = f"{variant}-LR{lr*10000:.0f}-GL{gae*100:.0f}-B{batch}-{scale}"
                    points.append(dict(configuration_id=name,
                                       profile=profile, reward_variant=variant, **params))
    return points


def balance(points):
    domains = dict(FACTORS, reward_variant=list(SPEC["rewards"]))
    expected = set(product(*domains.values()))
    if len(points) != 48 or {tuple(r[k] for k in domains) for r in points} != expected:
        raise ValueError("Expected the full 48-point factorial")
    summary = {}
    for profile, size in zip(("main", "gpu", "reserved-q1wang"), (24, 12, 12)):
        rows = [r for r in points if r["profile"] == profile]
        counts = {k: dict(Counter(r[k] for r in rows)) for k in domains}
        if len(rows) != size or any(counts[k] != dict.fromkeys(v, size // len(v)) for k, v in domains.items()):
            raise ValueError(f"Unbalanced {profile}")
        if len({tuple(r[k] for k in FACTORS) for r in rows}) != size // 2:
            raise ValueError("Unpaired rewards")
        summary[profile] = {k: {str(v): n for v, n in c.items()} for k, c in counts.items()}
    return summary


def compose(row, args=None):
    profile = row["profile"]
    hw = PROFILES[profile]
    variant = row["reward_variant"]
    reward = SPEC["rewards"][variant]
    workers = row["evaluation_workers"]
    extra = [f"reward.reward.progress_delta_bonus.{k}={reward[k]}" for k in ("units", "weight", "max_delta")]
    extra += [f"reward.reward.step_time_penalty.per_second={reward['per_second']}",
              "+environment.no_progress={timeout_s:5.0,min_progress_m:0.5}",
              "+evaluation.no_progress={timeout_s:0.0}", f"++evaluation.workers={workers}",
              f"wandb.project={PROJECT}", f"wandb.entity={ENTITY}"]
    config = p1.compose(row, hw["workers"], hw["envs"], hw["cpus"], extra=extra, group=NAME)
    e, p = config["experiment"], config["training_defaults"]
    protocol = resolve_evaluation_protocol(config, "selection")
    env = config["environment"]
    if (not config["wandb"]["enabled"] or config["wandb"]["mode"] != "online"
            or env["map_bundles_train"] != config["maps"]["train"]
            or env["map_bundles_eval"] != config["maps"]["selection"]
            or env["map_cycle"] != "per_episode" or env["map_pick"] != "round_robin"
            or e.get("stop_after_steps") is not None or e.get("checkpoint")
            or hw["gpus"] != int(profile != "main")
            or native.evaluation_workers(config) != workers or workers < 2
            or e["parallel_envs"] * e["envs_per_worker"] != 192 or e["seed"] != row["seed"]
            or e["total_steps"] != row["budget"] or not env["epoch_shuffle"]
            or protocol["map_bundles"] != config["maps"]["selection"] or protocol["max_steps"] != 8000
            or config["evaluation"]["every_steps"] != INTERVAL
            or config["algorithm"]["optimizer"] != "adam" or config["algorithm"]["advantage_estimator"] != "gae"
            or config["agents"]["car_0"]["reward"] != config["reward"]
            or config["evaluation"]["no_progress"]["timeout_s"] != 0
            or env["no_progress"] != dict(timeout_s=5., min_progress_m=.5)):
        raise ValueError("Unexpected V2 training or evaluation protocol")
    stage = row["sweep_stage"]
    wandb = config["wandb"]
    # V1's environment overrides must never redirect a V2 run.
    wandb.update(project=PROJECT, entity=ENTITY, job_type=stage,
                 tags=["V2", "P1", variant, stage, hw["tag"]])
    wandb["logging"].update(metrics=list(WANDB_METRICS), episode_details=True, optimizer_namespace=True)
    wandb["logging"].setdefault("groups", {})["reward_components"] = False
    config["logging"]["episode_update_metrics"] = True
    config["_launch"]["configuration_hash"] = digest(preset(config))
    config.update({k: p[k] for k in (*FACTORS, "gamma", "n_epochs", "n_steps")})
    config.update(reward_variant=variant, initial_action_std=math.exp(p["log_std_init"]),
                  entropy_coefficient=p["ent_coef"], evaluation_workers=workers, training_seed=e["seed"],
                  evaluation_seed=protocol["seed"], sweep_stage=stage, trial_index=row["index"],
                  configuration_id=row["configuration_id"], configuration_hash=config["_launch"]["configuration_hash"],
                  execution_profile=profile, partition=profile, learner_device=p["device"],
                  collector_count=e["parallel_envs"], environments_per_collector=e["envs_per_worker"],
                  training_budget=e["total_steps"])
    if "resolved_sha256" in row and (digest(config) != row["resolved_sha256"]
                                     or config["configuration_hash"] != row["configuration_hash"]):
        raise ValueError("Resolved configuration changed")
    return config


def load(directory, *, offline=False):
    plan = p1.read_manifest(directory)
    if plan["name"] != NAME:
        raise ValueError("Expected V2 manifest")
    if not offline and plan["directory"] != str(directory):
        raise ValueError("Use the original manifest location for execution and promotion")
    if not offline and (plan["spec_sha256"] != digest(SPEC)
                        or plan["source_code_sha256"] != native.source_code_sha256()):
        raise ValueError("Sweep specification or training code changed")
    if plan["stage"] == "A":
        balance(plan["trials"])
    return plan


def winners(directory, count, selected=None):
    from marl_race.experiments.p1_factorial_analysis import results
    plan = load(directory)
    ranked, trials, _, _ = results(directory, plan)
    if len(trials) != len(plan["trials"]):
        raise ValueError("Complete and validate the previous stage before promotion")
    names = selected.split(",") if selected else [r["configuration_id"] for r in ranked[:count]]
    lookup = {r["configuration_id"]: r for r in plan["trials"]}
    if len(set(names)) != count or len(names) != count or not set(names) <= lookup.keys():
        raise ValueError(f"Expected {count} distinct previous configuration IDs")
    for name in names:
        compose(lookup[name])
    return [lookup[name] for name in names]


def generate(directory, workers, selected=None):
    stage = directory.name
    settings = SPEC["stages"][stage]
    usage = allocation()
    points = design()
    summary = balance(points)
    if stage == "B":
        points = winners(directory.parent / "A", 4, selected)
    rows = []
    for point in points:
        params = {f"algorithm.params.{k}": v for k, v in
                  {**SPEC["fixed"], **{key: point[key] for key in FACTORS}}.items()}
        name = point["configuration_id"]
        profile = point["profile"]
        for seed in settings["seeds"]:
            run = f"{stage}-{name}-s{seed}"
            row = dict(index=len(rows), configuration_id=name, profile=profile, seed=seed,
                       parameters=params, reward_variant=point["reward_variant"],
                       sweep_stage=settings["job"], evaluation_workers=workers, evaluation_seed=10042,
                       budget=settings["budget"], run_id=run, path=f"{name}/{profile}/s{seed}",
                       wandb_id=digest([NAME, str(directory), run])[:32],
                       **{k: point[k] for k in FACTORS})
            config = compose(row)
            row["validation_maps"] = config["maps"]["selection"]
            row["configuration_hash"] = config["configuration_hash"]
            row["resolved_sha256"] = digest(config)
            rows.append(row)
    if len(rows) != {"A": 48, "B": 12}[stage]:
        raise ValueError("Unexpected stage size")
    for key in ("run_id", "path", "wandb_id", "resolved_sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key}")
    plan = dict(stage=stage, name=NAME, interval=INTERVAL, assignment_seed=SPEC["assignment_seed"],
                directory=str(directory), qos_usage=usage, rewards=SPEC["rewards"],
                spec_sha256=digest(SPEC), source_code_sha256=native.source_code_sha256(),
                git=native.source_revision(native.REPO), trials=rows, profiles=PROFILES,
                assignment=summary if stage == "A" else None, project=PROJECT, entity=ENTITY)
    atomic_json(directory / "manifest.json", dict(plan=plan, sha256=digest(plan)))
    table(directory / "matrix.csv", [
        {k: v for k, v in row.items() if k not in ("parameters", "validation_maps")}
        | SPEC["fixed"] | SPEC["rewards"][row["reward_variant"]]
        | dict(initial_action_std=math.exp(row["log_std_init"]), updates=row["budget"] // SPEC["fixed"]["n_steps"],
               evaluations=row["budget"] // INTERVAL + 1) for row in rows])
    print(directory, Counter(r["profile"] for r in rows), usage)


def preset(config):
    return dict(algorithm=dict(params={k: config["training_defaults"][k] for k in (*FACTORS, *SPEC["fixed"])}),
                reward=config["reward"], environment=dict(no_progress=config["environment"]["no_progress"]),
                evaluation=dict(no_progress=config["evaluation"]["no_progress"]))


def selected_stage_a(directory, configuration_id):
    """Read the original resolved launch, even after training code has advanced."""
    from agents.common.checkpoints import read_checkpoint
    plan = load(directory, offline=True)
    if plan["stage"] != "A" or plan["spec_sha256"] != digest(SPEC):
        raise ValueError("Expected the V2 Stage A design")
    matches = [r for r in plan["trials"] if r["configuration_id"] == configuration_id]
    if len(matches) != 1:
        raise ValueError("Choose one explicit Stage A configuration ID")
    row = matches[0]
    out = directory / row["path"]
    status = json.loads(out.with_suffix(".json").read_text())
    config = yaml.safe_load((out / "launch_config.yaml").read_text())
    budget = SPEC["stages"]["A"]["budget"]
    if (status["status"] != "completed" or status["trial"] != row or row["budget"] != budget
            or digest(config) != row["resolved_sha256"] or digest(preset(config)) != row["configuration_hash"]
            or config["experiment"]["total_steps"] != budget or config["training_defaults"]["gamma"] != .999
            or config["configuration_id"] != configuration_id or not native.completed(out, config)
            or not (out / "completed.json").is_file()):
        raise ValueError("Invalid or incomplete Stage A trial")
    p1.history(out, row, plan["interval"])
    for name in ("initial.pt", "latest.pt", "best.pt", "final.pt"):
        checkpoint = read_checkpoint(out / name)
        meta = checkpoint["metadata"]
        if (status["checkpoint_sha256"][name] != checkpoint["_identity"]["sha256"]
                or meta["provenance"]["run_id"] != row["run_id"]
                or name in ("latest.pt", "final.pt") and meta["progress"]["environment_steps"] != budget):
            raise ValueError(f"Wrong Stage A artifact: {name}")
    return dict(sweep=NAME, stage="A", configuration_id=configuration_id, trial=row,
                git=plan["git"], source_code_sha256=plan["source_code_sha256"],
                checkpoints=status["checkpoint_sha256"], resolved=config)


def validate(rows):
    import torch
    from core.task_builder import create_race_task
    torch.set_num_threads(1)
    specs = {}
    for row in rows:
        config = compose(row)
        variant = row["reward_variant"]
        if variant not in specs:
            for mode in ("train", "eval"):
                task = create_race_task(config, mode=mode)
                try:
                    if mode == "train":
                        specs[variant] = task.spec
                    progress, time_cost, terminal = task.reward_composers["car_0"]._components
                    if (task.env._no_progress_timeout != (5 if mode == "train" else 0)
                            or mode == "train" and task.env._no_progress_distance != .5
                            or progress.positive_only or not time_cost.apply_on_terminal
                            or dict(units=progress.units, weight=progress.weight, max_delta=progress.max_delta,
                                    per_second=time_cost.per_second) != SPEC["rewards"][variant]
                            or terminal.costs != dict(completion=2, failure=-2, timeout=-1)):
                        raise ValueError("Unexpected reward or truncation")
                finally:
                    task.close()
        learner = p1.check_learner(config, specs[variant])
        log_std = learner.actor.log_std
        _, std = learner.actor(torch.zeros(1, learner.obs_dim))
        if (not math.isclose(float(learner.gae.gamma), .999, rel_tol=1e-6)
                or learner.vf_coef != .5 or learner.max_grad_norm != .5
                or learner.target_kl is not None or learner.lr_schedule != "constant"
                or not log_std.requires_grad or not isinstance(learner.optimizer, torch.optim.Adam)
                or not any(p is log_std for group in learner.optimizer.param_groups for p in group["params"])
                or not torch.allclose(std, torch.full_like(std, math.exp(row["log_std_init"])))):
            raise ValueError("Unexpected optimizer, GAE or trainable exploration scale")
    print(f"Validated {len(rows)} trials")


def array_args(directory, rows, args):
    profile = args.profile
    hw = PROFILES[profile]
    limit = hw["limit"] if args.limit is None else args.limit
    if not 1 <= limit <= hw["limit"]:
        raise ValueError("Invalid concurrency for profile")
    indices = []
    for row in rows:
        out = directory / row["path"]
        status = out.with_suffix(".json")
        if status.exists():
            state = json.loads(status.read_text())
            if state["trial"] != row:
                raise ValueError("Trial identity mismatch")
            if state["status"] == "completed":
                continue
        if (out.exists() or status.exists()) and not args.resume:
            raise ValueError("Existing trial requires --resume")
        compose(row)
        indices.append(str(row["index"]))
    if not indices:
        return []
    cmd = ["--parsable", f"--partition={profile}", f"--account={hw['account']}", f"--qos={hw['qos']}",
           f"--time={args.walltime}", "--nodes=1", "--ntasks=1", f"--cpus-per-task={hw['cpus']}",
           f"--array={','.join(indices)}%{limit}", f"--job-name=p1v2-{directory.name}-{profile}",
           f"--chdir={native.REPO}", f"--output={directory}/slurm-%A_%a.log"]
    if hw["gpus"]:
        cmd.append(f"--gres=gpu:{hw['gpus']}")
        if args.exclude:
            cmd.append(f"--exclude={args.exclude}")
    cmd += ["scripts/hpc/p1_factorial.sh", "--task", "--root", str(directory.parent),
            "--stage", directory.name, "--profile", profile]
    if args.resume:
        cmd.append("--resume")
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("action", choices=("generate", "validate", "array", "run", "analyze", "export"))
    parser.add_argument("--root", type=Path, default=f"outputs/{NAME}")
    parser.add_argument("--stage", choices=("A", "B"), required=True)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--subset", help="Comma-separated array indices")
    parser.add_argument("--select", help="Four comma-separated screening IDs for B")
    parser.add_argument("--evaluation-workers", type=int, help="Freeze during generation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--walltime", default=SPEC["walltime"])
    parser.add_argument("--exclude", default=SPEC["exclude"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--intermediate", type=int, metavar="STEPS")
    args = parser.parse_args()
    directory = args.root.resolve() / args.stage
    if args.select and (args.action != "generate" or args.stage != "B"):
        parser.error("--select requires Stage B generation")
    if args.evaluation_workers is not None and args.action != "generate":
        parser.error("Worker count is frozen at generation")
    if args.action == "generate":
        workers = args.evaluation_workers if args.evaluation_workers is not None else SPEC["evaluation_workers"]
        directory.mkdir(parents=True, exist_ok=True)
        with exclusive(directory / ".generate.lock"):
            if any(p.name != ".generate.lock" for p in directory.iterdir()):
                parser.error("Stage directory already in use")
            return generate(directory, workers, args.select)
    if args.action == "export":
        if args.stage != "B":
            parser.error("Export requires confirmation results")
        best = winners(directory, 2)
        out = directory.parent / "C"
        out.mkdir()
        for i, row in enumerate(best, 1):
            native.atomic_yaml(out / f"{i}-{row['configuration_id']}.yaml", preset(compose(row)))
        return
    plan = load(directory, offline=args.action == "analyze")
    if args.action == "analyze":
        from marl_race.experiments.p1_factorial_analysis import analyze
        return analyze(directory, plan, args.intermediate, figures=args.figures)
    rows = [r for r in plan["trials"] if not args.profile or r["profile"] == args.profile]
    if args.subset:
        indices = list(map(int, args.subset.split(",")))
        rows = [r for r in rows if r["index"] in indices]
        if len(rows) != len(indices):
            parser.error("Unknown, duplicate or wrong-partition trial")
    if not rows and args.action != "array":
        parser.error("Empty subset")
    if args.action == "validate":
        return validate(rows)
    if not args.profile:
        parser.error("Specify --profile")
    if args.action == "array":
        for value in array_args(directory, rows, args):
            print(value)
        return
    if len(rows) != 1 or int(os.environ["SLURM_ARRAY_TASK_ID"]) != rows[0]["index"]:
        parser.error("Expected one matching Slurm task")

    def interrupted(signum, frame):
        raise InterruptedError(f"Slurm task received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    hw = PROFILES[args.profile]
    args.workers, args.envs, args.cpus = hw["workers"], hw["envs"], hw["cpus"]
    args.evaluation_workers = rows[0]["evaluation_workers"]
    p1.execute(directory, rows[0], args, resolver=compose)
