"""Launch scenario work items; training remains owned by run.py.

Work items are ordered scenario entries mapping output names to Hydra overrides.
A root manifest freezes every item before any training, including queued items.
"""
import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import time
import uuid

import yaml

REPO = Path(__file__).resolve().parents[3]

from marl_race.execution.jobs import dependency_order, report, run_ready, scenario_keys, work_graph
from utils.artifacts import atomic_json, file_sha256 as sha256, source_hash, verify_artifacts
from training.configuration import CollectionConfig
from training.evaluation_config import evaluation_workers
from marl_race.execution.resources import deployment_limits, training_cpus
from core.configuration import compose_configuration
from core.provenance import source_revision
from core.scenario import load_and_expand_scenario
from application.configuration import validate_experiment_scenario


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def task_identity(independent_cpu=False):
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    size = positive(int(os.environ.get("SLURM_NTASKS", "1")), "Slurm task count")
    nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", "1"))
    if not 0 <= rank < size:
        raise ValueError("Invalid Slurm task rank")
    if independent_cpu:
        if nodes != size or int(os.environ.get("SLURM_LOCALID", "0")) != 0:
            raise ValueError("Independent CPU experiments require exactly one Slurm task per node")
    elif nodes != 1:
        raise ValueError("Use the independent CPU entry point for multiple nodes")
    return rank, size, sorted(os.sched_getaffinity(0))


def work_items(config):
    launch = config.get("launch", {})
    if launch.get("type", "independent") not in {"independent", "continual"}:
        raise ValueError("launch.type must be independent or continual")
    items = launch.get("work_items", {"train": []})
    if not isinstance(items, dict) or not items:
        raise ValueError("launch.work_items must be a nonempty mapping of names to Hydra override lists")
    for name, overrides in items.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError(f"Invalid work-item directory name: {name!r}")
        if not isinstance(overrides, list) or any(not isinstance(v, str) for v in overrides):
            raise ValueError(f"{name}: work-item overrides must be a list of strings")
    return items


def batch_error(config, workers, envs):
    """Avoid TorchRL collection rounding and PPO update/minibatch overshoot."""
    layout = CollectionConfig(workers, envs)
    for agent in config["agents"].values():
        if agent.get("algorithm") != "ppo":
            continue
        params = {**config["training_defaults"], **agent.get("params", {})}
        frames = positive(params.get("frames_per_batch", 256), "frames_per_batch")
        target = positive(params["n_steps"], "n_steps")
        batch = positive(params["batch_size"], "batch_size")
        if layout.effective_frames(frames) != frames or target % frames or target % batch:
            return (f"{workers} workers x {envs} environments = {layout.slots} slots; "
                    f"frames_per_batch={frames} must divide into whole slot steps, "
                    f"and n_steps={target} must be divisible by frames_per_batch and batch_size={batch}")
    return None


def resolve_collectors(config, cpu_count, *, frozen=False):
    policy = config.get("execution", {}).get("collector", {})
    exp = config["experiment"]
    envs = exp["envs_per_worker"] if frozen else policy.get("envs_per_worker", exp["envs_per_worker"])
    positive(envs, "envs_per_worker")
    workers = exp["parallel_envs"] if frozen else policy.get("workers", exp["parallel_envs"])
    if workers is None:
        workers = next((n for n in range(cpu_count, 0, -1)
                        if training_cpus(config, n, envs) <= cpu_count and batch_error(config, n, envs) is None), None)
        if workers is None:
            raise ValueError(f"No exact PPO collector layout fits {cpu_count} CPUs. "
                             "Set an explicit envs-per-worker count or adjust the experiment batch configuration.")
        print(f"Collector: {cpu_count} affinity CPUs; "
              f"using {workers} workers x {envs} environments (exact batch alignment)", file=sys.stderr, flush=True)
    positive(workers, "collector workers")
    required = training_cpus(config, workers, envs)
    if required > cpu_count:
        raise ValueError(f"{'Frozen collector requires' if frozen else 'Collector requests'} {required} CPUs "
                         f"including worker threads and reserved CPUs, but task affinity has {cpu_count}. "
                         "Allocate more CPUs/task or reduce the layout before starting a new run.")
    # Legacy snapshots may have intentionally rounded batches; keep them intact.
    if not frozen and (error := batch_error(config, workers, envs)):
        raise ValueError(error + ". Choose compatible workers/envs or explicitly edit the scenario batch settings; "
                         "the launcher does not change optimization targets.")
    backend = exp.get("collection_backend", "process")
    params = config["training_defaults"]
    if backend == "process" and envs > 1 and params.get("collection_device") not in {None, "cpu"}:
        raise ValueError("TorchRL grouped process collection requires collection_device=cpu or null")
    if exp.get("distributed"):
        raise ValueError("Use the existing distributed launchers for experiment.distributed=true")
    if not frozen:
        exp.update(parallel_envs=workers, envs_per_worker=envs)
    budget = exp.get("total_steps")
    positive(budget if budget is not None else exp.get("episodes"), "training budget")
    validate_experiment_scenario(config)
    return config


def source_code_sha256():
    return source_hash(REPO)


def validate_revision(data, *, allow_code_change=False):
    """Require a frozen source hash before considering a code-change override."""
    expected = data.get("source_code_sha256")
    if not expected:
        raise ValueError("Recovery requires a launch manifest with source_code_sha256. Use the original checkout.")
    if expected == source_code_sha256():
        return
    message = ("Training source changed or revision compatibility cannot be proven "
               f"(original commit={data.get('git_commit')}, dirty={data.get('git_dirty')}). "
               "Restore the original training code, or audit compatibility and explicitly use --allow-code-change. "
               "Frozen configurations and W&B identities will be retained.")
    if not allow_code_change:
        raise ValueError(message)
    print("WARNING: " + message + " Proceeding with explicit code-change override.", file=sys.stderr, flush=True)


def atomic_yaml(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(value, sort_keys=False))
    temporary.replace(path)


def cli_overrides(args):
    overrides = list(args.overrides)
    for value, key in ((args.seed, "experiment.seed"),
                       (args.workers, "execution.collector.workers"),
                       (args.envs_per_worker, "execution.collector.envs_per_worker"),
                       (args.reserved_cpus, "execution.collector.reserved_cpus")):
        if value is not None:
            overrides.append(f"{key}={value}")
    return overrides


def prepare_configs(args, cpu_count):
    """Resolve items separately so Hydra projects group choices into training fields."""
    overrides = cli_overrides(args)
    template = compose_configuration(args.scenario, overrides)
    items, configs = work_items(template), {}
    sources = set()
    for name, item_overrides in items.items():
        config = load_and_expand_scenario(args.scenario, overrides=[*overrides, *item_overrides])
        source = args.source or config["adaptation"].get("checkpoint")
        if source:
            source = Path(source).expanduser().resolve()
            sources.add(str(source))
            if config["experiment"].get("require_p0_pin"):
                from application.behavioral import verify_p0
                verify_p0(source, config)
                snapshot = str(source)
            else:
                snapshot = str(args.root / "source.pt")
            # Compose again to propagate the snapshot through all interpolations.
            config = load_and_expand_scenario(args.scenario, overrides=[*overrides, *item_overrides,
                f"adaptation.checkpoint={json.dumps(snapshot)}",
                f"paths.pretrained_checkpoint={json.dumps(snapshot)}"])
            config["experiment"]["checkpoint"] = snapshot
        config["environment"]["render"] = False
        config["checkpoint"]["resume"] = None
        config = resolve_collectors(config, cpu_count)
        seed = config["experiment"]["seed"]
        run_id = f"{args.root.name}_{name}_s{seed}"
        group = config.get("launch", {}).get("wandb_group", args.root.name)
        config.setdefault("wandb", {}).update(group=group, name=run_id, id=uuid.uuid4().hex)
        config["_launch"] = {"run_id": run_id, "work_item": name, "cpu_count": cpu_count}
        configs[name] = config
    if len(sources) > 1:
        raise ValueError("Work items must share a source checkpoint; use separate roots for different sources")
    source = next(iter(sources), None)
    source_sha = sha256(source) if source and Path(source).is_file() else None
    for name, key in scenario_keys(configs, source_sha).items():
        configs[name]["_launch"]["trial_key"] = key
    return configs, source


def check_trial_keys(configs, source):
    if any("trial_key" not in c["_launch"] for c in configs.values()):
        raise ValueError("Launch manifest predates trial keys. Resume with the original checkout.")
    for name, key in scenario_keys(configs, source["sha256"] if source else None).items():
        if configs[name]["_launch"].get("trial_key") != key:
            raise ValueError(f"{name}: frozen trial settings or dependencies changed")


def check_local_devices(args, configs):
    check_placement(args, configs)
    if not getattr(args, "tasks", None):
        return
    for name, config in configs.items():
        exp = config["experiment"]
        params = config["training_defaults"]
        if (params.get("device") != "cpu" or params.get("collection_device") not in (None, "cpu")
                or exp.get("async_evaluation") and exp.get("async_evaluation_device", "cpu") != "cpu"):
            raise ValueError(f"{name}: --tasks requires CPU training, collection and evaluation")


def prepare_manifest(args, cpu_count):
    root, manifest = args.root, args.root / "launch_manifest.yaml"
    if args.resume and not root.is_dir():
        raise ValueError(f"Missing recovery root: {root}")
    root.mkdir(parents=True, exist_ok=True)
    # Serialize initialization across all Slurm tasks; queued items freeze now too.
    with (root / ".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.exists():
            data = yaml.safe_load(manifest.read_text())
            check_local_devices(args, data["items"])
            check_trial_keys(data["items"], data["source"])
            if not args.resume and (not os.environ.get("SLURM_JOB_ID")
                    or data["allocation"] != os.environ["SLURM_JOB_ID"]):
                raise ValueError(f"Existing experiment {root}; use --resume")
        else:
            existing = set(p.name for p in root.iterdir()) - {".launch.lock", ".allocation.lock", "source.pt"}
            if args.resume:
                raise ValueError(f"Recovery requires {manifest}. Use the original checkout for older runs.")
            if existing:
                raise ValueError(f"{root}: existing experiment data without a manifest; use a new root")
            configs, source = prepare_configs(args, cpu_count)
            check_local_devices(args, configs)
            source_record = None
            if source:
                original = Path(source)
                pinned = all(c["experiment"].get("require_p0_pin") for c in configs.values())
                snapshot = original if pinned else root / "source.pt"
                if snapshot.exists() and snapshot.resolve() != original.resolve():
                    if sha256(snapshot) != sha256(original):
                        raise ValueError(f"Existing source snapshot differs from {original}")
                elif not snapshot.exists():
                    temporary = root / ".source.pt.tmp"
                    shutil.copyfile(original, temporary)
                    temporary.chmod(0o444)
                    temporary.replace(snapshot)
                if snapshot != original:
                    snapshot.chmod(snapshot.stat().st_mode & ~0o222)
                source_record = {"path": str(snapshot), "original": str(original), "sha256": sha256(snapshot)}
            check_trial_keys(configs, source_record)
            revision = source_revision(REPO)
            data = dict(version=1, allocation=os.environ.get("SLURM_JOB_ID"), root=str(root),
                        git_commit=revision["commit"], git_dirty=revision["dirty"],
                        source_code_sha256=source_code_sha256(),
                        source=source_record, items=configs)
            atomic_yaml(manifest, data)
        validate_revision(data, allow_code_change=getattr(args, "allow_code_change", False))
        if data["root"] != str(root):
            raise ValueError("Recovery root moved; frozen checkpoint and output paths require the original location")
        if data["source"] and sha256(Path(data["source"]["path"])) != data["source"]["sha256"]:
            raise ValueError("Frozen source checkpoint content changed; restore the original snapshot")
        for name, config in data["items"].items():
            if args.resume or getattr(args, "deployment", None):
                resolve_collectors(deepcopy(config), cpu_count, frozen=True)
            source = config["adaptation"].get("checkpoint")
            if source and (data["source"] is None or source != data["source"]["path"]):
                raise ValueError(f"{name}: frozen source path differs from the root snapshot")
        allocation = root / ".allocation.json"
        previous = json.loads(allocation.read_text()) if allocation.exists() else {}
        prior_job = previous.get("job_id", data.get("allocation"))
        job = os.getenv("SLURM_JOB_ID")
        if args.resume and prior_job and prior_job != job:
            state = scheduler_state(prior_job)
            if state not in (None, "inactive"):
                raise ValueError(f"Slurm job {prior_job} is {state}. Wait for it to finish before resuming")
        atomic_json(allocation, dict(job_id=job, cpus_per_task=cpu_count,
                                     deployment=getattr(args, "deployment", None)))
        return data


def completed(out, config):
    if not (out / "final.pt").is_file():
        return False
    require_full_budget = True
    if config.get("continual"):
        results = out / "continual_results.json"
        if not results.is_file():
            return False
        curriculum = json.loads(results.read_text())
        require_full_budget = not curriculum.get("complete")
        if require_full_budget:
            gate = config["continual"].get("gate") or {}
            if not (gate.get("strict") and curriculum.get("stop_reason") == "global_budget_exhausted"
                    and curriculum["global_steps"] == config["experiment"]["total_steps"]):
                return False
        if "order" not in config["continual"]:
            return True
    summary = out / "run_summary.json"
    if not summary.is_file():
        return False
    summary = json.loads(summary.read_text())
    budget = config["experiment"].get("total_steps")
    key = "environment_steps" if budget is not None else "completed_episodes"
    if require_full_budget and int(summary.get(key, 0)) < (budget or config["experiment"]["episodes"]):
        return False
    if config["experiment"].get("async_evaluation"):
        from training.selection import verify_selected_checkpoint

        try:
            verify_selected_checkpoint(out, config)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, pickle.UnpicklingError) as exc:
            print(f"{out.name}: validation selection incomplete: {exc}", file=sys.stderr, flush=True)
            return False
    return True


def verify_cpu_item(config, affinity):
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", len(affinity)))
    if len(affinity) < cpus:
        raise ValueError(f"Slurm task requested {cpus} CPUs but has only {len(affinity)} in its affinity")
    resolve_collectors(deepcopy(config), cpus, frozen=True)
    experiment = config["experiment"]
    if experiment.get("async_evaluation") and experiment.get("async_evaluation_device", "cpu") != "cpu":
        raise ValueError("Independent CPU tasks require CPU evaluation")
    for agent in config["agents"].values():
        if agent.get("algorithm") in {"ppo", "mappo"}:
            params = {**config["training_defaults"], **agent.get("params", {})}
            if params.get("device") != "cpu" or params.get("collection_device") not in {None, "cpu"}:
                raise ValueError("Independent CPU tasks require CPU learner and collector devices")
    import torch

    if torch.cuda.is_available():
        raise ValueError("The independent CPU allocation exposes a CUDA device")


def validate_gpu(config):
    """CUDA indices remain relative to Slurm's task-local visibility."""
    device = config["training_defaults"].get("device", "cpu")
    if str(device).startswith("cuda"):
        import torch
        count = torch.cuda.device_count()
        if not count or ("SLURM_PROCID" in os.environ and count != 1):
            raise ValueError(f"Expected one visible GPU per Slurm task; found {count}; "
                             f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
        index = int(device.split(":")[1]) if ":" in device else 0
        if index >= count:
            raise ValueError(f"{device} is outside the task's {count} visible GPU(s); use cuda or cuda:0")


def completion_receipt(out, config, inputs):
    marker = out / "completed.json"
    receipt = dict(checkpoint=str(out / "final.pt"), run_id=config["_launch"]["run_id"])
    if inputs is not None:
        files = {key: sha256(out / key) for key in ("final.pt", "run_summary.json")}
        receipt.update(output=str(out), files=files, inputs=inputs)
    if marker.exists():
        if json.loads(marker.read_text()) != receipt:
            raise ValueError(f"Changed artifacts or dependencies for {out.name}")
    else:
        atomic_json(marker, receipt)
    return receipt


class TrainingFailure(RuntimeError):
    """The trainer exited before publishing a complete result."""


def run_item(args, name, config, identity, *, device_check=None, inputs=None):
    rank, size, affinity = identity
    out = args.root / name
    out.mkdir(exist_ok=True)
    with (out / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen, latest = out / "launch_config.yaml", out / "latest.pt"
        if frozen.exists():
            if yaml.safe_load(frozen.read_text()) != config:
                raise ValueError(f"{frozen}: differs from immutable root manifest")
            if not args.resume:
                raise ValueError(f"Existing experiment {out}; use --resume")
        else:
            if any(p.name != ".training.lock" for p in out.iterdir()):
                raise ValueError(f"{out}: missing original launch_config.yaml; refusing to overwrite history")
            atomic_yaml(frozen, config)
        if args.resume and completed(out, config):
            receipt = completion_receipt(out, config, inputs)
            print(f"{name}: already completed; skipping", flush=True)
            return receipt
        if (out / "completed.json").exists():
            raise ValueError(f"{out}: completion marker has no valid completed training result")
        capacity = len(affinity)
        if evaluation_workers(config) > 1:
            capacity = min(capacity, int(os.getenv("SLURM_CPUS_PER_TASK", capacity)))
        resolve_collectors(deepcopy(config), capacity, frozen=True)
        if args.prepare_only:
            return
        (device_check or validate_gpu)(config)
        run_id = config["_launch"]["run_id"]
        command = [sys.executable, str(REPO / "run.py"), "--scenario", str(frozen),
                   "--output-dir", str(out), "--run-id", run_id, "--no-render"]
        if args.resume and latest.exists():
            command += ["--resume", str(latest)]
        elif args.resume:
            # Initialization can fail before the first recovery checkpoint. Keep
            # its artifacts before run.py opens fresh CSV/config output files.
            previous = out / f"uncheckpointed_{uuid.uuid4().hex}"
            artifacts = [p for p in out.iterdir()
                         if p.name not in {".training.lock", "launch_config.yaml", "train.log", "attempts"}
                         and not p.name.startswith(("command_", "uncheckpointed_"))]
            if artifacts:
                previous.mkdir()
                for path in artifacts:
                    path.rename(previous / path.name)
            if artifacts or (out / "train.log").exists():
                print(f"{name}: no latest.pt; restarting from frozen initialization; "
                      f"prior train.log retained" + (f", other artifacts archived in {previous}" if artifacts else ""),
                      flush=True)
        environment = dict(os.environ)
        if getattr(args, "tasks", None):
            command = ["taskset", "--cpu-list", ",".join(map(str, affinity)), *command]
            environment["CUDA_VISIBLE_DEVICES"] = ""
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            environment.pop(key, None)
        attempt = out / "attempts" / f"{os.environ.get('SLURM_JOB_ID', 'local')}_{uuid.uuid4().hex}"
        attempt.mkdir(parents=True)
        record = dict(work_item=name, task=rank, tasks=size, cpu_affinity=affinity,
                      gpu=environment.get("CUDA_VISIBLE_DEVICES"), node=os.environ.get("SLURMD_NODENAME"),
                      slurm_job_id=os.environ.get("SLURM_JOB_ID"), started_unix=time.time(), status="running",
                      configuration=str(frozen), command=command, source_code_sha256=source_code_sha256(),
                      allow_code_change=getattr(args, "allow_code_change", False))
        atomic_json(attempt / "attempt.json", record)
        log_path = attempt / "train.log"
        print(f"Task {rank}/{size}: training {name}; log={log_path}", flush=True)
        try:
            with log_path.open("w") as log:
                # The trainer retains the lease if its supervising launcher exits.
                result = subprocess.run(command, cwd=REPO, env=environment, stdout=log,
                                        stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            record["returncode"] = result.returncode
            if result.returncode:
                raise TrainingFailure(f"{name}: exit {result.returncode}; see {log_path}; use --resume")
            if not completed(out, config):
                raise TrainingFailure(f"{name}: budget or checkpoint selection incomplete; use --resume")
            receipt = completion_receipt(out, config, inputs)
            record["status"] = "completed"
        except BaseException as exc:
            record.update(status="failed", error=str(exc))
            raise
        finally:
            record["finished_unix"] = time.time()
            atomic_json(attempt / "attempt.json", record)
            # Checkpoint writers atomically replace latest.pt, so the link pins this generation.
            if latest.is_file():
                try:
                    os.link(latest, attempt / "latest.pt")
                except OSError:
                    shutil.copy2(latest, attempt / "latest.pt")
        return receipt


def assignments(items, tasks):
    names = list(items)
    return {rank: names[rank::tasks] for rank in range(tasks)}


def verify_inputs(name, config, source_id):
    from agents.common.checkpoints import read_checkpoint
    from core.provenance import collect_map_protocols

    maps = config["maps"]
    if (not maps.get("shared_evaluation_maps", False)
            and not set(maps["selection"]).isdisjoint(maps.get("final_test", []))):
        raise ValueError(f"{name}: checkpoint selection and final-test maps overlap")
    protocols = collect_map_protocols(config["environment"])
    missing = [bundle for bundle in maps["available"]
               if bundle not in protocols or not protocols[bundle]["assets"]["image"]["sha256"]]
    if missing:
        raise ValueError(f"{name}: missing map files on this node: {', '.join(missing)}")
    if config["adaptation"]["mode"] == "lora" and config["algorithm"]["name"] == "ppo":
        if not source_id:
            raise ValueError(f"{name}: missing pretrained PPO base checkpoint")
        source = read_checkpoint(source_id["path"])["metadata"]
        if source["algorithm"] != "ppo" or source["adaptation"]["lora"] is not None:
            raise ValueError(f"{name}: expected a pretrained PPO base checkpoint")


def scheduler_state(job):
    """Look up the exact allocation, including a pending automatic requeue."""
    if not job or not shutil.which("squeue"):
        return None
    listing = subprocess.check_output(
        ["squeue", "--me", "--noheader", "--format=%i %T"], text=True, timeout=15)
    for row in listing.splitlines():
        fields = row.split()
        if len(fields) == 2 and fields[0] == str(job):
            return fields[1]
    return "inactive"


def lease_active(path):
    if not path.exists():
        return False
    with path.open("r") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def launch_status(root):
    data = yaml.safe_load((root / "launch_manifest.yaml").read_text())
    items = data["items"]
    check_trial_keys(items, data["source"])
    graph = work_graph(items)
    allocation = root / ".allocation.json"
    info = json.loads(allocation.read_text()) if allocation.exists() else {}
    job = info.get("job_id", data.get("allocation"))
    status = {"allocation": job, "scheduler": scheduler_state(job),
              "active": lease_active(root / ".allocation.lock"), "items": {}}
    rows = status["items"]
    for name in dependency_order(graph):
        out = root / name
        attempts = sorted((out / "attempts").glob("*/attempt.json"), key=lambda p: p.stat().st_mtime_ns)
        last = json.loads(attempts[-1].read_text()) if attempts else {}
        row = rows[name] = {"state": "queued", "attempts": len(attempts)}
        if attempts:
            row["log"] = str(attempts[-1].with_name("train.log"))
        if lease_active(out / ".training.lock"):
            row["state"] = "running"
        elif any(rows[p]["state"] in {"failed", "blocked", "interrupted"} for p in graph[name]):
            row["state"] = "blocked"
        elif (out / "completed.json").exists():
            receipt = json.loads((out / "completed.json").read_text())
            try:
                if receipt["run_id"] != items[name]["_launch"]["run_id"]:
                    raise ValueError("Run ID differs from manifest")
                if not (out / "final.pt").is_file() or not (out / "run_summary.json").is_file():
                    raise ValueError("Missing training output")
                if "files" in receipt:
                    verify_artifacts(receipt)
                row["state"] = "completed"
            except (ValueError, OSError, KeyError) as exc:
                row.update(state="failed", error=str(exc))
        elif last:
            row["state"] = "failed" if last["status"] == "failed" else "interrupted"
            if last.get("error"):
                row["error"] = last["error"]
    return status


def check_placement(args, configs):
    if getattr(args, "deployment", None):
        for name, config in configs.items():
            params = config["training_defaults"]
            devices = [params.get("device"), params.get("collection_device")]
            if config["experiment"].get("async_evaluation"):
                devices.append(config["experiment"].get("async_evaluation_device"))
            gpu = any(str(d).startswith("cuda") for d in devices)
            if gpu != bool(args.job_gpu):
                raise ValueError(f"{name}: deployment GPU request differs from scenario devices {devices}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", help="Required for new runs; recovery reads the root manifest")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", type=Path, help="Source to freeze; defaults to the scenario checkpoint")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-code-change", action="store_true",
                        help="Explicitly accept unproven training-code compatibility on recovery; preserves frozen settings")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--envs-per-worker", type=int)
    parser.add_argument("--reserved-cpus", type=int)
    parser.add_argument("--status", action="store_true", help="Show scheduler, attempts and verified results")
    parser.add_argument("--max-failures", type=int, default=0, help="Automatic retries per failed trainer")
    parser.add_argument("--deployment", help="Placement profile in configs/deployment")
    parser.add_argument("--plan-cpus", type=int, help="CPUs per task for --plan")
    parser.add_argument("--tasks", type=int, help="Local CPU tasks, or simulated task count with --plan")
    parser.add_argument("--plan", action="store_true", help="Resolve and print assignment; no writes or training")
    parser.add_argument("--prepare-only", action="store_true", help="Freeze configurations without training")
    parser.add_argument("--independent-cpu", action="store_true", help="Require one CPU-only independent task per node")
    parser.add_argument("--dispatch-id", type=uuid.UUID, help=argparse.SUPPRESS)
    parser.add_argument("--shared-token", help="Verify the run directory is shared with the batch host")
    parser.add_argument("--verify-allocation", action="store_true", help="Verify the assigned work item before training")
    args = parser.parse_args(argv)
    args.root = args.root.expanduser().resolve()
    if args.status:
        print(yaml.safe_dump(launch_status(args.root), sort_keys=False))
        return
    if args.max_failures < 0:
        parser.error("--max-failures must be nonnegative")
    if not args.scenario and not args.resume:
        parser.error("New experiments require --scenario")
    if args.allow_code_change and not args.resume:
        parser.error("--allow-code-change requires --resume")
    if args.resume and (cli_overrides(args) or args.source):
        parser.error("Recovery uses frozen settings; omit source, seed and configuration overrides")
    identity = task_identity(independent_cpu=True) if args.independent_cpu else task_identity()
    rank, size, affinity = identity
    if args.plan_cpus is not None and (not args.plan or args.plan_cpus < 1):
        parser.error("--plan-cpus requires --plan and a positive integer")
    if args.tasks is not None and args.tasks < 1:
        parser.error("--tasks requires a positive integer")
    resources = {}
    tasks = args.tasks or size
    capacity = args.plan_cpus or (len(affinity) // args.tasks if args.tasks else len(affinity))
    if args.deployment:
        tasks, capacity, resources = deployment_limits(args, size, affinity, REPO)
    if args.tasks and not args.plan:
        if args.independent_cpu or args.verify_allocation or "SLURM_PROCID" in os.environ or size != 1:
            parser.error("Use Slurm task counts for allocations and --tasks for local CPU runs")
        if not shutil.which("taskset"):
            parser.error("Local CPU tasks require taskset")
    if capacity < 1:
        parser.error("Fewer available CPUs than tasks")
    if args.plan:
        if args.resume:
            data = yaml.safe_load((args.root / "launch_manifest.yaml").read_text())
            validate_revision(data, allow_code_change=args.allow_code_change)
            configs = data["items"]
            check_trial_keys(configs, data["source"])
            for config in configs.values():
                resolve_collectors(deepcopy(config), capacity, frozen=True)
        else:
            configs = prepare_configs(args, capacity)[0]
        check_placement(args, configs)
        graph = work_graph(configs)
        order = dependency_order(graph)
        if any(graph.values()):
            placement = {"depends": graph, "initially_ready": [name for name in order if not graph[name]],
                         "task_limit": tasks}
        else:
            placement = {"assignment": assignments(configs, tasks), "max_concurrent_items": min(tasks, len(configs))}
        print(yaml.safe_dump({**placement, **resources,
                              "trial_keys": {n: c["_launch"]["trial_key"] for n, c in configs.items()},
                              "outputs": {n: str(args.root / n) for n in configs},
                              "cpus_per_task": capacity,
                              "required_cpus": {name: training_cpus(c, c["experiment"]["parallel_envs"],
                                                                    c["experiment"]["envs_per_worker"])
                                                for name, c in configs.items()},
                              "evaluation_workers": {n: evaluation_workers(c) for n, c in configs.items()},
                              "collectors": {n: {k: c["experiment"][k] for k in ("parallel_envs", "envs_per_worker")}
                                            for n, c in configs.items()}}, sort_keys=False))
        return
    if args.independent_cpu and (not args.shared_token or
            (args.root / ".allocation.lock").read_text().strip() != args.shared_token):
        raise ValueError(f"{args.root} is not shared with the batch host")
    if "SLURM_PROCID" in os.environ:
        return dispatch(args, identity, tasks, capacity)
    if args.resume and not args.root.is_dir():
        parser.error("Missing recovery root")
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".allocation.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Experiment already has an active allocation") from None
        return dispatch(args, identity, tasks, capacity)


def dispatch(args, identity, tasks, capacity):
    rank, size, affinity = identity
    data = prepare_manifest(args, capacity)
    items = data["items"]
    graph = work_graph(items)
    dependency_order(graph)
    dynamic = any(graph.values()) and not args.prepare_only
    queues = assignments(items, tasks)
    assigned = queues[rank]
    if args.verify_allocation:
        # Any rank can claim any ready job when dependencies are present.
        for name in (items if dynamic else assigned):
            config = data["items"][name]
            if args.independent_cpu:
                verify_cpu_item(config, affinity)
            else:
                resolve_collectors(deepcopy(config), len(affinity), frozen=True)
                validate_gpu(config)
            verify_inputs(name, config, data["source"])
            exp = config["experiment"]
            print(f"Verified {name}: rank={rank} node={os.environ.get('SLURMD_NODENAME', 'local')} "
                  f"cpus={os.environ.get('SLURM_CPUS_PER_TASK', len(affinity))} "
                  f"collectors={exp['parallel_envs']}x{exp['envs_per_worker']} "
                  f"eval_workers={evaluation_workers(config)} device={config['training_defaults']['device']} "
                  f"root={args.root}", flush=True)
        return

    from threading import Event

    stopping = Event()
    attempt = uuid.uuid4().hex
    if dynamic and size > 1:
        if not args.dispatch_id:
            raise ValueError("Multi-rank dependencies require a shared --dispatch-id from the batch launcher")
        attempt = args.dispatch_id.hex

    def run_queue(task):
        def run(name, **kwargs):
            if args.independent_cpu:
                verify_cpu_item(items[name], affinity)
            current = args
            for retry in range(args.max_failures + 1):
                try:
                    return run_item(current, name, items[name], task, **kwargs)
                except TrainingFailure as exc:
                    if retry == args.max_failures or stopping.is_set():
                        raise
                    print(f"{exc}. Retrying {retry + 1}/{args.max_failures}", file=sys.stderr, flush=True)
                    current = argparse.Namespace(**{**vars(args), "resume": True})

        if dynamic:
            rows = run_ready(args.root, attempt, graph, run, stopping)
            failed = [name for name, row in rows.items() if row["state"] != "completed"]
            if task[0] == 0:
                for name in failed:
                    print(f"{name}: {rows[name]['failure']}", file=sys.stderr, flush=True)
                if not failed and not stopping.is_set():
                    print(f"Verified results: {report(args.root, attempt, items, rows)}", flush=True)
            return failed
        failures = []
        for name in queues[task[0]]:
            if stopping.is_set():
                break
            try:
                run(name)
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"{name}: {exc}", file=sys.stderr, flush=True)
                failures.append(name)
        return failures

    if args.tasks:
        from concurrent.futures import ThreadPoolExecutor

        # Each thread supervises training subprocesses on its own CPU set.
        identities = [(i, tasks, affinity[i * capacity:(i + 1) * capacity])
                      for i, names in queues.items() if names]
        with ThreadPoolExecutor(max_workers=len(identities)) as pool:
            try:
                failures = [name for failed in pool.map(run_queue, identities) for name in failed]
            except KeyboardInterrupt:
                stopping.set()
                raise
    else:
        failures = run_queue(identity)
    if failures:
        raise SystemExit("Failed work items: " + ", ".join(dict.fromkeys(failures)))
