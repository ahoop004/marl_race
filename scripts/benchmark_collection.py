"""Compare collection layouts from configs/collection_matrix.json on one host."""
import argparse
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from utils.cpu_affinity import cpu_placement
from marl_race.analysis.performance import boundary_seconds, read_summary
from marl_race.execution.resources import required_cpus

DEFAULT_CONFIG = PROJECT_ROOT / "configs/collection_matrix.json"



def run_training(command, destination, profile):
    if not profile or shutil.which("nvidia-smi") is None:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        return
    # Device-wide samples include startup/saving and other GPU users. Keep this
    # diagnostic in separate profiled runs, outside the throughput comparison.
    with tempfile.TemporaryFile(mode="w+") as samples:
        sampler = subprocess.Popen([
            "nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits", "--loop-ms=500"],
            stdout=samples, stderr=subprocess.DEVNULL)
        try:
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        finally:
            sampler.terminate()
            try:
                sampler.wait(timeout=5)
            except subprocess.TimeoutExpired:
                sampler.kill()
                sampler.wait()
        summary_path = destination / "run_summary.json"
        summary = json.loads(summary_path.read_text())
        devices = {key.split("/")[2]: value.removeprefix("GPU-").lower()
                   for key, value in summary.items()
                   if key.startswith("perf/cuda_devices/") and key.endswith("/uuid")}
        rows = {index: [] for index in devices}
        samples.seek(0)
        for line in samples:
            try:
                _, uuid, utilization, memory = (part.strip() for part in line.split(","))
                utilization, memory = map(float, (utilization, memory))
            except ValueError:
                continue
            for index, expected_uuid in devices.items():
                # Slurm can remap CUDA ordinal 0 to any physical GPU index.
                if uuid.removeprefix("GPU-").lower() == expected_uuid:
                    rows[index].append((utilization, memory))
        groups = {f"perf/cuda_devices/{index}/sampling/": values for index, values in rows.items()}
        primary = str(summary.get("perf/cuda_device_index"))
        groups["perf/cuda_device_sampling/"] = rows.get(primary, [])
        for prefix, values in groups.items():
            if values:
                summary.update({prefix + "scope": "device-wide, whole run including startup and saving",
                                prefix + "interval_seconds": .5, prefix + "samples": len(values),
                                prefix + "mean_utilization_percent": sum(row[0] for row in values) / len(values),
                                prefix + "max_utilization_percent": max(row[0] for row in values),
                                prefix + "peak_memory_used_bytes": int(max(row[1] for row in values) * 1024**2)})
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")


def placement_masks(placement, count, minimum):
    """Use one allowed logical CPU per physical core; never widen the allocation."""
    if not placement["cpu_affinity"]:
        raise ValueError("Affinity experiments require Linux sched_getaffinity")
    sockets = {}
    for row in placement["cpu_topology"]:
        if row["socket"] is None or row["core"] is None:
            raise ValueError("Affinity experiments require Linux CPU socket/core topology")
        sockets.setdefault(row["socket"], {}).setdefault(row["core"], row["cpu"])
    pools = [list(cores.values()) for _, cores in sorted(sockets.items())]
    local = max(pools, key=len)
    if count < minimum or count > len(local):
        raise ValueError(f"--placement-cpus must be between {minimum} and {len(local)} "
                         "allocated physical cores on a single socket")
    masks = {"inherited": None, "socket": sorted(local[:count])}
    if len(pools) > 1:
        spread = [pool[index] for index in range(max(map(len, pools)))
                  for pool in pools if index < len(pool)]
        masks["spread"] = sorted(spread[:count])
    return masks


def training_command(args, frames, destination, mask=None, *, backend="process", collection_device="cpu",
                     workers=None, envs_per_worker=None, compilation=None):
    workload = args.config["algorithms"][args.algorithm]
    workers = args.workers if workers is None else workers
    envs_per_worker = args.envs_per_worker if envs_per_worker is None else envs_per_worker
    command = [sys.executable, str(PROJECT_ROOT / "run.py"), "--scenario", workload["scenario"],
               "--total-steps", str(args.total_steps), "--seed", str(args.seed), "--no-wandb", "--no-render",
               "--torch-threads", str(args.torch_threads), "--output-dir", str(destination),
               "--run-id", destination.name, "--quiet"]
    overrides = [f"experiment.parallel_envs={workers}",
                 f"experiment.envs_per_worker={envs_per_worker}",
                 f"++algorithm.params.frames_per_batch={frames}",
                 *(f"algorithm.params.{key}={workload[key]}" for key in ("n_steps", "batch_size", "n_epochs")),
                 f"execution.params.device={args.learner_device}",
                 f"execution.params.collection_device={collection_device}", "evaluation.enabled=false",
                 *args.config.get("overrides", []),
                 "++experiment.measure_services=true", "++logging.telemetry=true",
                 f"++experiment.measure_stages={str(getattr(args, 'profile', False)).lower()}",
                 f"++experiment.measure_cuda_sync={str(getattr(args, 'profile', False)).lower()}",
                 "experiment.measure_mpc=false",
                 "experiment.measure_hybrid=false",
                 f"++experiment.profiling_warmup_updates={args.compile_warmup_updates if compilation is not None else 1}",
                 "checkpoint.every_steps=null", "checkpoint.every_updates=null"]
    if compilation is not None:
        value = "false" if compilation == "eager" else (
            "{actor:" + str(compilation in {"actor", "both"}).lower() +
            ",critic:" + str(compilation in {"critic", "both"}).lower() +
            ",mode:" + args.compile_mode + "}")
        overrides.append("++execution.params.compile_networks=" + value)
    if backend != "process":
        overrides.append(f"++experiment.collection_backend={backend}")
    for override in overrides:
        command.extend(["--set", override])
    if mask is not None:
        command = ["taskset", "--cpu-list", ",".join(map(str, mask)), *command]
    return command


def report_run(destination, target, mask, allowed, *, backend="process", collection_device="cpu",
               learner_device=None, compilation=None, compile_mode=None):
    summary = read_summary(destination)
    snapshot = json.loads((destination / "config_snapshot.json").read_text())
    config = snapshot["config"]
    execution = snapshot["provenance"]["execution"]
    actual = summary["environment_steps"]
    batch = summary["perf/last_collection_batch_frames"]
    for name, expected in (("collection_backend", backend), ("collection_device", collection_device),
                           ("learner_device", learner_device)):
        measured = summary.get(f"perf/{name}", execution.get(name))
        if expected is not None and measured != expected:
            raise RuntimeError(f"{destination}: {name} did not match requested {expected}")
    if config["experiment"]["total_steps"] != target:
        raise RuntimeError(f"{destination}: saved decision target did not match requested {target}")
    if not target <= actual < target + batch:
        raise RuntimeError(f"{destination}: invalid collected budget {actual} for target {target}")
    if compilation is not None:
        for role in ("actor", "critic"):
            expected = compilation in {role, "both"}
            if summary.get(f"perf/compilation/{role}") is not expected:
                raise RuntimeError(f"{destination}: {role} compilation did not match requested {compilation}")
        if compilation != "eager" and (summary.get("perf/compilation/backend") != "inductor" or
                (compile_mode is not None and summary.get("perf/compilation/mode") != compile_mode)):
            raise RuntimeError(f"{destination}: compilation backend/mode did not match the requested experiment")
    parent = summary["perf/process/cpu_affinity"]
    if parent is not None and ((allowed is not None and not set(parent).issubset(allowed))
                               or (mask is not None and parent != mask)):
        raise RuntimeError(f"{destination}: parent affinity does not match the allocated placement")
    worker_masks = {key: value for key, value in summary.items()
                    if key.startswith("perf/workers/") and key.endswith("/cpu_affinity")}
    expected_workers = int(summary["perf/worker_count"])
    expected_processes = expected_workers if summary["perf/environment_slots"] > 1 or backend == "centralized" else 0
    if len(worker_masks) != expected_processes or any(value != parent for value in worker_masks.values()):
        raise RuntimeError(f"{destination}: workers did not inherit the parent affinity")
    worker_pids = {value for key, value in summary.items()
                   if key.startswith("perf/workers/") and key.endswith("/pid")}
    if len(worker_pids) != expected_processes:
        raise RuntimeError(f"{destination}: worker process count did not match the configured layout")
    boundaries = boundary_seconds(summary, ("collection", "aggregation", "update", "weight_sync",
                                             "rollout_device_transfer", "gae", "optimization", "worker_wait"))
    report = dict(run=str(destination), decisions=actual, budget_overshoot=actual - target,
                          collection_batches=summary.get("perf/collection_batches"), actual_batch_frames=batch,
                          decisions_per_second=summary["perf/environment_steps_per_second"],
                          steady_decisions_per_second=summary.get("perf/steady_environment_steps_per_second"),
                          learner_samples_per_second=summary["perf/learner_samples_per_second"],
                          physics_steps_per_second=summary["perf/physics_steps_per_second"],
                          physics_steps=summary["physics_steps"], completed_episodes=summary["completed_episodes"],
                          learner_samples=summary["agent_steps"], optimizer_steps=summary["optimizer_steps"],
                          backend=backend, collection_device=collection_device, learner_device=learner_device,
                          cpu_affinity=parent, worker_affinity_verified=True,
                          expected_worker_processes=expected_processes,
                          actual_worker_processes=len(worker_pids),
                          source_commit=snapshot["provenance"].get("git", {}).get("commit"),
                          source_dirty=snapshot["provenance"].get("git", {}).get("dirty"),
                          worker_startup_seconds=summary.get("perf/boundaries/initialization/worker_startup_seconds"),
                          parent_peak_rss_bytes=summary.get("perf/process/peak_rss_bytes"),
                          warmup_collection_seconds=summary.get("perf/boundaries/warmup/collection_seconds"),
                          warmup_update_seconds=summary.get("perf/boundaries/warmup/update_seconds"),
                          steady_collection_seconds=summary.get("perf/boundaries/steady/collection_seconds"),
                          steady_update_seconds=summary.get("perf/boundaries/steady/update_seconds"),
                          worker_wait_seconds=boundaries.pop("worker_wait"),
                          last_batch_worker_imbalance_ratio=summary.get("perf/workers/batch_imbalance_ratio"),
                          worker_wait_overlaps_collection=True, **boundaries,
                          profiling={key: value for key, value in summary.items()
                                     if key.startswith(("perf/inference/", "perf/cuda_collection/", "perf/workload/",
                                                        "perf/cuda_devices/", "perf/cuda_device_sampling/", "perf/compilation/"))
                                     or (key.startswith("perf/workers/") and "/compilation/" in key)})
    print(json.dumps(report), flush=True)
    return report


def parse_layout(value):
    try:
        layout = tuple(int(part) for part in value.split("x"))
    except ValueError:
        layout = ()
    if len(layout) != 3 or min(layout) < 1:
        raise argparse.ArgumentTypeError("Layouts must be positive WORKERSxENVS_PER_WORKERxFRAMES, e.g. 8x2x1024")
    return layout


def matrix_candidates(args, masks):
    config = args.config
    if args.matrix in {"inference", "devices"}:
        return [(args.workers, args.envs_per_worker, args.frames_per_batch, name, None, backend, parse_device(device))
                for name, (backend, device) in config[args.matrix].items()]
    if args.matrix == "compilation":
        return [(args.workers, args.envs_per_worker, args.frames_per_batch, name, None,
                 args.collection_backend, args.collection_device) for name in config["compilation"]]
    if args.matrix == "layouts":
        defaults = config["algorithms"][args.algorithm].get("layouts", config.get("layouts", []))
        layouts = args.layout or [parse_layout(item) for item in defaults]
        return [(workers, envs, size, "inherited", None, "process", "cpu")
                for workers, envs, size in dict.fromkeys(layouts)]
    frames = config["batches"] if args.matrix == "batches" else (args.frames_per_batch,)
    return [(args.workers, args.envs_per_worker, size, name, mask, "process", "cpu")
            for size in frames for name, mask in masks.items()]


def parse_device(value):
    if value in {"cpu", "cuda"} or (value.startswith("cuda:") and value[5:].isdigit()):
        return value
    raise argparse.ArgumentTypeError("Device must be cpu, cuda, or cuda:<index>")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", choices=("layouts", "batches", "affinity", "inference", "compilation", "devices"), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--algorithm", default="ppo", help="Workload key from the matrix configuration")
    for key in ("workers", "envs-per-worker", "frames-per-batch", "total-steps", "repetitions",
                "torch-threads", "compile-warmup-updates", "seed"):
        parser.add_argument(f"--{key}", type=int)
    parser.add_argument("--layout", type=parse_layout, action="append",
                        help="Repeat for multiple WORKERSxENVSxFRAMES layouts")
    parser.add_argument("--learner-device", type=parse_device, default="cuda")
    parser.add_argument("--collection-backend", choices=("process", "centralized"), default="process",
                        help="Backend for compilation experiments")
    parser.add_argument("--collection-device", type=parse_device, default="cpu",
                        help="Inference device for compilation experiments")
    parser.add_argument("--compile-mode", choices=("default", "max-autotune-no-cudagraphs"), default="default")
    parser.add_argument("--placement-cpus", type=int, default=None,
                        help="Physical cores for socket/spread; default is one thread budget per process")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs" / "collection")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running or creating files")
    parser.add_argument("--profile", action="store_true",
                        help="Enable detailed inference/transfer timing; use separate runs for throughput")
    args = parser.parse_args()
    args.config = json.loads(args.config.read_text())
    if args.algorithm not in args.config["algorithms"]:
        parser.error("Unknown workload in collection matrix")
    for key, value in args.config["defaults"].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.matrix == "devices":
        if args.learner_device not in {"cuda", "cuda:0"}:
            parser.error("--matrix devices requires --learner-device cuda:0")
        args.learner_device = "cuda:0"
    if args.layout and args.matrix != "layouts":
        parser.error("--layout is only supported with --matrix layouts")
    if min(args.workers, args.envs_per_worker, args.frames_per_batch, args.total_steps,
           args.repetitions, args.torch_threads, args.compile_warmup_updates) < 1:
        parser.error("Counts and budgets must be positive")
    placement = cpu_placement()
    print("Inherited placement: " + json.dumps(placement), flush=True)
    masks = {"inherited": None}
    if args.matrix == "affinity":
        if shutil.which("taskset") is None:
            parser.error("Affinity experiments require taskset")
        try:
            minimum = required_cpus(args.workers, args.envs_per_worker, 0, threads=args.torch_threads)
            count = minimum if args.placement_cpus is None else args.placement_cpus
            masks = placement_masks(placement, count, minimum)
        except ValueError as exc:
            parser.error(str(exc))
    try:
        candidates = matrix_candidates(args, masks)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    if not candidates:
        parser.error("The selected matrix has no candidates")
    for workers, envs, frames, name, mask, backend, _ in candidates:
        if args.matrix == "compilation" and name not in {"eager", "actor", "critic", "both"}:
            parser.error(f"Unknown compilation setting {name}")
        if backend not in {"process", "centralized"} or type(frames) is not int or frames < 1:
            parser.error(f"Invalid collection settings for {name}")
        needed = required_cpus(workers, envs, 0, threads=args.torch_threads, centralized=backend == "centralized")
        allowed = mask or placement["cpu_affinity"]
        if allowed and needed > len(allowed) and not args.dry_run:
            parser.error(f"{workers}x{envs} requires {needed} CPUs, allocation has {len(allowed)}")
    for repeat in range(1, args.repetitions + 1):
        # Rotate order to reduce bias from node load/warm caches between repetitions.
        offset = (repeat - 1) % len(candidates)
        for workers, envs, size, name, mask, backend, device in candidates[offset:] + candidates[:offset]:
            compilation = name if args.matrix == "compilation" else None
            destination = args.output_root.resolve() / args.algorithm / args.matrix / (
                f"w{workers}e{envs}_f{size}_{name}_r{repeat}")
            command = training_command(args, size, destination, mask, backend=backend, collection_device=device,
                                       workers=workers, envs_per_worker=envs, compilation=compilation)
            print(shlex.join(command), flush=True)
            if args.dry_run:
                continue
            if destination.exists():
                parser.error(f"Output already exists: {destination}; use another --output-root")
            run_training(command, destination, args.profile)
            report_run(destination, args.total_steps, mask, placement["cpu_affinity"],
                       backend=backend, collection_device=device, learner_device=args.learner_device,
                       compilation=compilation, compile_mode=args.compile_mode)


if __name__ == "__main__":
    main()
