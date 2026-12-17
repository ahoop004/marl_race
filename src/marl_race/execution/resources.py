"""Resource arithmetic for host-side plans and trainer preflight."""
import os


def trial_slots(resources, nodes):
    """Each trial must fit entirely on one node, including its GPU request."""
    return sum(min(int(node.get(key, 0) // amount) for key, amount in resources.items() if amount)
               for node in nodes)


def required_cpus(workers, envs_per_worker, reserved, *, threads=1, centralized=False, evaluators=0):
    """Serial collection runs in the learner process. Other layouts spawn workers."""
    for name, value in (("workers", workers), ("envs_per_worker", envs_per_worker), ("torch_threads", threads)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(reserved) is not int or reserved < 0:
        raise ValueError("reserved_cpus must be a nonnegative integer")
    serial = workers == envs_per_worker == 1 and not centralized
    # Serial collection shares the learner. A background evaluator becomes
    # the coordinator for a separate pool when more than one worker is used.
    if serial and not evaluators:
        return threads
    services = max(reserved, threads + int(evaluators > 0))
    if evaluators > 1:
        services += evaluators
    return services + (0 if serial else workers * threads)


def training_cpus(config, workers, envs_per_worker):
    """Include asynchronous selection, its coordinator and any evaluation pool."""
    from training.evaluation_config import evaluation_workers

    experiment = config["experiment"]
    policy = config.get("execution", {}).get("collector", {})
    count = evaluation_workers(config)
    return required_cpus(workers, envs_per_worker, policy.get("reserved_cpus", 1),
                         threads=experiment.get("torch_threads", 1),
                         centralized=experiment.get("collection_backend") == "centralized",
                         evaluators=count if experiment.get("async_evaluation") else 0)


def deployment_profile(name, repo):
    """Load placement constraints separately from the immutable learning configuration."""
    import re
    import yaml

    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Expected a deployment name from configs/deployment")
    path = repo / "configs" / "deployment" / f"{name}.yaml"
    if not path.is_file():
        raise ValueError(f"Unknown deployment profile: {path}")
    profile = yaml.safe_load(path.read_text())
    if not isinstance(profile, dict) or set(profile) != {"target", "nodes", "per_node", "per_job", "max_concurrent_trials"}:
        raise ValueError(f"Invalid deployment settings in {path}")
    if profile["target"] not in ("local", "slurm"):
        raise ValueError("Deployment target must be local or slurm")
    for key in ("nodes", "max_concurrent_trials"):
        if type(profile[key]) is not int or profile[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("per_node", "per_job"):
        values = profile[key]
        if not isinstance(values, dict) or set(values) != {"cpu", "gpu", "memory_mib"}:
            raise ValueError(f"{key} requires cpu, gpu and memory_mib")
        for resource, value in values.items():
            if type(value) is not int or value < (0 if resource == "gpu" else 1):
                raise ValueError(f"Invalid {key}.{resource}: {value!r}")
    if profile["per_job"]["gpu"] > 1:
        raise ValueError("Independent jobs support at most one GPU each")
    if profile["target"] == "local" and profile["nodes"] != 1:
        raise ValueError("Local deployments require one node")
    return profile


def placement_limit(profile, node):
    """Count whole jobs per node before applying the cluster concurrency cap."""
    job = profile["per_job"]
    slots = trial_slots(job, [node])
    if not slots:
        missing = [f"{key}: needs {amount}, available {node[key]}" for key, amount in job.items()
                   if node[key] < amount]
        raise ValueError("Job does not fit on one node (" + ", ".join(missing) + ")")
    return min(profile["max_concurrent_trials"], profile["nodes"] * slots)


def available_memory_mib():
    """Bound Linux host memory by any lower cgroup v2 allocation."""
    from pathlib import Path

    fields = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(line.split()[1]) for line in fields if line.startswith("MemAvailable:")) // 1024
    root = Path("/sys/fs/cgroup")
    if (root / "memory.max").exists():
        limit = (root / "memory.max").read_text().strip()
        if limit.isdecimal():
            remaining = int(limit) - int((root / "memory.current").read_text())
            available = min(available, max(0, remaining // 1048576))
    return available


def deployment_limits(args, size, affinity, repo):
    """Resolve native placement using either a preview or the live allocation."""
    profile = deployment_profile(args.deployment, repo)
    job, node = profile["per_job"], dict(profile["per_node"])
    local = profile["target"] == "local"
    if args.plan_cpus is not None:
        raise ValueError("Set per_job.cpu in the deployment profile instead of --plan-cpus")
    if local:
        if job["gpu"] or args.independent_cpu or "SLURM_PROCID" in os.environ:
            raise ValueError("Local native deployment requires CPU jobs outside Slurm")
        node["cpu"] = min(node["cpu"], len(affinity))
        node["memory_mib"] = min(node["memory_mib"], available_memory_mib())
    else:
        if job["gpu"] and profile["nodes"] != 1:
            raise ValueError("Use Ray for multi-node GPU deployments")
        if not args.plan:
            if "SLURM_PROCID" not in os.environ or bool(job["gpu"]) == args.independent_cpu:
                raise ValueError("Use the matching CPU or GPU Slurm launcher for this deployment")
            if int(os.getenv("SLURM_JOB_NUM_NODES", 1)) > profile["nodes"]:
                raise ValueError("Slurm node count exceeds deployment limit")
            allocated = int(os.getenv("SLURM_CPUS_PER_TASK", len(affinity)))
            if min(allocated, len(affinity)) < job["cpu"]:
                raise ValueError(f"Slurm task needs {job['cpu']} CPUs, got {min(allocated, len(affinity))}")
            memory = int(os.getenv("SLURM_MEM_PER_NODE", 0))
            if not memory and os.getenv("SLURM_MEM_PER_CPU"):
                memory = int(os.environ["SLURM_MEM_PER_CPU"]) * allocated * (size if job["gpu"] else 1)
            if memory:
                node["memory_mib"] = min(node["memory_mib"], memory)
    limit = placement_limit(profile, node)
    if not local and not job["gpu"]:
        limit = min(limit, profile["nodes"])  # One CPU task per Slurm node.
    tasks = args.tasks or (limit if args.plan or local else size)
    if tasks > limit:
        raise ValueError(f"Requested {tasks} jobs but deployment fits {limit}: {job=} {node=}")
    if local:
        args.tasks = tasks
    args.job_gpu = job["gpu"]
    preview = dict(deployment=args.deployment, per_job=job, per_node=node, concurrency_limit=limit)
    if not local:
        per_node = tasks if job["gpu"] else 1
        preview["sbatch"] = [f"--nodes={tasks // per_node}", f"--ntasks={tasks}",
                             f"--cpus-per-task={job['cpu']}", f"--mem={job['memory_mib'] * per_node}M"]
        if job["gpu"]:
            preview["sbatch"].append("--gpus-per-task=1")
    return tasks, job["cpu"], preview
