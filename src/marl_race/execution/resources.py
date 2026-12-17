"""Resource arithmetic for host-side plans and trainer preflight."""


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
