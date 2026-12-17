"""Resolve training inputs and assemble the learner, provenance and primary writer."""
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Optional

from application.checkpoints import normalize_resume_budget, resolve_checkpoint_path, validate_resume_experiment
from agents.common.checkpoints import read_checkpoint
from core.task_builder import create_race_task
from core.run_id import resolve_run_id, set_run_id_env
from core.provenance import build_run_provenance, learner_parameter_counts
from loggers.csv_logger import CSVLogger
from loggers.wandb_logger import WandbLogger
from loggers.metric_policy import MetricPolicy, TrainingLogPolicy
from training.algorithms import select_algorithm, learner_params, create_learner
from training.selection import create_selection_evaluator
from training.runtime import seed_process
from training.hooks import CheckpointHook, ConsoleHook, EvaluationCheckpointHook, TrainingLogHook
from utils.torch_io import resolve_device, resolve_collection_device


@dataclass
class TrainingSetup:
    algorithm: str
    run_id: str
    output_dir: str
    task: Any
    learner: Any
    params: dict
    logging_policy: TrainingLogPolicy
    wandb_logger: WandbLogger | None
    collection_device: str
    collection_backend: str
    workers: int
    envs_per_worker: int
    recovery_state: dict | None
    recovery_source: dict | None
    backbone: dict | None


def _resolve_sources(scenario, args, trainable_ids, distributed, total_steps, training_episodes):
    """Validate protocol, immutable inputs and resume budget before creating a learner."""
    hierarchy = scenario.get("hierarchical", {})
    backbone = None
    agent_configs = scenario["agents"]
    exp_cfg = scenario["experiment"]
    from training.evaluation_config import evaluation_workers, selection_reserve
    if evaluation_workers(scenario) > 1:
        reserved = scenario.get("execution", {}).get("collector", {}).get("reserved_cpus", 1)
        required = selection_reserve(scenario, reserved) + exp_cfg["parallel_envs"] * exp_cfg.get("torch_threads", 1)
        available = len(os.sched_getaffinity(0))
        available = min(available, int(os.getenv("SLURM_CPUS_PER_TASK", available)))
        if required > available:
            raise ValueError(f"Parallel evaluation layout requires {required} CPUs, only {available} available")
    unified = scenario.get("protocol") == "ppo-unified-v1"
    phase = scenario.get("phase2")
    if phase and not unified:
        raise ValueError("Phase 2 requires the unified protocol")
    pipeline = scenario.get("pipeline")
    if unified:
        p = scenario["training_defaults"]
        slots = exp_cfg["parallel_envs"] * exp_cfg["envs_per_worker"]
        if (slots < 2 or exp_cfg["collection_backend"] != "process" or distributed
                or p["frames_per_batch"] % slots
                or (not hierarchy.get("rollout_ll_steps") and (
                    p["n_steps"] % p["frames_per_batch"] or total_steps % p["n_steps"]
                    or p["n_steps"] % p["batch_size"]))):
            raise ValueError("Unified PPO needs aligned grouped process collection and whole updates")
        if phase:
            from application.phase2 import pinned_source
            source = Path(scenario["adaptation"]["checkpoint"])
            if pipeline:
                if source.name != "p0.pt" or source.parent.name != "pin" or str(source) != args.checkpoint:
                    raise ValueError("V2 transfer requires the immutable P0 snapshot")
                backbone = read_checkpoint(source)
                base = backbone["metadata"]["configuration"]["pipeline"]
                if base["experiment"] != "P0" or base["preset_sha256"] != pipeline["preset_sha256"]:
                    raise ValueError("Invalid V2 backbone provenance")
            else:
                if (source.name != "source.pt" or source.parent.name != phase["id"]
                        or getattr(args, "pretrained_actor", None) or not phase["source_sha256"]):
                    raise ValueError("Use launch_experiment.py with a pinned Phase 2 root")
                backbone = pinned_source(source.parent.parent)
            if backbone["_identity"]["sha256"] != phase["source_sha256"]:
                raise ValueError("Phase 2 P0 identity changed")
        elif args.checkpoint or getattr(args, "pretrained_actor", None) or scenario["adaptation"]["mode"] != "scratch":
            raise ValueError("P0–P4 require scratch initialization or recovery")
    resume_path = scenario.get("checkpoint", {}).get("resume")
    resume_path = resolve_checkpoint_path(resume_path, operation="resume") if resume_path else None
    resume_payload = read_checkpoint(resume_path) if resume_path else None
    if resume_payload:
        validate_resume_experiment(resume_payload["metadata"], scenario)
        training = resume_payload.get("training") or {}
        if unified:
            from agents.common.checkpoints import WORKER_RESUME_BOUNDARY
            if training.get("boundary") != WORKER_RESUME_BOUNDARY:
                raise ValueError("Unified recovery requires a checkpoint with worker streams")
            if not isinstance(training.get("budget"), dict):
                raise ValueError("Unified recovery requires a saved training budget")
        if "budget" in training:
            from utils.torch_io import validate_checkpoint_compatibility
            training["budget"] = normalize_resume_budget(
                training["budget"], resume_payload["metadata"]["configuration"])
            if (unified and not scenario.get("continual") and total_steps > training["budget"]["total_steps"]
                    and scenario["training_defaults"]["lr_schedule"] == "constant"):
                training["budget"]["total_steps"] = total_steps
            validate_checkpoint_compatibility(training["budget"], {
                "total_steps": total_steps, "n_episodes": training_episodes})
        saved = training.get("distributed")
        if bool(saved) != bool(distributed):
            raise ValueError("Recovery must retain distributed execution mode; use transfer to change mode")
        if distributed:
            workers = distributed.layout(exp_cfg.get("parallel_envs", 1), exp_cfg.get("envs_per_worker", 1),
                                         exp_cfg.get("torch_threads", 1))
            if (saved["world_size"], saved["workers_per_rank"], saved["envs_per_worker"]) != (
                    distributed.world_size, workers, exp_cfg.get("envs_per_worker", 1)):
                raise ValueError("Distributed recovery requires the same world size and collector layout")
    initial_checkpoint = None
    if args.checkpoint and not resume_path:
        if len(trainable_ids) != 1 or str(
            agent_configs[trainable_ids[0]]["algorithm"]
        ).strip().lower() != "ppo":
            raise ValueError("--checkpoint for training currently supports one PPO learner only.")
        initial_checkpoint = resolve_checkpoint_path(args.checkpoint, operation="transfer")

    return initial_checkpoint, resume_path, resume_payload, backbone["models"]["actor"] if phase else None


def _open_dashboard(scenario, algorithm, run_id, resume_payload, console, resources):
    hierarchy = scenario.get("hierarchical", {})
    exp_cfg = scenario["experiment"]
    unified = scenario.get("protocol") == "ppo-unified-v1"
    wandb_cfg = scenario["wandb"]
    wandb_logger: Optional[WandbLogger] = None
    from hierarchical import high_level_reward_contract

    high_level_reward = high_level_reward_contract(hierarchy)
    saved_wandb_id = (resume_payload["metadata"]["provenance"].get("wandb_run_id")
                      if resume_payload else None)
    wandb_identity = {}
    if saved_wandb_id:
        wandb_identity = {"id": saved_wandb_id, "resume": "must"}
    elif wandb_cfg.get("id"):
        wandb_identity = {"id": wandb_cfg["id"], "resume": "allow"}
    try:
        wandb_logger = WandbLogger(
            project=wandb_cfg.get("project", "f110"),
            name=wandb_cfg.get("name", exp_cfg.get("name")),
            config={**scenario, "high_level_reward": high_level_reward} if high_level_reward else scenario,
            tags=wandb_cfg.get("tags", []),
            group=wandb_cfg.get("group"),
            job_type=wandb_cfg.get("job_type", algorithm),
            entity=wandb_cfg.get("entity"),
            notes=wandb_cfg.get("notes"),
            mode=wandb_cfg.get("mode", "online"),
            logging_config=wandb_cfg.get("logging"),
            **wandb_identity,
            run_id=run_id,
        )
    except Exception as error:
        if not unified:
            raise
        console.print_info(f"W&B initialization unavailable, continuing locally: {error}")
    if wandb_logger:
        resources.callback(wandb_logger.finish)
    return wandb_logger


def prepare_training(scenario, args, console, scenario_dir, roles, resources, distributed, total_steps, training_episodes):
    """Initialize the run in seed order and register cleanup as resources are acquired."""
    primary = distributed is None or distributed.primary
    exp_cfg = scenario["experiment"]
    env_cfg = scenario["environment"]
    trainable_ids = list(roles.policy_agents)
    unified = scenario.get("protocol") == "ppo-unified-v1"
    phase = scenario.get("phase2")
    initial_checkpoint, resume_path, resume_payload, backbone = _resolve_sources(
        scenario, args, trainable_ids, distributed, total_steps, training_episodes)
    rl_agent_id = trainable_ids[0]
    algorithm = select_algorithm(scenario, trainable_ids)
    continual_enabled = bool(scenario.get("continual"))
    if continual_enabled and (algorithm != "ppo" or distributed):
        raise ValueError("Phase 1 continual learning requires non-distributed PPO")

    run_id = args.run_id or (resume_payload["metadata"]["provenance"].get("run_id") if resume_payload else None) or resolve_run_id(
        scenario_name=exp_cfg.get("name"),
        algorithm=algorithm,
        seed=exp_cfg.get("seed"),
    )
    if distributed:
        run_id = distributed.broadcast(run_id)
    output_dir = args.output_dir or (str(resume_path.parent) if resume_path else None) or os.path.join(
        scenario.get("paths", {}).get("output_root", "outputs"), exp_cfg.get("name", "unnamed"), run_id
    )
    set_run_id_env(run_id)

    # Loggers
    logging_policy = TrainingLogPolicy(scenario)
    wandb_cfg = scenario.get("wandb", {})
    wandb_enabled = (primary and logging_policy.enabled and wandb_cfg.get("enabled", False)
                     and wandb_cfg.get("mode") != "disabled")
    wandb_logger = (_open_dashboard(scenario, algorithm, run_id, resume_payload, console, resources)
                    if wandb_enabled else None)
    render = bool(env_cfg.get("render", False))
    seed_process(exp_cfg.get("seed"))
    task = create_race_task(scenario, scenario_dir=scenario_dir, roles=roles,
                            render_mode="human" if render else None)
    resources.callback(task.close)
    spec = task.spec
    params = learner_params(scenario, spec, algorithm)
    if distributed:
        if render:
            raise ValueError("Distributed training requires headless CPU environments")
        params["device"] = str(distributed.device)

    pretrained_actor_path: Optional[Path] = None
    if getattr(args, "pretrained_actor", None):
        params["pretrained_actor_checkpoint"] = str(resolve_checkpoint_path(args.pretrained_actor, operation="transfer"))
    pretrained_actor_value = params.get("pretrained_actor_checkpoint")
    if algorithm == "mappo" and pretrained_actor_value and not resume_path:
        pretrained_actor_path = resolve_checkpoint_path(
            str(pretrained_actor_value), operation="transfer", base_dir=scenario_dir)
        params["pretrained_actor_checkpoint"] = str(pretrained_actor_path)
    for source in (initial_checkpoint, pretrained_actor_path):
        if source is not None and Path(output_dir).resolve() == source.parent:
            raise ValueError("Use a new --output-dir for transfer to preserve the source checkpoints.")
    if params.get("require_pretrained_actor", False) and pretrained_actor_path is None and not resume_path:
        raise ValueError("This comparison requires --pretrained-actor or pretrained_actor_checkpoint for both training arms")

    if params.get("lora") is not None:
        source = initial_checkpoint if algorithm == "ppo" else pretrained_actor_path
        if source is None and not resume_path:
            raise ValueError("LoRA training requires a source checkpoint or --resume")

    # --- Startup banner ---
    maps_raw = env_cfg.get(
        "maps", env_cfg.get("map_bundles", env_cfg.get("map", "?"))
    )
    maps_str = ", ".join(maps_raw) if isinstance(maps_raw, list) else str(maps_raw)
    seed_str = str(exp_cfg.get("seed", "random"))
    device_str = str(resolve_device([params.get("device", "cpu")]))
    trainable_str = ", ".join(trainable_ids)
    fixed_str = ", ".join(task.fixed_policy_agents) or "none"

    console.print_header(
        f"Training: {exp_cfg.get('name', 'unnamed')}",
        f"algorithm={algorithm}  trainable=({trainable_str})  fixed=({fixed_str})",
    )
    console.print_info(
        f"map={maps_str}  seed={seed_str}  device={device_str}  "
        f"obs_dim={spec.observation_dims[rl_agent_id]}  action_dim={len(spec.action_lows[rl_agent_id])}"
    )

    learner = create_learner(algorithm, spec, params)
    learner.unified_metrics = unified
    learner.require_finite = bool(scenario.get("pipeline"))
    if getattr(task, "hierarchical", False):
        learner.frozen_bank_accounting = task.bank.accounting()
    workers = exp_cfg.get("parallel_envs", 1)
    envs_per_worker = exp_cfg.get("envs_per_worker", 1)
    if distributed:
        workers = distributed.layout(workers, envs_per_worker, exp_cfg.get("torch_threads", 1))
    total_envs = workers * envs_per_worker
    collection_backend = exp_cfg.get("collection_backend", "process")
    collection_device = resolve_collection_device(
        str(distributed.device) if distributed else params.get("collection_device"),
        learner.device, workers, envs_per_worker, collection_backend, distributed=distributed is not None)
    console.print_info(f"collection_device={collection_device}  learner_device={learner.device}  "
                       f"workers={workers}  envs_per_worker={envs_per_worker}  environment_slots={total_envs}")
    recovery_state = None
    if resume_payload:
        recovery_state, _ = learner.resume_training(resume_payload)
        console.print_info(f"Restoring unified worker state from {resume_path}" if unified else
                           f"Recovering from {resume_path}; partial episode discarded, environment schedules restart at the training seed.")
    elif initial_checkpoint is not None:
        learner.initialize_from_checkpoint(initial_checkpoint, scope=scenario["adaptation"]["load_scope"],
            observation_extension=params.get("pretrained_observation_extension"))
        kind = "PPO LoRA adapter" if getattr(learner, "adapter_warm_start", None) else "PPO"
        console.print_info(f"Initialized {kind} actor and critic from {initial_checkpoint}; fresh optimizer and schedule.")
    elif pretrained_actor_path is not None:
        learner.initialize_from_checkpoint(pretrained_actor_path, scope=scenario["adaptation"]["load_scope"],
            observation_extension=params.get("pretrained_actor_observation_extension"))
        console.print_info(f"Initialized MAPPO actors from checkpoint: {pretrained_actor_path}")
    if phase:
        if (learner.source_checkpoint or {}).get("sha256") != phase["source_sha256"]:
            raise ValueError("Phase 2 learner does not originate from pinned P0")
        if not resume_payload:
            # Adapter construction consumes draws independently of environment scheduling.
            seed_process(exp_cfg["seed"])
    tune_metadata = wandb_cfg.get("tune")
    expected_source = tune_metadata.get("source_sha256") if isinstance(tune_metadata, dict) else None
    if expected_source and (learner.source_checkpoint or {}).get("sha256") != expected_source:
        raise ValueError("Loaded PPO source differs from the frozen sweep SHA-256")
    if distributed:
        distributed.attach(learner)
        resources.callback(distributed.detach, learner)
        seed_process((int(exp_cfg.get("seed") or 0) + distributed.rank) % 2**32)

    return TrainingSetup(
        algorithm=algorithm, run_id=run_id, output_dir=output_dir, task=task, learner=learner,
        params=params, logging_policy=logging_policy, wandb_logger=wandb_logger, workers=workers,
        envs_per_worker=envs_per_worker, collection_backend=collection_backend,
        collection_device=str(collection_device), recovery_state=recovery_state,
        recovery_source=resume_payload["_identity"] if resume_payload else None, backbone=backbone)


def training_provenance(setup, scenario, scenario_path, roles, distributed, console):
    """Record the resolved policy, actor ownership, update contract and worker layout."""
    exp_cfg = scenario["experiment"]
    algorithm, learner, params = setup.algorithm, setup.learner, setup.params
    task, spec = setup.task, setup.task.spec
    trainable_ids = list(roles.policy_agents)
    rl_agent_id = trainable_ids[0]
    workers, envs_per_worker = setup.workers, setup.envs_per_worker
    total_envs = workers * envs_per_worker
    collection_backend, collection_device = setup.collection_backend, setup.collection_device
    centralized = collection_backend == "centralized"
    process_collection = total_envs > 1 or centralized or distributed is not None
    counts = learner_parameter_counts(learner)
    if getattr(learner, "lora_config", None) is not None:
        trainable, total = counts["actor_trainable"], counts["actor_total"]
        console.print_info(f"LoRA mode={learner.lora_config['mode']} rank={learner.lora_config['rank']} "
                           f"actor_trainable={trainable}/{total}; critic fully trainable")

    provenance = build_run_provenance(
        scenario,
        scenario_path=scenario_path,
        run_id=setup.run_id,
        algorithm=algorithm,
        trainable_agents=trainable_ids,
        observation_contracts=spec.observation_contracts,
        devices=(learner.device, collection_device),
    )
    if scenario.get("protocol") == "ppo-unified-v1":
        from math import ceil
        substeps = ceil(task.timestep / task.env.params["max_integration_step"])
        provenance["unified"] = dict(protocol=scenario["protocol"], integration="RK4",
            integration_timestep_s=task.timestep/substeps, integration_steps_per_tick=substeps,
            decision_interval_s=task.timestep*task.action_repeat, action_repeat=task.action_repeat,
            observation_dim=spec.observation_dims[rl_agent_id], action_dim=len(spec.action_lows[rl_agent_id]),
            slot_seeds=[(exp_cfg["seed"] + i) % 2**32 for i in range(total_envs)],
            episode_seed="SeedSequence([slot_seed, local_episode, 6]).generate_state(1)[0]")
    if learner.source_checkpoint:
        provenance["pretrained_source"] = learner.source_checkpoint
    if getattr(learner, "adapter_warm_start", None):
        provenance["adapter_warm_start"] = learner.adapter_warm_start
    if setup.recovery_source:
        provenance["recovery_source"] = setup.recovery_source
    if setup.wandb_logger:
        provenance["wandb_run_id"] = setup.wandb_logger.wandb_run_id
    provenance["network"] = learner.network_config
    provenance["parameter_counts"] = counts
    if getattr(learner, "lora_config", None) is not None:
        provenance["lora"] = {**learner.lora_contract, "target": "actor_head",
                              "target_modules": learner.actor.target_modules}
    if distributed:
        provenance["distributed"] = distributed.metadata()
        provenance["distributed"].update(global_workers=exp_cfg.get("parallel_envs", 1),
                                          workers_per_rank=workers, envs_per_worker=envs_per_worker)
    provenance["execution"] = {
        "requested_device": scenario.get("execution", {}).get("params", {}).get("device", params.get("device", "cpu")),
        "requested_collection_device": params.get("collection_device"),
        "collection_device": str(collection_device),
        "learner_device": str(learner.device),
        "policy_device": str(collection_device),
        "environment_device": "cpu",
        "rollout_storage_device": "cpu",
        "update_device": str(learner.device),
        "torch_threads": exp_cfg.get("torch_threads", 1),
        "parallel_envs": workers,
        "envs_per_worker": envs_per_worker,
        "collection_backend": collection_backend,
        "total_envs": total_envs,
        "measure_services": exp_cfg.get("measure_services", False),
        "measure_stages": exp_cfg.get("measure_stages", False),
        "measure_cuda_sync": exp_cfg.get("measure_cuda_sync", False),
        "profiling_detail_samples": exp_cfg.get("profiling_detail_samples", 0),
        "measure_mpc": exp_cfg.get("measure_mpc", False),
        "measure_hybrid": exp_cfg.get("measure_hybrid", False),
        "profiling_warmup_updates": exp_cfg.get("profiling_warmup_updates", 1),
        "compile_networks": dict(learner.compilation_config),
        "compilation_cuda_graphs": False,
    }
    provenance["algorithm_implementation"] = {
        "backend": "torchrl",
        "loss": "torchrl.ClipPPOLoss" if algorithm == "ppo" else "torchrl.MAPPOLoss",
        "advantage_estimator": ("hierarchical.DurationGAE" if getattr(learner, "hierarchical", None)
                                else "torchrl.GAE" if algorithm == "ppo" else "torchrl.MultiAgentGAE"),
        "update_version": params.get("update_version"),
    }
    if getattr(task, "hierarchical", False):
        provenance["hierarchical"] = {"contract": learner.hierarchy_contract,
                                      "frozen_bank": task.bank.accounting(), "budget_unit": "ll_decisions"}
        if learner.entropy_objective:
            provenance["entropy_objective"] = learner.entropy_objective
    provenance["collector"] = {
        "implementation": "torchrl.collectors.Collector",
        "backend": "process" if process_collection and not centralized else "direct",
        "task_adapter": "native_envbase",
        "mode": "synchronous" if process_collection else "serial",
        "num_collectors": 1 if centralized else workers,
        "envs_per_worker": envs_per_worker,
        "num_envs": total_envs,
        "environment_batch": ("ParallelEnv(SerialEnv)" if envs_per_worker > 1 else "ParallelEnv")
                             if centralized else ("SerialEnv" if envs_per_worker > 1 else "unbatched"),
        "inference": "centralized" if centralized else ("worker" if process_collection else "local"),
        "frames_per_batch": learner.frames_per_batch,
        **({"rank_frames_per_batch": (learner.frames_per_batch + distributed.world_size - 1) // distributed.world_size,
            "sample_targets_are_global": True} if distributed else {}),
        "learning_sample_target": learner.n_steps,
        "learning_sample_unit": "active_learner_samples",
        "effective_frames_per_batch": ((learner.frames_per_batch + total_envs - 1)
                                       // total_envs * total_envs),
        "worker_seed_scheme": "(experiment.seed + environment_id) modulo 2**32",
        "environment_id_scheme": "worker_id * envs_per_worker + local_env_id",
        "sync": True,
        "reset_at_each_iter": False,
        "set_truncated": False,
        "use_buffers": not process_collection,
        "environment_use_buffers": centralized,
        "track_policy_version": process_collection,
        "no_cuda_sync": not exp_cfg.get("measure_cuda_sync", False),
        "num_sub_threads": exp_cfg.get("torch_threads", 1),
    }
    if scenario.get("hierarchical", {}).get("rollout_ll_steps"):
        provenance["collector"].update(learning_sample_unit="executed_ll_decisions",
                                       minibatches=scenario["training_defaults"]["minibatches"])
    # TorchRL reads this at import time; set WEIGHT_SYNC_TIMEOUT in the launch
    # environment, never as a Hydra override after imports have already run.
    from torchrl._utils import WEIGHT_SYNC_TIMEOUT
    provenance["collector"]["initial_weight_sync_timeout_seconds"] = WEIGHT_SYNC_TIMEOUT
    provenance["collector"]["measure_startup"] = exp_cfg.get("measure_collector_startup", False)
    return provenance


def training_hooks(setup, scenario, scenario_dir, console, resources, provenance):
    """Only the primary rank owns files, evaluators and dashboards."""
    algorithm, learner, params = setup.algorithm, setup.learner, setup.params
    output_dir, spec = setup.output_dir, setup.task.spec
    logging_policy, wandb_logger = setup.logging_policy, setup.wandb_logger
    exp_cfg = scenario["experiment"]
    hooks = []
    csv_logger = CSVLogger(
        output_dir=output_dir,
        scenario_config=scenario,
        provenance=provenance,
        append=setup.recovery_state is not None,
    )

    resources.callback(csv_logger.close)

    eval_cfg = scenario.get("evaluation", {}) or {}
    if not isinstance(eval_cfg, dict):
        raise ValueError("Scenario 'evaluation' must be a mapping when provided.")
    evaluation_selection_enabled = bool(eval_cfg.get("enabled", False)) and algorithm in {"ppo", "mappo"}
    recovery_checkpoint = CheckpointHook(learner, output_dir, provenance=provenance, configuration=scenario,
                                         save_every_steps=scenario["checkpoint"]["every_steps"],
                                         save_every_updates=scenario["checkpoint"]["every_updates"])
    if logging_policy.enabled:
        dashboard = wandb_logger.policy if wandb_logger else MetricPolicy(scenario.get("wandb", {}).get("logging"), scenario)
        console_hook = ConsoleHook(console, summary_every=int(os.environ.get("F110_SUMMARY_EVERY", "25")),
                                   lap_completion=dashboard.lap_completion)
        hooks.append(TrainingLogHook(logging_policy, csv_logger, console_hook, wandb_logger))
    hooks.append(recovery_checkpoint)

    if params.get("_physics_contract") is not None and logging_policy.physics:
        from training.hooks import PhysicsEpisodeHook
        hooks.append(PhysicsEpisodeHook(output_dir))

    if evaluation_selection_enabled:
        background = None
        if exp_cfg.get("async_evaluation", False):
            from training.evaluation_config import resolve_evaluation_protocol
            from training.selection import BackgroundSelectionEvaluator

            device = exp_cfg.get("async_evaluation_device", "cpu")
            device = str(resolve_device(["cuda:0" if device == "cuda" else device]))
            workspace = Path(output_dir) / ".evaluation_pending"
            background = BackgroundSelectionEvaluator(algorithm, scenario, scenario_dir, spec, params, workspace,
                                                      device=device)
            resources.callback(background.close)
            evaluator = None
            validation_episodes = resolve_evaluation_protocol(scenario, "selection")["episodes"]
            console.print_info(f"Selection evaluation: {validation_episodes} fixed-seed races in a background process "
                               f"with policy inference on {device}")
        else:
            evaluator = create_selection_evaluator(algorithm, scenario, scenario_dir, spec, params)
            resources.callback(evaluator.close)
            evaluator.bind_agent(learner)
            console.print_info(f"Selection evaluation: {evaluator.episodes} fixed-seed races; "
                               f"completion={evaluator.completion}")
        hooks.append(EvaluationCheckpointHook(
            learner, output_dir, evaluator,
            evaluate_every=int(eval_cfg.get("every_episodes", 100)),
            selection_strategy=eval_cfg.get("selection_strategy",
                "team_completion" if algorithm == "mappo" else "completion_progress"),
            evaluate_every_steps=eval_cfg.get("every_steps"), provenance=provenance,
            console=console, wandb_logger=wandb_logger, configuration=scenario, background=background,
            recovery_checkpoint=recovery_checkpoint,
            backbone=setup.backbone,
        ))
    if scenario.get("pipeline"):
        from unified_v2.telemetry import Telemetry
        hooks.append(Telemetry(output_dir,scenario))
    if scenario.get("continual"):
        if scenario.get("protocol") == "ppo-unified-v1":
            from training.curriculum import CurriculumHook as ContinualHook
        else:
            from training.continual import ContinualHook
        hooks.insert(0, ContinualHook(scenario, scenario_dir, spec, params, output_dir,
                                     wandb=wandb_logger if "curriculum" in logging_policy.groups else None))
    return hooks, csv_logger
