"""Assemble one task and learner, then run training with owned resources."""
from contextlib import ExitStack
import os
import time
from pathlib import Path
from typing import Optional

from application.checkpoints import normalize_resume_budget, resolve_checkpoint_path, validate_resume_experiment
from agents.common.checkpoints import read_checkpoint
from core.task_builder import create_race_task
from core.run_id import resolve_run_id, set_run_id_env
from core.provenance import build_run_provenance, learner_parameter_counts
from loggers.csv_logger import CSVLogger
from loggers.wandb_logger import WandbLogger
from loggers.metric_policy import MetricPolicy
from training.algorithms import select_algorithm, learner_params, create_learner, create_trainer
from training.selection import create_selection_evaluator
from training.runtime import seed_process
from training.hooks import (CSVHook, CheckpointHook, ConsoleHook,
                            EvaluationCheckpointHook, WandbHook)


def run_training(scenario, args, console, scenario_dir, roles):
    from training.distributed import distributed_execution
    with distributed_execution(
            scenario["experiment"].get("distributed", False),
            timeout_seconds=scenario["experiment"].get("distributed_timeout_seconds", 1800)) as distributed:
        with ExitStack() as resources:
            _run_training(scenario, args, console, scenario_dir, roles, resources, distributed)


def _run_training(scenario, args, console, scenario_dir, roles, resources, distributed=None):
    hierarchy = scenario.get("hierarchical", {})
    if hierarchy.get("enabled", False) and hierarchy.get("selector", {}).get("type", "learned") != "learned":
        raise ValueError("Baseline hierarchical selectors are evaluation-only; train with hierarchical.selector.type=learned")
    initialization_started = time.perf_counter()
    primary = distributed is None or distributed.primary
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
    total_steps = exp_cfg.get("total_steps")
    training_episodes = 0 if total_steps is not None else int(exp_cfg.get("episodes", 1000))
    env_cfg = scenario["environment"]
    trainable_ids = list(roles.policy_agents)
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
    wandb_cfg = scenario.get("wandb", {})
    wandb_enabled = wandb_cfg.get("enabled", False) and primary
    wandb_logger: Optional[WandbLogger] = None
    if wandb_enabled:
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
    from utils.torch_io import resolve_device, resolve_collection_device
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
    learner.require_finite = bool(pipeline)
    if getattr(task, "hierarchical", False):
        learner.frozen_bank_accounting = task.bank.accounting()
    workers = exp_cfg.get("parallel_envs", 1)
    envs_per_worker = exp_cfg.get("envs_per_worker", 1)
    if distributed:
        workers = distributed.layout(workers, envs_per_worker, exp_cfg.get("torch_threads", 1))
    total_envs = workers * envs_per_worker
    collection_backend = exp_cfg.get("collection_backend", "process")
    centralized = collection_backend == "centralized"
    process_collection = total_envs > 1 or centralized or distributed is not None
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
    counts = learner_parameter_counts(learner)
    if getattr(learner, "lora_config", None) is not None:
        trainable, total = counts["actor_trainable"], counts["actor_total"]
        console.print_info(f"LoRA mode={learner.lora_config['mode']} rank={learner.lora_config['rank']} "
                           f"actor_trainable={trainable}/{total}; critic fully trainable")

    if distributed:
        distributed.attach(learner)
        resources.callback(distributed.detach, learner)
        seed_process((int(exp_cfg.get("seed") or 0) + distributed.rank) % 2**32)

    provenance = build_run_provenance(
        scenario,
        scenario_path=args.scenario,
        run_id=run_id,
        algorithm=algorithm,
        trainable_agents=trainable_ids,
        observation_contracts=spec.observation_contracts,
        devices=(learner.device, collection_device),
    )
    if unified:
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
    if resume_payload:
        provenance["recovery_source"] = resume_payload["_identity"]
    if wandb_logger:
        provenance["wandb_run_id"] = wandb_logger.wandb_run_id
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
    if hierarchy.get("rollout_ll_steps"):
        provenance["collector"].update(learning_sample_unit="executed_ll_decisions",
                                       minibatches=p["minibatches"])
    # TorchRL reads this at import time; set WEIGHT_SYNC_TIMEOUT in the launch
    # environment, never as a Hydra override after imports have already run.
    from torchrl._utils import WEIGHT_SYNC_TIMEOUT
    provenance["collector"]["initial_weight_sync_timeout_seconds"] = WEIGHT_SYNC_TIMEOUT
    provenance["collector"]["measure_startup"] = exp_cfg.get("measure_collector_startup", False)
    hooks = []
    if primary:
        csv_logger = CSVLogger(
            output_dir=output_dir,
            scenario_config=scenario,
            provenance=provenance,
            append=bool(resume_path),
        )

        resources.callback(csv_logger.close)

        # Hooks
        eval_cfg = scenario.get("evaluation", {}) or {}
        if not isinstance(eval_cfg, dict):
            raise ValueError("Scenario 'evaluation' must be a mapping when provided.")
        evaluation_selection_enabled = bool(eval_cfg.get("enabled", False)) and algorithm in {"ppo", "mappo"}
        compact_laps = MetricPolicy(scenario.get("wandb", {}).get("logging"), scenario).lap_completion

        recovery_checkpoint = CheckpointHook(learner, output_dir, provenance=provenance, configuration=scenario,
                                             save_every_steps=scenario["checkpoint"]["every_steps"],
                                             save_every_updates=scenario["checkpoint"]["every_updates"])
        hooks = [
            ConsoleHook(
                logger=console,
                summary_every=int(os.environ.get("F110_SUMMARY_EVERY", "25")),
                lap_completion=compact_laps,
            ),
            CSVHook(csv_logger),
            recovery_checkpoint,
        ]
        if wandb_logger:
            hooks.append(WandbHook(wandb_logger))

        if (params.get("_physics_contract") is not None
                and (scenario.get("logging") or {}).get("physics_episodes", True)):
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
                backbone=backbone["models"]["actor"] if phase else None,
            ))
        if pipeline:
            from unified_v2.telemetry import Telemetry
            hooks.append(Telemetry(output_dir,scenario))
        if continual_enabled:
            if unified:
                from training.curriculum import CurriculumHook as ContinualHook
            else:
                from training.continual import ContinualHook
            hooks.insert(0, ContinualHook(scenario, scenario_dir, spec, params, output_dir,
                                         wandb=wandb_logger))
    trainer = create_trainer(algorithm, task, learner, hooks=hooks, render=render, run_id=run_id,
                             collection_device=str(collection_device),
                             parallel_envs=workers, envs_per_worker=envs_per_worker,
                             collection_backend=collection_backend, distributed=distributed,
                             scenario=scenario, scenario_dir=scenario_dir,
                             measure_services=exp_cfg.get("measure_services", False),
                             measure_stages=exp_cfg.get("measure_stages", False),
                             measure_cuda_sync=exp_cfg.get("measure_cuda_sync", False),
                             profiling_detail_samples=exp_cfg.get("profiling_detail_samples", 0),
                             measure_mpc=exp_cfg.get("measure_mpc", False),
                             measure_hybrid=exp_cfg.get("measure_hybrid", False),
                             profiling_warmup_updates=exp_cfg.get("profiling_warmup_updates", 1))
    trainer.initialization_seconds = time.perf_counter() - initialization_started
    if recovery_state is not None:
        trainer.restore_training_state(recovery_state)
    if unified and not recovery_state:
        trainer.total_steps, trainer.n_episodes = total_steps, 0
        trainer.checkpoint_ready = True
        if evaluation_selection_enabled:
            selection = next(h for h in hooks if isinstance(h, EvaluationCheckpointHook))
            selection.on_update({"train/environment_steps": 0, "train/updates": 0})
            selection.on_checkpoint_boundary()
        recovery_checkpoint._save(Path(output_dir) / "initial.pt", resumable=True)
        recovery_checkpoint._save(Path(output_dir) / "latest.pt", resumable=True)
    budget = f"{total_steps} joint environment decisions" if total_steps is not None else f"{training_episodes} episodes"
    console.print_info(f"Starting {algorithm.upper()} training for {budget}")
    if continual_enabled:
        trainer.continual.run(trainer)
    else:
        trainer.train(training_episodes, total_steps=total_steps)
    if unified and trainer.checkpoint_ready:
        recovery_checkpoint._save(Path(output_dir) / "latest.pt", resumable=True)
    if primary and (trainer.measure_services or trainer.measure_stages or trainer.measure_mpc or trainer.measure_hybrid
                    or trainer.measure_collector_startup):
        # Include end-of-run service work, especially latest/final checkpoint saves.
        extra = {}
        if phase:
            extra["checkpoint_bytes"] = {p.name: p.stat().st_size for p in Path(output_dir).glob("*.pt")}
            extra["phase2"] = phase
        csv_logger.save_summary({**extra, **trainer.checkpoint_progress(), **trainer.service_metrics(),
                                 **trainer.performance_metrics(),
                                 **({"mpc_profile": trainer.mpc_summary()} if trainer.measure_mpc else {}),
                                 **({"hybrid_profile": trainer.hybrid_summary()} if trainer.measure_hybrid else {})})
