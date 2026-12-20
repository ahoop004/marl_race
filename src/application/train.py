"""Assemble one task and learner, then run training with owned resources."""
from contextlib import ExitStack
import time

from application.training_setup import prepare_training, training_hooks, training_provenance
from training.algorithms import create_trainer
from training.hooks import CheckpointHook, EvaluationCheckpointHook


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
    exp_cfg = scenario["experiment"]
    total_steps = exp_cfg.get("total_steps")
    if "behavioral" in scenario:
        from hierarchical.behavioral import training_allocation
        prior, transferred = training_allocation(scenario, args.checkpoint)
    training_episodes = 0 if total_steps is not None else int(exp_cfg.get("episodes", 1000))
    setup = prepare_training(scenario, args, console, scenario_dir, roles, resources, distributed,
                             total_steps, training_episodes)
    algorithm = setup.algorithm
    hooks = []
    if primary:
        provenance = training_provenance(setup, scenario, args.scenario, roles, distributed, console)
        hooks, csv_logger = training_hooks(setup, scenario, scenario_dir, console, resources, provenance)
    trainer = create_trainer(algorithm, setup.task, setup.learner, hooks=hooks,
                             render=bool(scenario["environment"].get("render", False)), run_id=setup.run_id,
                             collection=setup.collection, collection_device=setup.collection_device,
                             distributed=distributed, logging_policy=setup.logging_policy,
                             scenario=scenario, scenario_dir=scenario_dir)
    trainer.initialization_seconds = time.perf_counter() - initialization_started
    if setup.recovery_state is not None:
        trainer.restore_training_state(setup.recovery_state)
    elif scenario.get("experiment", {}).get("restore_workers", False):
        recovery_checkpoint = next(h for h in hooks if isinstance(h, CheckpointHook))
        selection = next((h for h in hooks if isinstance(h, EvaluationCheckpointHook)), None)
        trainer.total_steps, trainer.n_episodes = total_steps, 0
        trainer.checkpoint_ready = True
        if selection is not None:
            selection.on_update({"train/environment_steps": 0, "train/updates": 0})
        recovery_checkpoint.save_recovery()
        if selection is not None:
            selection.on_checkpoint_boundary()
    budget = f"{total_steps} joint environment decisions" if total_steps is not None else f"{training_episodes} episodes"
    console.print_info(f"Starting {algorithm.upper()} training for {budget}")
    if scenario.get("continual"):
        trainer.continual.run(trainer)
    else:
        trainer.train(training_episodes, total_steps=total_steps)
    if primary:
        # Include end-of-run service work, especially latest/final checkpoint saves.
        csv_logger.flush()
        accounting = {}
        if "behavioral" in scenario:
            actual = trainer.collected_steps
            unused = total_steps - actual
            accounting = {
                "allocated_steps": total_steps,
                "actual_steps": actual,
                "early_stopping_reason": trainer.early_stopping_reason,
                "unused_steps": unused,
                "cumulative_steps": prior + actual,
                "unused_specialist_steps": unused if scenario["environment"].get("section") else transferred,
                "transferred_h1_steps": transferred,
            }
        csv_logger.save_summary({**trainer.checkpoint_progress(), **trainer.service_metrics(),
                                 **trainer.performance_metrics(), **accounting,
                                 "training_elapsed_seconds": trainer.training_elapsed_seconds(),
                                 **({"mpc_profile": trainer.mpc_summary()} if trainer.measure_mpc else {}),
                                 **({"hybrid_profile": trainer.hybrid_summary()} if trainer.measure_hybrid else {})})
    if distributed:
        # The trainer's checkpoint barrier precedes collector shutdown and final reporting.
        distributed.broadcast(True)
