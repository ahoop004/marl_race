"""Standalone checkpoint evaluation using the shared task episode runner."""
import argparse
from contextlib import ExitStack
import copy
import sys
from pathlib import Path
from typing import Dict

import numpy as np

from application.checkpoints import resolve_checkpoint_path
from utils.artifacts import atomic_json, json_digest
from adapters.rewards import RewardMapping
from core.agent_roles import resolve_agent_roles
from training.evaluation_config import evaluation_scenario, resolve_evaluation_protocol
from core.task_builder import create_race_task
from core.run_id import resolve_run_id
from core.provenance import build_run_provenance, provenance_mismatches
from hierarchical.selectors import COMPOSITION_BASELINES
from hierarchical import REGULARIZATION_COSTS
from loggers.console import ConsoleLogger
from loggers.metric_policy import MetricPolicy
from loggers.lap_completion import episode_lap_summary
from metrics.racing_eval import aggregate_eval_episodes, episode_race_record, team_finish_result
from training.contracts import validate_team_reward_composers
from training.algorithms import select_algorithm, learner_params, create_learner
from training.evaluation import evaluation_summaries, run_evaluation_episode
from training.runtime import evaluation_mode, preserve_random_state, seed_process


def solo_scenario(scenario, agent_id, *, max_steps=None):
    """Use the existing solo spawn/termination protocol with the saved actor inputs."""
    from core.scenario import load_and_expand_scenario
    if agent_id not in resolve_agent_roles(scenario["agents"]).policy_agents:
        raise ValueError("--eval-actor must select a policy vehicle in the checkpoint scenario")
    baseline = load_and_expand_scenario("configs/scenarios/ppo_lap_completion_pretrain.yaml")
    result = copy.deepcopy(scenario)
    # A single physical vehicle keeps its original ID, including the neighbor
    # composer's ego one-hot. No invisible car_0 is created for car_1.
    result["agents"] = {agent_id: copy.deepcopy(scenario["agents"][agent_id])}
    cfg = result["agents"][agent_id]
    cfg.pop("target_id", None)
    cfg["reward"] = copy.deepcopy(baseline["agents"]["car_0"]["reward"])
    env = result["environment"]
    for key in ("spawn", "episode_termination", "terminal_agents", "lap_counting"):
        env[key] = copy.deepcopy(baseline["environment"][key])
    env["spawn"]["target"] = {"enabled": False}
    for key in ("controlled_agents", "trainable_agents", "fixed_policy_agents"):
        env.pop(key, None)
    horizon = 16000 if max_steps is None else max_steps
    env.update(physical_agent_ids=[agent_id], agent_teams={agent_id: "learners"},
               target_laps=3, max_steps=horizon)
    result["evaluation"].update(target_laps=3, max_steps=horizon, episode_termination_mode="any_agent",
        lap_completion=True, terminate_on_collision=True,
        final_test={"seed": 30042, "episodes": 100, "target_laps": 3, "max_steps": horizon})
    return result


def run_evaluation(scenario, args, console, scenario_dir):
    with ExitStack() as resources:
        _run_evaluation(scenario, args, console, scenario_dir, resources)


def _run_evaluation(
    scenario: Dict,
    args: argparse.Namespace,
    console: "ConsoleLogger",
    scenario_dir: Path,
    resources,
) -> None:
    """Evaluate a trained checkpoint or a nonlearned hierarchical baseline."""
    protocol_name = getattr(args, "eval_protocol", None)
    final = protocol_name == "final"
    final_config = (scenario.get("evaluation", {}).get("final_test") or {}) if final else {}
    checkpoint = args.checkpoint or final_config.get("checkpoint")
    solo_actor = getattr(args, "eval_actor", None)
    hierarchy = scenario.get("hierarchical", {})
    composition_baseline = (hierarchy.get("enabled", False)
                            and hierarchy.get("selector", {}).get("type") in COMPOSITION_BASELINES)
    if composition_baseline and (checkpoint or solo_actor):
        raise ValueError("Nonlearned composition uses the pinned bank without --checkpoint or --eval-actor")
    if not checkpoint and not composition_baseline:
        console.print_error("--eval requires --checkpoint or experiment.checkpoint in the scenario")
        sys.exit(1)

    checkpoint_path = resolve_checkpoint_path(checkpoint, base_dir=None if args.checkpoint else scenario_dir) if checkpoint else None
    if solo_actor:
        scenario = solo_scenario(scenario, solo_actor, max_steps=getattr(args, "max_steps", None))
    compact_laps = MetricPolicy(scenario.get("wandb", {}).get("logging"), scenario).lap_completion

    agent_configs = scenario.get("agents", {})
    trainable_ids = list(resolve_agent_roles(agent_configs).policy_agents)
    if not trainable_ids:
        console.print_error(
            "--eval requires at least one trainable agent in the scenario."
        )
        sys.exit(1)

    algorithm = select_algorithm(scenario, trainable_ids)

    focal_agent_id = trainable_ids[0]
    focal_cfg = agent_configs[focal_agent_id]
    from agents.common.checkpoints import evaluation_routing
    from agents.common.inference import read_inference

    checkpoint_hash = checkpoint_steps = stored_provenance = training_seed = export = None
    trained_reward = None
    if checkpoint_path is not None:
        checkpoint_payload = read_inference(checkpoint_path)
        if "kind" in checkpoint_payload:
            export = {k: checkpoint_payload[k] for k in ("kind", "source", "backbone") if k in checkpoint_payload}
        checkpoint_hash = checkpoint_payload["_identity"]["sha256"]
        metadata = checkpoint_payload["metadata"]
        checkpoint_steps = metadata["progress"].get("environment_steps")
        stored_provenance = metadata["provenance"]
        training_seed = (metadata.get("configuration") or {}).get("experiment", {}).get("seed",
            (stored_provenance or {}).get("seed"))
        trained_reward = (stored_provenance or {}).get("high_level_reward")
        regularization = hierarchy.get("regularization", {})
        if (trained_reward and hierarchy.get("enabled", False)
                and hierarchy.get("selector", {}).get("type", "learned") == "learned"):
            inherited = {key: trained_reward[key] for key in REGULARIZATION_COSTS
                         if key in trained_reward and key not in regularization}
            if inherited:
                scenario = {**scenario, "hierarchical": {**hierarchy, "regularization": {
                    **regularization, **inherited}}}

    provenance_scenario = scenario
    protocol = resolve_evaluation_protocol(scenario, protocol_name) if protocol_name else {}
    if protocol:
        scenario = evaluation_scenario(scenario, protocol)
    exp_cfg = scenario.get("experiment", {})
    env_cfg = scenario.get("environment", {})
    eval_episodes = (
        args.eval_episodes
        if args.eval_episodes is not None
        else int(exp_cfg.get("episodes", 1))
    )
    eval_episodes = max(1, int(eval_episodes))
    base_seed = int(exp_cfg.get("seed", 0) or 0)
    render = bool(env_cfg.get("render", False))
    action_repeat = int(env_cfg.get("action_repeat", 1))

    seed_process(base_seed)
    task = create_race_task(scenario, mode="eval", scenario_dir=scenario_dir,
                            render_mode="human" if render else None)
    resources.callback(task.close)
    env = task.env
    spec = task.spec
    params = learner_params(scenario, spec, algorithm)
    if getattr(args, "eval_device", None):
        params["device"] = args.eval_device
    action_dim = len(spec.action_lows[focal_agent_id])
    has_team_rewards = validate_team_reward_composers(
        task.reward_composers, trainable_ids=trainable_ids,
        opponent_ids=list(task.fixed_policy_agents), reward_mode=params.get("reward_mode", "individual"),
        critic_mode=params.get("critic_mode", "agent_conditioned"),
        team_return_mode=params.get("team_return_mode", "per_agent"), action_repeat=action_repeat,
    )
    calibration = exp_cfg.get("require_p0_pin") and protocol_name == "selection"
    if calibration:
        from application.behavioral import verify_p0

        source = verify_p0(scenario["adaptation"]["checkpoint"], scenario, training=False)
        if checkpoint_hash != source:
            adaptation = metadata["adaptation"]
            section = metadata["provenance"]["behavior_contracts"].get("section", {})
            if (adaptation["method"] != "lora" or adaptation["source_checkpoint"]["sha256"] != source
                    or section.get("skill") != env.section.skill
                    or section.get("manifest_sha256") != env.section.inventory.digest):
                raise ValueError("Expected pinned P0 or its matching behavioral specialist")
        if eval_episodes > len(env.section.fixed):
            raise ValueError("Selection exceeds the fixed section panel")
        solo_actor = focal_agent_id
    if checkpoint_path is not None:
        params.update(evaluation_routing(checkpoint_payload))

    hierarchical = getattr(task, "hierarchical", False)
    baseline = hierarchical and task.selector is not None
    agent = None
    if baseline:
        if not composition_baseline and checkpoint_hash != task.bank.manifest[0]["sha256"]:
            raise ValueError("Baseline selectors require the manifest's original PPO base checkpoint")
        checkpoint_steps = stored_provenance = training_seed = None
        selector = task.config["selector"]
        actor_identity = {"selector": selector, "skills": task.bank.manifest, "interval": task.executor.interval}
        if composition_baseline:
            actor_identity.update(task.selector.identity)
            actions_fn = lambda ids, observations: {aid: task.selector.select() for aid in ids}
        else:
            actor_identity["method"] = "categorical_" + selector["type"]
            actions_fn = lambda ids, observations: {aid: np.array([0], dtype=np.int64) for aid in ids}
    elif solo_actor:
        from agents.common.checkpoints import solo_evaluation_actor
        agent = solo_evaluation_actor(checkpoint_payload, spec, params, solo_actor)
    else:
        agent = create_learner(algorithm, spec, params, training=False)
        agent.load_for_evaluation(checkpoint_payload)
    if agent is not None:
        actions_fn = agent.evaluation_actions
        actor_identity = getattr(agent, "identity", None)
        if hierarchical:
            trained_hierarchy = ((checkpoint_payload["metadata"].get("configuration") or {}).get("hierarchical") or {})
            actor_identity = {"method": "learned_categorical" if task.categorical else "learned_composition",
                              "skills": task.bank.manifest,
                              **({"duration": task.duration_layout,
                                  "collection_interval": trained_hierarchy.get("interval", task.executor.interval)} if task.duration_layout
                                 else {"interval": task.executor.interval})}
            if not task.categorical:
                actor_identity.update(distribution=task.distribution,
                                      coefficient_constraint=task.action_contract.coefficient_constraint)
            elif task.duration_layout:
                actor_identity["distribution"] = task.distribution
            if trained_reward:
                actor_identity["training_high_level_reward"] = trained_reward
    if hierarchical:
        actor_identity["backend"] = task.backend
        if task.composition_layout:
            actor_identity["composition_layout"] = task.composition_layout
    mismatches = []
    if isinstance(stored_provenance, dict):
        current_provenance = build_run_provenance(
            provenance_scenario,
            scenario_path=args.scenario,
            run_id="evaluation",
            algorithm=algorithm,
            trainable_agents=trainable_ids,
            observation_contracts=spec.observation_contracts,
        )
        mismatches = provenance_mismatches(stored_provenance, current_provenance)
        if mismatches:
            console.print_info("Evaluation experiment provenance differs; model and physics contracts validated: "
                               + "; ".join(mismatches))
        else:
            console.print_info("Checkpoint experiment provenance matches.")

    other_agents = task.fixed_controllers

    device_str = "cpu" if baseline else str(agent.device)
    fixed_str = ", ".join(other_agents) or "none"
    trainable_str = ", ".join(trainable_ids)
    console.print_header(
        f"Evaluation: {exp_cfg.get('name', 'unnamed')}",
        f"algorithm={algorithm}  trainable=({trainable_str})  fixed=({fixed_str})",
    )
    evaluated = f"method={actor_identity['method']}" if baseline else f"checkpoint={checkpoint_path}"
    console.print_info(
        f"{evaluated}  episodes={eval_episodes}  "
        f"seed={base_seed}  device={device_str}  obs_dim={spec.observation_dims[focal_agent_id]}  "
        f"action_dim={action_dim}"
    )

    run_id = args.run_id or resolve_run_id(
        scenario_name=exp_cfg.get("name"), algorithm=f"{algorithm}-eval", seed=base_seed)
    output_dir = Path(args.output_dir) if args.output_dir else Path(scenario.get("paths", {}).get("output_root", "outputs")) / exp_cfg.get("name", "unnamed") / "evaluation" / run_id
    from training.routing_export import TraceBuffer
    buffer = TraceBuffer()
    if scenario.get("diagnostics", {}).get("evaluation_traces"):
        from uuid import uuid4
        # Claim a fresh directory even for concurrent invocations with the same run ID.
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            if (output_dir / "evaluation_report.json").exists():
                raise FileExistsError
            (output_dir / "routing").mkdir()
        except FileExistsError:
            output_dir = output_dir / ("evaluation_" + uuid4().hex)
    output_dir.mkdir(parents=True, exist_ok=True)
    from omegaconf import OmegaConf
    OmegaConf.save(OmegaConf.create(scenario), output_dir / "resolved_config.yaml")
    evaluation_provenance = build_run_provenance(scenario, scenario_path=args.scenario,
        run_id=run_id, algorithm=algorithm, trainable_agents=trainable_ids,
        observation_contracts=spec.observation_contracts)
    if baseline:
        evaluation_provenance.pop("training_total_steps", None)
        for key in ("policy_likelihood", "policy_entropy"):
            evaluation_provenance["behavior_contracts"].pop(key, None)
    opponent_ids = list(task.fixed_policy_agents)
    target_id = str(focal_cfg.get("target_id", "") or "")
    opponent_agent_id = target_id if target_id in opponent_ids else (opponent_ids[0] if opponent_ids else None)
    episodes = []
    options = dict(focal_agent_id=focal_agent_id, opponent_agent_id=opponent_agent_id, timestep=float(env.timestep))
    team_results = []

    mapping = RewardMapping(params.get("reward_mode", "individual"),
                            params.get("team_reward_reduction", "mean"))
    with evaluation_mode(agent) if agent is not None else preserve_random_state():
        for episode in range(eval_episodes):
            result = run_evaluation_episode(task, actions_fn,
                episode=episode, seed=base_seed + episode, reward_mapping=mapping, render=render,
                final=final, completion=protocol.get("completion", "race"),
                inference_policy=agent, trace_context=dict(output=output_dir, run_id=run_id, buffer=buffer,
                    checkpoint=checkpoint_hash, training_seed=training_seed, actor=actor_identity,
                    evaluation={**scenario.get("evaluation", {}), "episodes": eval_episodes,
                                "max_steps": task.episode_limits.max_steps, "action_repeat": action_repeat,
                                "timestep_s": task.timestep, "protocol": protocol}))
            episode_facts = result.facts
            info_dict = result.snapshot.infos
            env_steps = result.snapshot.physics_steps
            episode_summary = aggregate_eval_episodes([episode_facts], **options)
            episodes.append((episode_facts, result.map_id, result.record, episode_summary, result.physics))
            if has_team_rewards:
                team_results.append({
                    **team_finish_result(info_dict, trainable_ids, opponent_ids),
                    "team_episode_reward": result.team_return,
                })
            focal_outcome = episode_facts.agents[focal_agent_id].outcome
            reward_total = sum(
                episode_facts.agents[aid].reward_total
                for aid in trainable_ids
                if aid in episode_facts.agents
            )
            if not opponent_ids and len(trainable_ids) > 1:
                win_value = episode_summary.get("team_both_finished_rate", 0.0)
            else:
                win_value = episode_summary.get(
                    "team_win_rate", episode_summary.get("win_rate", 0.0)
                )
            if has_team_rewards:
                objective = task.reward_composers[focal_agent_id].team_contract[0]["objective"]
                win_value = team_results[-1]["both_finished" if objective == "combined" else objective]

            if "section" in result.record:
                continue
            if compact_laps:
                laps, lap_time, outcomes = episode_lap_summary({}, {
                    "race_record": episode_race_record(episode_facts, timestep=float(env.timestep), include_rewards=False),
                    "agent_outcomes": {aid: episode_facts.agents[aid].outcome for aid in trainable_ids}})
                laps_text = "n/a" if laps is None else f"{laps:g}"
                time_text = "n/a" if lap_time is None else f"{lap_time:.2f}s"
                console.print_info(
                    f"eval ep {episode + 1:4d}/{eval_episodes}  reward={reward_total:+.2f}  "
                    f"laps={laps_text}  lap_time={time_text}  outcome={outcomes}")
            else:
                console.print_info(
                    f"eval ep {episode + 1:4d}/{eval_episodes}  "
                    f"reward={reward_total:+.2f}  steps={env_steps:5d}  "
                    f"win={win_value:.0f}  outcome={focal_outcome}"
                )
    buffer.flush()
    summary, per_map = evaluation_summaries((row[:3] for row in episodes), **options)
    if "handoff_success_rate" not in summary:
        summary["strict_clean_finish_count"] = sum(row[2]["strict_clean_finish"] for row in episodes)
        summary["strict_clean_completion_rate"] = summary["strict_clean_finish_count"] / eval_episodes
    if not opponent_ids and len(trainable_ids) > 1:
        summary["success_rate"] = summary.get("team_both_finished_rate", 0.0)
    elif "team_win_rate" in summary:
        summary["success_rate"] = summary["team_win_rate"]
    elif "win_rate" in summary:
        summary["success_rate"] = summary["win_rate"]
    if has_team_rewards:
        objective = task.reward_composers[focal_agent_id].team_contract[0]["objective"]
        summary["team_objective"] = objective
        summary["team_result_means"] = {
            key: float(np.mean([row[key] for row in team_results])) for key in team_results[0]
        }
        summary["team_results_by_episode"] = team_results
        summary["success_rate"] = summary["team_result_means"][
            "both_finished" if objective == "combined" else objective
        ]

    if "handoff_success_rate" in summary:
        console.print_summary(summary, title="Section Evaluation")
    elif compact_laps:
        keys = ("race_count", "mean_episode_reward", "completion_rate",
                "team_both_finished_rate", "learner_failure_rate", "timeout_rate",
                "mean_net_progress", "mean_valid_lap_time_s", "valid_laps",
                "mean_clean_finish_time_s", "clean_finish_count")
        console.print_summary({key: summary[key] for key in keys if key in summary},
                              title="Evaluation Summary")
    elif len(trainable_ids) == 2 and len(opponent_ids) == 2:
        # Historical win/success aliases can mean beating just one opponent.
        # Keep them in the report for compatibility, but use explicit headlines.
        console.print_summary({key + "_rate" if key in {"team_first_place", "team_sweep"} else key: summary[key] for key in (
            "race_count", "team_both_finished_rate", "both_finished_count",
            "at_least_one_finished_count", "team_first_place", "first_place_count",
            "team_sweep", "sweep_count", "team_rank_score", "any_learner_collision_dnf_count",
            "mean_clean_finish_time_s", "finish_time_sample_count", "valid_laps",
            "mean_valid_lap_time_s") if key in summary}, title="Evaluation Summary")
    else:
        console.print_summary(summary, title="Evaluation Summary")
    if "handoff_success_rate" in summary:
        results = {"episodes" if final else "episode_results": [
            dict(record["section"], seed=record["seed"], map_bundle=name)
            for _, name, record, _, _ in episodes]}
    elif final:
        teams = env_cfg.get("agent_teams") or {}
        lineup = {aid: dict(policy=cfg["algorithm"], team=teams.get(aid),
                    **({"checkpoint_sha256": checkpoint_hash, "actor": solo_actor or aid} if aid in trainable_ids
                       else {"params": cfg.get("params", {})})) for aid, cfg in scenario["agents"].items()}
        lineup_id = json_digest(lineup)
        races, cars = [], []
        for facts, name, record, metrics, physics in episodes:
            episode_id = f"{run_id}_standalone_ep{facts.episode:06d}"
            agents = record.pop("agents")
            reasons = {car["terminal_reason"] for car in agents.values() if car["terminal_reason"]}
            races.append(dict(record, episode_id=episode_id, lineup_id=lineup_id, trial=facts.episode,
                              initial_condition_id=json_digest([name, record["seed"], record["spawn_configuration"]]),
                              termination_reason=next(iter(reasons)) if len(reasons) == 1 else "mixed" if reasons else None,
                              valid_laps=metrics.get("valid_laps"), mean_valid_lap_time_s=metrics.get("mean_valid_lap_time_s"),
                              **({"physics": physics} if physics is not None else {})))
            cars.extend(dict(car, episode_id=episode_id, agent_id=aid) for aid, car in agents.items())
        results = dict(episodes=races, agent_results=cars, lineup=lineup, lineup_id=lineup_id,
                       experiment=exp_cfg.get("name"), scenario=str(args.scenario), run_id=run_id,
                       completion=protocol.get("completion", "race"))
    else:
        results = dict(episode_results=[
            {"seed": record["seed"], "map_bundle": name,
             "race_record": {**record, "run_id": run_id, "environment_id": "evaluation",
                             "environment_seed": record["seed"], "action_repeat": action_repeat,
                             "episode_id": f"{run_id}_standalone_ep{facts.episode:06d}",
                             "checkpoint_sha256": checkpoint_hash},
             **({"physics": physics} if physics is not None else {}), **metrics}
            for facts, name, record, metrics, physics in episodes])
    report = {
        "checkpoint": str(checkpoint_path.resolve()) if checkpoint_path is not None else None,
        "checkpoint_sha256": checkpoint_hash,
        **({"inference_export": export} if export else {}),
        "checkpoint_provenance": stored_provenance,
        "actor_identity": actor_identity,
        "provenance_mismatches": mismatches,
        "evaluation_provenance": evaluation_provenance,
        "protocol": protocol_name or "custom",
        **({"episodes_per_map": protocol["episodes_per_map"]} if "episodes_per_map" in protocol else {}),
        **({"composition_inference": {f"inference_{key}": value
            for key, value in agent.composition_inference.items()}}
           if hasattr(agent, "composition_inference") else {}),
        "training_seed": training_seed,
        "inference_device": device_str,
        "environment_steps": checkpoint_steps,
        "seeds": list(range(base_seed, base_seed + eval_episodes)),
        "max_steps": env.max_steps,
        "target_laps": getattr(env, 'target_laps', None),
        "timestep_s": float(env.timestep),
        "horizon_s": env.max_steps * float(env.timestep) if env.max_steps > 0 else None,
        "action_repeat": action_repeat,
        "summary": summary,
        "per_map": per_map,
        **results,
    }
    if calibration:
        cases = [(row["section_id"], row["seed"]) for row in results["episode_results"]]
        panel = dict(manifest=env.section.inventory.digest, section=env_cfg["section"], cases=cases,
                     max_steps=env.max_steps, timestep=env.timestep, friction=env_cfg["friction"]["eval"])
        panel["section"] = {k: v for k, v in panel["section"].items() if k != "manifest"}
        report = dict(checkpoint=str(checkpoint_path), checkpoint_sha256=checkpoint_hash,
                      p0_sha256=source, manifest_sha256=env.section.inventory.digest,
                      protocol_sha256=json_digest(panel), protocol=protocol_name, skill=env.section.skill,
                      seed=base_seed, episodes=eval_episodes, summary=summary)
    report_path = output_dir / "evaluation_report.json"
    atomic_json(report_path, report)
    console.print_info(f"Evaluation report: {report_path}")


