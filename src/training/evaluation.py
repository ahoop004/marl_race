"""One task-driven race runner for checkpoint selection and standalone evaluation."""
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from adapters.rewards import RewardMapping
from marl_race.analysis.statistics import regularization_summary
from metrics import routing
from training.routing_export import capture_policy, export_episode, trace_samples
from utils.characteristics import for_environment
from metrics.racing_eval import (
    create_episode_facts, update_agent_step_facts, finalize_episode_facts,
    aggregate_eval_episodes, episode_race_record, section_totals, section_means,
)


@dataclass(frozen=True)
class EvaluationEpisode:
    facts: Any
    snapshot: Any
    map_id: str
    spawn_context: dict
    record: dict
    physics: Any
    team_return: float
    team_components: dict


def run_evaluation_episode(task, actions_fn, *, episode, seed,
                           reward_mapping=RewardMapping(), completion="race",
                           render=False, progress=None, include_rewards=True, inference_policy=None, trace_context=None,
                           final=False, reset_options=None, on_reset=None, stop_after_step=None, stop_after_ll=None):
    """Advance the physical race or stop when all exposed policy agents retire.

    actions_fn sees local composed observations only. Reward composers, physical
    actions, fixed controllers and resets remain exclusively owned by RaceTask.
    """
    if completion not in {"race", "policy"}:
        raise ValueError("Evaluation completion must be race or policy")
    hierarchical = getattr(task, 'hierarchical', False)
    categorical = getattr(task, 'categorical', True)
    time_high_level = hierarchical and (not categorical or getattr(task, 'selector', None) is None)
    hl_seconds = 0.
    begin = getattr(inference_policy, 'begin_evaluation_episode', None)
    inference_seed = begin(seed) if begin is not None else None
    settings = getattr(task, 'diagnostics', {})
    detail = settings.get('evaluation_traces', False)
    selective = detail if isinstance(detail, dict) else {}
    geometry = settings.get('characteristics') or selective.get('geometry') or selective.get('event')
    exporting = detail and trace_context and 'output' in trace_context
    evaluating = {'evaluating': True} if hierarchical and (detail or settings.get('characteristics')) else {}
    snapshot = task.reset(seed=seed, **evaluating,
                          options={"map_episode_index": episode, "spawn_episode_index": episode,
                                   **(reset_options or {})})
    if on_reset:
        on_reset(snapshot)
    track = (task.track if hierarchical else for_environment(task.env)) if geometry else None
    samples, sample = trace_samples(selective, track, task) if selective else ({}, None)
    standard = not hierarchical and (detail is True or settings.get('characteristics'))
    counts, steps = Counter(), []
    elapsed = 0.
    actor = getattr(inference_policy, 'actor', None)
    capture = (hierarchical and task.selector is None and (detail or task.config.get('record_trajectory'))
               and hasattr(actor, 'register_forward_hook'))
    spawn = task.episode_metadata.spawn_configuration
    map_id = task.episode_metadata.map_id
    facts = create_episode_facts(episode=episode, agent_ids=task.physical_agents,
                                trainable_ids=task.possible_agents,
                                opponent_ids=task.fixed_policy_agents)
    starts = {aid: task.env.get_agent_state(aid).pose.tolist() for aid in task.physical_agents} if final else {}
    contacts = dict.fromkeys(task.physical_agents if final else task.possible_agents, False)
    boundary_violations = contacts.copy()
    team_return, team_components = 0.0, {}

    def observe(substep):
        if sample:
            sample(substep)
        raw = substep.facts
        update_agent_step_facts(facts, step_idx=substep.physics_step, infos=raw.info,
                                terminations=raw.terminations, truncations=raw.truncations,
                                agent_states=raw.agent_states)
        for aid in contacts:
            info = raw.info.get(aid, {})
            contacts[aid] |= bool(info.get("collision", False))
            boundary_violations[aid] |= bool((info.get("track_limits") or {}).get("exceeded", False))
        if render:
            task.render()

    if progress:
        progress(facts, episode, 0, "starting")
    while not snapshot.episode_done and (completion == "race" or snapshot.agents):
        outputs = [] if capture else None
        hook = (actor.register_forward_hook(lambda module, inputs, output: outputs.append(output))
                if capture else nullcontext())
        with hook:
            if time_high_level:
                started = perf_counter()
            actions = actions_fn(snapshot.agents, snapshot.observations) if snapshot.agents else {}
            if time_high_level:
                hl_seconds += perf_counter() - started
        if outputs:
            capture_policy(task, actor, outputs[-1])
        if standard:
            pre = {aid: routing.pre_action(task.env, aid, track, routing.position(snapshot, aid),
                                           elapsed, counts['progress', aid]) for aid in snapshot.agents}
        # Segment boundaries are checked inside the macro without resampling
        # the routing action or replacing the policy's chosen duration.
        reached = False

        def boundary(result):
            nonlocal reached
            reached = stop_after_ll(result)
            return reached

        if hierarchical and stop_after_ll:
            step = task.step(actions, on_physics_step=observe, stop_after_ll=boundary)
        else:
            step = task.step(actions, on_physics_step=observe)
            if stop_after_ll:
                boundary(step)
        if selective.get('routing') and not hierarchical:
            for aid, decision in step.decisions.items():
                samples['routing_decisions'].append(dict(agent_id=aid, ll_decision_index=snapshot.decision_steps,
                    timestamp_s=snapshot.physics_steps * task.timestep, action=decision.action_normalized.tolist()))
        if standard:
            elapsed += step.elapsed_seconds
            for aid, decision in step.decisions.items():
                distance, collision = routing.step_outcome(step, aid, task.env.centerline_track_length)
                routing.count_step(counts, pre[aid].get('features', pre[aid]['feature']), distance, collision)
                counts['progress', aid] += distance
                if detail:
                    steps.append(dict(agent_id=aid, action=decision.action_normalized.tolist(),
                        decision_dt=step.elapsed_seconds,
                        **routing.execution(pre[aid], step, aid, len(steps), distance, collision)))
        if include_rewards:
            rewards = reward_mapping.from_step(step, task.possible_agents)
            if reward_mapping.mode == "team_shared" and rewards:
                team_return += next(iter(rewards.values()))
            for aid, decision in step.decisions.items():
                agent = facts.agents[aid]
                agent.individual_reward_total += decision.individual_reward
                agent.reward_total += rewards[aid]
                for name, value in decision.reward_components.items():
                    agent.reward_components[name] = agent.reward_components.get(name, 0.0) + value
            for name, value in step.team_reward_components.items():
                team_components[name] = team_components.get(name, 0.0) + value
        snapshot = step.after
        if reached or (stop_after_step and stop_after_step(step)):
            break
        if progress:
            progress(facts, episode, snapshot.physics_steps, "running")
    finalize_episode_facts(facts)
    if progress:
        progress(facts, episode, snapshot.physics_steps, "complete")
    record = {
        **episode_race_record(facts, timestep=task.timestep, include_rewards=include_rewards),
        "phase": "evaluation", "environment_episode": episode,
        "seed": seed, "map_id": map_id, "spawn_configuration": spawn,
        "strict_clean_finish": all(not contacts[aid] and not boundary_violations[aid] and facts.agents[aid].clean_finish
                                   for aid in task.possible_agents),
        "collision_observed": any(contacts[aid] for aid in task.possible_agents),
        "boundary_violation_observed": any(boundary_violations[aid] for aid in task.possible_agents),
    }
    section = snapshot.infos.get(task.possible_agents[0], {}).get("section")
    if section:
        record["section"] = section
    centerline = snapshot.infos.get(task.possible_agents[0], {}).get("centerline") or {}
    if "reference_lap_s" in centerline:
        record["reference_lap_s"] = centerline["reference_lap_s"]
        record["reference_relative_pace"] = (
            centerline["reference_lap_s"] / (snapshot.physics_steps * task.timestep)
            if record["strict_clean_finish"] else None
        )
    for aid, pose in starts.items():
        car = record["agents"][aid]
        progress = car["net_progress_laps"]
        car.update(start_pose=pose, collision=contacts[aid], track_limit_violation=boundary_violations[aid],
                   normalized_progress=None if progress is None else progress / task.episode_limits.target_laps)
    if hierarchical:
        metrics = task.metrics()
        if time_high_level:
            metrics['hierarchical/hl_inference_seconds_episode'] = hl_seconds
            if task.episode_hl:
                metrics['hierarchical/hl_inference_seconds_per_decision'] = hl_seconds / task.episode_hl
        record['hierarchical'] = {'metrics': metrics, 'skills': task.bank.manifest,
            'routing_type': 'categorical' if categorical else 'composition',
            'backend': task.backend,
            **({'duration': task.duration_layout, 'collection_interval': task.executor.interval}
               if task.duration_layout else {'interval': task.executor.interval}),
            'transition_counts': task.transitions.tolist(),
            'dwell_ll_decisions': task.dwell_times + [task.executor.state.since_change],
            'dwell_seconds': task.dwell_durations + [task.dwell_seconds]}
        if task.high_level_reward:
            record['hierarchical']['high_level_reward'] = task.high_level_reward
        if not categorical:
            record['hierarchical'].update(distribution=task.distribution,
                coefficient_constraint=task.action_contract.coefficient_constraint,
                influence_every=task.influence_every)
            if task.composition_layout:
                record['hierarchical'].update(composition_layout=task.composition_layout,
                    layer_transition_counts=task.layer_transition_counts.tolist())
        elif task.duration_layout:
            record['hierarchical']['distribution'] = task.distribution
        if inference_seed is not None:
            record['hierarchical']['inference_seed'] = inference_seed
        if task.config.get('selector', {}).get('type') in ('random', 'random_composition'):
            record['hierarchical']['selector_seed'] = task.selector_seed
        if task.config.get('record_trajectory', False) and not exporting:
            record['hierarchical']['trajectory'] = task.trace
            if not categorical:
                record['hierarchical']['composition_trajectory'] = task.composition_trace
            else:
                record['hierarchical']['skill_trajectory'] = task.skill_trace
    if settings.get('characteristics'):
        record['characteristics'] = ({key: track.provenance[key] for key in (
            'map_id', 'schema_version', 'algorithm_version', 'source_geometry_sha256', 'result_sha256')}
            if track else None)
    if detail:
        decisions = None
        if hierarchical:
            counts, steps = task.routing_counts, task.trace
            decisions = task.skill_trace if categorical else task.composition_trace
        if selective:
            if selective.get('event') and hierarchical:
                samples['events'].extend(dict(agent_id=task.aid, ll_decision_index=r['ll_decision_index'],
                    timestamp_s=r['pre_action']['timestamp_s'], events=['switch']) for r in steps
                    if r.get('switched') or r.get('dominant_changed'))
            steps = None
            if not selective.get('routing'):
                decisions = None
            elif decisions:
                decisions = [dict({k: v for k, v in d.items() if k != 'pre_action'},
                                  timestamp_s=d['pre_action']['timestamp_s']) for d in decisions]
        if exporting:
            export_episode(task, record, trace_context, track, counts, steps, decisions, samples)
        elif selective:
            record.update(samples)
            if decisions:
                record['routing_decisions'] = decisions
        elif not hierarchical or not task.config.get('record_trajectory'):
            record['execution_steps'] = steps
            if hierarchical:
                record['routing_decisions'] = decisions
    elif settings.get('characteristics'):
        record['geometry_metrics'] = (routing.summarize(task.routing_counts, task.bank.manifest,
                                                       task.action_contract.layers)
                                      if hierarchical else routing.summarize(counts))
    if include_rewards:
        record.update(reward_mode=reward_mapping.mode,
                      team_reward_reduction=reward_mapping.reduction,
                      team_reward_components=team_components)
        if reward_mapping.mode == "team_shared":
            record["team_episode_reward"] = team_return
    physics = snapshot.infos.get(task.possible_agents[0], {}).get("physics")
    return EvaluationEpisode(facts, snapshot, map_id, spawn, record, physics,
                             team_return, team_components)


def evaluation_summaries(episodes, *, selection=False, clean_laps=None, **options):
    """Group facts and their matching records once, retaining episode order."""
    groups = {}
    for facts, map_id, record in episodes:
        groups.setdefault(None, []).append((facts, record))
        if map_id is not None:
            groups.setdefault(map_id, []).append((facts, record))

    def summarize(rows):
        facts, records = zip(*rows)
        if "section" in records[0]:
            totals = Counter()
            for record in records:
                totals.update(section_totals(record["section"]))
            return {"episodes": len(records), **section_means(totals)}
        row = aggregate_eval_episodes(facts, include_rewards=not selection, **options)
        row.update(hierarchical_return_means(records))
        if selection and options.get("focal_agent_id") is not None:
            row["strict_clean_finish_count"] = sum(r["strict_clean_finish"] for r in records)
        relative = any(a.relative_lap for a in facts[0].agents.values())
        if clean_laps or relative:
            successes = [r for r in records if r["strict_clean_finish"]]
            times = [t for r in successes for a in r["agents"].values() for t in a["valid_lap_times_s"]]
            progress = [r["mean_net_progress_laps"] for r in records]
            if relative:
                earned = row["mean_net_progress"]
                row.update(relative_lap=True, normalized_progress=earned)
                if "reference_relative_pace" in records[0]:
                    pace = [r["reference_relative_pace"] for r in successes]
                    row["reference_relative_pace"] = sum(pace) / len(pace) if pace else None
            else:
                earned = (sum(min(1., max(0., x / clean_laps)) for x in progress) / len(rows)
                          if None not in progress else None)
            row.update(clean_completion_rate=len(successes) / len(rows), earned_normalized_progress=earned,
                       successful_lap_time_s=sum(times) / len(times) if times else None)
        return row

    summary = summarize(groups.pop(None))
    return summary, {name: summarize(rows) for name, rows in groups.items()}


def hierarchical_return_means(records):
    """Summarize racing returns, macro learning returns and decision frequency."""
    hierarchy = [r['hierarchical'] for r in records if 'hierarchical' in r]
    rows = [row['metrics'] for row in hierarchy]
    if not rows:
        return {}
    reward = hierarchy[0].get('high_level_reward')
    if any(row.get('high_level_reward') != reward for row in hierarchy):
        raise ValueError('Cannot aggregate evaluation episodes with different high-level reward conventions or costs')
    keys = ('return_ll_undiscounted', 'return_macro_discounted_sum', 'return_ll_globally_discounted',
            'hl_decisions', 'll_decisions', 'll_inference_seconds_episode')
    if all('hierarchical/hl_inference_seconds_episode' in row for row in rows):
        keys += ('hl_inference_seconds_episode',)
    cost_accounting = all('hierarchical/decision_cost_total' in row for row in rows)
    if cost_accounting:
        keys += ('return_macro_unregularized_sum', 'return_macro_regularized_sum',
                 'decision_cost_total', 'decision_cost_globally_discounted',
                 'return_regularized_globally_discounted')
    summary = {f'mean_{key}': sum(row[f'hierarchical/{key}'] for row in rows) / len(rows) for key in keys}
    hl = sum(row['hierarchical/hl_decisions'] for row in rows)
    ll = sum(row['hierarchical/ll_decisions'] for row in rows)
    for rate, exposure in (('ll_decision', 'll_decisions'), ('simulated_second', 'elapsed_simulated_seconds'),
                           ('metre', 'forward_centerline_progress_m')):
        total = sum(row[f'hierarchical/{exposure}'] for row in rows)
        summary[f'hl_decisions_per_{rate}'] = hl / total if total else 0.
    summary['mean_actual_macro_duration'] = ll / hl if hl else 0.
    if reward:
        summary['high_level_reward'] = reward
    if cost_accounting:
        total_cost = sum(row['hierarchical/decision_cost_total'] for row in rows)
        summary['decision_cost_per_ll_decision'] = total_cost / ll if ll else 0.
    summary.update(regularization_summary(rows))
    return summary
