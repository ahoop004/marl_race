"""Racing lifecycle reports subscribed to native environment events.

No policy execution, trajectory storage, or optimization belongs here.
"""
from collections import Counter

from metrics import routing
from utils.characteristics import for_environment
from metrics.outcomes import determine_outcome
from metrics.racing_eval import (create_episode_facts, update_agent_step_facts,
                                finalize_episode_facts, episode_race_record,
                                team_finish_result, training_episode_totals, section_totals)
from env.types import TransitionRecord
from training.hooks import transition_record_hooks
from training.transition_records import transition_lifecycle_fields


class RaceTrainingReports:
    def __init__(self, trainer, logging_policy=None, *, reward_options=None, profile=None):
        self.logging = logging_policy
        self.trainer = trainer
        self.profile = profile
        self.reward_options = reward_options if reward_options is not None else {
            name: getattr(trainer.agent, name, None)
            for name in ("reward_mode", "team_reward_reduction", "team_return_mode")}
        self.transition_hooks = transition_record_hooks(trainer.hooks)
        self.details = self.logging is None or self.logging.details or bool(self.transition_hooks)
        self.hierarchy_details = self.logging is None or self.logging.hierarchy_details or bool(self.transition_hooks)
        self.components = self.logging is None or self.logging.reward_components or bool(self.transition_hooks)
        self.aggregate = self.logging is not None and (self.logging.aggregate or self.logging.agent_metrics)
        self.bind_task(trainer.task)
        self.completed = 0
        self.next_episode = 0
        self.pending_episodes = []
        self.environment_id = getattr(trainer, "environment_id", 0)
        self.episode_stride = getattr(trainer, "episode_stride", 1)
        self.environment_episode = -1

    def bind_task(self, task):
        self.task = task
        self.ids = list(task.possible_agents)
        if self.logging is not None:
            if getattr(task, "hierarchical", False):
                task.training_details = self.hierarchy_details
                task.training_groups = self.logging.routing
                enabled = bool(self.logging.routing)
            else:
                enabled = "geometry" in self.logging.routing
            task.training_counts = Counter() if enabled else None

    def reset(self, snapshot):
        t = self.trainer
        # Collector eagerly resets after terminal transitions, even on its last
        # frame. Do not report a new episode when the experiment has ended.
        if t.budget_reached() or t._should_stop():
            return
        self.geometry_counts = (None if getattr(self.task, "hierarchical", False)
                                else getattr(self.task, "training_counts", None))
        if self.geometry_counts is not None:
            profiled = self.logging is not None
            self.track = for_environment(self.task.env) if profiled or self.task.diagnostics.get("characteristics") else None
        self.episode = self.next_episode
        self.next_episode += self.episode_stride
        self.environment_episode += 1
        self.episode_id = f"{t.run_id}_ep{self.episode:06d}"
        metadata = self.task.episode_metadata
        self.map_id = metadata.map_id
        self.start_policy = t._updates
        self.steps = self.physics_steps = self.ll_steps = 0
        self.reward = 0.0
        self.track_exposure = hasattr(t.env, "exposure")
        self.completion_reward = 0.
        if self.details:
            self.spawn_ids = {aid: metadata.spawn_id(aid) for aid in self.task.physical_agents}
            self.environment_seed = metadata.environment_seed
            self.spawn_context = metadata.spawn_configuration
            self.rewards = dict.fromkeys(self.ids, 0.0)
            self.individual_rewards = dict(self.rewards)
            self.last_info = {aid: {} for aid in self.ids}
            self.truncated = dict.fromkeys(self.ids, False)
            self.team_components = {}
        if self.details or self.aggregate:
            self.facts = create_episode_facts(
                episode=self.episode, agent_ids=self.task.physical_agents if self.details else self.ids,
                trainable_ids=self.ids, opponent_ids=list(self.task.fixed_controllers) if self.details else [])
        for hook in t.hooks:
            metadata = dict(episode_id=self.episode_id, map_id=self.map_id)
            if self.logging is None or self.logging.physics or self.transition_hooks:
                metadata["physics"] = snapshot.infos.get(t.focal_id, {}).get("physics")
            t.call_hook(hook, "on_episode_start", metadata)

    def physics(self, substep):
        self.physics_steps += 1
        self.trainer._physics_steps += 1
        if not self.details and not self.aggregate:
            return
        speed = self.track_exposure or self.aggregate
        update_agent_step_facts(self.facts, step_idx=self.physics_steps,
                               infos=substep.facts.info,
                               terminations=substep.facts.terminations,
                               truncations=substep.facts.truncations,
                               agent_states=substep.facts.agent_states if speed else None,
                               collect_speed=speed, collect_details=self.details)

    def decision(self, result):
        t = self.trainer
        if self.steps == 0:
            self.start_policy = t._updates
        if self.geometry_counts is not None:
            for aid in result.decisions:
                feature = routing.feature_at(self.track, routing.position(result.before, aid))
                distance, collision = routing.step_outcome(result, aid, self.task.env.centerline_track_length)
                routing.count_step(self.geometry_counts, feature, distance, collision)
        if self.details or self.aggregate:
            rewards = t.env.last_rewards
            self.reward += next(iter(rewards.values()), 0.0) if t.algorithm == "mappo" else sum(rewards.values())
            if self.track_exposure and self.aggregate:
                # Preserve the clean-completion indicator without
                # retaining a reward breakdown or the full race for each worker.
                self.completion_reward += result.decisions[t.focal_id].reward_components.get("terminal/completion", 0.)
            if self.details:
                self._record_details(result, rewards)
            elif "agents" in self.logging.groups:
                for aid, decision in result.decisions.items():
                    self.facts.agents[aid].individual_reward_total += decision.individual_reward
        self.steps += 1
        self.ll_steps += result.ll_decisions
        t._environment_steps += result.ll_decisions
        if self.profile is not None:
            self.profile.count_decisions()
        t._agent_steps += result.agent_steps
        t._pending_learning_steps += result.agent_steps
        if result.after.episode_done:
            self.finish(result)

    def _record_details(self, result, rewards):
        t = self.trainer
        if self.components:
            for name, value in result.team_reward_components.items():
                self.team_components[name] = self.team_components.get(name, 0.0) + value
        for aid, decision in result.decisions.items():
            reward = rewards[aid]
            info = dict(decision.info)
            if t.algorithm == "mappo":
                info.update(individual_reward=decision.individual_reward, learning_reward=reward,
                            reward_mode=self.reward_options["reward_mode"],
                            team_reward_reduction=self.reward_options["team_reward_reduction"],
                            team_return_mode=self.reward_options["team_return_mode"])
            self.rewards[aid] += reward
            self.individual_rewards[aid] += decision.individual_reward
            self.last_info[aid] = info
            self.truncated[aid] |= decision.truncated
            fact = self.facts.agents[aid]
            fact.reward_total += reward
            fact.individual_reward_total += decision.individual_reward
            if self.components:
                for name, value in decision.reward_components.items():
                    fact.reward_components[name] = fact.reward_components.get(name, 0.0) + value
            if self.transition_hooks:
                record = TransitionRecord(
                    obs=decision.observation, action_norm=decision.action_normalized,
                    action_phys=decision.action_physical, reward=reward,
                    reward_components={**decision.reward_components, **result.team_reward_components},
                    next_obs=decision.next_observation, terminated=decision.terminated,
                    truncated=decision.truncated, info=info,
                    global_state=result.before.global_state.vector.copy(),
                    map_id=self.map_id, spawn_id=self.spawn_ids[aid],
                    episode_id=self.episode_id, step_idx=self.steps, agent_id=aid,
                    **transition_lifecycle_fields(info, global_state=result.after.global_state))
                for hook in self.transition_hooks:
                    t.call_hook(hook, "on_step", record)

    def finish(self, result):
        info, metrics = self._episode_details(result) if self.details else ({}, {})
        if self.aggregate:
            totals = metrics["_episode_totals"] = training_episode_totals(
                self.facts, self.reward, self.task.timestep, self.task.episode_limits, self.logging.groups)
            if section := result.after.infos.get(self.trainer.focal_id, {}).get("section"):
                totals.update(section_totals(section))
            elif self.track_exposure:
                agent = self.facts.agents[self.trainer.focal_id]
                totals.update(clean_completion_rate=int(self.completion_reward > 0),
                              track_limit_rate=int(agent.terminal_reason == "track_boundary"),
                              timeout_rate=int(agent.timed_out))
                if self.logging.episode_update_metrics:
                    totals.update(episode_length=self.ll_steps,
                                  no_progress_termination_rate=int(agent.terminal_reason == "no_progress"))
                    if totals["progress_count"]:
                        totals["net_progress_laps"] = agent.net_progress
        self.pending_episodes.append((self.episode, self.reward, info, metrics))
        self.completed += 1
        if self.details:
            metrics.update(self.trainer.counter_metrics())

    def _episode_details(self, result):
        t = self.trainer
        info = dict(self.last_info[t.focal_id])
        info["outcome"] = determine_outcome(info, truncated=self.truncated[t.focal_id]).value
        info.setdefault("map_bundle", self.map_id)
        metrics = dict(
            episode_steps=self.ll_steps, episode_id=self.episode_id,
            environment_id=self.environment_id,
            environment_episode=(self.environment_episode if self.episode_stride > 1
                                 or getattr(t.env, "environment_id", None) is not None else self.episode))
        lap_steps = info.get("lap_time_steps")
        metrics["lap_time_s"] = float(lap_steps) * self.task.timestep if lap_steps is not None else None
        metrics.update(
            agent_rewards=dict(self.rewards), agent_individual_rewards=dict(self.individual_rewards),
            agent_outcomes={aid: determine_outcome(self.last_info[aid], truncated=self.truncated[aid]).value
                            for aid in self.ids},
            agent_terminal_reasons={aid: self.last_info[aid].get("terminal_reason") for aid in self.ids},
            agent_finish_positions={aid: self.last_info[aid].get("finish_position") for aid in self.ids},
            agent_lap_counts={aid: int(self.last_info[aid].get("lap_count", 0)) for aid in self.ids})
        if self.hierarchy_details and getattr(self.task, "hierarchical", False):
            hierarchy_metrics = self.task.metrics()
            metrics.update(hierarchy_metrics)
        if t.algorithm == "mappo":
            metrics.update(reward_mode=self.reward_options["reward_mode"],
                           team_reward_reduction=self.reward_options["team_reward_reduction"],
                           team_episode_reward=self.reward)
            metrics.update({f"team_result/{key}": value for key, value in team_finish_result(
                result.after.infos, self.ids, list(self.task.fixed_controllers)).items()})
        metrics["race_record"] = {
            **episode_race_record(finalize_episode_facts(self.facts), timestep=self.task.timestep,
                                 finite_race=self.task.episode_limits.finish_on_laps),
            "run_id": t.run_id, "environment_id": self.environment_id, "episode_id": self.episode_id,
            "environment_episode": metrics["environment_episode"],
            "map_id": self.map_id,
            "environment_seed": self.environment_seed, "spawn_ids": self.spawn_ids,
            "spawn_configuration": self.spawn_context, "environment_decisions": self.ll_steps,
            "environment_decisions_total": t._environment_steps,
            "action_repeat": self.task.action_repeat,
            "policy_version_start": self.start_policy, "policy_version_end": t._updates,
            "reported_at_environment_steps": t._environment_steps,
            "team_reward_components": dict(self.team_components), "training_return": self.reward}
        if self.hierarchy_details and getattr(self.task, "hierarchical", False):
            metrics["race_record"]["hierarchical"] = {
                "metrics": hierarchy_metrics,
                "routing_type": "categorical" if getattr(self.task, "categorical", True) else "composition",
                "backend": self.task.backend,
            }
            if self.task.high_level_reward:
                metrics["race_record"]["hierarchical"]["high_level_reward"] = self.task.high_level_reward
            if self.task.composition_layout:
                metrics["race_record"]["hierarchical"]["composition_layout"] = self.task.composition_layout
            if self.task.duration_layout:
                metrics["race_record"]["hierarchical"]["duration"] = self.task.duration_layout
        if (t.algorithm == "ppo" and self.episode_stride == 1
                and getattr(t.env, "environment_id", None) is None):
            # Preserve PPO's existing episode CSV path and metric contract.
            metrics.pop("race_record")
        return info, metrics

    def dispatch(self, update_metrics, *, parent=True):
        # Zero-based parent reporting order, not physical finish-time order.
        # Completions were counted when queued; reuse that checkpointed count
        # without incrementing it again or introducing another resume counter.
        first_completion = self.completed - len(self.pending_episodes)
        for index, (episode, reward, info, metrics) in enumerate(self.pending_episodes):
            metrics = {**update_metrics, **metrics}
            if parent:
                completion_index = first_completion + index
                metrics["episode/completion_index"] = completion_index
                race = metrics.get("race_record")
                if race is not None:
                    race["completion_index"] = completion_index
            for hook in self.trainer.hooks:
                self.trainer.call_hook(hook, "on_episode_end", episode, reward, info, metrics)
        self.pending_episodes.clear()


def map_metrics(bundles, exposure, races):
    """Cumulative slot exposure and means over races ending in this update."""
    from pathlib import Path
    metrics = {}
    for bundle in bundles:
        name = Path(bundle).parent.name or bundle
        for key in ("steps", "episodes", "laps"):
            metrics[f"train/map/{name}/{key}"] = exposure[bundle, key]
    if races:
        if "decisions" in races[0]:
            metrics["train/episodes/count"] = len(races)
            metrics["train/episodes/episode_length"] = sum(r["decisions"] for r in races) / len(races)
            metrics["train/episodes/net_progress_laps"] = sum(r["net_progress_laps"] for r in races) / len(races)
            metrics["train/episodes/no_progress_termination_rate"] = sum(
                r["terminal_reason"] == "no_progress" for r in races) / len(races)
        for key, field in (("collision_rate", "collision_dnf"), ("track_limit_rate", "boundary_dnf"),
                           ("timeout_rate", "timeout"), ("reward", "reward"), ("mean_speed", "mean_speed_m_s"),
                           ("successful_lap_time_s", "mean_valid_lap_time_s")):
            values = [r[field] for r in races if r[field] is not None]
            if values:
                metrics["train/episodes/" + key] = sum(values) / len(values)
        metrics["train/episodes/clean_completion_rate"] = sum(
            r["reward_components"].get("terminal/completion", 0) > 0 for r in races) / len(races)
        metrics["train/episodes/normalized_progress"] = sum(
            min(1., max(0., r["net_progress_laps"])) for r in races) / len(races)
    return metrics


def group_map_metrics(exposure):
    """Balanced-map paths start with the map family. Count assignments once per reset."""
    metrics = Counter()
    for (bundle, field), value in exposure.items():
        if field in ("steps", "episodes"):
            group = bundle.split("/", 1)[0]
            metrics[f"train/map/{group}/{field}"] += value
            if field == "episodes" and value:
                metrics["train/map/unique"] += 1
    return metrics
