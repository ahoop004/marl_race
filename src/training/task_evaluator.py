"""Shared checkpoint-evaluation reporting around the task episode runner."""
from adapters.rewards import RewardMapping
from metrics.racing_eval import aggregate_eval_episodes
from training.evaluation import run_evaluation_episode, hierarchical_return_means
from training.runtime import evaluation_mode


class TaskEvaluator:
    include_rewards = False
    hash_trajectory = False
    completion = "race"
    focal_summary = False

    def __init__(self, *, task, episodes, base_seed, protocol_name="selection",
                 reward_mapping=RewardMapping()):
        if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
            raise ValueError("Evaluation episodes must be a positive integer")
        self.task = task
        self.trace_context = {}
        self.trainable_ids = list(task.possible_agents)
        self.episodes, self.base_seed = episodes, int(base_seed)
        self.protocol_name, self.reward_mapping = protocol_name, reward_mapping
        self.action_repeat = task.action_repeat
        if not task.episode_limits.is_bounded(
            task.physical_agents, task.possible_agents, completion=self.completion,
        ):
            raise ValueError("Checkpoint evaluation requires a finite horizon for its termination group")

    def bind_agent(self, agent):
        self.agent = agent
        return self

    def _evaluate_episode(self, episode, protocol):
        actions = self.agent.evaluation_actions
        if self.hash_trajectory:
            import hashlib
            trajectory = hashlib.sha256()

            def actions(ids, observations):
                output = self.agent.evaluation_actions(ids, observations)
                for aid in ids:
                    trajectory.update(observations[aid].tobytes())
                    action = output[aid]
                    if hasattr(action, "duration_index"):
                        trajectory.update(str((action.skill, action.duration_index)).encode())
                        action = action.coefficients
                    if action is not None:
                        trajectory.update(action.tobytes())
                return output

        result = run_evaluation_episode(
            self.task, actions, episode=episode, seed=self.base_seed + episode,
            reward_mapping=self.reward_mapping, completion=self.completion,
            render=getattr(self, "render", False),
            include_rewards=self.include_rewards, inference_policy=self.agent,
            trace_context={**self.trace_context, "evaluation": protocol} if self.trace_context else None,
        )
        if self.hash_trajectory:
            result.record["trajectory_sha256"] = trajectory.hexdigest()
        physics = ({"seed": self.base_seed + episode, "map_bundle": result.map_id,
                    "physics": result.physics} if result.physics is not None else None)
        return result.facts, str(result.map_id or "unknown"), result.record, physics

    def evaluate(self, agent=None, *, preserve_rng=True):
        if agent is not None:
            self.bind_agent(agent)
        if not hasattr(self, "agent"):
            raise ValueError("Checkpoint evaluation requires a bound policy")
        protocol = self.protocol()
        with evaluation_mode(self.agent, preserve_rng=preserve_rng):
            return self.aggregate(protocol, (self._evaluate_episode(i, protocol) for i in range(self.episodes)))

    def protocol(self):
        protocol = dict(name=self.protocol_name, spawn_schedule="episode_index_v1",
            seeds=list(range(self.base_seed, self.base_seed + self.episodes)),
            max_steps=self.task.episode_limits.max_steps, timestep_s=self.task.timestep,
            target_laps=self.task.episode_limits.target_laps, action_repeat=self.action_repeat,
            completion=self.completion)
        if hasattr(getattr(self, 'agent', None), 'composition_inference'):
            protocol['composition_inference'] = {f'inference_{key}': value
                for key, value in self.agent.composition_inference.items()}
        return protocol

    def aggregate(self, protocol, episodes):
        by_map, physics, records, results = {}, [], [], []
        for result, map_id, record, physics_record in episodes:
            results.append(result)
            by_map.setdefault(map_id, []).append(result)
            records.append(record)
            if physics_record is not None:
                physics.append(physics_record)
        kwargs = {"timestep": self.task.timestep}
        if self.focal_summary:
            kwargs["focal_agent_id"] = self.trainable_ids[0]
        summary = aggregate_eval_episodes(results, **kwargs)
        summary["per_map"] = {name: aggregate_eval_episodes(rows, **kwargs)
                              for name, rows in by_map.items()}
        summary.update(hierarchical_return_means(records))
        for name, row in summary["per_map"].items():
            row.update(hierarchical_return_means([record for record in records
                       if str(record["map_id"] or "unknown") == name]))
        summary["episode_results"], summary["evaluation_protocol"] = records, protocol
        for row in [summary, *summary["per_map"].values()]:
            # Selection is fact-based, although rewards follow the same task path.
            for key in ("mean_episode_reward", "per_agent_rewards_mean",
                        "per_agent_individual_rewards_mean", "per_agent_reward_components_mean"):
                row.pop(key, None)
        if getattr(self, "clean_progress", False):
            for name, row in [*summary["per_map"].items(), (None, summary)]:
                subset = [r for r in records if name is None or r["map_id"] == name]
                successes = [r for r in subset if r["strict_clean_finish"]]
                times = [t for r in successes for a in r["agents"].values() for t in a["valid_lap_times_s"]]
                progress = [r["mean_net_progress_laps"] for r in subset]
                row.update(clean_completion_rate=len(successes) / len(subset),
                           earned_normalized_progress=(sum(min(1., max(0., x / protocol["target_laps"]))
                               for x in progress) / len(subset) if None not in progress else None),
                           successful_lap_time_s=sum(times) / len(times) if times else None)
        if self.focal_summary:
            summary["strict_clean_finish_count"] = sum(row["strict_clean_finish"] for row in records)
            for name, row in summary["per_map"].items():
                row["strict_clean_finish_count"] = sum(record["strict_clean_finish"]
                    for record in records if str(record["map_id"] or "unknown") == name)
            if physics:
                protocol["physics_episodes"] = physics
        elif physics:
            summary["physics_episodes"] = physics
        return summary

    def close(self):
        self.task.close()
