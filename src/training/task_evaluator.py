"""Shared checkpoint-evaluation reporting around the task episode runner."""
from adapters.rewards import RewardMapping
from training.evaluation import run_evaluation_episode, evaluation_summaries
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
        self.conditions = {}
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
        from training.routing_export import TraceBuffer
        protocol = self.protocol()
        if self.trace_context:
            self.trace_context["buffer"] = TraceBuffer()
        with evaluation_mode(self.agent, preserve_rng=preserve_rng):
            summary = self.aggregate(protocol, (self._evaluate_episode(i, protocol) for i in range(self.episodes)))
        if self.trace_context:
            self.trace_context.pop("buffer").flush()
        return summary

    def protocol(self):
        protocol = dict(name=self.protocol_name, spawn_schedule="episode_index_v1",
            seeds=list(range(self.base_seed, self.base_seed + self.episodes)),
            max_steps=self.task.episode_limits.max_steps, timestep_s=self.task.timestep,
            target_laps=self.task.episode_limits.target_laps, action_repeat=self.action_repeat,
            completion=self.completion, **self.conditions)
        if hasattr(getattr(self, 'agent', None), 'composition_inference'):
            protocol['composition_inference'] = {f'inference_{key}': value
                for key, value in self.agent.composition_inference.items()}
        return protocol

    def aggregate(self, protocol, episodes):
        rows = list(episodes)
        summary, per_map = evaluation_summaries(
            ((facts, name, record) for facts, name, record, _ in rows),
            selection=True, timestep=self.task.timestep,
            focal_agent_id=self.trainable_ids[0] if self.focal_summary else None,
            clean_laps=protocol["target_laps"] if getattr(self, "clean_progress", False) else None)
        physics = [data for *_, data in rows if data is not None]
        if physics:
            (protocol if self.focal_summary else summary)["physics_episodes"] = physics
        summary.update(per_map=per_map, episode_results=[row[2] for row in rows], evaluation_protocol=protocol)
        return summary

    def close(self):
        self.task.close()
