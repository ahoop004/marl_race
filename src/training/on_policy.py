"""Synchronous TorchRL collection and the shared PPO/MAPPO update loop."""
import time
from collections import Counter
import json
import math
import logging
from contextlib import nullcontext

import torch
from tensordict import TensorDict

from training.collection import CollectorSession
from training.contracts import validate_team_reward_composers
from training.profiling import TrainingProfile
from training.race_reporting import RaceTrainingReports
from training.runtime import CudaCollectionProfile, profiling_sample_indices
from utils.torch_io import synchronize_device, resolve_collection_device
from utils.cpu_affinity import cpu_placement


class OnPolicyTrainer(TrainingProfile):
    def __init__(self, task, agent, *, hooks=None, render=False, run_id="run",
                 focal_agent_id=None, algorithm=None, measure_services=False,
                 measure_stages=False, measure_mpc=False, measure_hybrid=False,
                 profiling_warmup_updates=1, measure_cuda_sync=False, profiling_detail_samples=0,
                 parallel_envs=1, envs_per_worker=1, scenario=None, scenario_dir=None, collection_device=None,
                 collection_backend="process", distributed=None, logging_policy=None):
        self.agent = agent
        self.distributed = distributed
        self._global_progress = None
        self._global_pending_steps = 0
        self._distributed_stop = False
        self._distributed_checkpoint = None
        self.rank_metrics = {}
        self.routing_counts = Counter()
        if type(parallel_envs) is not int or parallel_envs < 1:
            raise ValueError("parallel_envs must be a positive integer")
        if type(envs_per_worker) is not int or envs_per_worker < 1:
            raise ValueError("envs_per_worker must be a positive integer")
        self.envs_per_worker = envs_per_worker
        self.total_envs = parallel_envs * envs_per_worker
        if not isinstance(collection_backend, str) or collection_backend not in {"process", "centralized"}:
            raise ValueError("collection_backend must be process or centralized")
        self.collection_backend = collection_backend
        self.centralized_collection = collection_backend == "centralized"
        self.process_collection = self.total_envs > 1 or self.centralized_collection or distributed is not None
        self.worker_offset = distributed.rank * parallel_envs if distributed else 0
        self.environment_offset = self.worker_offset * envs_per_worker
        self.global_frames_per_batch = getattr(agent, "frames_per_batch", 1)
        if distributed:
            agent.frames_per_batch = math.ceil(agent.frames_per_batch / distributed.world_size)
        if self.process_collection:
            if scenario is None:
                raise ValueError("Process collection requires the task's scenario configuration")
            if render:
                raise ValueError("Process collection requires headless environments")
        self.parallel_envs, self.scenario = parallel_envs, scenario
        self.stop_after_steps = (scenario or {}).get("experiment", {}).get("stop_after_steps")
        if self.stop_after_steps is not None and (type(self.stop_after_steps) is not int
                                                 or self.stop_after_steps <= 0):
            raise ValueError("experiment.stop_after_steps must be a positive integer or null")
        self.measure_collector_startup = bool(scenario and scenario["experiment"].get("measure_collector_startup", False))
        self.collector_startup = {}
        self._process_placement = cpu_placement()
        self._process_placement.pop("cpu_topology")
        self._collection_batches = self._last_collection_batch_frames = 0
        self._batch_ll_since_update = []
        self._last_batch_ll_decisions = 0
        self.collection_device = resolve_collection_device(
            collection_device, agent.device, parallel_envs, envs_per_worker, collection_backend,
            distributed=distributed is not None)
        self.scenario_dir = str(scenario_dir) if scenario_dir is not None else None
        self._worker_policy_starts = {}
        self.worker_states = {}
        self.exposure = Counter()
        self.finished_races = []
        self.algorithm = algorithm or ("mappo" if hasattr(agent, "global_state_dim") else "ppo")
        if self.algorithm not in {"ppo", "mappo"}:
            raise ValueError(f"Unsupported on-policy algorithm: {self.algorithm!r}")
        self.hooks, self.render, self.run_id = hooks or [], render, run_id
        super().__init__(task, measure_services=measure_services, measure_stages=measure_stages,
                         measure_mpc=measure_mpc, measure_hybrid=measure_hybrid,
                         measure_cuda_sync=measure_cuda_sync, profiling_warmup_updates=profiling_warmup_updates,
                         profiling_detail_samples=profiling_detail_samples)
        self.focal_id = focal_agent_id or self.trainable_ids[0]
        if self.focal_id not in self.trainable_ids:
            raise ValueError("Focal agent must be a policy agent")
        if self.algorithm == "ppo":
            if len(self.trainable_ids) != 1 or task.team_reward_agent_id is not None:
                raise ValueError("PPO requires exactly one learner and individual rewards")
        else:
            if list(agent.agent_ids) != self.trainable_ids:
                raise ValueError("Task policy agents must exactly match MAPPO agent ID order")
            validate_team_reward_composers(
                task.reward_composers, trainable_ids=self.trainable_ids,
                opponent_ids=list(task.fixed_controllers), reward_mode=agent.reward_mode,
                critic_mode=agent.critic_mode, team_return_mode=agent.team_return_mode,
                action_repeat=task.action_repeat)
            if task.action_repeat != 1:
                raise ValueError("Joint team returns require action_repeat=1")
        self._environment_steps = self._physics_steps = self._agent_steps = self._updates = 0
        # n_steps targets global active actor samples. Serial MAPPO overshoots
        # by at most learners - 1; processes stop at a physical batch boundary.
        self._pending_learning_steps = 0
        self.total_steps = self.n_episodes = None
        self.env = None
        self.agent.logging_policy = logging_policy
        self.reports = RaceTrainingReports(self, logging_policy, profile=self)
        self._optimizer_steps = 0
        self._resume_state = None
        self.checkpoint_ready = False
        self.continual = None
        self._collection_rng = None
        for hook in self.hooks:
            bind = getattr(hook, "bind_trainer", None)
            if bind:
                bind(self)

    def _rate_counters(self):
        if self.distributed:
            progress = self.checkpoint_progress()
            return tuple(progress[name] for name in ("environment_steps", "physics_steps", "agent_steps", "optimizer_steps"))
        return (self._environment_steps, self._physics_steps, self._agent_steps, self._optimizer_steps)

    def _synchronize_progress(self):
        if self.distributed is None:
            return
        names = ("environment_steps", "physics_steps", "agent_steps", "completed_episodes")
        values = self.distributed.sum([self._environment_steps, self._physics_steps, self._agent_steps,
                                       self.reports.completed, self._pending_learning_steps]).tolist()
        self._global_pending_steps = values.pop()
        self._global_progress = dict(zip(names, values))
        self._global_progress["next_episode"] = int(self.distributed.maximum(self.reports.next_episode))
        self._distributed_stop = bool(self.distributed.maximum(int(self._should_stop())))

    def _dispatch_episodes(self, metrics):
        if self.distributed is None:
            return self.reports.dispatch(metrics)
        packets = self.distributed.gather(self.reports.pending_episodes)
        self.reports.pending_episodes.clear()
        if not self.distributed.primary:
            return
        episodes = [episode for packet in packets for episode in packet]
        first = self.checkpoint_progress()["completed_episodes"] - len(episodes)
        for index, (episode, reward, info, facts) in enumerate(episodes):
            values = {**metrics, **facts, **self.counter_metrics(), "episode/completion_index": first + index}
            race = values.get("race_record")
            if race is not None:
                race.update(completion_index=first + index, reported_at_environment_steps=self.collected_steps,
                            environment_decisions_total=self.collected_steps)
            for hook in self.hooks:
                self.call_hook(hook, "on_episode_end", episode, reward, info, values)

    def _cache_distributed_checkpoint(self):
        if self.distributed is None:
            return
        from agents.common.checkpoints import capture_rng
        local = {"progress": self._local_progress(), "rng": capture_rng(self.distributed.device),
                 "recovery_seed": getattr(self.task.env, "seed", None) or 0}
        self._distributed_checkpoint = {
            "world_size": self.distributed.world_size, "workers_per_rank": self.parallel_envs,
            "envs_per_worker": self.envs_per_worker, "ranks": self.distributed.gather(local)}

    def _receive_worker_profile(self, worker, packet):
        if "process" in packet:
            self.worker_metrics[worker] = packet["process"]
        if "recovery" in packet:
            self.worker_states[worker] = packet["recovery"]
        if "exposure" in packet:
            self.exposure.update(packet["exposure"])
        if "routing" in packet:
            self.routing_counts.update(packet["routing"])
        self._merge_profile(self.inference_profile[self._timing_phase], packet.get("inference", {}))
        for name in ("stage_seconds", "stage_calls", "scope_seconds"):
            target = getattr(self, "worker_" + name)
            for phase, values in packet.get(name, {}).items():
                phase = "initialization" if phase == "initialization" else self._timing_phase
                self._merge_profile(target[phase], values)
        for kind in ("mpc", "hybrid"):
            groups = packet.get(kind, {})
            for dimension in ("phase", "agent_phase"):
                groups[dimension] = {
                    (self._timing_phase if dimension == "phase" else key.rsplit("/", 1)[0] + "/" + self._timing_phase): values
                    for key, values in groups.get(dimension, {}).items()}
            self._merge_profile(getattr(self, kind + "_totals"), groups)

    def call_hook(self, hook, method, *args):
        callback = getattr(hook, method, None)
        if callback:
            return self.measure_service(getattr(hook, "service_name", None), callback, *args)

    def _local_progress(self):
        return {"environment_steps": self._environment_steps, "agent_steps": self._agent_steps,
                "physics_steps": self._physics_steps, "completed_episodes": self.reports.completed,
                "updates": self._updates, "optimizer_steps": self._optimizer_steps,
                "next_episode": self.reports.next_episode}

    def checkpoint_progress(self):
        return {**self._local_progress(), **(self._global_progress or {}),
                "updates": self._updates, "optimizer_steps": self._optimizer_steps}

    def counter_metrics(self):
        progress = self.checkpoint_progress()
        metrics = {"train/" + key: progress[key] for key in (
            "environment_steps", "physics_steps", "agent_steps", "completed_episodes", "updates")}
        if getattr(self.agent, "hierarchical", None):
            metrics.update({"hierarchical/ll_decisions": progress["environment_steps"],
                            "hierarchical/hl_decisions": progress["agent_steps"],
                            "hierarchical/hl_learner_samples": progress["agent_steps"],
                            "hierarchical/simulated_seconds": progress["physics_steps"] * self.task.timestep})
        metrics["train/optimizer_steps_total"] = self._optimizer_steps
        if self.continual is not None:
            metrics.update(self.continual.progress_metrics())
        if self.process_collection:
            metrics.update({
                "train/budget_step_overshoot": max(0, progress["environment_steps"] - self.total_steps) if self.total_steps is not None else 0,
                "train/budget_episode_overshoot": max(0, progress["completed_episodes"] - self.n_episodes) if self.total_steps is None and self.n_episodes is not None else 0,
            })
        return metrics

    def checkpoint_state(self):
        """Recovery at a completed update. Unified workers reconstruct partial races.

        Historical protocols discard partial episodes and restart at recovery_seed.
        """
        from agents.common.checkpoints import RESUME_BOUNDARY, WORKER_RESUME_BOUNDARY, capture_rng, optimization_contract
        if not self.checkpoint_ready or getattr(self.agent, "_pending_batches", []):
            raise ValueError("Resumable checkpoints require a completed update with no pending trajectories")
        if self.distributed and self._distributed_checkpoint is None:
            raise ValueError("Distributed checkpoints require a synchronized checkpoint boundary")
        progress = self.checkpoint_progress()
        completed, total = ((progress["environment_steps"], self.total_steps) if self.total_steps is not None
                            else (progress["completed_episodes"], self.n_episodes))
        return {"boundary": RESUME_BOUNDARY, "optimizer": self.agent.optimizer.state_dict(),
                "scheduler": self.agent.scheduler.state_dict() if self.agent.scheduler is not None else None,
                "optimization_contract": optimization_contract(self.agent),
                "schedule_progress": completed / max(total, 1), "progress": self.checkpoint_progress(),
                "budget": {"total_steps": self.total_steps, "n_episodes": self.n_episodes},
                "rng": capture_rng(self.distributed.device if self.distributed else None),
                "recovery_seed": getattr(self.task.env, "seed", None) or 0,
                "hooks": {type(hook).__name__: hook.state_dict() for hook in self.hooks
                          if hasattr(hook, "state_dict")},
                "recovery": {"discard_partial_episode": True, "environment_schedules": "restart_at_seed"},
                **({"boundary": WORKER_RESUME_BOUNDARY, "workers": self.worker_states, "exposure": dict(self.exposure),
                    "policy_starts": self._worker_policy_starts,
                    "recovery": {"discard_partial_episode": False, "environment_schedules": "restore"}}
                   if self.scenario and self.scenario.get("protocol") == "ppo-unified-v1" else {}),
                **({"distributed": self._distributed_checkpoint} if self.distributed else {})}

    def restore_training_state(self, state):
        distributed_state = state.get("distributed")
        if bool(distributed_state) != bool(self.distributed):
            raise ValueError("Training recovery must retain distributed execution mode; use transfer to change mode")
        if self.distributed:
            expected = (self.distributed.world_size, self.parallel_envs, self.envs_per_worker)
            actual = tuple(distributed_state[key] for key in ("world_size", "workers_per_rank", "envs_per_worker"))
            if expected != actual:
                raise ValueError("Distributed recovery requires the same world size and collector layout")
            self._global_progress = dict(state["progress"])
            local = distributed_state["ranks"][self.distributed.rank]
            state = {**state, **local}
            state["progress"] = {**local["progress"], "next_episode": self._global_progress["next_episode"]}
        self.worker_states = state.get("workers", {})
        self._worker_policy_starts = state.get("policy_starts", {})
        self.exposure.update(state.get("exposure", {}))
        self._resume_state = state
        progress = state["progress"]
        self._environment_steps, self._agent_steps, self._physics_steps = (
            progress["environment_steps"], progress["agent_steps"], progress["physics_steps"])
        self._updates, self._optimizer_steps = progress["updates"], progress["optimizer_steps"]
        self.reports.completed = progress["completed_episodes"]
        self.reports.next_episode = progress["next_episode"]
        for hook in self.hooks:
            if hasattr(hook, "load_state_dict"):
                if type(hook).__name__ not in state["hooks"]:
                    raise ValueError(f"Resume checkpoint missing state for {type(hook).__name__}")
                hook._environment_steps, hook._policy_version = self.checkpoint_progress()["environment_steps"], self._updates
                hook.load_state_dict(state["hooks"][type(hook).__name__])

    @property
    def collected_steps(self):
        return self.checkpoint_progress()["environment_steps"]

    def _should_stop(self):
        return self._distributed_stop or bool(getattr(self.agent, "should_stop", False)) or any(
            getattr(hook, "should_stop", False) for hook in self.hooks)

    def budget_reached(self):
        if self.continual is not None:
            return self.continual.complete or getattr(self.continual, "budget_exhausted", False)
        if self.total_steps is not None:
            return self.checkpoint_progress()["environment_steps"] >= self.total_steps
        return self.n_episodes is not None and self.checkpoint_progress()["completed_episodes"] >= self.n_episodes

    def collection_budget_reached(self):
        return (self.continual.stage_reached() if self.continual is not None
                else self.budget_reached())

    def _diagnostic_stop_reached(self):
        # This limit is execution-only: it never shortens collection rollouts,
        # the LR horizon or the immutable budget stored for recovery.
        return self.stop_after_steps is not None and self.collected_steps >= self.stop_after_steps

    def _set_progress(self):
        setter = getattr(self.agent, "set_training_progress", None)
        if setter:
            progress = self.checkpoint_progress()
            completed, total = ((progress["environment_steps"], self.total_steps) if self.total_steps is not None
                                else (progress["completed_episodes"], self.n_episodes))
            setter(completed / max(total, 1))

    def _process_factories(self):
        from training.process_collection import RaceEnvFactory
        seed = (self._resume_state["recovery_seed"] if self._resume_state is not None
                else self.scenario["experiment"].get("seed"))
        if self.scenario.get("protocol") == "ppo-unified-v1":
            seed = self.scenario["experiment"]["seed"]
        # A missing seed still gets a reproducible worker schedule for this run.
        seed = 0 if seed is None else seed
        options = {name: getattr(self.agent, name, default) for name, default in (
            ("reward_mode", "individual"), ("team_reward_reduction", "mean"),
            ("team_return_mode", None), ("critic_mode", None))}
        return [RaceEnvFactory(
            self.scenario, self.scenario_dir, self.algorithm, self.run_id, worker + self.worker_offset,
            self.parallel_envs * (self.distributed.world_size if self.distributed else 1),
            self.reports.next_episode, (seed + (worker + self.worker_offset) * self.envs_per_worker) % 2**32,
            options, bool(self.reports.transition_hooks), self.focal_id,
            dict(measure_stages=self.measure_stages, measure_mpc=self.measure_mpc,
                 measure_hybrid=self.measure_hybrid, measure_cuda_sync=self.measure_cuda_sync),
            "cpu" if self.centralized_collection else str(self.collection_device), self.envs_per_worker,
            tuple(self._process_placement["cpu_affinity"]) if self._process_placement["cpu_affinity"] is not None else None,
            self.worker_states.get(worker), logging_policy=self.reports.logging)
            for worker in range(self.parallel_envs)]

    def _process_batch_steps(self, batch):
        """Validate worker/slot/time axes without indexing any TensorDict leaves."""
        expected_dims = 3 if self.envs_per_worker > 1 else 2
        if batch.ndim != expected_dims or batch.batch_size[0] != self.parallel_envs:
            raise RuntimeError(f"Unexpected process batch layout: {batch.batch_size}")
        if self.envs_per_worker > 1 and batch.batch_size[1] != self.envs_per_worker:
            raise RuntimeError(f"Unexpected grouped process batch layout: {batch.batch_size}")
        return batch.batch_size[-1]

    def _process_streams(self, batch):
        """Yield one chronological time stream per independent race slot."""
        steps = self._process_batch_steps(batch)
        # Unbind each leaf once instead of recursively indexing the TensorDict
        # for every slot. At the parent handoff, batch is already an owned clone;
        # its views survive collector reuse. Merging axes preserves slot order.
        streams = batch.reshape(self.total_envs, steps).unbind(0)
        for environment, stream in enumerate(streams):
            worker, local = divmod(environment, self.envs_per_worker)
            yield worker, local, stream

    def _receive_process_batch(self, batch):
        """Aggregate actual worker decisions, including fixed-only continuations."""
        # The next-state tag is stamped at the action's environment step. The
        # root tag can still describe the previous batch's last observation.
        expected = self._updates - self._initial_updates
        with self.measure_boundary("batch_policy_validation"):
            if not (batch["next", "policy_version"] == expected).all():
                raise RuntimeError(f"Collected a stale policy batch; expected version {expected}")
        if self.measure_collector_startup:
            self.collector_startup["last_collected_policy_version"] = expected
            self.collector_startup["workers_with_verified_policy_version"] = self.parallel_envs
        steps = self._process_batch_steps(batch)
        # Read numerical leaves once. All reporting arithmetic stays on the CPU;
        # the time axis remains independent for every worker/environment slot.
        # Attribute batched work here; sampled scopes below time only the
        # remaining per-slot validation and selected-counter preparation.
        with self.measure_boundary("batch_reporting_numerics"):
            environments = batch["environment_id"].reshape(self.total_envs, steps)
            valid_environments = (environments == (torch.arange(
                self.total_envs, device=environments.device) + self.environment_offset).unsqueeze(-1)).all(dim=1).tolist()
            episodes = batch["environment_episode"].reshape(self.total_envs, steps)
            starts = [[] for _ in range(self.total_envs)]
            for environment, index in (episodes[:, 1:] != episodes[:, :-1]).nonzero().tolist():
                starts[environment].append(index + 1)
            counters = torch.stack((
                batch["next", "decision_physics_steps"].reshape(self.total_envs, steps),
                batch["next", "agent_steps"].reshape(self.total_envs, steps)), dim=-1).cumsum(dim=1)
        ll_durations = batch.get(("next", "steps_to_next_obs"), None)
        ll_prefix = (ll_durations.reshape(self.total_envs, steps).cumsum(dim=1).tolist()
                     if getattr(self.agent, "hierarchical", None) else None)
        profiles = batch.get("worker_profile")
        legacy_events = batch.get(("next", "race_events"), None)
        durations = []
        samples = (profiling_sample_indices(self.total_envs, self.profiling_detail_samples)
                   if self.measure_stages else ())
        report_events = episode_events = 0
        for environment in range(self.total_envs):
            worker, local = divmod(environment, self.envs_per_worker)
            detail = self.measure_boundary if worker * self.envs_per_worker + local in samples else None
            if detail:
                self.record_workload("sampled_reporting_streams")
            if local == 0:
                with detail("sampled_worker_metadata") if detail else nullcontext():
                    location = (worker, 0, 0) if self.envs_per_worker > 1 else (worker, 0)
                    packet = profiles[location].data
                    self._receive_worker_profile(worker, packet)
                    if "collection_seconds" in packet:
                        durations.append(packet["collection_seconds"])
            with detail("sampled_stream_validation") if detail else nullcontext():
                if not valid_environments[environment]:
                    raise RuntimeError(f"Unexpected environment ID in worker {worker}, slot {local}")
            with detail("sampled_event_reconstruction") if detail else nullcontext():
                if "race_events" in packet:
                    events = dict(packet["race_events"].get(environment + self.environment_offset, ()))
                else:
                    location = (worker, local) if self.envs_per_worker > 1 else worker
                    events = {index: value for index, value in enumerate(legacy_events[location].tolist())
                              if value}
            # Only reporting and episode boundaries require Python work. Prefix
            # sums preserve the exact counters visible to each hook, including
            # fixed-only decisions and rows without any reporting events.
            with detail("sampled_prefix_counters") if detail else nullcontext():
                positions = sorted({0, steps - 1, *starts[environment], *events})
                selected_counters = counters[environment, positions].tolist()
                selected_episodes = episodes[environment, positions].tolist()
            previous_index, previous_physics, previous_samples = -1, 0, 0
            with detail("sampled_event_dispatch_nonservice", exclude_services=True) if detail else nullcontext():
                for index, local_episode, (physics, samples_count) in zip(positions, selected_episodes, selected_counters):
                    key = environment, local_episode
                    self._worker_policy_starts.setdefault(key, self._updates)
                    decisions = index - previous_index
                    ll_decisions = (ll_prefix[environment][index] - (ll_prefix[environment][previous_index] if previous_index >= 0 else 0)
                                    if ll_prefix is not None else decisions)
                    self._environment_steps += ll_decisions
                    self._physics_steps += physics - previous_physics
                    self._agent_steps += samples_count - previous_samples
                    self._pending_learning_steps += samples_count - previous_samples
                    previous_index, previous_physics, previous_samples = index, physics, samples_count
                    self.count_decisions(decisions)
                    for method, args in events.get(index, ()):
                        if self.measure_stages:
                            report_events += 1
                            episode_events += method in {"on_episode_start", "on_episode_end"}
                        if method == "on_episode_start":
                            self.reports.next_episode = max(self.reports.next_episode, args[0]["episode"] + 1)
                        if method == "on_episode_end":
                            episode, reward, info, metrics = args
                            self.reports.completed += 1
                            race = metrics.get("race_record")
                            start_policy = self._worker_policy_starts.pop(key)
                            if (race is not None and "exposure" in packet
                                    and (self.reports.logging is None or self.reports.logging.legacy)):
                                facts = race["agents"][self.focal_id]
                                if self.scenario.get("logging", {}).get("episode_update_metrics"):
                                    facts = dict(facts, decisions=race["environment_decisions"])
                                self.finished_races.append(facts)
                            if race is not None:
                                race.update(environment_decisions_total=self._environment_steps,
                                            reported_at_environment_steps=self._environment_steps,
                                            policy_version_start=start_policy,
                                            policy_version_end=self._updates,
                                            worker_id=worker + self.worker_offset)
                                metrics.update(self.counter_metrics())
                            self.reports.pending_episodes.append((episode, reward, info, metrics))
                        else:
                            hooks = self.reports.transition_hooks if method == "on_step" else self.hooks
                            for hook in hooks:
                                self.call_hook(hook, method, *args)
        if self.measure_stages:
            self.record_workload("reporting_streams", self.parallel_envs * self.envs_per_worker)
            self.record_workload("report_events", report_events)
            self.record_workload("episode_events", episode_events)
        if not durations:
            return
        self.worker_batch_metrics = {
            "perf/workers/batch_collection_min_seconds": min(durations),
            "perf/workers/batch_collection_max_seconds": max(durations),
            "perf/workers/batch_collection_mean_seconds": sum(durations) / len(durations),
            "perf/workers/batch_imbalance_ratio": max(durations) / max(sum(durations) / len(durations), 1e-9),
        }
        values = self.boundary_seconds[self._timing_phase]
        for name, value in (("worker_collection_sum", sum(durations)),
                            ("worker_collection_max", max(durations)),
                            ("worker_collection_min", min(durations)),
                            ("worker_wait", len(durations) * max(durations) - sum(durations))):
            values[name] = values.get(name, 0.) + value

    @staticmethod
    def _process_rollouts(pending, *, profile=None):
        """Join time within environment slots and split physical races before GAE."""
        rollouts = []
        samples = profiling_sample_indices(len(pending), profile.profiling_detail_samples) if profile else ()
        for index, chunks in enumerate(pending.values()):
            detail = profile.measure_boundary if index in samples else None
            if detail:
                profile.record_workload("sampled_reconstruction_streams")
            with detail("sampled_trajectory_concatenation") if detail else nullcontext():
                data = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            with detail("sampled_inactive_filtering") if detail else nullcontext():
                active = data["agents", "active"].any(dim=(-2, -1))
                if not active.all():
                    data = data[active]
            if not data.batch_size.numel():
                continue
            with detail("sampled_trajectory_splitting") if detail else nullcontext():
                episodes = data["environment_episode"].squeeze(-1)
                boundaries = (episodes[1:] != episodes[:-1]).nonzero().flatten().add(1).tolist()
                start = 0
                for end in [*boundaries, len(data)]:
                    rollouts.append(data[start:end])
                    start = end
        if profile:
            profile.record_workload("trajectory_count", len(rollouts))
            profile.record_workload("trajectory_rows", sum(len(rollout) for rollout in rollouts))
        return rollouts

    def train(self, n_episodes=0, *, total_steps=None, finalize=True):
        self._start_profile_run()
        self._synchronize_progress()
        if total_steps is not None and (type(total_steps) is not int or total_steps <= 0):
            raise ValueError("total_steps must be a positive integer")
        if total_steps is None and (type(n_episodes) is not int or n_episodes < 0):
            raise ValueError("n_episodes must be a nonnegative integer")
        if self.stop_after_steps is not None and total_steps is None:
            raise ValueError("experiment.stop_after_steps requires a total_steps budget")
        if self._resume_state is not None:
            from utils.torch_io import validate_checkpoint_compatibility
            validate_checkpoint_compatibility(self._resume_state["budget"], {
                "total_steps": total_steps, "n_episodes": n_episodes})
        for hook in self.hooks:
            bind = getattr(hook, "bind_trainer", None)
            if bind:
                bind(self)
        self.total_steps, self.n_episodes = total_steps, n_episodes
        with CollectorSession(self).open() as session:
            self._train_updates(session, finalize)

    def _train_updates(self, session, finalize):
        process = self.process_collection
        pending = {} if process else []
        collection_started = time.perf_counter()
        collection_service_seconds = sum(self.service_seconds.values())
        metrics = {}
        update_environment_steps, update_physics_steps, update_agent_steps = self._rate_counters()[:3]
        self._set_progress()

        def report_update(updated, update_started):
            nonlocal collection_started, update_environment_steps, update_physics_steps, update_agent_steps
            nonlocal collection_service_seconds
            if updated:
                if self.distributed:
                    names = ("train/rollout_steps", "train/rollout_agent_samples")
                    totals = self.distributed.sum([updated[name] for name in names]).tolist()
                    updated.update(zip(names, totals))
                if getattr(self.task, "training_counts", None) is not None:
                    from metrics.routing import summarize
                    local = self.routing_counts if process else self.task.training_counts
                    totals = Counter()
                    for packet in self.distributed.gather(local) if self.distributed else (local,):
                        totals.update(packet)
                    local.clear()
                    if self.reports.logging is None or self.reports.logging.legacy:
                        stats = (summarize(totals, self.task.bank.manifest, self.task.action_contract.layers)
                                 if getattr(self.task, "hierarchical", False) else summarize(totals))
                        updated.update({"train/routing/" + key: value for key, value in stats.items()})
                    else:
                        for hook in self.hooks:
                            self.call_hook(hook, "on_routing_counts", totals)
                if self.exposure:
                    if len(self.worker_states) != self.parallel_envs or sum(
                            v for (_, key), v in self.exposure.items() if key == "steps") != self.collected_steps:
                        raise RuntimeError("Incomplete unified worker recovery or exposure accounting")
                    from training.race_reporting import unified_metrics
                    policy = self.reports.logging
                    if policy is None or policy.legacy or policy.aggregate:
                        updated.update(unified_metrics(self.scenario["maps"]["train"], self.exposure, self.finished_races))
                    self.finished_races.clear()
                self._updates += 1
                self._optimizer_steps += int(updated["train/optimizer_steps"])
                decisions, physics, samples = self._rate_counters()[:3]
                performance = self.performance_metrics()
                updated.update({
                    **self.counter_metrics(),
                    **self.service_metrics(),
                    **performance,
                    "train/update_environment_steps": decisions - update_environment_steps,
                    "train/update_physics_steps": physics - update_physics_steps,
                    **({"hierarchical/last_collection_batch_ll_decisions": self._last_batch_ll_decisions,
                        "hierarchical/collection_batch_ll_decisions": json.dumps(self._batch_ll_since_update)}
                       if getattr(self.agent, "hierarchical", None) else {}),
                    "train/update_agent_samples": samples - update_agent_steps,
                    "perf/update_seconds": time.perf_counter() - update_started,
                    "perf/collection_seconds": max(0.0, update_started - collection_started - (
                        sum(self.service_seconds.values()) - collection_service_seconds)),
                })
                if (getattr(self.agent, "hierarchical", None) or {}).get("rollout_ll_steps"):
                    if (updated["train/rollout_steps"] != decisions - update_environment_steps
                            or updated["train/rollout_agent_samples"] != samples - update_agent_steps):
                        raise RuntimeError("HL batch counters disagree with the collected rollout")
                    updated["hierarchical/rollout_ll_steps"] = updated["train/rollout_steps"]
                    updated["hierarchical/rollout_hl_samples"] = updated["train/rollout_agent_samples"]
                if process:
                    frames = (int(self.distributed.sum(self._last_collection_batch_frames))
                              if self.distributed else self._last_collection_batch_frames)
                    requested = self.global_frames_per_batch
                    updated.update({
                        "train/update_sample_overshoot": max(0, updated["train/rollout_agent_samples"] - self.agent.n_steps),
                        "train/collection_batch_requested_frames": requested,
                        "train/collection_batch_frames": frames,
                        "train/collection_batch_rounding": max(0, frames - requested),
                    })
                update_environment_steps, update_physics_steps, update_agent_steps = decisions, physics, samples
                if self.distributed and (self.reports.logging is None or self.reports.logging.telemetry):
                    diagnostics = self.distributed.gather({
                        **{key: value for key, value in performance.items()
                           if not key.startswith("perf/ranks/")},
                        "perf/local_environment_steps": self._environment_steps,
                        "perf/local_agent_steps": self._agent_steps})
                    self.rank_metrics = {f"perf/ranks/{rank}/{name.removeprefix('perf/')}": value
                                         for rank, record in enumerate(diagnostics) for name, value in record.items()}
                    updated.update(self.rank_metrics)
                for hook in self.hooks:
                    self.call_hook(hook, "on_update", updated)
                self._batch_ll_since_update.clear()
                collection_started = time.perf_counter()
                collection_service_seconds = sum(self.service_seconds.values())
            return updated

        def checkpoint_boundary():
            self.checkpoint_ready = True
            self._cache_distributed_checkpoint()
            for hook in self.hooks:
                self.call_hook(hook, "on_checkpoint_boundary")
            if self.distributed:
                self.distributed.broadcast(True)  # Rank-zero checkpoint writes have finished.

        def optimize(data):
            self._set_progress()
            def sync_update():
                if self.measure_stages and torch.device(self.agent.device).type == "cuda":
                    self.measure_stage("cuda_synchronization", synchronize_device, self.agent.device)
                else:
                    synchronize_device(self.agent.device)
            sync_update()
            update_started = time.perf_counter()
            update = self.agent.update_rollouts if process else self.agent.update
            updated = (self.measure_stage("update", update, data, device=self.agent.device)
                       if self.measure_stages else update(data))
            # The trainer owns cadence, including final rollouts smaller than
            # the legacy PPO minimum used by direct update_rollouts callers.
            if not updated and getattr(self.agent, "_pending_batches", []):
                updated = (self.measure_stage("update", self.agent.flush_pending_update, device=self.agent.device)
                           if self.measure_stages else self.agent.flush_pending_update())
            sync_update()
            self._record_boundary("update", update_started)
            if updated and (process or self.collection_device != self.agent.device):
                # Synchronous workers are idle here. Publish the new actor before
                # any next() call; native version tags verify worker application.
                sync_started = time.perf_counter()
                # The TensorDict form works for both direct policy copies and
                # process collectors in TorchRL 0.14 (the direct module form
                # is not converted to weights by its fallback updater).
                collector.update_policy_weights_(TensorDict.from_module(self.agent.collection_policy).data)
                self._record_boundary("weight_sync", sync_started)
            return report_update(updated, update_started)

        def optimize_pending():
            prepare_started = time.perf_counter()
            with self.measure_boundary("trajectory_reconstruction"):
                rollouts = (self._process_rollouts(pending, profile=self if self.measure_stages else None)
                            if process else torch.cat(pending, dim=0))
            if self.measure_stages and not process:
                self.record_workload("trajectory_count")
                self.record_workload("trajectory_rows", len(rollouts))
            self._record_boundary("aggregation", prepare_started)
            metrics = optimize(rollouts)
            pending.clear()
            self._pending_learning_steps = 0
            return metrics

        session.instrument()
        require_source = getattr(self.agent, "_require_lora_source", None)
        if require_source:
            require_source()
        if not self.collection_budget_reached() and not self._diagnostic_stop_reached():
            # Serial interrupts at an exact decision boundary. Processes
            # consume whole synchronous batches and report their overshoot.
            # Neither path introduces artificial trajectory truncations.
            collector, startup_started = session.start()
            self._set_timing_phase("warmup" if self.profiling_warmup_updates else "steady")
            if self._timing_phase == "steady":
                self._steady_started, self._steady_baseline = time.perf_counter(), self._rate_counters()
            if self._resume_state is not None:
                from agents.common.checkpoints import restore_rng
                restore_rng(self._resume_state["rng"])
            elif self._collection_rng is not None:
                from agents.common.checkpoints import restore_rng
                restore_rng(self._collection_rng)
            self._collection_rng = None
            iterator = iter(collector)
            while True:
                try:
                    batch_ll_start = self._rate_counters()[0]
                    batch_started = time.perf_counter()
                    if self.measure_collector_startup and not self._collection_batches:
                        self.collector_startup["first_collection_begin_seconds"] = batch_started - startup_started
                        logging.getLogger("torchrl").info("First collection begins")
                    with CudaCollectionProfile((not process or self.centralized_collection)
                                               and self.measure_stages and self.measure_cuda_sync
                                               and self.collection_device.type == "cuda") as copy_profile:
                        data = (self.measure_stage("collector", next, iterator)
                                if self.measure_stages else next(iterator))
                    if copy_profile.enabled:
                        self.cuda_copy_seconds += copy_profile.device_to_cpu_seconds
                        self.cuda_copy_calls += copy_profile.device_to_cpu_calls
                        self.cuda_upload_seconds += copy_profile.cpu_to_device_seconds
                        self.cuda_upload_calls += copy_profile.cpu_to_device_calls
                    self._record_boundary("collection", batch_started)
                except StopIteration:
                    break
                self.checkpoint_ready = False
                self._collection_batches += 1
                self._last_collection_batch_frames = data.numel()
                updated = False
                metrics = {}
                aggregation_started = time.perf_counter()
                # Fixed-only continuation counts toward the physical budget,
                # but follows the learner endpoint and needs no GAE rows.
                if process:
                    with self.measure_boundary("batch_reporting"):
                        self._receive_process_batch(data)
                    # Own the retained tensors before the next collector
                    # batch; per-environment slices can then safely be views.
                    with self.measure_boundary("retained_batch_clone"):
                        owned = self.agent.select_rollout(data, retain_episode=True).clone()
                    if self.measure_stages:
                        self.record_payload("retained", owned)
                    with self.measure_boundary("stream_extraction"):
                        for worker, local, fragment in self._process_streams(owned):
                            environment = worker * self.envs_per_worker + local
                            pending.setdefault(environment, []).append(fragment)
                    if self.measure_stages:
                        self.record_workload("fragment_count", self.total_envs)
                else:
                    data = self.agent.select_rollout(data)
                    data = data[data["agents", "active"].any(dim=(-2, -1))]
                    if data.batch_size.numel():
                        pending.append(data)
                        if self.measure_stages:
                            self.record_payload("retained", data)
                            self.record_workload("fragment_count")
                self._record_boundary("aggregation", aggregation_started)
                self._synchronize_progress()
                if getattr(self.agent, "hierarchical", None):
                    self._last_batch_ll_decisions = self._rate_counters()[0] - batch_ll_start
                    self._batch_ll_since_update.append(self._last_batch_ll_decisions)
                target = (getattr(self.agent, "hierarchical", None) or {}).get("rollout_ll_steps")
                if target:
                    ready = sum(self._batch_ll_since_update) >= target
                else:
                    ready = (self._global_pending_steps if self.distributed else self._pending_learning_steps) >= self.agent.n_steps
                ready = ready or self.collection_budget_reached()
                if ready and (pending or self.distributed):
                    metrics = optimize_pending()
                    updated = bool(metrics)
                with self.measure_boundary("episode_dispatch_nonservice", exclude_services=True):
                    self._dispatch_episodes(metrics)
                if updated:
                    checkpoint_boundary()
                    if (self._timing_phase == "warmup"
                            and self._updates - self._initial_updates >= self.profiling_warmup_updates):
                        self._set_timing_phase("steady")
                        self._steady_started, self._steady_baseline = time.perf_counter(), self._rate_counters()
                self._synchronize_progress()
                if (self.collection_budget_reached() or self._should_stop()
                        or (updated and self._diagnostic_stop_reached())):
                    break
            remaining = self._global_pending_steps if self.distributed else pending
            if not self._should_stop() and remaining and optimize_pending():
                checkpoint_boundary()
        self._steady_finished = time.perf_counter()
        if finalize:
            for hook in self.hooks:
                self.call_hook(hook, "on_training_end")
        if self.distributed:
            self.distributed.broadcast(True)
