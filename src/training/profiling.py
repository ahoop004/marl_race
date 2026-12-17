"""Phase timing and fixed-controller statistics for collectors and training."""
from contextlib import contextmanager
from functools import wraps
import math
import sys
import time

import torch

from training.runtime import tensor_payload
from utils.cpu_affinity import cpu_placement
from utils.torch_io import synchronize_device

try:
    import resource
except ImportError:  # Not available on Windows.
    resource = None


class CollectionProfile:
    """A worker can instrument its environment without a policy or optimizer."""
    _HYBRID_COUNTERS = ("seconds", "input_speed", "target_speed", "abs_steering",
                        "blocked", "emergency_brake", "mode_switch", "no_gap",
                        "missing_scan", "invalid_state", "stopped", "braking",
                        "cold_start", "map_changed", "lidar_hits", "path_samples", "gap_candidates")
    _MPC_COUNTERS = ("seconds", "solver_seconds", "objective_seconds", "optimization_starts",
                     "nfev", "nit", "solver_failures", "outside_trajectory_evaluations",
                     "alternative_start_decisions", "alternative_starts", "braking_fallback",
                     "braking_selected", "warm_available", "warm_used", "new_plan", "cold_start",
                     "new_shoot_signatures")

    def __init__(self, task, env=None, *, measure_services=False, measure_stages=False,
                 measure_mpc=False, measure_hybrid=False, profiling_warmup_updates=1,
                 measure_cuda_sync=False, profiling_detail_samples=0):
        self.task, self.env = task, env
        if type(measure_services) is not bool:
            raise ValueError("measure_services must be a boolean")
        self.measure_services = measure_services
        self.service_seconds = dict(logging=0.0, evaluation=0.0, checkpoint=0.0)
        if type(measure_stages) is not bool:
            raise ValueError("measure_stages must be a boolean")
        if type(profiling_warmup_updates) is not int or profiling_warmup_updates < 0:
            raise ValueError("profiling_warmup_updates must be a nonnegative integer")
        if type(measure_mpc) is not bool:
            raise ValueError("measure_mpc must be a boolean")
        self.measure_mpc = measure_mpc
        self.mpc_totals = {}
        self.mpc_environment_decisions = {}
        if type(measure_hybrid) is not bool:
            raise ValueError("measure_hybrid must be a boolean")
        self.measure_hybrid = measure_hybrid
        self.hybrid_totals = {}
        self.hybrid_environment_decisions = {}
        self.measure_stages = measure_stages
        if type(measure_cuda_sync) is not bool:
            raise ValueError("measure_cuda_sync must be a boolean")
        self.measure_cuda_sync = measure_cuda_sync
        if type(profiling_detail_samples) is not int or not 0 <= profiling_detail_samples <= 32:
            raise ValueError("profiling_detail_samples must be an integer in [0, 32]")
        # Opt-in host samples: streams per collector batch / reconstruction, and
        # minibatches per learner update. Zero keeps standard attribution coarse.
        self.profiling_detail_samples = profiling_detail_samples
        self.profiling_warmup_updates = profiling_warmup_updates
        self.stage_seconds = {phase: {} for phase in ("initialization", "warmup", "steady")}
        self.stage_calls = {phase: {} for phase in self.stage_seconds}
        self.scope_seconds = {phase: {} for phase in self.stage_seconds}
        self.process_cpu_seconds = {phase: 0.0 for phase in self.stage_seconds}
        self._process_phase_started = None
        self._peak_rss_bytes = None
        self._timing_phase = "initialization"
        self.initialization_seconds = 0.0
        self._run_started = self._run_finished = self._steady_started = None
        self._steady_finished = None
        self._rate_baseline = self._steady_baseline = None
        self._reset_batch_counters()
        self.trainable_ids = list(task.possible_agents)

    def _reset_batch_counters(self):
        self.boundary_seconds = {phase: {} for phase in self.stage_seconds}
        self.workload_counts = {phase: {} for phase in self.stage_seconds}
        self.boundary_calls = {phase: {} for phase in self.stage_seconds}
        self.worker_stage_seconds = {phase: {} for phase in self.stage_seconds}
        self.worker_stage_calls = {phase: {} for phase in self.stage_seconds}
        self.worker_scope_seconds = {phase: {} for phase in self.stage_seconds}
        self.worker_metrics = {}
        self.worker_batch_metrics = {}
        self.inference_profile = {phase: {} for phase in self.stage_seconds}
        self.cuda_copy_seconds = 0.
        self.cuda_copy_calls = 0
        self.cuda_upload_seconds = 0.
        self.cuda_upload_calls = 0

    def count_decisions(self, count=1):
        phase = self._timing_phase
        if self.measure_mpc:
            totals = self.mpc_environment_decisions
            totals[phase] = totals.get(phase, 0) + count
        if self.measure_hybrid:
            totals = self.hybrid_environment_decisions
            totals[phase] = totals.get(phase, 0) + count

    def drain_worker_batch(self, packet):
        for name in ("stage_seconds", "stage_calls", "scope_seconds", "mpc_totals", "hybrid_totals"):
            self._merge_profile(packet.setdefault(name.removesuffix("_totals"), {}), getattr(self, name))
            setattr(self, name, {} if name.endswith("_totals") else {phase: {} for phase in self.stage_seconds})

    def measure_service(self, category, callback, *args, **kwargs):
        if not self.measure_services or category is None:
            return callback(*args, **kwargs)
        previous = sum(self.service_seconds.values())
        started = time.perf_counter()
        try:
            return callback(*args, **kwargs)
        finally:
            nested = sum(self.service_seconds.values()) - previous
            self.service_seconds[category] += max(0.0, time.perf_counter() - started - nested)

    def _stage_total(self):
        return sum(sum(values.values()) for values in self.stage_seconds.values())

    def measure_stage(self, category, callback, *args, device=None, **kwargs):
        if not self.measure_stages:
            return callback(*args, **kwargs)
        with self.measure_region(category, device=device):
            return callback(*args, **kwargs)

    @contextmanager
    def measure_region(self, category, *, device=None):
        """Exclusive wall time; extra CUDA synchronization is separately opt-in."""
        if not self.measure_stages:
            yield
            return
        phase = self._timing_phase
        previous = self._stage_total() + sum(self.service_seconds.values())
        started = time.perf_counter()
        sync = (self.measure_cuda_sync and device is not None
                and torch.device(device).type == "cuda")
        try:
            if sync:
                self.measure_stage("cuda_synchronization", synchronize_device, device)
            yield
        finally:
            if sync:
                self.measure_stage("cuda_synchronization", synchronize_device, device)
            elapsed = time.perf_counter() - started
            nested = self._stage_total() + sum(self.service_seconds.values()) - previous
            values, calls = self.stage_seconds[phase], self.stage_calls[phase]
            values[category] = values.get(category, 0.0) + max(0.0, elapsed - nested)
            calls[category] = calls.get(category, 0) + 1
            # Inclusive envelopes are reported separately and never summed with stages.
            scope = {"environment_adapter": "environment_step", "physics_overhead": "physics_step"}.get(category)
            if scope:
                totals = self.scope_seconds[phase]
                totals[scope] = totals.get(scope, 0.0) + elapsed

    def _instrument_stages(self, resources):
        # Only measured runs install wrappers. Restore existing instance methods
        # when collection ends; no global patches or private Collector state.
        def instrument(owner, name, category, device=None):
            original = getattr(owner, name, None)
            if original is None:
                return
            own_value = vars(owner).get(name)
            had_value = name in vars(owner)
            @wraps(original)
            def timed(*args, **kwargs):
                return self._profile_learning(category, original, *args, device=device, **kwargs)
            setattr(owner, name, timed)
            def restore():
                if had_value:
                    setattr(owner, name, own_value)
                else:
                    delattr(owner, name)
            resources.callback(restore)

        worker_local = not hasattr(self, "agent")
        if not worker_local:
            self._instrument_learner(instrument, resources)
            if self.process_collection or not self.measure_stages:
                return
        # Worker policy-version transforms dispatch to the native methods;
        # the direct collector calls the public step/reset entrypoints.
        instrument(self.env, "_step" if worker_local else "step", "environment_adapter")
        instrument(self.env, "_reset" if worker_local else "reset", "environment_reset")
        instrument(self.env, "_output", "tensor_construction")
        instrument(self.task, "step", "race_bookkeeping_reward")
        instrument(self.task.env, "step", "race_bookkeeping_reward")
        if not worker_local and self.collection_device == self.agent.device:
            instrument(self.agent.collection_policy, "forward", "policy_inference", self.collection_device)
        for composer in self.task.obs_composers.values():
            instrument(composer, "wrap", "observation_state")
        for composer in self.task.reward_composers.values():
            instrument(composer, "compute", "race_bookkeeping_reward")
        instrument(self.task, "_make_snapshot", "observation_state")
        for controller in self.task.fixed_controllers.values():
            instrument(controller, "act", "fixed_controller")
        for name in ("_split_obs", "_update_centerline_observation_facts", "_attach_central_state", "get_global_state"):
            instrument(self.task.env, name, "observation_state")
        simulator = getattr(self.task.env, "sim", None)
        if simulator is not None:
            instrument(simulator, "step", "physics_overhead")
            instrument(simulator, "refresh_scans", "lidar")
            instrument(simulator.scan_simulator, "scan", "lidar")
            for vehicle in simulator.agents:
                instrument(vehicle, "update_pose", "physics_dynamics")
                instrument(vehicle, "compute_scan", "lidar")
                instrument(vehicle, "check_ttc", "physics_collisions")
                instrument(vehicle, "ray_cast_agents", "lidar")
            original = getattr(simulator, "profile_region", None)
            simulator.profile_region = self.measure_region
            resources.callback(setattr, simulator, "profile_region", original)
        original = getattr(self.task, "profile_region", None)
        self.task.profile_region = self.measure_region
        resources.callback(setattr, self.task, "profile_region", original)
        self.env.profile_call = self.measure_stage
        resources.callback(setattr, self.env, "profile_call", None)

    def _profile_learning(self, category, callback, *args, device=None, **kwargs):
        # Coarse learning timers stay enabled in benchmarks. Detailed CUDA
        # completion timings remain opt-in through measure_cuda_sync.
        if category not in {"rollout_device_transfer", "gae", "optimization"}:
            return self.measure_stage(category, callback, *args, device=device, **kwargs)
        started = time.perf_counter()
        try:
            return self.measure_stage(category, callback, *args, device=device, **kwargs)
        finally:
            self._record_boundary(category, started)

    def _instrument_mpc(self, resources):
        from agents.mpc.racing import RacingMPCAgent
        from wrappers.actions.composer import WheelReferenceAdapter

        self._mpc_ids = []
        for aid, adapter in self.task.fixed_controllers.items():
            controller = adapter.controller if isinstance(adapter, WheelReferenceAdapter) else adapter
            if not isinstance(controller, RacingMPCAgent):
                continue
            self._mpc_ids.append(aid)
            self.mpc_totals.setdefault("agent", {}).setdefault(aid, {})
            original = controller.profile_mpc
            controller.profile_mpc = self._record_mpc
            resources.callback(setattr, controller, "profile_mpc", original)

    def _record_mpc(self, record):
        # Read the same live physical lifecycle used by RaceTask.step. Retired
        # wrecks can still be nearby traffic; they are not active vehicles.
        active = self.task.env.agents
        context = dict(phase=self._timing_phase, agent=record["agent_id"],
                       active_vehicles=len(active),
                       active_learners=sum(aid in active for aid in self.trainable_ids),
                       active_mpc=sum(aid in active for aid in self._mpc_ids),
                       traffic=record["traffic_count"], starts=record["optimization_starts"],
                       warm_used=record["warm_used"], cold_start=record["cold_start"],
                       new_shoot_signatures=int(record["new_shoot_signatures"] > 0))
        groups = [("all", "all"), *context.items(),
                  ("agent_phase", f"{context['agent']}/{context['phase']}")]
        for dimension, key in groups:
            bucket = self.mpc_totals.setdefault(dimension, {}).setdefault(str(key), {})
            bucket["calls"] = bucket.get("calls", 0)+1
            for name in self._MPC_COUNTERS:
                bucket[name] = bucket.get(name, 0)+record[name]
            for name in ("stages", "solver_statuses"):
                totals = bucket.setdefault(name, {})
                for stage, value in record[name].items():
                    totals[stage] = totals.get(stage, 0)+value

    @classmethod
    def _mpc_statistics(cls, bucket):
        result = {name: bucket.get(name, 0) for name in cls._MPC_COUNTERS}
        result["solver_statuses"] = dict(bucket.get("solver_statuses", {}))
        calls, seconds = bucket.get("calls", 0), bucket.get("seconds", 0.0)
        starts, nfev = bucket.get("optimization_starts", 0), bucket.get("nfev", 0)
        result.update(calls=calls, seconds=seconds,
                      mean_ms_per_call=1000*seconds/calls if calls else 0.0,
                      mean_nfev_per_optimization=nfev/starts if starts else 0.0,
                      mean_nit_per_optimization=bucket.get("nit", 0)/starts if starts else 0.0,
                      solver_failure_rate=bucket.get("solver_failures", 0)/starts if starts else 0.0,
                      mean_solver_ms=1000*bucket.get("solver_seconds", 0)/starts if starts else 0.0,
                      mean_objective_ms=1000*bucket.get("objective_seconds", 0)/nfev if nfev else 0.0)
        for name in ("braking_fallback", "braking_selected", "alternative_start_decisions", "warm_used"):
            result[f"{name}_rate"] = bucket.get(name, 0)/calls if calls else 0.0
        result["stages"] = {name: dict(seconds=value,
            mean_ms_per_call=1000*value/calls if calls else 0.0,
            percent_mpc=100*value/seconds if seconds else 0.0)
            for name, value in bucket.get("stages", {}).items()}
        return result

    def mpc_summary(self):
        if not self.measure_mpc:
            return {}
        groups = {dimension: {key: self._mpc_statistics(bucket) for key, bucket in values.items()}
                  for dimension, values in self.mpc_totals.items()}
        overall = groups.pop("all", {}).get("all", self._mpc_statistics({}))
        for dimension, keys in (("phase", self.stage_seconds), ("active_vehicles", range(1, 5))):
            values = groups.setdefault(dimension, {})
            for key in keys:
                values.setdefault(str(key), self._mpc_statistics({}))
        decisions = sum(self.mpc_environment_decisions.values())
        now = self._run_finished or time.perf_counter()
        elapsed = max(now-self._run_started, 0.0) if self._run_started is not None else 0.0
        overall.update(environment_decisions=decisions,
                       ms_per_environment_decision=1000*overall["seconds"]/decisions if decisions else 0.0,
                       end_to_end_seconds=elapsed,
                       percent_end_to_end=100*overall["seconds"]/elapsed if elapsed else 0.0)
        for phase, values in groups["phase"].items():
            count = self.mpc_environment_decisions.get(phase, 0)
            values["environment_decisions"] = count
            values["ms_per_environment_decision"] = 1000*values["seconds"]/count if count else 0.0
        return dict(overall=overall, **groups, definitions={
            "scope": "Training collection only; totals reset at each train() call and accumulate across episodes.",
            "seconds": "Wall time inside RacingMPCAgent.act, excluding adapter and post-call aggregation.",
            "stages": "Exclusive seconds; scipy_optimization excludes objective_evaluation. other includes bookkeeping.",
            "solver_seconds": "Inclusive minimize wall time; diagnostic only, do not add to exclusive stages.",
            "nfev_nit": "Summed SciPy OptimizeResult metadata; means divide by optimization_starts.",
            "environment_decisions": "All training joint decisions, including decisions with no active MPC opponents.",
            "percent_end_to_end": "MPC seconds / trainer wall time, including collection, updates, and hooks; excludes application setup.",
            "activity": "RaceEnv.agents; nearby traffic can include retired stationary vehicles.",
            "braking": "fallback means no feasible candidate; selected also counts feasible braking candidates.",
            "phase": "Collector initialization, then profiling_warmup_updates completed updates, then steady.",
            "cold_start": "First MPC decision of each episode; map/JIT work is included in its phase.",
            "new_shoot_signatures": "Calls adding Numba shooting signatures, including cache loads; not isolated JIT compile time.",
            "groups": "Each grouping is an independent partition; do not sum different dimensions."})

    def mpc_metrics(self):
        if not self.measure_mpc:
            return {}
        summary = self.mpc_summary()
        result = {}
        for prefix, values in [("all", summary["overall"]),
                               *[(f"agent/{key}", value) for key, value in summary.get("agent", {}).items()],
                               *[(f"phase/{key}", value) for key, value in summary["phase"].items()]]:
            for key, value in values.items():
                if isinstance(value, (int, float)):
                    result[f"perf/mpc/{prefix}/{key}"] = value
        return result

    def _instrument_hybrid(self, resources):
        from agents.fixed.hybrid import HybridPPFTGAgent
        from wrappers.actions.composer import WheelReferenceAdapter

        self._hybrid_ids = []
        for aid, adapter in self.task.fixed_controllers.items():
            controller = adapter.controller if isinstance(adapter, WheelReferenceAdapter) else adapter
            if not isinstance(controller, HybridPPFTGAgent):
                continue
            self._hybrid_ids.append(aid)
            self.hybrid_totals.setdefault("agent", {}).setdefault(aid, {})
            original = controller.profile_hybrid
            controller.profile_hybrid = self._record_hybrid
            resources.callback(setattr, controller, "profile_hybrid", original)

    def _record_hybrid(self, record):
        active = self.task.env.agents
        context = dict(phase=self._timing_phase, agent=record["agent_id"],
                       active_vehicles=len(active),
                       active_learners=sum(aid in active for aid in self.trainable_ids),
                       active_hybrid=sum(aid in active for aid in self._hybrid_ids),
                       traffic=record["traffic_count"], mode=record["mode"],
                       blocked=record["blocked"], emergency_brake=record["emergency_brake"],
                       invalid_state=record["invalid_state"], cold_start=record["cold_start"],
                       map_changed=record["map_changed"])
        groups = [("all", "all"), *context.items(),
                  ("agent_phase", f"{context['agent']}/{context['phase']}")]
        for dimension, key in groups:
            bucket = self.hybrid_totals.setdefault(dimension, {}).setdefault(str(key), {})
            bucket["calls"] = bucket.get("calls", 0) + 1
            for name in self._HYBRID_COUNTERS:
                bucket[name] = bucket.get(name, 0) + record[name]
            bucket["seconds_squared"] = bucket.get("seconds_squared", 0.) + record["seconds"] ** 2
            bucket["max_seconds"] = max(bucket.get("max_seconds", 0.), record["seconds"])
            for name in ("stages", "stage_calls"):
                totals = bucket.setdefault(name, {})
                for stage, value in record[name].items():
                    totals[stage] = totals.get(stage, 0) + value

    @classmethod
    def _hybrid_statistics(cls, bucket):
        mean_counters = {"input_speed", "target_speed", "abs_steering", "lidar_hits", "path_samples", "gap_candidates"}
        result = {name: bucket.get(name, 0) for name in cls._HYBRID_COUNTERS if name not in mean_counters}
        calls, seconds = bucket.get("calls", 0), bucket.get("seconds", 0.)
        mean = seconds / calls if calls else 0.
        result.update(calls=calls, mean_ms_per_call=1000 * mean,
                      max_ms_per_call=1000 * bucket.get("max_seconds", 0.),
                      std_ms_per_call=1000 * math.sqrt(max(0., bucket.get("seconds_squared", 0.) / calls - mean ** 2)) if calls else 0.)
        for name in cls._HYBRID_COUNTERS:
            if name == "seconds":
                continue
            key = f"mean_{name}" if name in mean_counters else f"{name}_rate"
            result[key] = bucket.get(name, 0) / calls if calls else 0.
        result["stages"] = {}
        for name in ("map_preparation", "pure_pursuit", "speed_planning", "lidar_preprocessing",
                     "traffic_prediction", "path_checks", "gap_selection", "smoothing", "other"):
            value = bucket.get("stages", {}).get(name, 0.)
            invocations = bucket.get("stage_calls", {}).get(name, 0)
            result["stages"][name] = dict(seconds=value, calls=invocations,
                mean_ms_per_call=1000 * value / calls if calls else 0.,
                mean_ms_per_invocation=1000 * value / invocations if invocations else 0.,
                percent_hybrid=100 * value / seconds if seconds else 0.)
        return result

    def hybrid_summary(self):
        if not self.measure_hybrid:
            return {}
        groups = {dimension: {key: self._hybrid_statistics(bucket) for key, bucket in values.items()}
                  for dimension, values in self.hybrid_totals.items()}
        overall = groups.pop("all", {}).get("all", self._hybrid_statistics({}))
        for dimension, keys in (("phase", self.stage_seconds), ("active_vehicles", range(1, 5)),
                                ("mode", ("pp", "ftg", "invalid"))):
            values = groups.setdefault(dimension, {})
            for key in keys:
                values.setdefault(str(key), self._hybrid_statistics({}))
        decisions = sum(self.hybrid_environment_decisions.values())
        now = self._run_finished or time.perf_counter()
        elapsed = max(now - self._run_started, 0.) if self._run_started is not None else 0.
        overall.update(environment_decisions=decisions,
                       ms_per_environment_decision=1000 * overall["seconds"] / decisions if decisions else 0.,
                       end_to_end_seconds=elapsed,
                       percent_end_to_end=100 * overall["seconds"] / elapsed if elapsed else 0.)
        for phase, values in groups["phase"].items():
            count = self.hybrid_environment_decisions.get(phase, 0)
            values["environment_decisions"] = count
            values["ms_per_environment_decision"] = 1000 * values["seconds"] / count if count else 0.
        for values in groups["mode"].values():
            values["fraction"] = values["calls"] / overall["calls"] if overall["calls"] else 0.
        return dict(overall=overall, **groups, definitions={
            "scope": "Training collection only; totals reset at each train() call and accumulate across episodes.",
            "seconds": "Wall time inside HybridPPFTGAgent.act, excluding adapter conversion and post-call aggregation.",
            "stages": "Exclusive sequential seconds; other covers bookkeeping and early-return work. Pure Pursuit is computed in FTG calls too.",
            "stage_means": "mean_ms_per_call divides by all controller calls; mean_ms_per_invocation divides by that stage's calls.",
            "environment_decisions": "All training joint decisions, including decisions with no active hybrid opponents.",
            "percent_end_to_end": "Hybrid seconds / trainer wall time including updates and hooks, excluding application setup.",
            "mode": "Final decision mode; invalid labels invalid pose, velocity, yaw, steering, or grip. FTG includes hysteresis and missing-scan stops.",
            "braking": "Commanded target speed below measured forward speed by more than 0.001 m/s; stopped means target <= 0.000001 m/s.",
            "mode_switch": "PP/FTG transitions within valid decisions; episode/map resets are not switches.",
            "no_gap": "FTG search returned no gap; missing scans and emergency traffic braking have separate counters.",
            "phase": "Collector initialization, then profiling_warmup_updates completed updates, then steady.",
            "cold_start": "First decision after episode/map reset; map preparation and any JIT/cache work remain in the calling stage.",
            "traffic": "Forward nearby cars used by the short traffic envelope, including retired stationary wrecks; active counts use RaceEnv.agents.",
            "dispersion": "Population standard deviation and maximum per-call time; no per-decision samples retained.",
            "work": "Mean lidar_hits counts occupied scan returns; path_samples counts centerline preview points; gap_candidates counts tested steering arcs across gap tiers.",
            "commands": "Mean input/target speed in m/s and absolute physical steering in radians, before adapter conversion.",
            "groups": "Each grouping is an independent partition; do not sum different dimensions."})

    def hybrid_metrics(self):
        if not self.measure_hybrid:
            return {}
        summary = self.hybrid_summary()
        result = {}
        for prefix, values in [("all", summary["overall"]),
                               *[(f"agent/{key}", value) for key, value in summary.get("agent", {}).items()],
                               *[(f"phase/{key}", value) for key, value in summary["phase"].items()],
                               *[(f"mode/{key}", value) for key, value in summary["mode"].items()]]:
            for key, value in values.items():
                if isinstance(value, (int, float)):
                    result[f"perf/hybrid/{prefix}/{key}"] = value
            for stage, fields in values["stages"].items():
                for key, value in fields.items():
                    result[f"perf/hybrid/{prefix}/stages/{stage}/{key}"] = value
        return result

    def _finish_process_phase(self):
        if self._process_phase_started is not None:
            self.process_cpu_seconds[self._timing_phase] += time.process_time() - self._process_phase_started
            self._process_phase_started = None

    def _set_timing_phase(self, phase):
        self._finish_process_phase()
        self._timing_phase = phase
        self._process_phase_started = time.process_time()

    def _record_boundary(self, name, started):
        values = self.boundary_seconds[self._timing_phase]
        values[name] = values.get(name, 0.) + time.perf_counter() - started

    @contextmanager
    def measure_boundary(self, name, *, exclude_services=False):
        """Inclusive parent host wall time, nested in existing envelopes.

        No CUDA synchronization and no subtraction from historical stage timers.
        The optional nonservice variant excludes only existing service timers.
        """
        if not self.measure_stages:
            yield
            return
        services = sum(self.service_seconds.values()) if exclude_services else 0.
        started = time.perf_counter()
        try:
            yield
        finally:
            if exclude_services:
                started += sum(self.service_seconds.values()) - services
            self._record_boundary(name, started)
            calls = self.boundary_calls[self._timing_phase]
            calls[name] = calls.get(name, 0) + 1

    def record_workload(self, name, value=1):
        if self.measure_stages:
            counts = self.workload_counts[self._timing_phase]
            counts[name] = counts.get(name, 0) + value

    def record_payload(self, name, data, *, destination=None, trajectories=1):
        if not self.measure_stages:
            return
        # Count calls/leaves, not CUDA memcpy operations. Storage-span unions
        # avoid counting observation aliases twice without reading tensor data.
        # A grouped transfer is one call but still represents its original
        # physical trajectories; neither counter counts optimization samples.
        with self.measure_boundary("profiling_payload"):
            source = "cpu" if destination is not None else None
            if destination is not None and torch.device(destination).type != "cuda":
                return
            leaves, size = tensor_payload(data, source_device=source)
            self.record_workload(name + "_tensor_leaves", leaves)
            self.record_workload(name + "_storage_span_bytes", size)
            if destination is not None and leaves:
                self.record_workload("cpu_to_cuda_tensordict_calls")
                self.record_workload("transferred_trajectories", trajectories)

    @staticmethod
    def _merge_profile(target, source):
        for key, value in source.items():
            if isinstance(value, dict):
                CollectionProfile._merge_profile(target.setdefault(key, {}), value)
            elif key == "max_seconds":
                target[key] = max(target.get(key, 0.), value)
            else:
                target[key] = target.get(key, 0) + value

    def service_metrics(self):
        return ({f"perf/{name}_seconds": seconds for name, seconds in self.service_seconds.items()}
                if self.measure_services else {})


class TrainingProfile(CollectionProfile):
    """Extend collection timing with learner callbacks and run summaries."""

    def _instrument_learner(self, instrument, resources):
        instrument(self.agent.gae, "forward", "gae", self.agent.device)
        self.agent.profile_call = self._profile_learning
        resources.callback(setattr, self.agent, "profile_call", None)
        # New attribution uses inclusive host boundaries only. In particular it
        # never adds CUDA waits, even when legacy stage completion timing is on.
        for name, value in (("profile_region", self.measure_boundary),
                            ("profile_count", self.record_workload),
                            ("profile_payload", self.record_payload),
                            ("profiling_detail_samples", self.profiling_detail_samples)):
            original = getattr(self.agent, name, None)
            setattr(self.agent, name, value if self.measure_stages else None)
            resources.callback(setattr, self.agent, name, original)

    def _start_profile_run(self):
        self._run_started, self._run_finished = time.perf_counter(), None
        self._final_compilation_metrics = None
        self._process_placement = cpu_placement()
        self._process_placement.pop("cpu_topology")
        self._collection_batches = self._last_collection_batch_frames = 0
        self._steady_started = self._steady_finished = None
        self._reset_batch_counters()
        self._rate_baseline = self._rate_counters()
        self._initial_updates = self._updates
        self.process_cpu_seconds = dict.fromkeys(self.stage_seconds, 0.0)
        self._set_timing_phase("initialization")
        self.mpc_totals = {}
        self.mpc_environment_decisions = {}
        self.hybrid_totals = {}
        self.hybrid_environment_decisions = {}

    def _sample_peak_rss(self):
        if resource is not None:
            # ru_maxrss is bytes on macOS and KiB on other supported Unix hosts.
            self._peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if sys.platform == "darwin" else 1024)

    def performance_metrics(self):
        if self._run_started is None:
            return {}
        now = self._run_finished or time.perf_counter()
        elapsed = max(now - self._run_started, 1e-9)
        names = ("environment_steps", "physics_steps", "learner_samples", "optimizer_steps")
        result = {f"perf/{name}_per_second": (value - base) / elapsed
                  for name, value, base in zip(names, self._rate_counters(), self._rate_baseline)}
        result["perf/elapsed_seconds"] = elapsed
        if self._run_finished is not None:
            state = getattr(getattr(self.agent, "optimizer", None), "state", {})
            tensors = (value for parameter in state.values() for value in parameter.values()
                       if isinstance(value, torch.Tensor))
            result["perf/optimizer_state_tensor_bytes"] = sum(t.numel() * t.element_size() for t in tensors)
        from agents.common.compilation import compilation_metrics
        compilation = getattr(self.agent, "compilation_config", dict(actor=False, critic=False,
                                                                     backend="inductor", mode="default"))
        result.update({f"perf/compilation/{key}": value for key, value in compilation.items()})
        result["perf/compilation/cuda_graphs"] = False
        result["perf/compilation/gae_deactivate_vmap"] = compilation["critic"]
        if compilation["actor"] or compilation["critic"]:
            counters = self._final_compilation_metrics
            if counters is None:
                counters = compilation_metrics()
            result.update({"perf/compilation/" + key: value for key, value in counters.items()})
            result["perf/compilation/first_call_includes_execution"] = True
            result["perf/compilation/first_call_excludes_backward_and_later_recompiles"] = True
        result["perf/end_to_end_env_steps_per_second"] = result["perf/environment_steps_per_second"]
        result.update({"perf/collection_device": str(self.collection_device),
                       "perf/collection_backend": self.collection_backend,
                       "perf/learner_device": str(self.agent.device),
                       "perf/worker_count": self.parallel_envs,
                       "perf/envs_per_worker": self.envs_per_worker,
                       "perf/environment_slots": self.total_envs,
                       "perf/worker_wait_overlaps_collection": True,
                       "perf/worker_collection_includes_central_inference": self.centralized_collection,
                       "perf/learning_cuda_completion_timing": self.measure_stages and self.measure_cuda_sync,
                       "perf/action_transfer_in_collection": self.collection_device.type == "cuda"})
        if self.measure_stages and self.measure_cuda_sync and self.collection_device.type == "cuda":
            result["perf/cuda_collection/device_to_cpu_seconds"] = self.cuda_copy_seconds + sum(
                values.get("collection_device_to_cpu_seconds", 0.) for values in self.worker_metrics.values())
            result["perf/cuda_collection/device_to_cpu_calls"] = self.cuda_copy_calls + sum(
                values.get("collection_device_to_cpu_calls", 0) for values in self.worker_metrics.values())
            result["perf/cuda_collection/cpu_to_device_seconds"] = self.cuda_upload_seconds + sum(
                values.get("collection_cpu_to_device_seconds", 0.) for values in self.worker_metrics.values())
            result["perf/cuda_collection/cpu_to_device_calls"] = self.cuda_upload_calls + sum(
                values.get("collection_cpu_to_device_calls", 0) for values in self.worker_metrics.values())
        cuda_devices = {}
        for role, device in (("learner", self.agent.device), ("inference", self.collection_device)):
            device = torch.device(device)
            if device.type == "cuda":
                index = device.index if device.index is not None else torch.cuda.current_device()
                cuda_devices.setdefault(index, []).append(role)
        for index, roles in cuda_devices.items():
            device = torch.device("cuda", index)
            properties = torch.cuda.get_device_properties(device)
            prefix = f"perf/cuda_devices/{index}/"
            result.update({prefix + "roles": roles,
                           prefix + "name": properties.name,
                           prefix + "uuid": str(properties.uuid),
                           prefix + "parent_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                           prefix + "parent_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)})
        if cuda_devices:
            # Retain the original single-device fields for older report readers.
            index = next(iter(cuda_devices))
            cuda_device = torch.device("cuda", index)
            result["perf/cuda_device_name"] = torch.cuda.get_device_name(cuda_device)
            result["perf/cuda_device_index"] = index
            result["perf/cuda_parent_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(cuda_device)
            result["perf/cuda_parent_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(cuda_device)
        result.update({f"perf/boundaries/{phase}/{name}_seconds": seconds
            for phase, values in self.boundary_seconds.items() for name, seconds in values.items()})
        if self.reports.logging is None or self.reports.logging.telemetry:
            for worker, values in self.worker_metrics.items():
                result.update({f"perf/workers/{worker}/{name}": value for name, value in values.items()})
            result.update(self.worker_batch_metrics)
        result.update({"perf/startup/" + name: value for name, value in self.collector_startup.items()})
        if self.measure_collector_startup:
            for stage in ("policy_ready", "environment_construction", "initial_weight_receive"):
                workers = {worker: values[f"startup/{stage}_seconds"]
                           for worker, values in self.worker_metrics.items()
                           if f"startup/{stage}_seconds" in values}
                if workers:
                    slowest = max(workers, key=workers.get)
                    result[f"perf/startup/slowest_{stage}_worker"] = slowest
                    result[f"perf/startup/slowest_{stage}_seconds"] = workers[slowest]
        if self.measure_stages:
            result["perf/inference/cuda_completion_timing"] = self.measure_cuda_sync
            result["perf/inference/worker_seconds_overlap"] = not self.centralized_collection
            for phase, values in self.inference_profile.items():
                if not values.get("calls"):
                    continue
                prefix = f"perf/inference/{phase}/"
                result.update({prefix + name: value for name, value in values.items()})
                result.update({prefix + "mean_environment_batch": values["environment_rows"] / values["calls"],
                               prefix + "mean_agent_batch": values["agent_rows"] / values["calls"],
                               prefix + "mean_latency_ms": 1000 * values["seconds"] / values["calls"]})
        result.update({f"perf/worker_stages/{phase}/{name}_seconds": seconds
            for phase, values in self.worker_stage_seconds.items() for name, seconds in values.items()})
        result.update({f"perf/worker_stages/{phase}/{name}_calls": calls
            for phase, values in self.worker_stage_calls.items() for name, calls in values.items()})
        result.update({f"perf/worker_scopes/{phase}/{name}_seconds": seconds
            for phase, values in self.worker_scope_seconds.items() for name, seconds in values.items()})
        cpu = dict(self.process_cpu_seconds)
        if self._process_phase_started is not None:
            cpu[self._timing_phase] += time.process_time() - self._process_phase_started
        result.update({f"perf/process/{phase}_cpu_seconds": seconds for phase, seconds in cpu.items()})
        result["perf/process/cpu_seconds"] = sum(cpu.values())
        result["perf/process/cpu_percent"] = 100 * sum(cpu.values()) / elapsed
        if self._run_finished is None:
            self._sample_peak_rss()
        if self._peak_rss_bytes is not None:
            result["perf/process/peak_rss_bytes"] = self._peak_rss_bytes
        result.update({f"perf/process/{name}": value for name, value in self._process_placement.items()})
        result["perf/collection_batches"] = self._collection_batches
        if self.distributed:
            result.update({"perf/distributed/world_size": self.distributed.world_size,
                           "perf/distributed/rank": self.distributed.rank,
                           "perf/distributed/global_workers": self.parallel_envs * self.distributed.world_size,
                           "perf/distributed/global_environment_slots": self.total_envs * self.distributed.world_size})
        result["perf/last_collection_batch_frames"] = self._last_collection_batch_frames
        if self._steady_started is not None:
            duration = max((self._steady_finished or now) - self._steady_started, 1e-9)
            result["perf/steady_elapsed_seconds"] = duration
            result.update({f"perf/steady_{name}": value - base
                for name, value, base in zip(names, self._rate_counters(), self._steady_baseline)})
            result.update({f"perf/steady_{name}_per_second": (value - base) / duration
                for name, value, base in zip(names, self._rate_counters(), self._steady_baseline)})
        if self.measure_stages:
            result.update({"perf/profiling/detail_samples": self.profiling_detail_samples,
                           "perf/profiling/attribution_adds_cuda_sync": False,
                           "perf/profiling/event_dispatch_excludes_measured_services": self.measure_services})
            result.update({f"perf/boundaries/{phase}/{name}_calls": calls
                           for phase, values in self.boundary_calls.items() for name, calls in values.items()})
            result.update({f"perf/workload/{phase}/{name}": value
                           for phase, values in self.workload_counts.items() for name, value in values.items()})
            for phase, values in self.workload_counts.items():
                if values.get("trajectory_count"):
                    result[f"perf/workload/{phase}/mean_trajectory_length"] = (
                        values["trajectory_rows"] / values["trajectory_count"])
            result.update({f"perf/stages/{phase}/{name}_seconds": seconds
                for phase, values in self.stage_seconds.items() for name, seconds in values.items()})
            result.update({f"perf/stages/{phase}/{name}_calls": calls
                for phase, values in self.stage_calls.items() for name, calls in values.items()})
            result.update({f"perf/scopes/{phase}/{name}_seconds": seconds
                for phase, values in self.scope_seconds.items() for name, seconds in values.items()})
            result["perf/measure_cuda_sync"] = self.measure_cuda_sync
            result["perf/initialization_seconds"] = self.initialization_seconds + sum(self.stage_seconds["initialization"].values())
            result["perf/warmup_seconds"] = sum(self.stage_seconds["warmup"].values())
        result.update(self.mpc_metrics())
        result.update(self.hybrid_metrics())
        result.update(self.rank_metrics)
        return result
