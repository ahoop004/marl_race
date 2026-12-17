"""Own the native environment, TorchRL collector and per-run instrumentation."""
from contextlib import ExitStack, contextmanager
from functools import partial
import logging
import time

import torch
from tensordict import NonTensorData
from torchrl.collectors import Collector
from torchrl.envs import ParallelEnv, TransformedEnv

from adapters.native_torchrl import NativeRaceTorchRLEnv
from training.runtime import preserve_random_state


class _CollectionBoundary:
    """The supported Collector interruptor protocol, evaluated after each step."""
    def __init__(self, trainer):
        self.trainer = trainer

    def collection_stopped(self):
        t = self.trainer
        return (t.collection_budget_reached() or t._should_stop()
                or t._pending_learning_steps >= t.agent.n_steps
                or t.env.last_step is None)  # Collector has just auto-reset a race.


class CollectorSession:
    def __init__(self, trainer):
        self.trainer = trainer
        self.stages = ExitStack()
        self.central_env = self.central_threads = self.collector = None

    @contextmanager
    def open(self):
        t = self.trainer
        t.env = NativeRaceTorchRLEnv(
            t.task, reward_mode=getattr(t.agent, "reward_mode", "individual"),
            team_reward_reduction=getattr(t.agent, "team_reward_reduction", "mean"))
        try:
            t.env.render_mode = "human" if t.render else None
            process = t.process_collection
            if not process:
                t.env.on_reset = t.reports.reset
                t.env.on_decision = t.reports.decision
                t.env.on_physics_step = t.reports.physics
            if t.measure_stages:
                t.initialization_seconds += time.perf_counter() - t._run_started
            yield self
        finally:
            try:
                self.stages.close()
            finally:
                self._shutdown()

    def instrument(self):
        t = self.trainer
        process = t.process_collection
        if t.measure_mpc and not process:
            t._instrument_mpc(self.stages)
        if t.measure_hybrid and not process:
            t._instrument_hybrid(self.stages)
        t._instrument_stages(self.stages)

    def _create(self):
        t = self.trainer
        process = t.process_collection
        options = dict(frames_per_batch=t.agent.frames_per_batch, total_frames=-1,
                       policy_device=t.collection_device, env_device="cpu", storing_device="cpu",
                       no_cuda_sync=not t.measure_cuda_sync, reset_at_each_iter=False,
                       set_truncated=False, auto_register_policy_transforms=False)
        if t.centralized_collection:
            from training.process_collection import reset_inference_profile, inference_profile
            self.central_threads = torch.get_num_threads()
            # Shared buffers avoid per-step tensor serialization.
            # Metadata probes reuse factories that seed their process;
            # preserve the parent's policy RNG while they run.
            with preserve_random_state():
                central_env = self.central_env = ParallelEnv(
                    t.parallel_envs, [partial(factory) for factory in t._process_factories()],
                    use_buffers=True, mp_start_method="spawn", serial_for_single=False,
                    num_threads=self.central_threads,
                    num_sub_threads=t.scenario["experiment"].get("torch_threads", 1))

            def receive_reports(batch):
                if t.measure_stages:
                    t._merge_profile(t.inference_profile[t._timing_phase], inference_profile())
                packets = central_env.end_collection()
                batch["worker_profile"] = torch.stack([
                    NonTensorData(packet, batch_size=batch.batch_size[1:])
                    for packet in packets], dim=0)

            def begin_batch():
                reset_inference_profile()
                central_env.begin_collection()

            return Collector(
                TransformedEnv(central_env), t.agent.collection_policy,
                backend="direct", **options, use_buffers=False, track_policy_version=True,
                pre_collect_hook=begin_batch, post_collect_hook=receive_reports)
        if process:
            from training.process_collection import (
                pre_collect_profile, post_collect_profile, instrument_policy_inference)
            if t.measure_stages:
                instrument_policy_inference(t.agent.collection_policy, self.stages,
                                            cuda_sync=t.measure_cuda_sync)
            startup_options = {}
            if t.measure_collector_startup:
                from training.process_collection import (
                    StartupProfileCollector, StartupProfileWeightSync, begin_worker_startup)
                scheme = StartupProfileWeightSync()
                startup_options = dict(collector_class=StartupProfileCollector,
                                       init_fn=begin_worker_startup,
                                       weight_sync_schemes={"policy": scheme})
            self.collector = Collector(
                t._process_factories(), t.agent.collection_policy,
                backend="process", num_collectors=t.parallel_envs, sync=True,
                **options, use_buffers=False, track_policy_version=True,
                pre_collect_hook=pre_collect_profile, post_collect_hook=post_collect_profile,
                backend_options={"cat_results": "stack", "num_sub_threads": t.scenario["experiment"].get("torch_threads", 1),
                                 **startup_options})
            if t.measure_collector_startup:
                ready = time.perf_counter()
                t.collector_startup.update({
                    "worker_spawning_seconds": scheme.startup["worker_spawning_seconds"],
                    "spawned_workers": scheme.startup["spawned_workers"],
                    "initial_weight_dispatch_seconds": scheme.startup["initial_weight_dispatch_seconds"],
                    "readiness_wait_seconds": ready - scheme.startup["weight_dispatch_finished"],
                    "initialized_workers": t.parallel_envs,
                    "environment_slots": t.total_envs,
                })
            return self.collector
        return Collector(
            t.env, t.agent.collection_policy, backend="direct",
            **options, use_buffers=True,
            # Buffered interruption pads unused rows with traj_ids=-1.
            postproc=lambda batch: batch[batch["collector", "traj_ids"] >= 0],
            interruptor=_CollectionBoundary(t))

    def start(self):
        t = self.trainer
        process = t.process_collection
        if t._resume_state is not None:
            t.env.set_seed(t._resume_state["recovery_seed"])
        startup_started = time.perf_counter()
        try:
            self.collector = (t.measure_stage("collector_initialize", self._create)
                              if t.measure_stages else self._create())
            collector = self.collector
        except Exception:
            if t.measure_collector_startup:
                logging.getLogger("torchrl").exception("Collector initialization failed after %.3fs",
                                                     time.perf_counter() - startup_started)
            raise
        if t.measure_collector_startup:
            t.collector_startup["collector_initialize_seconds"] = time.perf_counter() - startup_started
            t.collector_startup["collection_ready"] = True
            logging.getLogger("torchrl").info("Collector ready: %s workers, %s environment slots, %.3fs",
                                            t.parallel_envs, t.total_envs,
                                            t.collector_startup["collector_initialize_seconds"])
        if t.centralized_collection and t.measure_stages:
            from training.process_collection import instrument_policy_inference
            instrument_policy_inference(collector.policy, self.stages,
                                        cuda_sync=t.measure_cuda_sync)
        if not process and t.measure_stages and t.collection_device != t.agent.device:
            # Instrument the copy only after TorchRL creates it; wrapping
            # the source's forward would survive deepcopy with a bound
            # reference to the learner on the wrong device.
            original_forward = collector.policy.forward
            collector.policy.forward = lambda *args, **kwargs: t.measure_stage(
                "policy_inference", original_forward, *args, device=t.collection_device, **kwargs)
            self.stages.callback(setattr, collector.policy, "forward", original_forward)
        t._record_boundary("worker_startup" if process else "collector_startup", startup_started)
        return collector, startup_started

    def _shutdown(self):
        t = self.trainer
        started = time.perf_counter()
        with ExitStack() as cleanup:
            # ParallelEnv.close changes the parent thread count. Restore it last.
            if self.central_threads is not None:
                cleanup.callback(torch.set_num_threads, self.central_threads)
            def close_native():
                if not t.env.is_closed:
                    t.env.close()
            cleanup.callback(close_native)
            if self.central_env is not None:
                def close_parallel():
                    if not self.central_env.is_closed:
                        self.central_env.close()
                cleanup.callback(close_parallel)
            if self.collector is not None:
                try:
                    if t.centralized_collection and getattr(t.agent, "compilation_config", {}).get("actor"):
                        # The collector can own the only CPU copy of a CUDA actor.
                        from agents.common.compilation import compilation_metrics
                        t._final_compilation_metrics = compilation_metrics()
                finally:
                    self.collector.shutdown()
                if t.measure_collector_startup:
                    t.collector_startup.update(shutdown_returned=True, shutdown_seconds=time.perf_counter() - started)
        t._record_boundary("shutdown", started)
        t._run_finished = time.perf_counter()
        t._finish_process_phase()
        if t.measure_stages:
            t._sample_peak_rss()
