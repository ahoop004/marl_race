import math
import pytest
import torch
from support.ppo import Capture


def check_collection_devices(
        algorithm, learner_device, collection_device, workers, envs_per_worker, collection_backend,
        tmp_path, monkeypatch):
    for value in (learner_device, collection_device):
        if value is not None and value.startswith("cuda"):
            device = torch.device(value)
            if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
                pytest.skip(f"Requested CUDA hardware unavailable: {value}")
    from core.configuration import PROJECT_ROOT
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from training.algorithms import create_learner, learner_params
    from training.on_policy import OnPolicyTrainer

    scenario_name = ("mappo_2v2_completion_scratch.yaml" if algorithm == "mappo" and envs_per_worker > 1
                     else f"{algorithm}_serial_profile.yaml")
    scenario = load_and_expand_scenario(
        PROJECT_ROOT / "configs" / "scenarios" / scenario_name, overrides=[
            f"experiment.parallel_envs={workers}", "environment.max_steps=12",
            f"experiment.envs_per_worker={envs_per_worker}",
            "algorithm.params.n_steps=16", f"++algorithm.params.frames_per_batch={7 if envs_per_worker > 1 else 8}",
            "algorithm.params.n_epochs=1", "algorithm.params.batch_size=8",
            f"execution.params.device={learner_device}",
        ])
    if envs_per_worker > 1:
        scenario["environment"]["max_steps"] = 3
    process = workers * envs_per_worker > 1 or collection_backend == "centralized"
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    task = create_race_task(scenario, scenario_dir=PROJECT_ROOT / "configs" / "scenarios")
    params = learner_params(scenario, task.spec, algorithm)
    policy = create_learner(algorithm, task.spec, params)
    initial = {key: value.clone() for key, value in policy.actor.state_dict().items()}
    capture = Capture(envs_per_worker > 1)
    training = OnPolicyTrainer(task, policy, hooks=[capture], parallel_envs=workers,
                               envs_per_worker=envs_per_worker,
                               scenario=scenario, collection_device=collection_device,
                               collection_backend=collection_backend,
                               measure_stages=(collection_backend == "centralized" or
                                               (workers, envs_per_worker) == (2, 2)))
    learner_placement = next(policy.actor.parameters()).device
    inference_devices = []
    inference_policy_refs = []
    inference_handles = []
    if collection_backend == "centralized":
        import weakref
        import training.collection as pipeline
        from utils.torch_io import resolve_device
        expected_inference = resolve_device([collection_device])
        if expected_inference.type == "cuda" and expected_inference.index is None:
            expected_inference = torch.device("cuda", torch.cuda.current_device())
        factory = pipeline.Collector
        def checked_collector(*args, **kwargs):
            collector = factory(*args, **kwargs)
            assert collector.env_device == collector.storing_device == torch.device("cpu")
            assert {p.device for p in collector.policy.parameters()} == {expected_inference}
            inference_policy_refs.append(weakref.ref(collector.policy))
            def check_inference(module, args):
                device = args[0]["agents", "observation"].device
                assert device == expected_inference
                inference_devices.append(device)
            inference_handles.append(collector.policy.register_forward_pre_hook(check_inference))
            return collector
        monkeypatch.setattr(pipeline, "Collector", checked_collector)
    update = policy.update_rollouts if process else policy.update
    seen_batches = []
    physical_batches = []
    collector_batches = []
    collector_storages = set()
    reference_pending = {}
    receive = training._receive_process_batch

    def check_process_batch(data):
        time_steps = math.ceil(policy.frames_per_batch / (workers * envs_per_worker))
        expected = ((workers, envs_per_worker, time_steps) if envs_per_worker > 1
                    else (workers, time_steps))
        assert tuple(data.batch_size) == expected
        physical_batches.append(data.numel())
        collector_batches.append(data)  # Keep compared storages alive to prevent allocator reuse.
        collector_storages.update(value.untyped_storage().data_ptr() for value in data.values(True, True)
                                  if isinstance(value, torch.Tensor))
        receive(data)
        # Capture full streams before pruning. Their identities and values must
        # reconstruct exactly the same races as the smaller retained payload.
        for worker in range(workers):
            for local in range(envs_per_worker):
                stream = data[worker, local] if envs_per_worker > 1 else data[worker]
                reference_pending.setdefault(worker * envs_per_worker + local, []).append(stream.clone())

    monkeypatch.setattr(training, "_receive_process_batch", check_process_batch)

    def check_then_update(data):
        fragments = data if isinstance(data, list) else [data]
        references = training._process_rollouts(reference_pending) if process else fragments
        reference_pending.clear()
        assert len(references) == len(fragments)
        for fragment, reference in zip(fragments, references):
            if process:
                assert fragment.ndim == 1
                assert reference["environment_id"].unique().numel() == 1
                assert fragment["environment_episode"].unique().numel() == 1
                assert reference["collector", "traj_ids"].unique().numel() == 1
                decisions = reference["decision_steps"].squeeze(-1)
                assert (decisions[1:] == decisions[:-1] + 1).all()
                assert not reference[:-1]["next", "done"].any()
                assert fragment["agents", "active"].any(dim=(-2, -1)).all()
                expected = policy.select_rollout(reference, retain_episode=True)
                assert set(fragment.keys(True, True)) == set(expected.keys(True, True))
                for key in expected.keys(True, True):
                    torch.testing.assert_close(fragment[key], expected[key], rtol=0, atol=0)
                assert "physical" not in fragment and "collector" not in fragment
                for key, value in fragment.items(True, True):
                    if isinstance(value, torch.Tensor):
                        assert value.untyped_storage().data_ptr() not in collector_storages, key
            assert all(value.device.type == "cpu" for value in fragment.values(True, True)
                       if isinstance(value, torch.Tensor))
            current = fragment.to(policy.device).clone()
            if algorithm == "ppo":
                raw_key, log_key = "raw_action", "raw_log_prob"
            else:
                raw_key, log_key = ("agents", "raw_action"), ("agents", "raw_log_prob")
            with torch.no_grad():
                log_prob = policy.probabilistic_actor.get_dist(current).log_prob(current[raw_key])
            torch.testing.assert_close(log_prob, current[log_key], atol=2e-5, rtol=2e-5)
            seen_batches.append(fragment)
        return update(data)

    monkeypatch.setattr(policy, "update_rollouts" if process else "update", check_then_update)
    gae_devices = []
    handle = policy.gae.register_forward_pre_hook(
        lambda module, args: gae_devices.append(args[0]["next", "observation"].device
                                               if algorithm == "ppo" else args[0]["state"].device))
    try:
        training.train(total_steps=23 if envs_per_worker > 1 else 24)
        assert torch.get_num_threads() == 1
        assert seen_batches and len(capture.updates) >= 2
        assert set(gae_devices) == {learner_placement}
        assert {p.device for p in policy.actor.parameters()} == {learner_placement}
        assert {p.device for p in policy.critic.parameters()} == {learner_placement}
        if collection_backend == "centralized":
            assert inference_devices and set(inference_devices) == {expected_inference}
            if expected_inference != learner_placement:
                import gc
                gc.collect()
                assert all(ref() is None for ref in inference_policy_refs)
        assert any(not torch.equal(initial[key], value) for key, value in policy.actor.state_dict().items())
        if process:
            assert training.collected_steps == sum(physical_batches) == 24
            assert training._agent_steps == sum(int(f["agents", "active"].sum()) for f in seen_batches)
            metrics = training.performance_metrics()
            assert metrics["perf/collection_backend"] == collection_backend
            roles = {}
            for role, device in (("learner", learner_placement), ("inference", training.collection_device)):
                if device.type == "cuda":
                    index = device.index if device.index is not None else torch.cuda.current_device()
                    roles.setdefault(index, []).append(role)
            for index, expected_roles in roles.items():
                prefix = f"perf/cuda_devices/{index}/"
                assert metrics[prefix + "roles"] == expected_roles
                assert metrics[prefix + "uuid"]
                # Worker-policy allocations live in other processes.
                if collection_backend == "centralized" or learner_placement.type == "cuda":
                    assert metrics[prefix + "parent_peak_allocated_bytes"] > 0
            if training.measure_stages:
                batch_size = workers * envs_per_worker if collection_backend == "centralized" else envs_per_worker
                for phase, profile in training.inference_profile.items():
                    if profile.get("calls"):
                        assert metrics[f"perf/inference/{phase}/mean_environment_batch"] == batch_size
                        assert metrics[f"perf/inference/{phase}/mean_agent_batch"] == batch_size * len(task.possible_agents)
                assert sum(p.get("environment_rows", 0) for p in training.inference_profile.values()) == 24
                assert sum(p.get("calls", 0) for p in training.inference_profile.values()) == 24 // batch_size
                workload = training.workload_counts.values()
                assert sum(c.get("fragment_count", 0) for c in workload) == len(physical_batches) * training.total_envs
                assert sum(c.get("reporting_streams", 0) for c in workload) == len(physical_batches) * training.total_envs
                assert sum(c.get("trajectory_count", 0) for c in workload) == len(seen_batches)
                assert sum(c.get("retained_storage_span_bytes", 0) for c in workload) > 0
                for name in ("batch_reporting", "retained_batch_clone", "stream_extraction", "trajectory_reconstruction"):
                    assert sum(c.get(name, 0) for c in training.boundary_calls.values()) > 0
            assert metrics["perf/collection_batches"] == len(physical_batches)
            assert metrics["perf/last_collection_batch_frames"] == physical_batches[-1]
            parent_cpus = metrics["perf/process/cpu_affinity"]
            worker_pids = set()
            for worker in range(workers):
                prefix = f"perf/workers/{worker}/"
                worker_pids.add(metrics[prefix + "pid"])
                if parent_cpus is not None:
                    assert metrics[prefix + "cpu_affinity"] == parent_cpus
                    assert metrics[prefix + "cpu_affinity_within_parent"]
                    assert metrics[prefix + "cpu_affinity_matches_parent"]
                    assert metrics[prefix + "cpu_sockets"] == metrics["perf/process/cpu_sockets"]
                    assert metrics[prefix + "numa_nodes"] == metrics["perf/process/numa_nodes"]
            assert len(worker_pids) == workers and metrics["perf/process/pid"] not in worker_pids
            import multiprocessing
            assert not worker_pids.intersection(child.pid for child in multiprocessing.active_children())
        if envs_per_worker > 1:
            assert training.counter_metrics()["train/budget_step_overshoot"] == 1
            assert len(capture.steps) == training._agent_steps
            assert capture.updates[-1]["train/collection_batch_frames"] == 8
            assert capture.updates[-1]["train/collection_batch_requested_frames"] == 7
            assert capture.updates[-1]["train/collection_batch_rounding"] == 1
            races = [metrics["race_record"] for _, _, _, metrics in capture.episodes]
            assert len(races) == training.reports.completed == 8
            assert len({race["episode_id"] for race in races}) == 8
            assert {race["environment_id"] for race in races} == set(range(workers * envs_per_worker))
            assert all(race["environment_seed"] == 42 + race["environment_id"] for race in races)
            assert all(race["worker_id"] == race["environment_id"] // envs_per_worker for race in races)
        if process or learner_device != str(training.collection_device):
            assert sum(values.get("weight_sync", 0.) for values in training.boundary_seconds.values()) > 0
        checkpoint = tmp_path / "devices.pt"
        policy.save_checkpoint(checkpoint, training_state=training.checkpoint_state())
        for device in {"cpu", learner_device}:
            restored = create_learner(algorithm, task.spec, {**params, "device": device})
            restored.resume_training(checkpoint)
            for key, value in policy.actor.state_dict().items():
                torch.testing.assert_close(restored.actor.state_dict()[key].cpu(), value.cpu(), rtol=0, atol=0)
            assert all(value.device == next(restored.actor.parameters()).device for state in restored.optimizer.state.values()
                       for key, value in state.items() if isinstance(value, torch.Tensor) and key != "step")
    finally:
        handle.remove()
        for inference_handle in inference_handles:
            inference_handle.remove()
        task.close()
        torch.set_num_threads(previous_threads)
