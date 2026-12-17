"""Profiling must preserve the committed simulation contract exactly."""
from pathlib import Path
from math import ceil

import numpy as np
from core.configuration import compose_vehicle
import pytest

from physics.profiling import COUNTERS, SerialPhysicsProfile

# Use the same workload builders as the serial benchmark, without a learner.
import importlib.util

spec = importlib.util.spec_from_file_location(
    "benchmark_physics", Path(__file__).resolve().parents[1] / "scripts/benchmark_physics.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize("name", [f"B{i}" for i in range(1, 7)])
def test_profiling_rollout_is_bit_identical_and_restores_instances(tmp_path, name, monkeypatch):
    monkeypatch.setenv("PYGLET_HEADLESS", "true")
    sim, task, reset, advance, _ = bench.build_case(name, bench.synthetic_map(tmp_path), bench.ROOT, 12)
    profile = SerialPhysicsProfile()
    try:
        with monkeypatch.context() as disabled:
            disabled.setattr("physics.profiling.perf_counter",
                             lambda: pytest.fail("disabled profiling read a clock"))
            plain = bench.run_rollout(sim, task, reset, advance, 12, capture=True)
        original_sim = vars(sim).copy()
        original_car = vars(sim.agents[0]).copy()
        measured = bench.run_rollout(sim, task, reset, advance, 12, profile, capture=True)
        assert measured["digest"] == plain["digest"]
        assert vars(sim).keys() == original_sim.keys()
        assert vars(sim.agents[0]).keys() == original_car.keys()
        assert sim.profile_region is None and sim.profile_counters is None
        assert "advance" not in vars(sim.agents[0]._physics)
        counts = measured["profile"]["counters"]
        substeps = ceil(sim.time_step / sim.params["max_integration_step"])
        assert counts["integration_substeps"] == measured["vehicle_steps"] * substeps
        stops = counts["physical_contact_resolutions"] + counts["predictive_stops"]
        # RK4 evaluates four RHS and three actuator samples per substep, plus
        # one final sample/solve per vehicle step and one per resolved stop.
        assert counts["load_solves"] == measured["vehicle_steps"] * (4 * substeps + 1) + stops
        assert counts["actuator_pair_samples"] == measured["vehicle_steps"] * (3 * substeps + 1) + stops
        assert counts["mf61_evaluations"] == 2 * (counts["load_iterations"] + 2 * counts["load_solves"])
        assert sum(measured["profile"]["exclusive_seconds"].values()) <= measured["wall_seconds"]
        if name in {"B4", "B5"}:
            assert counts["physical_contact_resolutions"] > 0
            assert counts["refinement_bisections"] > 0
        if name == "B5":
            assert counts["repeated_pair_queries"] > 0
        if task:
            assert measured["profile"]["calls"]["rewards"] > 0
            assert measured["profile"]["calls"]["finish_intersections"] > 0
            assert task.episode_done  # truncation/terminal masks included in digest
        with pytest.raises(RuntimeError, match="sentinel"):
            with profile.attach(sim, task=task):
                raise RuntimeError("sentinel")
        assert sim.profile_region is None and sim.profile_counters is None
    finally:
        if task:
            task.close()


def test_nested_region_accounting_is_exclusive(monkeypatch):
    clock = iter([0., 1., 3., 5.])
    monkeypatch.setattr("physics.profiling.perf_counter", lambda: next(clock))
    profile = SerialPhysicsProfile()
    with profile.region("outer"):
        with profile.region("inner"):
            pass
    assert profile.seconds == {"inner": 2., "outer": 3.}
    assert profile.inclusive_seconds == {"inner": 2., "outer": 5.}
    profile.clear()
    assert not profile.seconds and not profile.calls
    np.testing.assert_array_equal(profile.counters, np.zeros(len(COUNTERS)))


@pytest.mark.parametrize("finish_x", [2.05, 2.3])
def test_finish_root_counts_preserve_finish_collision_chronology(tmp_path, finish_x):
    from support.swept_collision import finish_env
    params = compose_vehicle("combined_slip")
    results = []
    for enabled in (False, True):
        env = finish_env(tmp_path, params, finish_x=finish_x)
        try:
            profile = SerialPhysicsProfile()
            if enabled:
                with profile.attach(env.sim, environment=env, detail=True):
                    output = env.step({"car_0": np.array([0., 100.])})
                assert profile.finish_counts[2] > 0
                if finish_x == 2.05:
                    assert profile.finish_counts[5] > 0
                    assert profile.calls["finish_polyroots"] == profile.finish_counts[5]
            else:
                output = env.step({"car_0": np.array([0., 100.])})
            results.append(bench.digest((output, env.sim.collision_times,
                                        env.sim.agents[0].physics_state)).hexdigest())
            assert output[2]["car_0"]
            assert output[4]["car_0"]["terminal_reason"] == ("race_complete" if finish_x == 2.05 else "collision")
        finally:
            env.close()
    assert results[0] == results[1]


def test_detach_copy_counts_respect_alias_memo_and_readonly_arrays():
    from tasks.race_task import _detach
    array = np.arange(8, dtype=np.float64)
    array.setflags(write=False)
    counts = np.zeros(4, dtype=np.int64)
    source = {"left": array, "right": array}
    copied = _detach(source, counters=counts)
    assert copied["left"] is copied["right"] and copied["left"] is not array
    assert not copied["left"].flags.writeable
    np.testing.assert_array_equal(counts, [1, array.nbytes, 1, 1])
