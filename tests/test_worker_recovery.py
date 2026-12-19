"""Small protocol checks without training or evaluating a map."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from application.configuration import validate_experiment_scenario
from core.scenario import load_and_expand_scenario
from env.map_schedule import MapScheduler
from training.curriculum import CurriculumHook, sparse_metrics
from wrappers.rewards.composer import RewardComposer


@pytest.fixture(scope="module")
def configs():
    return [load_and_expand_scenario(f"configs/scenarios/ppo_{name}.yaml", overrides=overrides)
            for name, overrides in [
                ("recoverable_circle", []), ("multitask", []),
                ("curriculum", ["continual=sequential"]), ("curriculum", []),
                ("curriculum", ["continual.rehearsal=0.2"])]]


def test_protocol(configs):
    for i, s in enumerate(configs):
        validate_experiment_scenario(s)
        assert s["adaptation"]["mode"] == "scratch" and not s["adaptation"]["checkpoint"]
        assert s["training_defaults"] == configs[0]["training_defaults"]
        assert s["training_defaults"]["gamma"] == .999
        assert s["agents"]["car_0"]["reward"] == configs[0]["reward"]
        assert s["evaluation"]["episodes"] == (80 if i else 20)
        assert s["environment"]["terminate_on_collision"] and s["environment"]["track_limits"]["terminate"]
    assert all(s["continual"]["tasks"] == configs[2]["continual"]["tasks"] for s in configs[3:])
    maps = configs[1]["maps"]
    train = set(maps["train"])
    assert train == {r["bundle"] for r in configs[2]["continual"]["tasks"]}
    assert train.isdisjoint(maps["selection"] + maps["final_test"])
    assert [len(maps[k]) for k in ("train", "selection", "final_test")] == [40, 8, 12]


def test_reward(configs):
    reward = RewardComposer.from_config(configs[0]["reward"])
    for delta, terminal, flags in [
        (-.001, 0, {}), (.001, 2, dict(race_completed=True, lap_crossed=True)),
        (.001, -1, dict(terminal_reason="time_limit")),
        (.001, -2, dict(boundary_event=True, collision=True, race_completed=True, lap_crossed=True)),
        (.001, -2, dict(terminal_reason="time_limit", boundary_event=True))]:
        reward.reset()
        step = dict(info=dict(centerline=dict(progress_delta=delta), **flags),
                    done=bool(flags), truncated=flags.get("terminal_reason") == "time_limit", timestep=.05)
        assert reward.compute(step)[0] == pytest.approx(delta - .00025*.05 + terminal)
        assert reward.compute(step)[0] == pytest.approx(delta - .00025*.05)


def test_permutations_and_rehearsal(configs):
    cfg = configs[1]["environment"]
    def stream(seed, state=None):
        schedule = MapScheduler(cfg, rng=np.random.default_rng(seed))
        schedule.training_stream(seed, state=state)
        return schedule
    a = stream(42)
    draw = lambda s, n: [s.select_next_bundle("train") for _ in range(n)]
    first = draw(a, 40)
    assert set(first) == set(cfg["map_bundles_train"])
    assert first == draw(stream(42), 40) != draw(stream(43), 40)
    b = stream(42, a.training_state())
    assert draw(a, 80) == draw(b, 80)
    b = MapScheduler(dict(cfg, epoch_shuffle=False, map_bundles_train=["now", "a", "b"]),
                     rng=np.random.default_rng(0))
    b.training_stream(42, rehearsal=.2)
    counts = Counter(draw(b, 5000))
    assert 3800 < counts["now"] < 4200 and abs(counts["a"]-counts["b"]) < 100


def test_gate_recovery_and_reserve(configs, tmp_path):
    s = configs[4]
    def make():
        hook = CurriculumHook(s, None, None, s["training_defaults"], tmp_path)
        hook._trainer = SimpleNamespace(exposure=Counter())
        return hook
    hook = make()
    for check, rate in enumerate([.8, .75, .8, .8], 1):
        hook._trainer.collected_steps = check * 122880
        hook._probe = lambda names, *_: {names[0]: dict(clean_completion_rate=rate)}
        hook.on_update({"train/updates": check*2})
        assert hook.streak == [1, 0, 1, 2][check-1]
        saved = hook.state_dict()
        hook = make()
        hook.load_state_dict(saved)
    assert hook.reason == "mastered"
    hook.index = 38
    hook.stage_start = hook.total - 2*245760
    assert hook.cap == 245760


def test_sparse_scores():
    rows = [dict(global_steps=i*10, completed_stages=i,
                 tasks={n: dict(score=x) for n,x in zip("abc", xs) if x is not None})
            for i,xs in enumerate([[0,0,0], [1,.2,None], [None,1,.3], [.5,.75,1]])]
    data = sparse_metrics(rows, list("abc"), "score")
    assert data["matrix"][1][2] is None
    assert data["history"][-1]["bwt"] == -.375
    assert data["history"][-1]["zero_shot_improvement"] == .25


def test_ranking():
    from training.hooks import EvaluationCheckpointHook

    def score(rate, progress, lap):
        return EvaluationCheckpointHook.selection_score(
            dict(clean_completion_rate=rate, earned_normalized_progress=progress, successful_lap_time_s=lap),
            'clean_progress_time',
        )

    assert score(1.0, 1.0, 10) > score(1.0, 1.0, 11) > score(1.0, 1.0, None) > score(0.99, 1.0, 8)
    assert score(0.5, 0.8, 11) > score(0.5, 0.7, 2)
    assert score(0.5, 0.8, None) == score(0.5, 0.8 + 1e-12, float('nan'))


@pytest.mark.parametrize(
    'n,low,high',
    [(12288, 1024, 1024), (6144, 512, 512), (4096, 341, 342), (3072, 256, 256), (103, 8, 9), (5, 1, 1)],
)
def test_balanced(n, low, high):
    from agents.torchrl_updates import balanced_sizes

    sizes = balanced_sizes(n, 12)
    assert (min(sizes), max(sizes), sum(sizes), len(sizes)) == (low, high, n, min(n, 12))
