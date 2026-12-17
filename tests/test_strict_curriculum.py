"""Strict gates stop without promoting unmastered tasks."""
from collections import Counter
import json
from types import SimpleNamespace

import pytest

from core.scenario import load_and_expand_scenario
from training.continual import SCORES
from training.curriculum import CurriculumHook


@pytest.mark.parametrize("rehearsal", [0., .2])
def test_strict_mastery(rehearsal, tmp_path):
    cfg = load_and_expand_scenario("configs/scenarios/ppo_curriculum.yaml",
                                   overrides=["continual=strict", f"continual.rehearsal={rehearsal}"])
    assert cfg["continual"]["rehearsal"] == rehearsal
    assert cfg["adaptation"]["mode"] == "scratch"
    assert cfg["experiment"]["total_steps"] == 24576000
    trainer = SimpleNamespace(exposure=Counter(), collected_steps=0, _resume_state=None,
                              hooks=[], worker_states={}, _worker_policy_starts={},
                              _pending_learning_steps=0, _should_stop=lambda: False,
                              _diagnostic_stop_reached=lambda: False)
    def make():
        hook = CurriculumHook(cfg, None, None, cfg["training_defaults"], tmp_path)
        hook._trainer = trainer
        return hook
    hook = make()
    assert hook.strict and hook.cap == hook.total
    for i, rate in enumerate([0.] * 10 + [.8, .75, .8, .8], 1):
        trainer.collected_steps = i * 122880
        hook._probe = lambda names, *_: {names[0]: dict(clean_completion_rate=rate)}
        hook.on_update({"train/updates": 2*i})
        assert hook.stage_reached() == (i == 14)
        if i == 13:
            saved = hook.state_dict()
            hook = make()
            hook.load_state_dict(saved)
    assert hook.reason == "mastered"
    initial = {name: dict.fromkeys(SCORES, 0.) for name in hook.families}
    hook.evaluations = [dict(completed_stages=0, tasks=initial, global_steps=0)]
    hook._boundary = lambda: None

    def stage(trainer, active, total):
        expected = [hook.tasks[1]["bundle"]]
        if rehearsal:
            expected.append(hook.tasks[0]["bundle"])
        assert active["environment"]["map_bundles_train"] == expected
        trainer.collected_steps = total
        hook._probe = lambda names, *_: {names[0]: dict(clean_completion_rate=0.)}
        hook.on_update({"train/updates": 400})
    hook._train_stage = stage
    hook.run(trainer)
    assert hook.budget_exhausted and not hook.complete
    result = json.loads((tmp_path / "continual_results.json").read_text())
    assert result["completed_tasks"] == result["mastered_count"] == 1
    assert result["unfinished_task"] == hook.families[1]
    assert result["stop_reason"] == "global_budget_exhausted"
    assert result["mastery_fraction"] == 1/40
