"""Small composition and transfer checks, without training or map evaluation."""
from copy import deepcopy

import pytest

from core.map_selection import unified_maps
from core.scenario import load_and_expand_scenario
from training.transfer import transfer_metrics


def test_specialists():
    names = load_and_expand_scenario("scenarios/ppo_p1.yaml")["dataset"]["specialists"]
    for i, family in enumerate(names, 1):
        lora, full = [load_and_expand_scenario(f"scenarios/ppo_{prefix}{i}.yaml") for prefix in "lf"]
        for key in ("maps", "environment", "algorithm", "network", "checkpoint", "evaluation", "reward"):
            assert lora[key] == full[key]
        assert lora["phase2"]["family"] == full["phase2"]["family"] == family
        assert lora["adaptation"]["mode"] == "lora" and full["adaptation"]["mode"] == "full_finetune"
        assert lora["experiment"]["total_steps"] == full["experiment"]["total_steps"] == 6144000
        assert [len(lora["maps"][k]) for k in ("train", "selection", "final_test")] == [4, 1, 1]
        for key in ("train", "selection", "final_test"):
            bad = deepcopy(lora)
            bad["maps"][key][0] = bad["maps"]["train"][-1]
            with pytest.raises(ValueError):
                unified_maps(bad)


def test_generalized_transfer():
    for i in range(1, 5):
        scratch, transfer = [load_and_expand_scenario(f"scenarios/ppo_p{j}.yaml") for j in (i, i+4)]
        for key in ("maps", "continual", "environment", "evaluation", "training_defaults", "reward", "checkpoint"):
            assert scratch.get(key) == transfer.get(key)
        assert transfer["adaptation"]["mode"] == "full_finetune"


def test_first_crossings():
    metrics = {}
    for step, rate in enumerate((.5, .9, .6, .9)):
        metrics = transfer_metrics(metrics, (rate, 1.), (.9, 1.), step*10, 10)
    assert metrics["steps_to_50"] == 0
    assert metrics["steps_to_75"] == metrics["steps_to_90"] == 10
    assert "steps_to_95" not in metrics
