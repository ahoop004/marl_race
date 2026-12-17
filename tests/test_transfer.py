"""Small composition and transfer checks, without training or map evaluation."""
from copy import deepcopy

import pytest

from core.map_selection import validate_dataset
from core.scenario import load_and_expand_scenario
from training.transfer import transfer_metrics


def test_specialists():
    for family in ("straight", "sweeper", "hairpin", "chicane", "s_curve"):
        lora, full = [load_and_expand_scenario("configs/scenarios/ppo_multitask.yaml", overrides=[
            f"maps.family={family}", f"adaptation={mode}"])
            for mode in ("ppo_lora", "full_finetune")]
        for key in ("maps", "environment", "algorithm", "network", "checkpoint", "evaluation", "reward"):
            assert lora[key] == full[key]
        assert lora["maps"]["family"] == full["maps"]["family"] == family
        assert lora["adaptation"]["mode"] == "lora" and full["adaptation"]["mode"] == "full_finetune"
        assert lora["experiment"]["total_steps"] == full["experiment"]["total_steps"] > 0
        assert [len(lora["maps"][k]) for k in ("train", "selection", "final_test")] == [4, 1, 1]
        for key in ("train", "selection", "final_test"):
            bad = deepcopy(lora)
            bad["maps"][key][0] = bad["maps"]["train"][-1]
            with pytest.raises(ValueError):
                validate_dataset(bad)


def test_first_crossings():
    metrics = {}
    for step, rate in enumerate((.5, .9, .6, .9)):
        metrics = transfer_metrics(metrics, (rate, 1.), (.9, 1.), step*10, 10)
    assert metrics["steps_to_50"] == 0
    assert metrics["steps_to_75"] == metrics["steps_to_90"] == 10
    assert "steps_to_95" not in metrics
