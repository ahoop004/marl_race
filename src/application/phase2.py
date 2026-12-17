"""Phase 2 uses one immutable, content-identified P0 per experiment root."""
import json
from math import ceil
from pathlib import Path

import torch

from agents.common.checkpoints import _validate_models, read_checkpoint
from core.configuration import PROJECT_ROOT
from core.provenance import behavior_contracts
from core.scenario import load_and_expand_scenario
from core.task_builder import create_race_task
from training.algorithms import create_learner, learner_params
from utils.torch_io import validate_checkpoint_compatibility


def validate_p0(checkpoint, *, expected=None):
    meta = checkpoint["metadata"]
    config, provenance = meta["configuration"], meta["provenance"]
    directory = PROJECT_ROOT / "scenarios"
    if expected is None:
        expected = load_and_expand_scenario(directory / "ppo_p0.yaml")
    elif (config["pipeline"] != expected["pipeline"] or config["_launch"] != expected["_launch"]
          or provenance["seed"] != expected["experiment"]["seed"]):
        raise ValueError("Different V2 preset, seed or run")
    if (meta["adaptation"] != dict(method="scratch", lora=None, source_checkpoint=None)
            or config["experiment"]["name"] != expected["experiment"]["name"]
            or config.get("continual") or config.get("phase2")):
        raise ValueError("Phase 2 requires a scratch unified P0 checkpoint")
    keys = ("protocol", "algorithm", "network", "reward", "agents", "evaluation")
    actual = {key: config[key] for key in keys}
    reference = {key: expected[key] for key in keys}
    if expected.get("pipeline"):
        for values in (actual, reference):
            values["evaluation"] = {k: v for k, v in values["evaluation"].items() if k != "workers"}
    validate_checkpoint_compatibility(actual, reference)
    validate_checkpoint_compatibility(config["environment"], {
        k: v for k, v in expected["environment"].items() if k not in ("map_dir", "render")})
    validate_checkpoint_compatibility(config["training_defaults"], expected["algorithm"]["params"])
    validate_checkpoint_compatibility(provenance, dict(behavior_contracts=behavior_contracts(expected),
        map_split=dict(train=expected["maps"]["train"], eval=expected["maps"]["selection"])))
    task = create_race_task(expected, scenario_dir=directory)
    try:
        params = learner_params(expected, task.spec, "ppo")
        policy = create_learner("ppo", task.spec, dict(params, device="cpu"))
        _validate_models(policy, checkpoint, critic=True)
        if any(not torch.isfinite(t).all() for role in ("actor", "critic") for t in checkpoint["models"][role].values()):
            raise ValueError("Non-finite P0 weights")
        n = ceil(task.timestep / task.env.params["max_integration_step"])
        validate_checkpoint_compatibility(provenance["unified"], dict(protocol=expected["protocol"],
            integration="RK4", integration_steps_per_tick=n, integration_timestep_s=task.timestep/n,
            decision_interval_s=task.timestep*task.action_repeat, action_repeat=task.action_repeat,
            observation_dim=policy.obs_dim, action_dim=policy.action_dim))
    finally:
        task.close()


def pinned_source(root):
    path = Path(root) / "source" / "p0.pt"
    record = json.loads(path.with_suffix(".json").read_text())
    checkpoint = read_checkpoint(path)
    if path.is_symlink() or checkpoint["_identity"] != record["snapshot"]:
        raise ValueError("Pinned P0 path or SHA-256 changed")
    validate_p0(checkpoint)
    return checkpoint
