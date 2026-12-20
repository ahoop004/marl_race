"""Identity and admission checks for a single seed's immutable behavioral bank."""

import json
from pathlib import Path

from utils.artifacts import atomic_json, json_digest

NAMES = ("base", "acceleration", "braking", "sustained", "tight", "reversal")
SKILLS = "ABSTR"
BACKBONES = ("P0", "P1")


def short_checkpoint(run, *, with_digest=False):
    from agents.common.checkpoints import read_checkpoint

    budget = json.loads((run / "config_snapshot.json").read_text())["config"]["behavioral"]
    step = budget["backbone_steps"]
    path = run / f"step_{step}.pt"
    checkpoint = read_checkpoint(path, with_digest=with_digest)
    if checkpoint["metadata"]["progress"]["environment_steps"] != step:
        raise ValueError(f"Backbone milestone must be exactly {step} decisions")
    return path, checkpoint


def bank_budget(budget, skills):
    prior = sum(entry["consumed_steps"] for entry in skills)
    unused = sum(budget["specialist_steps"].values()) - (prior - budget["backbone_steps"])
    remaining = budget["total_steps"] - prior
    if remaining <= 0 or unused < 0:
        raise ValueError("Invalid cumulative behavioral budget")
    return {"prior_steps": prior, "transferred_h1_steps": unused, "h1_steps": remaining}


def training_allocation(scenario, source):
    """Resolve the charge preceding this learner and reject conflicting CLI overrides."""
    budget = scenario["behavioral"]
    exp = scenario["experiment"]
    hierarchy = scenario.get("hierarchical", {})
    bank = hierarchy["bank"] if hierarchy.get("behavioral_manifest") else {}
    maximum = bank.get("h1_steps", budget["total_steps"])
    prior = bank.get("prior_steps", 0)
    if section := scenario["environment"].get("section"):
        maximum = budget["specialist_steps"][section["skill"]]
        prior = budget["backbone_steps"]
        expected = Path(scenario["paths"]["seed_root"]) / exp["backbone"] / "train" / f"step_{prior}.pt"
        if source and Path(source).resolve() != expected.resolve():
            raise ValueError(f"Specialists require the backbone milestone {expected}")
    if exp.get("total_steps") != maximum or prior + maximum > budget["total_steps"]:
        raise ValueError("Training budget differs from the behavioral allocation")
    return prior, bank.get("transferred_h1_steps", 0)


def load_bank(path, seed):
    data = json.loads(Path(path).read_text())
    if (
        data["schema"] != "behavioral-bank.v1"
        or data["seed"] != seed
        or [(e["id"], e["name"]) for e in data["skills"]] != list(enumerate(NAMES))
        or data["digest"] != json_digest({k: v for k, v in data.items() if k != "digest"})
    ):
        raise ValueError(f"Invalid behavioral bank order, digest or seed in {path}")
    return data


def check_specialist(manifest, entry, checkpoint, base):
    m = checkpoint["metadata"]
    cfg = m["configuration"]["environment"].get("section") or {}
    prov = m["provenance"]
    lora = m["adaptation"]["lora"]
    skill = SKILLS[entry["id"] - 1]
    if (
        cfg.get("skill") != skill
        or prov["seed"] != manifest["seed"]
        or prov["behavior_contracts"]["section"]["manifest_sha256"] != manifest["inventory"]
        or (m["selection"] or {}).get("selection_strategy") != "handoff"
        or lora["rank"] != 4
        or lora["alpha"] != 4
        or lora["train_log_std"]
        or lora["target_layers"] != [0, 2]
        or lora["mode"] != "shared"
    ):
        raise ValueError(
            f"Expected validation-selected {skill}, matching seed, inventory and rank-4 frozen LoRA"
        )
    import torch

    if not torch.equal(base["log_std"], checkpoint["models"]["actor"]["log_std"]):
        raise ValueError(f"{skill}: changed frozen log_std")


def prepare(root, seed, inventory, *, backbone="P0", validate=False, smoke=False):
    import torch

    from agents.common.checkpoints import read_checkpoint, solo_evaluation_actor
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from hierarchical.bank import AdapterBank
    from training.algorithms import resolve_training_params
    from training.selection import verify_selected_checkpoint

    path = root / f"bank-{backbone}/manifest.json"
    cfg = load_and_expand_scenario(
        f"configs/scenarios/ppo_behavioral_{backbone.lower()}.yaml", overrides=[f"experiment.seed={seed}"]
    )
    manifest = {
        "schema": "behavioral-bank.v1",
        "seed": seed,
        "inventory": inventory.digest,
        "skills": [],
        "smoke": smoke,
    }
    task = create_race_task(cfg)
    try:
        obs = torch.tensor([task.reset(seed=i).observations["car_0"].tolist() for i in range(4)])
        params = resolve_training_params(cfg["agents"]["car_0"], cfg)
        params["device"] = "cpu"
        expected = []
        for i, name in enumerate(NAMES):
            stage = f"L{i}-{backbone}" if i else backbone
            run = root / stage / "train"
            if i:
                file = run / "best.pt"
                cp = read_checkpoint(file, with_digest=True)
            else:
                file, cp = short_checkpoint(run, with_digest=True)
            m = cp["metadata"]
            prov = m["provenance"]
            config = m["configuration"]
            if prov["seed"] != seed or config["experiment"]["seed"] != seed:
                raise ValueError(f"{name}: incorrect seed")
            if not i:
                manifest.update(commit=(prov.get("git") or {}).get("commit"), backbone=cp["_identity"]["sha256"])
                budget = config["behavioral"]
                steps = budget["backbone_steps"]
                manifest["backbone_seconds"] = cp["training"]["elapsed_seconds"]
            else:
                verify_selected_checkpoint(run, {**config, "_launch": {"run_id": prov["run_id"]}})
                summary = json.loads((run / "run_summary.json").read_text())
                steps = summary["environment_steps"]
                maximum = budget["specialist_steps"][SKILLS[i - 1]]
                if not 0 < steps <= maximum or (steps < maximum and not summary["early_stopping_reason"]):
                    raise ValueError(f"{name}: incomplete or excessive specialist training")
            manifest["skills"].append(
                {
                    "id": i,
                    "name": name,
                    "checkpoint": str(file.resolve()),
                    "sha256": cp["_identity"]["sha256"],
                    "selected_steps": m["progress"]["environment_steps"],
                    "consumed_steps": steps,
                }
            )
            actor = solo_evaluation_actor(cp, task.spec, params, "car_0").actor
            expected.append(actor.get_action(obs, deterministic=True)[0].detach())
        manifest.update(bank_budget(budget, manifest["skills"]))
        manifest["digest"] = json_digest(manifest)
        bank = AdapterBank(manifest, spec=task.spec)
        if bank.accounting()["trainable"]:
            raise ValueError("The behavioral bank must be frozen")
        for i, actions in enumerate(expected):
            torch.testing.assert_close(bank(obs, torch.full((len(obs),), i)), actions, rtol=0, atol=0)
        if validate:
            saved = load_bank(path, seed)
            if [e["sha256"] for e in saved["skills"]] != [e["sha256"] for e in manifest["skills"]]:
                raise ValueError("Bank membership changed")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(path, manifest, freeze=True)
        return manifest["digest"]
    finally:
        task.close()
