"""Identity and admission checks for a single seed's immutable behavioral bank."""

import json
from pathlib import Path

from utils.artifacts import atomic_json, file_sha256, json_digest

NAMES = ("base", "acceleration", "braking", "sustained", "tight", "reversal")
SKILLS = "ABSTR"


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


def prepare(root, seed, inventory, *, validate=False, smoke=False, extended=()):
    import torch

    from agents.common.checkpoints import read_checkpoint, solo_evaluation_actor
    from application.behavioral import verify_p0
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from hierarchical.bank import AdapterBank
    from training.algorithms import resolve_training_params
    from training.selection import verify_selected_checkpoint

    path = root / "bank/manifest.json"
    base = root / "P0.pt"
    cfg = load_and_expand_scenario(
        "configs/scenarios/ppo_behavioral_p0.yaml", overrides=[f"experiment.seed={seed}"]
    )
    verify_p0(base, cfg)

    if file_sha256(root / "P0/train/best.pt") != file_sha256(base):
        raise ValueError("Pinned P0 differs from validation winner")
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
            stage = f"L{i}" if i else "P0"
            run = root / (stage + "-extended" if stage in extended else stage) / "train"
            file = run / "best.pt" if i else base
            cp = read_checkpoint(file)
            m = cp["metadata"]
            prov = m["provenance"]
            config = m["configuration"]
            if stage in extended and not config["experiment"].get("extend_from"):
                raise ValueError(f"{stage} is not a continuation")
            if prov["seed"] != seed or config["experiment"]["seed"] != seed:
                raise ValueError(f"{name}: incorrect seed")
            if not i:
                if not smoke:
                    from core.configuration import PROJECT_ROOT
                    from core.provenance import source_revision

                    if prov["git"] != source_revision(PROJECT_ROOT, require_clean=True):
                        raise ValueError("P0 revision differs from checkout")
                manifest.update(commit=prov["git"]["commit"], backbone=cp["_identity"]["sha256"])
            if prov["git"]["commit"] != manifest["commit"] or (not smoke and prov["git"]["dirty"]):
                raise ValueError(f"{name}: incompatible source revision")
            verify_selected_checkpoint(run, {**config, "_launch": {"run_id": prov["run_id"]}})
            summary = json.loads((run / "run_summary.json").read_text())
            steps = summary["environment_steps"]
            if steps != config["experiment"]["total_steps"] or (
                not smoke and steps < (1228800 if i else 18432000)
            ):
                raise ValueError(f"{name}: incomplete training budget")
            manifest["skills"].append(
                {
                    "id": i,
                    "name": name,
                    "checkpoint": str(file.resolve()),
                    "sha256": cp["_identity"]["sha256"],
                    "selected_steps": m["progress"]["environment_steps"],
                    "consumed_steps": steps,
                    "configuration": prov["resolved_config_sha256"],
                }
            )
            actor = solo_evaluation_actor(cp, task.spec, params, "car_0").actor
            expected.append(actor.get_action(obs, deterministic=True)[0].detach())
        manifest["digest"] = json_digest(manifest)
        bank = AdapterBank(manifest, spec=task.spec)
        if bank.accounting()["trainable"]:
            raise ValueError("The behavioral bank must be frozen")
        for i, actions in enumerate(expected):
            torch.testing.assert_close(bank(obs, torch.full((len(obs),), i)), actions, rtol=0, atol=0)
        if validate:
            if manifest != load_bank(path, seed):
                raise ValueError("Bank membership changed")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(path, manifest, freeze=True)
        return manifest["digest"]
    finally:
        task.close()
