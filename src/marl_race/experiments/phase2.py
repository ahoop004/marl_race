"""Pin a unified P0 or assemble and parity-check the completed LoRA bank."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]

from agents.common.checkpoints import read_checkpoint
from application.phase2 import pinned_source, validate_p0
from core.map_selection import specialist_names, unified_maps
from hierarchical.bank import AdapterBank, ResidualBank
from training.selection import verify_selected_checkpoint


def pin(root, source):
    if not source.is_absolute():
        raise ValueError("Select an absolute P0 checkpoint path")
    target = root / "source"
    if target.exists():
        raise FileExistsError(target)
    if any(root.glob("*/launch_manifest.yaml")):
        raise ValueError("Existing experiment root has lost its pin. Restore the original snapshot.")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "p0.pt"
        shutil.copyfile(source, path)
        checkpoint = read_checkpoint(path)
        validate_p0(checkpoint)
        meta = checkpoint["metadata"]
        record = dict(original=str(source), snapshot=dict(path=str(target / path.name),
            sha256=checkpoint["_identity"]["sha256"]), seed=meta["provenance"].get("seed"),
            progress=meta["progress"], validation=meta["selection"], bytes=path.stat().st_size,
            unified=meta["provenance"]["unified"], git=meta["provenance"].get("git"))
        path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        for file in path.parent.iterdir():
            file.chmod(0o444)
        path.parent.rename(target)
    print(record["snapshot"])


def parity(bank):
    names = [entry["name"] for entry in bank["skills"]]
    if not names or names[0] != "base":
        raise ValueError("The first skill must be the P0 backbone")
    specialist_names(names[1:])
    actors, residual = AdapterBank(bank), ResidualBank(bank)
    obs = torch.randn(len(bank["skills"]), actors.obs_dim, generator=torch.Generator().manual_seed(42))
    one_hot = torch.eye(len(obs))
    actions = actors(obs, torch.arange(len(obs)))
    mixed = actors.compose_actions(obs, one_hot, constraint="convex")[0]
    torch.testing.assert_close(mixed, actions)
    weights = one_hot[:, 1:]
    torch.testing.assert_close(residual(obs, weights), actions)
    torch.testing.assert_close(residual(obs, weights[:, None].expand(-1, len(residual.layer_contract), -1)), actions)
    print("One-hot parity passed", residual.layer_contract)


def assemble(root):
    target = root / "bank-v1"
    if target.exists():
        raise FileExistsError(target)
    base = pinned_source(root)["_identity"]
    skills = [dict(id=0, name="base", checkpoint=base["path"], sha256=base["sha256"])]
    records = []
    first = yaml.safe_load((root / "L1/train/launch_config.yaml").read_text())
    specialists = specialist_names(first["dataset"]["specialists"])
    for i, family in enumerate(specialists, 1):
        code = f"L{i}"
        out = root / code / "train"
        config = yaml.safe_load((out / "launch_config.yaml").read_text())
        manifest = yaml.safe_load((out.parent / "launch_manifest.yaml").read_text())
        budget = 12288000 if (out / "extension.yaml").exists() else 6144000
        if (manifest["items"]["train"] != config or manifest["source"]["sha256"] != base["sha256"]
                or not (out / "completed.json").is_file() or not (out / "final.pt").is_file()
                or json.loads((out / "run_summary.json").read_text())["environment_steps"] != budget):
            raise ValueError(f"{code}: incomplete or inconsistent run")
        final = read_checkpoint(out / "final.pt")["metadata"]
        if (final["progress"]["environment_steps"] != budget
                or final["adaptation"]["source_checkpoint"]["sha256"] != base["sha256"]
                or final["configuration"]["phase2"] != config["phase2"]
                or final["provenance"]["run_id"] != config["_launch"]["run_id"]):
            raise ValueError(f"{code}: invalid final checkpoint")
        if config["dataset"] != first["dataset"] or config["maps"]["manifest_sha256"] != first["maps"]["manifest_sha256"]:
            raise ValueError(f"{code}: inconsistent specialist dataset")
        unified_maps(config)
        verify_selected_checkpoint(out, config)
        best = read_checkpoint(out / "best.pt")
        meta = best["metadata"]
        phase = config["phase2"]
        lora = meta["adaptation"]["lora"]
        if (phase != dict(id=code, family=family, source_sha256=base["sha256"])
                or meta["configuration"]["phase2"] != phase or meta["configuration"]["maps"] != config["maps"]
                or meta["provenance"]["map_split"] != dict(train=config["maps"]["train"], eval=config["maps"]["selection"])
                or (lora["rank"], lora["alpha"], lora["mode"], lora["train_log_std"]) != (4, 4., "shared", True)):
            raise ValueError(f"{code}: wrong specialist identity or LoRA contract")
        skills.append(dict(id=i, name=family, checkpoint=str(out / "best.pt"), sha256=best["_identity"]["sha256"]))
        records.append(dict(**phase, run_id=meta["selection"]["run_id"], progress=meta["progress"], lora=lora))
    bank = dict(skills=skills)
    parity(bank)
    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)
        (path / "bank.yaml").write_text(yaml.safe_dump(bank, sort_keys=False))
        (path / "manifest.json").write_text(json.dumps(dict(version=1, skills=skills, runs=records), indent=2)+"\n")
        path.rename(target)
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pin", "bank", "check"))
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/ppo-unified-v1-phase2")
    parser.add_argument("--source", type=Path, default=Path.home() / "marl_race/outputs/ppo-unified-v1/P0/train/best.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.root.expanduser().resolve()
    if args.action == "pin":
        pin(root, args.source)
    elif args.action == "bank":
        assemble(root)
    else:
        bank = yaml.safe_load((root / "bank-v1/bank.yaml").read_text())
        manifest = json.loads((root / "bank-v1/manifest.json").read_text())
        if bank["skills"] != manifest["skills"]:
            raise ValueError("Bank differs from its recorded manifest")
        parity(bank)
