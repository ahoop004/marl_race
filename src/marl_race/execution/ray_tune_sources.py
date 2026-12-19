"""PPO source records shared by sweep preflight and remote trial starts.

Print a manifest from a real, natively selected PPO checkpoint with:
  PYTHONPATH=src python3 scripts/ray_tune_sources.py CHECKPOINT --network mlp_base --pretraining-seed 42
Paths in manifests are relative to the manifest file; exported paths are absolute.
"""
from pathlib import Path

import yaml

from utils.artifacts import file_sha256

NETWORKS = {"mlp_small", "mlp", "mlp_base", "mlp_wide", "mlp_deep", "resmlp_base", "cnn1d_base", "rescnn1d_base"}
ADAPTATIONS = {"scratch", "full_finetune", "lora"}


def source_record(path, network, pretraining_seed):
    """Identify a PPO source. The native learner checks the model against its task."""
    from agents.common.checkpoints import read_checkpoint
    from application.checkpoints import resolve_checkpoint_path
    if not isinstance(network, str) or network not in NETWORKS:
        raise ValueError(f"Unknown network preset: {network}")
    if type(pretraining_seed) is not int or not 0 <= pretraining_seed < 2**32:
        raise ValueError("pretraining_seed must be an integer in the NumPy seed range")
    payload = read_checkpoint(resolve_checkpoint_path(path, operation="transfer"), with_digest=True)
    meta = payload["metadata"]
    if meta["algorithm"] != "ppo" or meta["adaptation"]["lora"] is not None:
        raise ValueError("Source must be a complete PPO checkpoint")
    return {"network": network, "pretraining_seed": pretraining_seed,
            "checkpoint": payload["_identity"]["path"], "sha256": payload["_identity"]["sha256"]}


def read_sources(path):
    manifest = Path(path)
    if not manifest.is_file():
        raise ValueError(f"Missing PPO source manifest: {manifest}; populate configs/sweeps/ppo_sources.template.yaml")
    value = yaml.safe_load(manifest.read_text())
    if (not isinstance(value, dict) or set(value) != {"schema_version", "sources"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1):
        raise ValueError("Source manifest requires schema_version: 1 and sources: [records]")
    if not isinstance(value["sources"], list):
        raise ValueError("Source manifest sources must be a list")
    records = {}
    fields = {"network", "pretraining_seed", "checkpoint"}
    for record in value["sources"]:
        if not isinstance(record, dict) or not fields <= record.keys():
            raise ValueError(f"Source record requires {sorted(fields)}; generate records with scripts/ray_tune_sources.py")
        key = (record["network"], record["pretraining_seed"])
        if (not isinstance(record["network"], str) or record["network"] not in NETWORKS or type(record["pretraining_seed"]) is not int
                or not 0 <= record["pretraining_seed"] < 2**32 or key in records):
            raise ValueError(f"Invalid or duplicate source key: {key}")
        if not isinstance(record["checkpoint"], str) or not record["checkpoint"].strip():
            raise ValueError(f"Source {key} needs an existing checkpoint path")
        resolved = (manifest.parent / Path(record["checkpoint"]).expanduser()).resolve()
        if resolved.is_dir() or not record.get("sha256"):
            record = source_record(resolved, *key)
        else:
            record = {**record, "checkpoint": str(resolved)}
        records[key] = record
    return records


def verify_source(record):
    path = Path(record["checkpoint"])
    if not path.is_file():
        raise ValueError(f"Missing PPO source: {path}")
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"PPO source SHA-256 changed: {path}")


def inspect_model(config, source=None, *, benchmark_source=None):
    """Build CPU inference models using the real task specs; no reset or collector.

    Native transfer validates the complete PPO actor AND critic, physics, actions,
    driving observations, and explicit neighbor extension before loading weights.
    """
    import torch
    from core.task_builder import create_race_task
    from training.algorithms import learner_params, create_learner
    from agents.common.networks import model_spec
    from core.provenance import learner_parameter_counts

    algorithm = config["algorithm"]["name"]
    task = create_race_task(config)
    try:
        params = learner_params(config, task.spec, algorithm)
        params.update(device="cpu", compile_networks=False)
        with torch.random.fork_rng(devices=[]):
            learner = create_learner(algorithm, task.spec, params, training=False)
            if source and config["adaptation"]["observation_extension"] != "frenet_neighbors":
                raise ValueError("MAPPO sweep transfer requires explicit frenet_neighbors extension")
            if origin := source or benchmark_source:
                learner.initialize_from_checkpoint(origin["checkpoint"], scope=config["adaptation"]["load_scope"],
                    observation_extension=config["adaptation"]["observation_extension"])
                if learner.source_checkpoint["sha256"] != origin["sha256"]:
                    raise ValueError("Loaded PPO source SHA-256 changed during validation")
            if getattr(task, "hierarchical", False):
                learner.frozen_bank_accounting = task.bank.accounting()
            counts = learner_parameter_counts(learner)
            return {**({"hierarchy": learner.hierarchy_contract, "frozen_bank": task.bank.accounting()}
                       if getattr(learner, "hierarchical", None) else {}),
                    "resolved_network": learner.network_config,
                    "encoder_type": model_spec(learner.network_config, "actor")["encoder"]["type"],
                    "actor_head": model_spec(learner.network_config, "actor")["architecture"],
                    "critic_head": model_spec(learner.network_config, "critic")["architecture"],
                    **({"critic_state_dim": task.spec.state_dim, "critic_state_version": task.spec.state_version}
                       if algorithm == "mappo" else {}),
                    "observation_dims": task.spec.observation_dims, "lidar_beams": config["environment"]["lidar_beams"],
                    "actor_sharing": config["network"]["actor"]["parameter_sharing"],
                    "lora": config["adaptation"]["lora"], "parameter_counts": counts}
    finally:
        task.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--network", required=True, choices=sorted(NETWORKS))
    parser.add_argument("--pretraining-seed", required=True, type=int)
    args = parser.parse_args()
    print(yaml.safe_dump({"schema_version": 1, "sources": [source_record(args.checkpoint, args.network, args.pretraining_seed)]}, sort_keys=False))
