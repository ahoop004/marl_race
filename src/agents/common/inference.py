"""Evaluation-only actor exports and digest-pinned references to full checkpoints."""
import os
from pathlib import Path

import torch

from agents.common.checkpoints import (
    INFERENCE_FORMAT, SCHEMA_VERSION, _observation_transfer, _prepare_model_transfer,
    _read_snapshot, _validate_ppo_transfer_source, _validate_schema, read_checkpoint,
)
from utils.torch_io import atomic_save, validate_checkpoint_compatibility


def _reference(path, digest, directory):
    return {"path": os.path.relpath(Path(path).resolve(), directory), "sha256": digest}


def _dependency(directory, reference, dependencies=None):
    if (not isinstance(reference, dict) or not isinstance(reference.get("path"), str)
            or not reference["path"] or Path(reference["path"]).is_absolute()
            or not isinstance(reference.get("sha256"), str) or len(reference["sha256"]) != 64):
        raise ValueError("Invalid inference checkpoint reference")
    # Only full checkpoints may be dependencies. Never follow a chain of exports.
    path = (directory / reference["path"]).resolve()
    key = path, reference["sha256"]
    if dependencies is not None and key in dependencies:
        return dependencies[key]
    target = read_checkpoint(path, expected_sha256=reference["sha256"])
    if dependencies is not None:
        dependencies[key] = target
    return target


def _adapter_key(key, lora):
    return (key.startswith(("adapters.", "log_stds.", "encoder.neighbors."))
            or key == "log_std" and lora["train_log_std"] and not lora.get("per_agent_log_std"))


def _restore_adapter(metadata, delta, backbone):
    from agents.common.networks import build_actor

    adaptation = metadata["adaptation"]
    lora, source = adaptation["lora"], adaptation["source_checkpoint"]
    base = backbone["metadata"]
    if (not lora or not source or source["sha256"] != backbone["_identity"]["sha256"]
            or base["algorithm"] != "ppo" or base["adaptation"]["lora"] is not None):
        raise ValueError("Adapter requires its original PPO backbone")
    if any(not _adapter_key(key, lora) for key in delta):
        raise ValueError("Adapter export cannot override frozen backbone tensors")
    contracts = metadata["contracts"]
    validate_checkpoint_compatibility(base["contracts"], {k: contracts[k] for k in ("actions", "physics")})
    observation = _validate_ppo_transfer_source(backbone, base["network"])
    observations = contracts["observations"]
    expansions = [_observation_transfer(observation, obs, "frenet_neighbors") for obs in observations.values()]
    # Match transfer's input projection expansion without consuming initialization RNG.
    with torch.device("meta"):
        template = build_actor(max(obs["dim"] for obs in observations.values()), contracts["actions"]["dim"],
            metadata["network"], observation_contracts={aid: obs["contract"] for aid, obs in observations.items()})
    expected = template.to_empty(device="cpu").state_dict()
    if any(key not in delta for key in expected if _adapter_key(key, lora)):
        raise ValueError("Adapter export missing trained actor tensors")
    expected.update({k: v for k, v in delta.items() if k in expected})
    restored = _prepare_model_transfer(backbone["models"]["actor"], expected, base["network"],
        metadata["network"], observation, any(expansions), role="actor")
    return {**restored, **delta}


def export_inference(source, output, *, kind="actor", backbone=None):
    """Create a new evaluation artifact without changing the training checkpoint."""
    if kind not in {"reference", "actor", "adapter"} or backbone is not None and kind != "adapter":
        raise ValueError("Choose reference, actor or adapter. Only adapter accepts a backbone")
    checkpoint = read_checkpoint(source, with_digest=True)
    output = Path(output).absolute()
    directory = output.parent.resolve()
    payload = dict(format=INFERENCE_FORMAT, schema_version=SCHEMA_VERSION, kind=kind,
                   source=_reference(source, checkpoint["_identity"]["sha256"], directory))
    if kind != "reference":
        metadata = checkpoint["metadata"]
        if metadata["selection"]:
            metadata["selection"] = {k: v for k, v in metadata["selection"].items()
                                     if k not in {"episode_results", "per_map"}}
        actor = checkpoint["models"]["actor"]
        if kind == "adapter":
            adaptation = metadata["adaptation"]
            lora, origin = adaptation["lora"], adaptation["source_checkpoint"]
            if not lora or not origin or not origin.get("sha256") or not (backbone or origin.get("path")):
                raise ValueError("Adapter export requires a trained LoRA policy with a known backbone")
            payload["backbone"] = _reference(backbone or origin["path"], origin["sha256"], directory)
            delta = {k: v for k, v in actor.items() if _adapter_key(k, lora)}
            restored = _restore_adapter(metadata, delta, _dependency(directory, payload["backbone"]))
            validate_checkpoint_compatibility({"actor": restored}, {"actor": actor}, states=[("actor", restored, actor)])
            actor = delta
        payload.update(metadata=metadata, models={"actor": actor}, training=None)
    atomic_save(payload, output, exclusive=True)


def read_inference(path, *, expected_sha256=None, dependencies=None, with_digest=False):
    """Verify dependencies and reconstruct the actor before validating against the task."""
    checkpoint = _read_snapshot(path, expected_sha256, with_digest=with_digest)
    if checkpoint.get("format") != INFERENCE_FORMAT:
        _validate_schema(checkpoint)
        return checkpoint
    if type(checkpoint.get("schema_version")) is not int or checkpoint["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported inference export version")
    directory = Path(checkpoint["_identity"]["path"]).parent
    kind = checkpoint.get("kind")
    if kind == "reference":
        target = _dependency(directory, checkpoint.get("source"), dependencies)
        checkpoint.update(metadata=target["metadata"], models={"actor": target["models"]["actor"]}, training=None)
    elif kind not in {"actor", "adapter"}:
        raise ValueError("Unknown inference export kind")
    _validate_schema(checkpoint, evaluation=True)
    if kind == "adapter":
        base = _dependency(directory, checkpoint.get("backbone"), dependencies)
        checkpoint["models"]["actor"] = _restore_adapter(checkpoint["metadata"], checkpoint["models"]["actor"], base)
    return checkpoint
