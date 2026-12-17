"""Scenario-level map bundle discovery and split selection."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import math
import hashlib
import json
from collections import Counter

import numpy as np

from utils.map_loader import load_map_yaml, relative_yaml_name, resolve_bundle_yaml


def coerce_bundle_list(value: Any) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise ValueError("environment.map_bundles cannot be empty")
        return [value]
    if isinstance(value, (list, tuple)):
        bundles = [str(item).strip() for item in value]
        bundles = [item for item in bundles if item]
        if not bundles:
            raise ValueError("environment.map_bundles cannot be empty")
        return bundles
    raise TypeError("environment.map_bundles must be a string or list of strings")


def discover_map_bundles(env_config: Dict[str, Any]) -> List[str]:
    map_root = env_config.get("map_dir") or env_config.get("map_root") or "maps"
    map_dir = Path(str(map_root)).expanduser()
    if not map_dir.is_absolute():
        map_dir = (Path.cwd() / map_dir).resolve()

    bundles: List[str] = []
    for entry in sorted(map_dir.iterdir()):
        if not entry.is_dir():
            continue
        yaml_files = sorted(entry.glob("*.yaml"))
        if not yaml_files:
            continue
        yaml_path = yaml_files[0]
        try:
            metadata = load_map_yaml(yaml_path.read_bytes())
        except Exception:
            continue
        if not isinstance(metadata, dict):
            continue
        image_field = metadata.get("image")
        if image_field:
            image_path = (yaml_path.parent / image_field).expanduser().resolve()
        else:
            image_path = None
            for ext in (".png", ".pgm", ".jpg", ".jpeg"):
                candidate = yaml_path.with_suffix(ext)
                if candidate.exists():
                    image_path = candidate
                    break
        if image_path is None or not image_path.exists():
            continue
        stem = yaml_path.stem
        centerline_path = yaml_path.with_name(f"{stem}_centerline.csv")
        walls_path = yaml_path.with_name(f"{stem}_walls.csv")
        if not centerline_path.exists() or not walls_path.exists():
            continue
        bundles.append(entry.name)

    return bundles


def apply_map_bundle(env_config: Dict[str, Any], bundle: str) -> Dict[str, Any]:
    map_root = env_config.get("map_dir") or env_config.get("map_root") or "maps"
    map_dir = Path(str(map_root)).expanduser()
    if not map_dir.is_absolute():
        map_dir = (Path.cwd() / map_dir).resolve()

    yaml_path = resolve_bundle_yaml(map_dir, bundle)
    env_config["map_dir"] = str(map_dir)
    env_config["map_yaml"] = relative_yaml_name(map_dir, yaml_path)
    env_config["map"] = env_config["map_yaml"]
    env_config["map_bundle"] = str(bundle)
    return env_config


def normalize_maps_key(env_config: Dict[str, Any]) -> Dict[str, Any]:
    """Translate `maps:` into the legacy map/map_bundles representation."""

    maps_raw = env_config.get("maps")
    if maps_raw is None:
        return env_config

    env_config = dict(env_config)
    env_config.pop("maps")

    if isinstance(maps_raw, str) and maps_raw.strip().lower() in {"auto", "all"}:
        env_config["map_bundles"] = True
        return env_config

    maps_list = [maps_raw] if isinstance(maps_raw, str) else list(maps_raw)

    if len(maps_list) == 1:
        bundle = str(maps_list[0]).strip()
        map_dir = Path(str(env_config.get("map_dir", "maps"))).expanduser()
        if not map_dir.is_absolute():
            map_dir = (Path.cwd() / map_dir).resolve()
        try:
            yaml_path = resolve_bundle_yaml(map_dir, bundle)
            env_config["map"] = str(yaml_path)
            env_config.setdefault("map_dir", str(map_dir))
        except FileNotFoundError:
            env_config["map"] = bundle
    else:
        env_config["map_bundles"] = maps_list

    return env_config


def apply_map_split(
    env_config: Dict[str, Any],
    experiment_config: Dict[str, Any],
    mode: str,
) -> Dict[str, Any]:
    env_config = normalize_maps_key(env_config)
    explicit_train = coerce_bundle_list(env_config.get("map_bundles_train"))
    explicit_eval = coerce_bundle_list(env_config.get("map_bundles_eval"))
    if explicit_train or explicit_eval:
        train_bundles = explicit_train or explicit_eval or []
        eval_bundles = explicit_eval or train_bundles
        is_eval = str(mode).lower() in {"eval", "evaluation", "test"}
        active_bundles = eval_bundles if is_eval else train_bundles
        if not active_bundles:
            raise ValueError(f"No explicit map bundles configured for {mode} mode")
        env_config = dict(env_config)
        env_config["map_bundles_train"] = list(train_bundles)
        env_config["map_bundles_eval"] = list(eval_bundles)
        env_config["map_bundle_active"] = active_bundles[0]
        env_config["map_split_mode"] = "eval" if is_eval else "train"
        return apply_map_bundle(env_config, active_bundles[0])

    map_bundles_raw = env_config.get("map_bundles")
    if map_bundles_raw is None:
        map_bundles = coerce_bundle_list(map_bundles_raw)
    elif (
        map_bundles_raw is True
        or (isinstance(map_bundles_raw, str) and map_bundles_raw.strip().lower() in {"auto", "all"})
    ):
        map_bundles = discover_map_bundles(env_config)
        env_config = dict(env_config)
        env_config["map_bundles"] = list(map_bundles)
    else:
        map_bundles = coerce_bundle_list(map_bundles_raw)
    if not map_bundles:
        return env_config

    split_cfg = env_config.get("map_split") or {}
    if not isinstance(split_cfg, dict):
        raise TypeError("environment.map_split must be a mapping when provided")

    train_ratio = split_cfg.get("train_ratio", 0.8)
    try:
        train_ratio = float(train_ratio)
    except (TypeError, ValueError):
        train_ratio = 0.8
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("map_split.train_ratio must be between 0 and 1")

    seed = split_cfg.get("seed")
    if seed is None:
        seed = experiment_config.get("seed", env_config.get("seed", 0))
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = 0

    shuffle = split_cfg.get("shuffle", True)
    rng = np.random.default_rng(seed)
    bundles = list(map_bundles)
    if shuffle:
        rng.shuffle(bundles)

    total = len(bundles)
    if total == 1:
        train_bundles = bundles
        eval_bundles: List[str] = []
    else:
        train_count = int(math.floor(train_ratio * total))
        train_count = max(1, min(total - 1, train_count))
        train_bundles = bundles[:train_count]
        eval_bundles = bundles[train_count:]

    is_eval = str(mode).lower() in {"eval", "evaluation", "test"}
    active_bundles = eval_bundles if is_eval else train_bundles
    if not active_bundles:
        active_bundles = train_bundles

    pick_key = "eval_pick" if is_eval else "train_pick"
    pick_strategy = split_cfg.get(pick_key, split_cfg.get("pick", "first"))
    if str(env_config.get("map_cycle", "")).lower() == "per_episode":
        pick_strategy = env_config.get("map_pick", pick_strategy)
    if pick_strategy not in {"first", "random"}:
        pick_strategy = "first"
    if pick_strategy == "random":
        chosen = active_bundles[int(rng.integers(0, len(active_bundles)))]
    else:
        chosen = active_bundles[0]

    env_config = dict(env_config)
    env_config["map_bundles_train"] = list(train_bundles)
    env_config["map_bundles_eval"] = list(eval_bundles)
    env_config["map_bundle_active"] = chosen
    env_config["map_split_mode"] = "eval" if is_eval else "train"
    return apply_map_bundle(env_config, chosen)


SPLITS = {"train": "train", "selection": "validation", "final_test": "test"}


def specialist_names(names):
    if (not isinstance(names, list) or not names
            or any(not isinstance(n, str) or not n.strip() or n != n.strip() or n == "base" for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("Expected unique ordered specialist names excluding base")
    return names


def manifest_rows(root, maps):
    """Validate the complete inventory before selecting any family or split."""
    root = root.resolve()
    raw = (root / "manifest.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)
    if (maps.get("manifest_sha256", sha) != sha
            or maps.get("dataset_id", manifest["dataset_id"]) != manifest["dataset_id"]):
        raise ValueError("Changed generated map manifest")
    rows = manifest["accepted"]
    paths, slots = set(), set()
    for row in rows:
        path = (root / row["map"]).resolve()
        slot = row["slot_id"]
        if (not slot or slot in slots or path in paths or not path.is_relative_to(root)
                or not path.is_file() or row["split"] not in SPLITS.values()):
            raise ValueError(f"Invalid generated dataset membership at {slot}")
        paths.add(path)
        slots.add(slot)
    if not rows or manifest.get("complete") is False:
        raise ValueError("Incomplete generated dataset")
    maps["manifest_sha256"] = sha
    maps["dataset_id"] = manifest["dataset_id"]
    return rows


def specialist_rows(rows, family):
    return [r for r in rows if r["generation_mode"] == "specialist" and r["target_family"] == family]


def split_maps(rows):
    return {key: [r["map"] for r in rows if r["split"] == split] for key, split in SPLITS.items()}


def populate_manifest_maps(maps):
    from core.configuration import source_path
    rows = manifest_rows(source_path(maps.root), maps)
    if maps.family is not None:
        rows = specialist_rows(rows, maps.family)
    splits = split_maps(rows)
    if not all(splits.values()):
        raise ValueError("Manifest selection requires training, validation and test maps")
    for key, paths in splits.items():
        maps[key] = paths
    maps.available = [row["map"] for row in rows]
    del maps.from_manifest


def unified_maps(config):
    """Pin manifest membership and measured curriculum order at composition time."""
    maps, env, dataset = config["maps"], config["environment"], config["dataset"]
    phase = config.get("phase2")
    if env["map_bundles_train"] != maps["train"] or env["map_bundles_eval"] != maps["selection"]:
        raise ValueError("Environment splits differ from map preset")
    if "shared_bundles" in dataset:
        bundles = dataset["shared_bundles"]
        if (not bundles or phase is not None or config.get("continual")
                or any(maps[key] != bundles for key in (*SPLITS, "available"))):
            raise ValueError("Shared dataset requires the configured bundles and no curriculum or transfer")
        return
    family = None
    if phase is not None:
        code = phase.get("id", "")
        names = specialist_names(dataset["specialists"])
        expected = {f"{prefix}{i}": name for prefix in "LF" for i, name in enumerate(names, 1)}
        expected.update(dict.fromkeys(dataset["generalized_runs"]))
        family = phase["family"]
        mode = "lora" if code.startswith("L") else "full_finetune"
        if (code not in expected or family != expected[code] or config["adaptation"]["mode"] != mode
                or config["evaluation"].get("final_test") is not None):
            raise ValueError("Invalid Phase 2 identity, adaptation or map protocol")
        if family and (config.get("continual") or not env["epoch_shuffle"]
                       or env["map_pick"] != "round_robin" or env["map_cycle"] != "per_episode"):
            raise ValueError("Specialists require shuffled per-episode round robin")
    root = Path(env["map_dir"])
    rows = manifest_rows(root, maps)
    for split, counts in dataset["splits"].items():
        if Counter(r["generation_mode"] for r in rows if r["split"] == split) != counts:
            raise ValueError(f"Generated {split} counts disagree with dataset preset")
    if family:
        rows = specialist_rows(rows, family)
    expected = split_maps(rows)
    # Selection sweeps deliberately exclude held-out files from their active inventory.
    inventories = [[r["map"] for r in rows]]
    if not config["evaluation"].get("final_test"):
        inventories.append(expected["train"] + expected["selection"])
    if maps["available"] not in inventories or env["map_bundles"] != maps["available"]:
        raise ValueError("Available bundles differ from the manifest")
    for key, paths in expected.items():
        if (paths != maps[key] or not paths
                or family and len(paths) != dataset["specialist_counts"][SPLITS[key]]):
            raise ValueError(f"Generated {SPLITS[key]} maps disagree with manifest")
    if config.get("continual"):
        order_curriculum(config["continual"], dataset["curriculum"], root, rows)


def order_curriculum(cl, curriculum, root, rows):
    from utils.characteristics import load_characteristics

    families = curriculum["families"]
    if len(set(families)) != len(families):
        raise ValueError("Duplicate curriculum families")
    tasks = []
    for r in rows:
        if r["split"] != "train":
            continue
        track = load_characteristics(root / r["map"])
        severity = sum(s["severity"] * s["length_m"] for s in track.segments) / track.length
        tasks.append(dict(name=r["slot_id"], bundle=r["map"], family=r["target_family"],
                          complexity=r["complexity"], severity=severity))
    tasks.sort(key=lambda t: (families.index(t["family"]), t["complexity"] or 0, t["severity"], t["name"]))
    digest = hashlib.sha256(json.dumps([cl["order"], tasks], sort_keys=True).encode()).hexdigest()
    if cl["order"] != curriculum["order"] or cl.get("fingerprint", digest) != digest:
        raise ValueError("Changed curriculum order or measured geometry")
    cl.update(tasks=tasks, fingerprint=digest)
