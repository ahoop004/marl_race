"""Scenario-level map bundle discovery and split selection."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import math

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


SPECIALISTS = ("straight", "sweeper", "hairpin", "chicane", "s_curve")


def unified_maps(config):
    """Pin manifest membership and proposed geometry order at composition time."""
    import hashlib
    import json
    from utils.characteristics import load_characteristics

    maps, env = config["maps"], config["environment"]
    phase = config.get("phase2")
    family = None
    if phase is not None:
        code = phase.get("id", "")
        expected = {f"{prefix}{i}": name for prefix in "LF" for i, name in enumerate(SPECIALISTS, 1)}
        expected.update({f"P{i}": None for i in range(5, 9)})
        family = phase["family"]
        mode = "lora" if code.startswith("L") else "full_finetune"
        if (code not in expected or family != expected[code] or config["adaptation"]["mode"] != mode
                or maps["train"] == ["circle_map"] or config["evaluation"].get("final_test") is not None):
            raise ValueError("Invalid Phase 2 identity, adaptation or map protocol")
        if family and (config.get("continual") or not env["epoch_shuffle"]
                       or env["map_pick"] != "round_robin" or env["map_cycle"] != "per_episode"):
            raise ValueError("Specialists require shuffled per-episode round robin")
    if maps["train"] == ["circle_map"]:
        if env["map_bundles_train"] != maps["train"] or env["map_bundles_eval"] != maps["train"]:
            raise ValueError("Circle environment must use circle only")
        if maps["selection"] != maps["train"] or config.get("continual"):
            raise ValueError("Circle protocol requires circle validation and no curriculum")
        return
    root = Path(env["map_dir"])
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    rows = manifest["accepted"]
    if len(set(r["map"] for r in rows)) != 60 or len(set(r["slot_id"] for r in rows)) != 60:
        raise ValueError("Invalid generated dataset membership")
    if family:
        rows = [r for r in rows if r["target_family"] == family and r["generation_mode"] == "specialist"]
        if (len(rows) != 6 or [r["map"] for r in rows] != maps["available"] or env["map_bundles"] != maps["available"]
                or any(not (root / r["map"]).is_file() for r in rows)):
            raise ValueError("Specialist bundles differ from the manifest")
    for key, split, counts in (("train", "train", (20, 20)), ("selection", "validation", (5, 3)),
                               ("final_test", "test", (5, 7))):
        subset = [r for r in rows if r["split"] == split]
        if family:
            counts = (4 if key == "train" else 1, 0)
        if ([r["map"] for r in subset] != maps[key] or
                tuple(sum(r["generation_mode"] == mode for r in subset)
                      for mode in ("specialist", "composite")) != counts):
            raise ValueError(f"Generated {split} maps disagree with manifest")
    maps["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    maps["dataset_id"] = manifest["dataset_id"]
    if env["map_bundles_train"] != maps["train"] or env["map_bundles_eval"] != maps["selection"]:
        raise ValueError("Environment splits differ from manifest")
    cl = config.get("continual")
    if not cl:
        return
    families = ("straight", "sweeper", "hairpin", "s_curve", "chicane", None)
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
    if cl["order"] != "geometry-v1" or cl.get("fingerprint", digest) != digest:
        raise ValueError("Changed curriculum order or measured geometry")
    cl.update(tasks=tasks, fingerprint=digest)
