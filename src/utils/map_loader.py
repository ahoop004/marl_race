"""Utility for loading map metadata and image information for F110 environment."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
from weakref import WeakValueDictionary
import csv
import math

import numpy as np
import yaml
from PIL import Image


def load_map_yaml(source: str | bytes) -> Any:
    """Parse map metadata using the available safe YAML parser."""
    return yaml.load(source, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def resolve_bundle_yaml(map_dir: Path, bundle: str) -> Path:
    bundle_str = str(bundle).strip()
    if not bundle_str:
        raise ValueError("map bundle identifier cannot be empty")

    candidate_path = Path(bundle_str)
    resolved = candidate_path if candidate_path.is_absolute() else (map_dir / candidate_path).resolve()
    if resolved.is_file():
        return resolved

    yaml_with_suffix = resolved.with_suffix(".yaml")
    if yaml_with_suffix.is_file():
        return yaml_with_suffix

    if candidate_path.is_absolute():
        raise FileNotFoundError(f"Map YAML not found for bundle '{bundle_str}': {resolved}")

    if resolved.is_dir():
        yaml_files = sorted(resolved.glob("*.yaml"))
        if yaml_files:
            return yaml_files[0].resolve()

    search_name = candidate_path.name
    matches = sorted(map_dir.rglob(f"{search_name}.yaml"))
    if matches:
        return matches[0].resolve()

    raise FileNotFoundError(f"Map YAML not found for bundle '{bundle_str}' within {map_dir}")


def relative_yaml_name(map_dir: Path, yaml_path: Path) -> str:
    try:
        return yaml_path.relative_to(map_dir).as_posix()
    except ValueError:
        return str(yaml_path)


def resolve_map_asset_paths(map_dir: Path, yaml_path: Path, metadata: Dict, env_cfg: Dict) -> Dict[str, Path]:
    """Resolve the same image/geometry assets for loading and launch preflight."""
    image = metadata.get("image")
    fallback = env_cfg.get("map_image")
    paths = {"image": ((yaml_path.parent / image).expanduser().resolve() if image else
        (map_dir / fallback).expanduser().resolve() if fallback else
        yaml_path.with_suffix(env_cfg.get("map_ext", ".png")))}
    for name in ("centerline", "walls"):
        explicit = env_cfg.get(f"{name}_csv")
        auto = env_cfg.get(f"{name}_autoload", True)
        if explicit or (name == "centerline" and explicit is not None) or auto is None or auto:
            candidate = ((map_dir / Path(explicit)).resolve() if explicit else
                         yaml_path.with_name(f"{yaml_path.stem}_{name}.csv"))
            if candidate.is_file():
                paths[name] = candidate
    return paths


def parse_surface_metadata(value: Any) -> Optional[Dict[str, Any]]:
    """Validate optional uniform surface metadata, without applying tire forces.

    Friction is a tire/surface measurement, not a material-only coefficient.
    Missing data stays unknown; it never becomes an implicit mu override.
    Return detached nested dictionaries so cached map metadata cannot leak edits.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("surface must be a mapping or null")
    allowed = {"version", "id", "material", "condition", "friction"}
    if set(value) - allowed or not {"version", "id"} <= set(value):
        raise ValueError("surface requires version/id; supports only material, condition, and friction")
    if type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("surface.version must be integer 1")
    for name in ("id", "material", "condition"):
        if name in value and (not isinstance(value[name], str) or not value[name].strip()):
            raise ValueError(f"surface.{name} must be a nonempty string")
    result = dict(value)
    friction = value.get("friction")
    if friction is None:
        return result
    required = {"mu", "reference_tire", "calibration_id", "calibration_status", "source"}
    if (not isinstance(friction, dict) or not required <= set(friction)
            or set(friction) - (required | {"relative_std"})):
        raise ValueError("surface.friction requires mu, reference_tire, calibration_id, calibration_status, source; optional relative_std")
    friction = dict(friction)
    for name in required - {"mu"}:
        if not isinstance(friction[name], str) or not friction[name].strip():
            raise ValueError(f"surface.friction.{name} must be a nonempty string")
    if friction["calibration_status"] not in {"uncalibrated", "measured"}:
        raise ValueError("surface.friction.calibration_status must be uncalibrated or measured")
    for name in ("mu", "relative_std"):
        if name not in friction:
            continue
        number = friction[name]
        if (isinstance(number, (bool, np.bool_, str)) or not np.isscalar(number)
                or not isinstance(number, (int, float, np.integer, np.floating))):
            raise ValueError(f"surface.friction.{name} must be a finite nonnegative number")
        try:
            number = float(number)
        except OverflowError as exc:
            raise ValueError(f"surface.friction.{name} must be finite") from exc
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"surface.friction.{name} must be a finite nonnegative number")
        friction[name] = number
    result["friction"] = friction
    return result


_Revision = tuple[int, int, int, int]


def _revision(path: Path) -> _Revision:
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class _Raster:
    """Share image-derived arrays only. Geometry and metadata stay loader-local."""

    def __init__(self, path: Path, revision: _Revision):
        self.path = path
        self.revision = revision
        with Image.open(path) as image, image.convert("L") as converted:
            self.size = converted.size
            self.gray = np.asarray(converted, dtype=np.uint8)
        self.gray.setflags(write=False)
        self.occupancies: dict[tuple[int, bool], tuple[np.ndarray, dict[float, np.ndarray]]] = {}

    @cached_property
    def default_threshold(self) -> int:
        return 200 if self.gray.mean() > 127 else 127

    def occupancy(self, threshold, inverted):
        key = (self.default_threshold if threshold is None else int(threshold), inverted)
        if key not in self.occupancies:
            mask = self.gray < key[0] if inverted else self.gray >= key[0]
            mask.setflags(write=False)
            self.occupancies[key] = mask, {}
        return self.occupancies[key]


# Loaders and live MapData own the arrays. The process index never pins old maps.
_rasters: WeakValueDictionary[tuple[Path, _Revision], _Raster] = WeakValueDictionary()


@dataclass
class MapData:
    metadata: Dict[str, Any]
    image_path: Path
    image_size: Tuple[int, int]
    yaml_path: Path
    track_mask: np.ndarray | None
    centerline_path: Optional[Path] = None
    centerline: Optional[np.ndarray] = None
    walls_path: Optional[Path] = None
    walls: Optional[Dict[int, np.ndarray]] = None
    spawn_points: Dict[str, np.ndarray] = field(default_factory=dict)
    distance_transforms: Dict[float, np.ndarray] = field(default_factory=dict, repr=False)
    _raster: _Raster | None = field(default=None, repr=False, compare=False)


class MapLoader:
    """Handles map YAML/image resolution with sensible fallbacks."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or Path.cwd()
        self._cache: dict[Path, _CachedMap] = {}

    def _resolve_path(self, path: Path) -> Path:
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    def load(self, env_cfg: Dict[str, Any]) -> MapData:
        map_root_value = env_cfg.get("map_dir") or env_cfg.get("map_root") or "maps"
        map_dir = self._resolve_path(Path(str(map_root_value)))
        env_cfg["map_dir"] = str(map_dir)

        map_yaml_name = env_cfg.get("map_yaml")
        map_value = env_cfg.get("map")
        bundle_value = env_cfg.get("map_bundle")

        if map_yaml_name is None:
            candidate = bundle_value if bundle_value is not None else map_value
            if candidate is None:
                raise ValueError("env configuration must define a 'map' bundle or explicit 'map_yaml'")
            map_yaml_path = resolve_bundle_yaml(map_dir, candidate)
            map_yaml_name = relative_yaml_name(map_dir, map_yaml_path)
            env_cfg["map_yaml"] = map_yaml_name
            env_cfg["map"] = map_yaml_name
            env_cfg["map_bundle"] = str(candidate)
        else:
            yaml_candidate = Path(str(map_yaml_name)).expanduser()
            if not yaml_candidate.is_absolute():
                yaml_candidate = (map_dir / yaml_candidate)
            map_yaml_path = yaml_candidate.resolve()

        if not map_yaml_path.is_file():
            raise FileNotFoundError(f"Map YAML not found: {map_yaml_path}")

        cached = self._cache.get(map_yaml_path)
        revision = _revision(map_yaml_path)
        if cached is None or cached.yaml_revision != revision:
            metadata = load_map_yaml(map_yaml_path.read_bytes())
            if not isinstance(metadata, dict):
                raise TypeError(f"Map YAML must define a mapping at root: {map_yaml_path}")
            cached = _CachedMap(metadata, revision, self._parse_spawn_points(metadata))
            self._cache[map_yaml_path] = cached

        asset_paths = resolve_map_asset_paths(map_dir, map_yaml_path, cached.metadata, env_cfg)
        image_path = asset_paths["image"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Map image not found: {image_path}")

        image_revision = _revision(image_path)
        raster = cached.raster
        if raster is None or raster.path != image_path or raster.revision != image_revision:
            key = (image_path, image_revision)
            raster = _rasters.get(key)
            if raster is None:
                raster = _rasters.setdefault(key, _Raster(*key))
            cached.raster = raster
        track_mask, transforms = raster.occupancy(
            env_cfg.get("track_threshold"), bool(env_cfg.get("track_inverted", False))
        )

        metadata_view = dict(cached.metadata)
        if "surface" in metadata_view:
            metadata_view["surface"] = parse_surface_metadata(metadata_view["surface"])

        centerline_path = asset_paths.get("centerline")

        centerline: Optional[np.ndarray] = None
        if centerline_path is not None:
            cl_revision = _revision(centerline_path)
            cached_cl = cached.centerline
            if (
                cached.centerline_path != centerline_path
                or cached.centerline_revision != cl_revision
                or cached_cl is None
            ):
                centerline = self._load_centerline(centerline_path)
                if centerline is not None:
                    centerline.setflags(write=False)
                cached.centerline = centerline
                cached.centerline_path = centerline_path
                cached.centerline_revision = cl_revision
            else:
                centerline = cached_cl

        walls_path = asset_paths.get("walls")
        walls: Optional[Dict[int, np.ndarray]] = None

        if walls_path is not None:
            wl_revision = _revision(walls_path)
            cached_walls = cached.walls
            if (
                cached.walls_path != walls_path
                or cached.walls_revision != wl_revision
                or cached_walls is None
            ):
                walls = self._load_walls(walls_path)
                cached.walls = walls
                cached.walls_path = walls_path
                cached.walls_revision = wl_revision
            else:
                walls = cached_walls

        return MapData(
            metadata=metadata_view,
            image_path=raster.path,
            image_size=raster.size,
            yaml_path=map_yaml_path,
            track_mask=track_mask,
            distance_transforms=transforms,
            _raster=raster,
            centerline_path=centerline_path,
            centerline=centerline,
            walls_path=walls_path,
            walls=walls,
            spawn_points={name: value.copy() for name, value in cached.spawn_points.items()},
        )

    @staticmethod
    def _load_centerline(path: Path) -> np.ndarray:
        def _read(skip_header: int) -> np.ndarray:
            return np.genfromtxt(
                path,
                delimiter=",",
                comments="#",
                skip_header=skip_header,
                usecols=(0, 1, 2),
                dtype=np.float64,
            )

        data = _read(1)
        if data.size == 0:
            data = _read(0)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if np.isnan(data).any():
            data = data[~np.isnan(data).any(axis=1)]
        return data

    @staticmethod
    def _load_walls(path: Path) -> Dict[int, np.ndarray]:
        walls: Dict[int, list] = {}
        with path.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                try:
                    wall_id = int(float(row.get("wall_id", 0)))
                except (TypeError, ValueError):
                    continue
                try:
                    x = float(row.get("x", "nan"))
                    y = float(row.get("y", "nan"))
                except (TypeError, ValueError):
                    continue
                if math.isnan(x) or math.isnan(y):
                    continue
                walls.setdefault(wall_id, []).append([x, y])
        return {wid: np.asarray(points, dtype=np.float32) for wid, points in walls.items()}

    @staticmethod
    def _parse_spawn_points(metadata: Dict[str, Any]) -> Dict[str, np.ndarray]:
        annotations = metadata.get("annotations")
        if not isinstance(annotations, dict):
            return {}

        points_raw = annotations.get("spawn_points")
        if not points_raw:
            return {}

        spawn_points: Dict[str, np.ndarray] = {}
        for entry in points_raw:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name") or entry.get("id") or entry.get("label")
            if not name:
                continue
            pose_raw = entry.get("pose") or entry.get("poses") or entry.get("position")
            if pose_raw is None:
                continue
            pose_arr = np.asarray(pose_raw, dtype=np.float32)
            if pose_arr.ndim != 1:
                pose_arr = pose_arr.reshape(-1)
            if pose_arr.size < 2:
                continue
            if pose_arr.size == 2:
                pose_arr = np.concatenate([pose_arr, np.zeros(1, dtype=np.float32)])
            elif pose_arr.size > 3:
                pose_arr = pose_arr[:3]
            pose_arr = pose_arr.astype(np.float32, copy=True)
            pose_arr.setflags(write=False)
            spawn_points[str(name)] = pose_arr
        return spawn_points


@dataclass
class _CachedMap:
    metadata: Dict[str, Any]
    yaml_revision: _Revision
    spawn_points: Dict[str, np.ndarray]
    raster: _Raster | None = None
    centerline_path: Optional[Path] = None
    centerline_revision: Optional[_Revision] = None
    centerline: Optional[np.ndarray] = None
    walls_path: Optional[Path] = None
    walls_revision: Optional[_Revision] = None
    walls: Optional[Dict[int, np.ndarray]] = None
