"""File identities and JSON publication shared with the standard-library-only scheduler."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_artifacts(result):
    out = Path(result['output'])
    if not result['files']:
        raise ValueError('Empty artifact receipt')
    for file, expected in result['files'].items():
        path = out / file
        if path.is_symlink() or file_sha256(path) != expected:
            raise ValueError(f'Missing or changed artifact {path}')


def source_hash(repo: Path) -> str:
    """Hash ordered relative names and bytes of the launcher and training sources."""
    digest = hashlib.sha256()
    for path in sorted([repo / "run.py", *(repo / "src").rglob("*.py")]):
        digest.update(path.relative_to(repo).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def json_digest(value) -> str:
    """Preserve the default JSON separators used by saved experiment identities."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path: Path, value, *, freeze=False, newline=True) -> None:
    """Publish a complete JSON file. Frozen artifacts are read-only and exclusive."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            if newline:
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            if freeze:
                temporary.chmod(0o444)
                os.link(temporary, path)
            else:
                temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def evaluation_rows(report):
    """Join final race and vehicle tables for consumers of historical reports."""
    if "agent_results" not in report:
        rows = report["episode_results"]
        if "seeds" in report and [row.get("seed") for row in rows] != report["seeds"]:
            raise ValueError("Missing or reordered evaluation trials")
        return rows
    checkpoint = report.get("checkpoint_sha256")
    lineup = report["lineup"]
    if not lineup or json_digest(lineup) != report["lineup_id"]:
        raise ValueError("Missing or changed evaluation lineup")
    if any(car.get("checkpoint_sha256", checkpoint) != checkpoint for car in lineup.values()):
        raise ValueError("Evaluation checkpoint identity differs")
    races = {r["episode_id"]: dict(r, agents={}) for r in report["episodes"]}
    if (len(races) != len(report["episodes"]) or len(races) != report["summary"]["episodes"]
            or [r["seed"] for r in races.values()] != report["seeds"]):
        raise ValueError("Duplicate or missing evaluation trials")
    for car in report["agent_results"]:
        race = races.get(car["episode_id"])
        aid = car["agent_id"]
        if race is None or aid not in lineup or aid in race["agents"]:
            raise ValueError("Orphan or duplicate evaluation agent")
        race["agents"][aid] = car
    rows = []
    for race in races.values():
        if race["agents"].keys() != lineup.keys() or race["lineup_id"] != report["lineup_id"]:
            raise ValueError("Incomplete evaluation lineup")
        rows.append(dict(seed=race["seed"], map_bundle=race["map_id"], race_record=race,
                         physics=race.get("physics"), valid_laps=race["valid_laps"],
                         mean_valid_lap_time_s=race["mean_valid_lap_time_s"]))
    return rows
