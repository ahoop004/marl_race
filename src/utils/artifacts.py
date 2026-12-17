"""File identities and JSON publication shared with the standard-library-only scheduler."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
