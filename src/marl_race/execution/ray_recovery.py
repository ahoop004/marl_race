"""Recover the newest validated native boundary from Ray or shared storage."""
import json
import os
from pathlib import Path
import shutil

from .ray_artifacts import checkpoint_payload


def copy_checkpoint(source, target):
    # Native saves use atomic rename. Open once to pin that complete generation,
    # then copy bytes, never symlink the mutable latest.pt into a Ray checkpoint.
    with source.open("rb") as old, target.open("wb") as new:
        shutil.copyfileobj(old, new)
        new.flush()
        os.fsync(new.fileno())


def restore_native(checkpoint, out, attempt, identity):
    candidates = []
    if checkpoint is not None:
        with checkpoint.as_directory() as directory:
            directory = Path(directory)
            stored = json.loads((directory / "adapter.json").read_text())
            if stored["identity"] != identity:
                raise ValueError("Ray checkpoint trial identity/configuration mismatch")
            copy_checkpoint(directory / "latest.pt", attempt / "resume.pt")
            payload = checkpoint_payload(attempt / "resume.pt", identity)
            candidates.append((attempt / "resume.pt", payload))
    # Shared latest may be newer than Tune's last durable experiment-state save.
    # Validate it too; a corrupt/incompatible latest must fail visibly.
    if (out / "latest.pt").exists():
        copy_checkpoint(out / "latest.pt", attempt / "native_resume.pt")
        candidates.append((attempt / "native_resume.pt", checkpoint_payload(attempt / "native_resume.pt", identity)))
    if not candidates:
        if (out / "started.json").exists():
            raise RuntimeError(f"Trial already started but has no recovery checkpoint: {out}")
        return None
    # A boundary checkpoint has the same decision count as the preceding PPO
    # checkpoint but commits an additional completed task and evaluation row.
    # On a tie prefer the shared native checkpoint, which is written later.
    def recovery_order(item):
        index, (_, payload) = item
        state = payload["training"]
        task_index = state.get("hooks", {}).get("ContinualHook", {}).get("task_index", 0)
        return state["progress"]["environment_steps"], task_index, index
    return max(enumerate(candidates), key=recovery_order)[1][0]
