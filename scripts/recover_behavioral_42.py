"""Run the reviewed bank/evaluation readers against the original Wahab checkout."""

import json
from pathlib import Path
import runpy
import sys

FROZEN = Path.cwd().resolve()
READERS = Path(__file__).resolve().parents[1] / "src"


def main():
    # Only the two readers and their provenance helper are overlaid. All
    # simulator, training, checkpoint and protocol code stays at the old SHA.
    sys.path.insert(0, str(FROZEN / "src"))
    import application
    import hierarchical

    if READERS == FROZEN / "src":
        raise ValueError("Extract the recovery readers outside the frozen source tree")
    application.__path__.insert(0, str(READERS / "application"))
    hierarchical.__path__.insert(0, str(READERS / "hierarchical"))
    from core.configuration import PROJECT_ROOT
    from core.provenance import source_revision
    from hierarchical.behavioral_revision import LEGACY_COMMIT, LEGACY_SOURCE, training_checker
    from utils.artifacts import source_hash

    base = FROZEN / "outputs/ppo-behavioral-v2"
    root = base / "seed-42"
    protocol = json.loads((base / "protocol.json").read_text())
    if (PROJECT_ROOT != FROZEN or source_revision(FROZEN, require_clean=True)["commit"] != LEGACY_COMMIT
            or source_hash(FROZEN) != LEGACY_SOURCE or protocol["commit"] != LEGACY_COMMIT
            or protocol["digest"] != "4f01c6a09e79d9ff22ddb2d4e50c18263a26e7e15ef24289708656539cb0e851"):
        raise ValueError("Wrong recovery checkout, source hash or protocol")

    args = sys.argv[1:]
    if args == ["preflight"]:
        from agents.common.checkpoints import read_checkpoint

        check = training_checker()
        for stage in ("P0", "P1", "L1", "L2", "L3", "L4", "L5"):
            run = root / stage / "train"
            files = ["best.pt"]
            if stage == "P1":
                files.extend(["step_18432000.pt", "final.pt"])
            for name in files:
                check(read_checkpoint(run / name)["metadata"]["provenance"], run)
                print("Verified", stage, name, flush=True)
        return
    if args not in (["assemble"], ["validate"]) and args not in [
        ["evaluate", "--group", group, "--traces"] for group in "ABCD"
    ]:
        raise ValueError("Expected preflight, assemble, validate or a primary evaluation")
    script = FROZEN / "scripts/behavioral.py"
    sys.argv = [str(script), "--base", str(base), "--seed", "42", *args]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
