"""Verify behavioral training sources without rewriting saved provenance."""

from pathlib import Path

from utils.artifacts import file_sha256, source_hash

LEGACY_COMMIT = "4a4faa792e099f9c30a2ff265663fa0d5aa1dc80"
LEGACY_SOURCE = "42961de4dc2d2156b79af73c2d445e47ebbac46b608a89c117fa23ba0e1223c9"


def training_checker():
    from core.configuration import PROJECT_ROOT
    from core.provenance import source_revision

    commit = source_revision(PROJECT_ROOT, require_clean=True)["commit"]
    digest = source_hash(PROJECT_ROOT)

    def check(prov, run):
        verify_training_source(prov, Path(run), commit, digest)

    return check


def verify_training_source(prov, run, commit, digest):
    git = prov["git"]
    if not commit or git["commit"] != commit:
        raise ValueError(f"{run}: training commit differs from checkout")
    if "source_code_sha256" in prov:
        if git["dirty"] is not False or prov["source_code_sha256"] != digest:
            raise ValueError(f"{run}: dirty training sources or source fingerprint mismatch")
        return

    # Only the frozen seed-42 campaign predates the scoped dirty flag and
    # checkpoint fingerprint. Its launcher recorded the hash separately.
    import yaml

    if (commit, digest, prov["seed"]) != (LEGACY_COMMIT, LEGACY_SOURCE, 42):
        raise ValueError(f"{run}: no verified legacy source fingerprint")
    if run.name != "train" or run.parent.name not in {"P0", "P1", "L1", "L2", "L3", "L4", "L5", "H1"}:
        raise ValueError(f"{run}: unexpected legacy run")
    launch = yaml.safe_load((run.parent / "launch_manifest.yaml").read_text())
    frozen = run / "launch_config.yaml"
    config = launch["items"]["train"]
    if (
        launch["git_commit"] != commit
        or launch["source_code_sha256"] != digest
        or not isinstance(git["dirty"], bool)
        or launch["git_dirty"] is not git["dirty"]
        or Path(launch["root"]).resolve() != run.parent.resolve()
        or config["experiment"]["seed"] != 42
        or config["_launch"]["run_id"] != prov["run_id"]
        or Path(prov["scenario_path"]).resolve() != frozen.resolve()
        or prov["scenario_source_sha256"] != file_sha256(frozen)
        or yaml.safe_load(frozen.read_text()) != config
    ):
        raise ValueError(f"{run}: legacy launch manifest or frozen configuration mismatch")
