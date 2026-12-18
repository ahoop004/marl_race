"""Regression tests for checkpoint admission and experiment-scoped Git status."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import yaml

from hierarchical.behavioral_revision import LEGACY_COMMIT, LEGACY_SOURCE, verify_training_source
from utils.artifacts import file_sha256


class RevisionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name) / "L1/train"
        self.run_dir.mkdir(parents=True)
        self.launch = self.run_dir.parent / "launch_manifest.yaml"
        cfg = {"_launch": {"run_id": "L1_train_s42"}, "experiment": {"seed": 42}}
        self.data = dict(root=str(self.run_dir.parent), items={"train": cfg}, git_commit=LEGACY_COMMIT,
                         git_dirty=True, source_code_sha256=LEGACY_SOURCE)
        self.launch.write_text(yaml.safe_dump(self.data))
        frozen = self.run_dir / "launch_config.yaml"
        frozen.write_text(yaml.safe_dump(cfg))
        self.prov = dict(git=dict(commit=LEGACY_COMMIT, dirty=True), seed=42, run_id="L1_train_s42",
                         scenario_path=str(frozen), scenario_source_sha256=file_sha256(frozen))

    def check(self, commit=LEGACY_COMMIT, digest=LEGACY_SOURCE):
        verify_training_source(self.prov, self.run_dir, commit, digest)

    def test_legacy(self):
        self.check()
        for change in ({"commit": "different"}, {"digest": "different"}):
            with self.assertRaises(ValueError):
                self.check(**change)
        for key, value in (("git_dirty", False), ("source_code_sha256", "other"), ("git_commit", "other")):
            self.launch.write_text(yaml.safe_dump({**self.data, key: value}))
            with self.assertRaises(ValueError):
                self.check()
        self.launch.write_text(yaml.safe_dump(self.data))
        Path(self.prov["scenario_path"]).write_text("changed")
        with self.assertRaises(ValueError):
            self.check()

    def test_native(self):
        self.prov.update(git=dict(commit="new", dirty=False), source_code_sha256="current")
        self.check("new", "current")
        with self.assertRaises(ValueError):
            self.check("new", "changed")
        self.prov["git"]["dirty"] = True
        with self.assertRaises(ValueError):
            self.check("new", "current")

    def test_scope(self):
        from core.provenance import source_revision

        repo = self.run_dir
        def git(*args):
            subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
        git("init")
        git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "--allow-empty", "-m", "base")
        (repo / "inventory.txt").touch()
        self.assertFalse(source_revision(repo)["dirty"])
        self.assertEqual(source_revision(repo), source_revision(repo, require_clean=True))
        (repo / "configs").mkdir()
        (repo / "configs/test.yaml").touch()
        self.assertTrue(source_revision(repo)["dirty"])
        with self.assertRaises(ValueError):
            source_revision(repo, require_clean=True)
