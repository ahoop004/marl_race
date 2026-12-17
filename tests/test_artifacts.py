"""On-disk compatibility across the host scheduler, training and launch scripts."""
from hashlib import sha256
import json
import stat

import pytest

from utils.artifacts import atomic_json, file_sha256, json_digest, source_hash


def test_file_and_experiment_hashes_use_the_original_bytes(tmp_path):
    payload = b"\0\xffabc" * 300_000
    path = tmp_path / "run.py"
    path.write_bytes(payload)
    assert file_sha256(str(path)) == sha256(payload).hexdigest()
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_bytes(b"a\n")
    (tmp_path / "src/ignored.pt").write_bytes(b"other")
    expected = b"run.py\0" + payload + b"\0src/a.py\0a\n\0"
    assert source_hash(tmp_path) == sha256(expected).hexdigest()
    value = {"z": 1, "a": ["é", None, True]}
    assert json_digest(value) == sha256(b'{"a": ["\\u00e9", null, true], "z": 1}').hexdigest()
    with pytest.raises(ValueError):
        json_digest(float("nan"))


def test_frozen_artifacts_are_exclusive_and_keep_their_format(tmp_path):
    data = {"z": "é", "a": [1, 2]}
    encoded = json.dumps(data, indent=2).encode()
    target = tmp_path / "sub" / "plan.json"
    target.parent.mkdir()
    atomic_json(target, data, newline=False, freeze=True)
    assert target.read_bytes() == encoded
    assert stat.S_IMODE(target.stat().st_mode) == 0o444
    with pytest.raises(FileExistsError):
        atomic_json(target, {}, newline=False, freeze=True)
    assert target.read_bytes() == encoded
    assert list(target.parent.iterdir()) == [target]
    manifest = tmp_path / "manifest.json"
    atomic_json(manifest, data, newline=False)
    assert manifest.read_bytes() == encoded
    atomic_json(manifest, data)
    assert manifest.read_bytes() == encoded + b"\n"


def test_failed_publication_keeps_previous_file_and_cleans_up(tmp_path, monkeypatch):
    path = tmp_path / "result.json"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError):
        atomic_json(path, {"incomplete": [10, float("inf")]})

    def fail_sync(fd):
        raise OSError("disk full")

    monkeypatch.setattr("utils.artifacts.os.fsync", fail_sync)
    with pytest.raises(OSError, match="disk full"):
        atomic_json(path, {"new": True})
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_trial_reports_require_complete_unique_frozen_outputs(tmp_path):
    from marl_race.execution.jobs import verify_trial_results

    plan = [dict(trial_key=name, seed=i, config_digest=name) for i, name in enumerate(("a", "b"))]
    settings = dict(root=str(tmp_path), experiment_id="grid", trial_plan=plan)
    settings["manifest_digest"] = json_digest(settings)
    results = []
    for entry in plan:
        output = tmp_path / "trial_runs" / entry["trial_key"]
        output.mkdir(parents=True)
        identity = dict(experiment_id="grid", sweep_trial=entry)
        (output / "ray_trial.json").write_text(json.dumps(dict(settings=identity)))
        results.append(dict(entry, status="completed", training_output_dir=str(output)))
    verify_trial_results(settings, results[::-1])
    first, second = results
    for rows in ([first], [first, first], [first, dict(second, seed=0)],
                 [first, dict(second, trial_key="unknown")],
                 [first, dict(second, training_output_dir=first["training_output_dir"])]):
        with pytest.raises(ValueError):
            verify_trial_results(settings, rows)
