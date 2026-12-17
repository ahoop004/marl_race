from itertools import product
import sys
from types import ModuleType, SimpleNamespace
import pytest
import yaml
from marl_race.execution import ray_tune_trials as adapter


@pytest.fixture
def tune(monkeypatch):
    # Let TorchRL discover installed backends before tests replace ray in sys.modules.
    import torchrl  # noqa: F401
    # Lightweight stand-ins exercise orchestration without installing Ray.
    class Domain:
        def __init__(self, kind, *values):
            self.kind, self.values = kind, values

        def sample(self, rng):
            if self.kind == "choice":
                values = self.values[0]
                return values[int(rng.integers(len(values)))]
            low, high = self.values
            if self.kind == "randint":
                return int(rng.integers(low, high))
            if self.kind == "uniform":
                return float(rng.uniform(low, high))
            import numpy as np
            return float(np.exp(rng.uniform(np.log(low), np.log(high))))

    def variants(spec, random_state):
        paths, options = [], []
        for path, value in spec["config"].items():
            paths.append(path)
            options.append(value["grid_search"] if isinstance(value, dict) else [value.sample(random_state)])
        for values in product(*options):
            yield {}, {"config": dict(zip(paths, values))}

    module = ModuleType("ray.tune.search.variant_generator")
    module.generate_variants = variants
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return SimpleNamespace(grid_search=lambda values: {"grid_search": values},
                           **{kind: (lambda *v, kind=kind: Domain(kind, *v)) for kind in
                              ("choice", "randint", "uniform", "loguniform")})


def spec_file(tmp_path, **updates):
    spec = yaml.safe_load((adapter.REPO / "configs/sweeps/ppo_lr_smoke.yaml").read_text())
    spec.update(updates)
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path
