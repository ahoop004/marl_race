"""Read native trainer counters and timings without importing training dependencies."""
import csv
import json
import math
from pathlib import Path

WORK = ("environment_steps", "physics_steps", "agent_steps", "optimizer_steps")


def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def read_summary(directory):
    path = Path(directory) / "run_summary.json"
    summary = json.loads(path.read_text())
    for key in WORK:
        value = summary.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"{path}: invalid workload counter {key}={value!r}")
    return summary


def boundary_seconds(summary, stages):
    """Sum the requested stage over initialization, warmup and steady collection."""
    return {stage: sum(value for key, value in summary.items()
                       if key.startswith("perf/boundaries/") and key.endswith(f"/{stage}_seconds"))
            for stage in stages}


def update_times(directory):
    """Sum recorded per-update durations in one pass, rejecting partial measurements."""
    path = Path(directory) / "update_metrics.csv"
    totals = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            for name in ("collection_seconds", "update_seconds"):
                value = finite(row.get(f"perf/{name}"))
                if value is None or value < 0:
                    raise ValueError(f"{path}: invalid {name}")
                totals[name] = totals.get(name, 0.) + value
    if not totals:
        raise ValueError(f"{path}: no recorded updates")
    return totals
