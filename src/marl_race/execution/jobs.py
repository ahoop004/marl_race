"""Dependency checks shared by the host scheduler and scenario launcher."""
from copy import deepcopy
import fcntl
from graphlib import TopologicalSorter
import json

from utils.artifacts import atomic_json, json_digest, verify_artifacts


def configuration_digest(config):
    value = deepcopy(config)
    value.pop("_configuration", None)
    value.pop("wandb", None)  # Run IDs and attempt/node metadata are assigned later.
    value.get("checkpoint", {}).pop("resume", None)
    return json_digest(value)


def trial_key(experiment, algorithm, preset, config_digest, source, seed, repeat=None):
    return json_digest(dict(experiment=experiment, algorithm=algorithm, preset=preset,
                            config=config_digest, source=source, seed=seed, repeat=repeat))


def scenario_keys(items, source_sha256):
    """Bind each item to its settings and ancestors, excluding launch placement."""
    graph = work_graph(items)
    keys = {}
    for name in dependency_order(graph):
        config = items[name]
        settings = {k: v for k, v in config.items() if k not in ("launch", "_launch")}
        parents = {p: keys[p] for p in graph[name]}
        source = dict(parents=parents)
        if config["adaptation"].get("checkpoint"):
            source["sha256"] = source_sha256
        keys[name] = trial_key(name, config["algorithm"]["name"],
                               config["_configuration"]["choices"].get("network"),
                               configuration_digest(settings), source, config["experiment"]["seed"])
    return keys


def dependency_order(graph):
    for name, parents in graph.items():
        if (not isinstance(parents, list) or any(not isinstance(p, str) for p in parents)
                or len(set(parents)) != len(parents) or set(parents) - graph.keys()):
            raise ValueError(f"{name}: expected a list of distinct dependencies from this plan, got {parents!r}")
    return list(TopologicalSorter(graph).static_order())


def dependency_state(parents, failed):
    blocked = [p["id"] for p in parents if p["state"] in failed]
    if blocked:
        return "blocked", "Blocked by " + ", ".join(blocked)
    return ("eligible" if all(p["state"] == "completed" for p in parents) else "waiting"), None


def work_graph(items):
    """Every resolved scenario must describe the same graph, even after overrides."""
    graph = None
    for config in items.values():
        edges = config.get("launch", {}).get("depends", {})
        if not isinstance(edges, dict) or edges.keys() - items.keys():
            raise ValueError("launch.depends must map work item names to prerequisites")
        if graph is not None and edges != graph:
            raise ValueError("Work items cannot override launch.depends")
        graph = edges
    return {name: graph.get(name, []) for name in items}


def run_ready(root, attempt, graph, run, stopping):
    """Workers on any node claim ready items using the shared filesystem.

    Claims expire on process exit. Each invocation starts with fresh dispatch
    records so even completed items go through native resume verification.
    """
    directory = root / ".dispatch" / attempt
    directory.mkdir(parents=True, exist_ok=True)
    pending = dict.fromkeys(dependency_order(graph))
    finished = {}
    while pending and not stopping.is_set():
        progress = False
        for name in list(pending):
            if stopping.is_set():
                return finished
            path = directory / f"{name}.json"
            if path.exists():
                finished[name] = json.loads(path.read_text())
                del pending[name]
                progress = True
                continue
            if any(parent not in finished for parent in graph[name]):
                continue
            with (directory / f"{name}.lock").open("a") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    continue
                parents = [finished[p] for p in graph[name]]
                state, reason = dependency_state(parents, {"failed", "blocked"})
                row = dict(id=name, state=state, failure=reason)
                if state == "eligible":
                    try:
                        for parent in parents:
                            verify_artifacts(parent["result"])
                        inputs = {p["id"]: p["result"]["files"] for p in parents}
                        result = run(name, inputs=inputs)
                        row.update(state="completed", result=result)
                    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                        row.update(state="failed", failure=str(exc))
                atomic_json(path, row)
                progress = True
                break
        if not progress:
            stopping.wait(.2)
    return finished


def report(root, attempt, items, rows):
    """Publish one entry per planned job after a final check of every artifact."""
    results = {}
    for name in items:
        result = rows[name]["result"]
        verify_artifacts(result)
        metrics = json.loads((root / name / "run_summary.json").read_text())
        results[name] = dict(trial_key=items[name]["_launch"]["trial_key"], result=result, metrics=metrics)
    path = root / ".dispatch" / attempt / "_summary.json"
    atomic_json(path, results)
    return path
