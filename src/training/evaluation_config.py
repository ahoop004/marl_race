"""Selection and final-test protocols for racing experiments."""
from collections import Counter
from copy import deepcopy
from typing import Any, Dict

from core.agent_roles import is_policy_agent
from core.scenario import ScenarioError


EVALUATION_STRATEGIES = frozenset({"clean_progress", "clean_progress_time", "completion_progress", "lap_time", "team_completion"})


def resolve_evaluation_protocol(scenario: Dict[str, Any], protocol: str) -> Dict[str, Any]:
    """Resolve fixed selection/final seeds without mutating training config."""
    evaluation = scenario.get("evaluation", {}) or {}
    if not isinstance(evaluation, dict):
        raise ScenarioError("'evaluation' must be a dictionary.")
    if "workers" in evaluation:
        try:
            evaluation_workers(scenario)
        except ValueError as error:
            raise ScenarioError(str(error)) from error
    if evaluation.get("selection_strategy", "completion_progress") not in EVALUATION_STRATEGIES:
        raise ScenarioError(f"Expected one of {sorted(EVALUATION_STRATEGIES)} for evaluation.selection_strategy")
    if "progress_agent_id" in evaluation:
        raise ScenarioError("evaluation.progress_agent_id is unsupported for completion experiments")
    for key in ("terminate_on_track_limit", "terminate_on_collision", "lap_completion"):
        if key in evaluation and not isinstance(evaluation[key], bool):
            raise ScenarioError(f"evaluation.{key} must be boolean")
    if evaluation.get("episode_termination_mode") is not None and evaluation["episode_termination_mode"] not in {
            "any_agent", "all_agents", "all_trainable"}:
        raise ScenarioError("evaluation.episode_termination_mode must be any_agent, all_agents, or all_trainable")
    for key in ("target_laps", "every_steps", "every_episodes"):
        value = evaluation.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            raise ScenarioError(f"evaluation.{key} must be a positive integer")
    if protocol not in {"selection", "final"}:
        raise ScenarioError(f"Unknown evaluation protocol: {protocol!r}.")
    selection = {
        "seed": evaluation.get("seed", int(scenario["experiment"].get("seed", 0) or 0) + 10_000),
        "episodes": evaluation.get("episodes", 8),
    }
    final = evaluation.get("final_test")
    if final is not None and (not isinstance(final, dict) or not {"seed", "episodes"} <= final.keys()):
        raise ScenarioError("'evaluation.final_test' requires explicit seed and episodes.")
    conditions = {"spawn", "opponents", "map_bundles", "no_progress"}
    final_fields = {"lineup", "agent_teams", "checkpoint", "completion"}
    if final and "lineup" in final and "opponents" in final:
        raise ScenarioError("Specify a complete fixed lineup or patches to existing opponents")
    if final and "checkpoint" in final and (not isinstance(final["checkpoint"], str) or not final["checkpoint"].strip()):
        raise ScenarioError("evaluation.final_test.checkpoint must be a path")
    if final and final.get("completion", "race") not in ("race", "policy"):
        raise ScenarioError("evaluation.final_test.completion must be race or policy")
    if final and (unknown := set(final) - conditions - final_fields - {"seed", "episodes", "target_laps", "max_steps", "per_map"}):
        raise ScenarioError(f"Unsupported evaluation.final_test fields: {sorted(unknown)}")
    for block in (evaluation, final or {}):
        for key in conditions - {"map_bundles"}:
            if key in block and not isinstance(block[key], dict):
                raise ScenarioError(f"Evaluation {key} must be a mapping")
        for aid, patch in block.get("opponents", {}).items():
            agent = scenario.get("agents", {}).get(aid)
            if (not agent or is_policy_agent(agent) or not isinstance(patch, dict)
                    or is_policy_agent({**agent, **patch})):
                raise ScenarioError(f"Evaluation opponent {aid} must remain a fixed controller")
        if "map_bundles" in block:
            maps = block["map_bundles"]
            if (not isinstance(maps, list) or not maps or any(not isinstance(m, str) or not m for m in maps)
                    or len(set(maps)) != len(maps)):
                raise ScenarioError("Evaluation map_bundles must be a nonempty list of unique maps")
    for key in ("target_laps", "max_steps"):
        value = (final or {}).get(key)
        minimum = 0 if key == "max_steps" else 1
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < minimum):
            raise ScenarioError(f"evaluation.final_test.{key} must be an integer >= {minimum}")
    for name, config in (("selection", selection), ("final", final)):
        if config is None:
            continue
        for key, minimum in (("seed", 0), ("episodes", 1)):
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ScenarioError(f"Evaluation {name} {key} must be an integer >= {minimum}.")
    map_lists = scenario.get("maps", {})
    episodes_per_map = None
    if final is not None:
        per_map = final.get("per_map")
        if "per_map" in final and type(per_map) is not bool:
            raise ScenarioError("evaluation.final_test.per_map must be boolean")
        if per_map is None:
            # Older frozen composition scenarios already used episodes per map.
            hierarchy = scenario.get("hierarchical", {})
            if hierarchy.get("enabled", False):
                from hierarchical.composition import composition_spec
                per_map = not composition_spec(hierarchy.get("composition", {})).categorical
        if per_map:
            bundles = final.get("map_bundles", map_lists.get("final_test", []))
            if not bundles or len(set(bundles)) != len(bundles):
                raise ScenarioError("Final evaluation per map requires a nonempty list of unique map bundles")
            episodes_per_map = final["episodes"]
            final = {**final, "episodes": episodes_per_map * len(bundles)}
    for name, config in (("selection", selection), ("final", final)):
        if config is not None and config["seed"] + config["episodes"] > 2**32:
            raise ScenarioError(f"Evaluation {name} seeds exceed the NumPy seed range.")
    if final is not None and max(selection["seed"], final["seed"]) < min(
        selection["seed"] + selection["episodes"], final["seed"] + final["episodes"]
    ):
        raise ScenarioError("Checkpoint-selection and final-test seed ranges must be disjoint.")
    if protocol == "final" and final is None:
        raise ScenarioError("--eval-protocol final requires evaluation.final_test.")
    config = selection if protocol == "selection" else final
    # Final evaluation may override the horizon; otherwise inherit selection.
    max_steps = evaluation.get("max_steps")
    if max_steps is None:
        max_steps = scenario["environment"].get("max_steps", 5000)
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ScenarioError("Evaluation max_steps must be a nonnegative integer.")
    environment = scenario["environment"]
    termination = environment.get("episode_termination", {})
    target_laps = evaluation.get("target_laps")
    if target_laps is None:
        target_laps = environment.get("target_laps", 1)
    result = {"name": protocol, "seed": config["seed"], "episodes": config["episodes"],
              "max_steps": config["max_steps"] if config.get("max_steps") is not None else max_steps,
              "target_laps": config["target_laps"] if config.get("target_laps") is not None else target_laps,
              "episode_termination_mode": evaluation.get("episode_termination_mode", termination.get("mode", "any_agent")),
              "lap_completion": evaluation.get("lap_completion", termination.get("lap_completion", True)),
              "terminate_on_collision": evaluation.get("terminate_on_collision", environment.get("terminate_on_collision", True)),
              "terminate_on_track_limit": evaluation.get("terminate_on_track_limit", environment.get("track_limits", {}).get("terminate", False))}
    block = evaluation if protocol == "selection" else final
    split = "selection" if protocol == "selection" else "final_test"
    if split in map_lists:
        result["map_bundles"] = list(map_lists[split])
    result.update({key: deepcopy(block[key]) for key in conditions if key in block})
    if protocol == "final":
        result.update({key: deepcopy(final[key]) for key in final_fields if key in final})
    if protocol == "selection":
        strategy = evaluation.get("selection_strategy")
        balanced = strategy in ("clean_progress", "clean_progress_time")
        required = evaluation.get("require_map_coverage", "map_bundles" in evaluation)
        if type(required) is not bool:
            raise ScenarioError("evaluation.require_map_coverage must be boolean")
        if balanced or required:
            maps = result.get("map_bundles", environment.get("map_bundles_eval", []))
            if not maps or len(set(maps)) != len(maps) or result["episodes"] < len(maps) or (
                    balanced and result["episodes"] % len(maps)):
                raise ScenarioError("Selection must cover every required map and balance clean progress trials")
            result.update(map_bundles=list(maps), require_map_coverage=True)
    if protocol == "final" and episodes_per_map is not None:
        result["episodes_per_map"] = episodes_per_map
    return result


def evaluation_scenario(scenario, protocol):
    """Apply a resolved protocol without modifying training or its map schedule."""
    result = deepcopy(scenario)
    result["experiment"].update(seed=protocol["seed"], episodes=protocol["episodes"])
    result.setdefault("evaluation", {}).update(max_steps=protocol["max_steps"], target_laps=protocol["target_laps"])
    env = result["environment"]
    env["max_steps"] = protocol["max_steps"]
    if "map_bundles" in protocol:
        env["map_bundles_eval"] = list(protocol["map_bundles"])
    if "spawn" in protocol:
        env["spawn"] = deepcopy(protocol["spawn"])
    if "no_progress" in protocol:
        result["evaluation"]["no_progress"] = deepcopy(protocol["no_progress"])
    if "lineup" in protocol:
        # Keep the saved policy inputs and replace only the fixed vehicles.
        agents = {aid: cfg for aid, cfg in result["agents"].items() if is_policy_agent(cfg)}
        lineup = protocol["lineup"]
        if not isinstance(lineup, dict) or agents.keys() & lineup.keys() or any(is_policy_agent(c) for c in lineup.values()):
            raise ScenarioError("Final lineup must be a mapping of fixed vehicles")
        result["agents"] = {**agents, **deepcopy(lineup)}
        env.update(physical_agent_ids=list(result["agents"]), n_agents=len(result["agents"]),
                   trainable_agents=list(agents), fixed_policy_agents=list(lineup))
        env.pop("agent_teams", None)
    if "agent_teams" in protocol:
        env["agent_teams"] = deepcopy(protocol["agent_teams"])
    for aid, patch in protocol.get("opponents", {}).items():
        result["agents"][aid].update(deepcopy(patch))
    if ("episodes_per_map" in protocol or protocol.get("require_map_coverage") or
            (protocol["name"] == "final" and "map_bundles" in (result["evaluation"].get("final_test") or {}))):
        env.update(map_cycle="per_episode", map_pick="round_robin", epoch_shuffle=False)
    elif protocol["name"] == "selection" and result.get("protocol") == "ppo-unified-v1":
        env["epoch_shuffle"] = False
    if "lineup" in protocol or "agent_teams" in protocol or "opponents" in protocol:
        from core.scenario import validate_scenario
        validate_scenario(result)
    return result


def selection_coverage(record):
    """Return ordered assignments and terminal counts for either journal format."""
    if "episode_results" in record:
        rows = record["episode_results"]
        return ([r.get("seed") for r in rows], [r.get("map_id") for r in rows],
                dict(Counter(str(a.get("terminal_reason")) for r in rows for a in r.get("agents", {}).values())))
    protocol = record["evaluation_protocol"]
    return protocol["seeds"], protocol["map_ids"], record["terminal_reasons"]


def evaluation_workers(config):
    count = (config.get("evaluation") or {}).get("workers", 1)
    if type(count) is not int or count < 1:
        raise ValueError("evaluation.workers must be a positive integer")
    if count > 1:
        exp = config["experiment"]
        hierarchy = config.get("hierarchical", {})
        if hierarchy.get("enabled"):
            skills = hierarchy.get("bank", {}).get("skills", [])
            if (not skills or any(not s.get("sha256") for s in skills)
                    or hierarchy.get("selector", {}).get("type", "learned") != "learned"):
                raise ValueError("Parallel hierarchical selection needs a learned policy and a pinned bank")
        if (not exp.get("async_evaluation") or exp.get("async_evaluation_device", "cpu") != "cpu"
                or exp.get("distributed")
                or config.get("diagnostics", {}).get("evaluation_traces")
                or not any(a.get("algorithm") == "ppo" for a in config.get("agents", {}).values())):
            raise ValueError("Parallel selection requires non-distributed asynchronous CPU PPO without routing traces")
    return count


def selection_reserve(config, reserved):
    count = evaluation_workers(config)
    if not config["experiment"].get("async_evaluation"):
        return reserved
    # The original reservation includes the learner and one background process.
    # That process becomes the coordinator when the episode pool is enabled.
    return max(reserved, config["experiment"].get("torch_threads", 1) + 1) + (count if count > 1 else 0)
