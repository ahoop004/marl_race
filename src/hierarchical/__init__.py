"""Frozen driving skills and duration-aware hierarchical racing."""
from sys import float_info


def decision_cost(hierarchy):
    """Resolve the optional cost shared by task execution and checkpoint recovery."""
    regularization = hierarchy.get("regularization", {})
    if not isinstance(regularization, dict):
        raise ValueError("hierarchical.regularization must be a mapping")
    cost = regularization.get("decision_cost", 0)
    if type(cost) not in (int, float) or not 0 <= cost <= float_info.max:
        raise ValueError("hierarchical.regularization.decision_cost must be finite and nonnegative")
    if cost and (not hierarchy.get("enabled", True)
                 or hierarchy.get("selector", {}).get("type", "learned") != "learned"):
        raise ValueError("Decision cost requires enabled hierarchical routing with a learned selector")
    return float(cost)


def high_level_reward_contract(hierarchy):
    cost = decision_cost(hierarchy)
    if cost:
        return {"decision_cost": cost, "convention": "discounted_ll_sum_minus_cost_at_macro_start_v1"}
    return None
