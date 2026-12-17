"""Training output policy and destination-specific dashboard filters."""
from fnmatch import fnmatchcase

from training.evaluation_config import EVALUATION_STRATEGIES


class TrainingLogPolicy:
    """Resolve optional training outputs independently of selection and recovery."""

    _telemetry_prefixes = ("perf/workers/", "perf/ranks/", "perf/worker_")
    _routing = {"specialists", "switches", "duration", "routing_entropy", "composition", "geometry"}
    _progress = {
        "train/environment_steps", "train/physics_steps", "train/agent_steps",
        "train/updates", "train/completed_episodes", "train/optimizer_steps_total",
        "perf/elapsed_seconds", "perf/environment_steps_per_second",
    }

    def __init__(self, scenario):
        settings = scenario.get("logging", {})
        if not isinstance(settings, dict):
            raise ValueError("logging must be a mapping")
        profile = settings.get("profile", "standard")
        if profile not in ("off", "minimal", "standard", "detailed", "debug"):
            raise ValueError("logging.profile must be off, minimal, standard, detailed or debug")
        self.every_updates = settings.get("every_updates", 1)
        if type(self.every_updates) is not int or self.every_updates < 1:
            raise ValueError("logging.every_updates must be a positive integer")
        self.enabled = profile != "off"
        self.minimal = profile == "minimal"
        self.debug = profile == "debug"

        def option(name, default, options=settings):
            value = options.get(name)
            if value is not None and type(value) is not bool:
                path = "logging" if options is settings else "logging.groups"
                raise ValueError(f"{path}.{name} must be boolean or null")
            return self.enabled and (default if value is None else value)

        self.episodes = option("episodes", profile in ("detailed", "debug") or settings.get("csv_exports", False))
        self.physics = option("physics_episodes", self.debug)
        wandb = scenario.get("wandb", {})
        dashboard = wandb.get("logging") or {}
        custom = dashboard.get("metrics") or {}
        rules = custom if isinstance(custom, dict) else dict.fromkeys(custom, True)
        groups = dashboard.get("groups", {})
        requested = (dashboard.get("profile") == "debug" or dashboard.get("episode_details")
                     or groups.get("reward_components")
                     or any(key.startswith("episode/") and value for key, value in rules.items()))
        self.wandb_episodes = bool(wandb.get("enabled") and wandb.get("mode") != "disabled"
                                   and groups.get("train", True) and option("episodes", self.episodes or requested))
        self.details = self.episodes or self.wandb_episodes
        self.reward_components = self.episodes or (self.wandb_episodes and
            groups.get("reward_components", self.debug or dashboard.get("profile") == "debug"))
        self.hierarchy_details = self.episodes or (self.wandb_episodes and (
            not rules or any(key.startswith(("episode/hierarchical/", "episode/composition/",
                                           "episode/duration/", "episode/regularization/", "episode/*"))
                             and value for key, value in rules.items())))
        self.aggregate = self.enabled and not self.minimal
        experiment = scenario.get("experiment", {})
        profiling = experiment.get("measure_stages") or experiment.get("measure_collector_startup", False)
        self.telemetry = option("telemetry", self.debug or profiling)
        self.worker_timing = bool(scenario.get("logging", {}).get("worker_timing"))
        self.episode_update_metrics = settings.get("episode_update_metrics", False)
        overrides = settings.get("groups", {})
        defaults = dict.fromkeys(self._routing, self.debug or (
            not self.minimal and scenario.get("diagnostics", {}).get("training_aggregates", False)))
        defaults.update(agents=self.debug, team=self.debug, curriculum=not self.minimal,
                        adaptation=not self.minimal, learning_rate=not self.minimal)
        if not isinstance(overrides, dict) or overrides.keys() - defaults.keys():
            raise ValueError("logging.groups must be a mapping of known training metric groups")
        self.groups = {name for name, default in defaults.items() if option(name, default, overrides)}
        self.routing = self.groups & self._routing
        self.learner_metrics = self.enabled and not self.minimal
        self.composition = option("composition", self.episodes or "composition" in self.groups, overrides)
        self.agent_metrics = bool(self.groups & {"agents", "team"})

    def update_metrics(self, metrics):
        if not self.enabled:
            return {}

        def include(key):
            if key.startswith(self._telemetry_prefixes):
                return self.telemetry
            if key.startswith(("cl/", "perf/cl_")):
                return "curriculum" in self.groups
            if key.endswith("/learning_rate"):
                return "learning_rate" in self.groups
            if key.startswith("train/routing/"):
                return bool(self.routing)
            if key.startswith("train/composition/"):
                return self.composition
            if key.startswith(("train/duration/", "train/optimizer_entropy/", "train/distribution_entropy")):
                name = key.rsplit("/", 1)[-1]
                group = "duration" if "duration" in name or "/joint/" in key else "routing_entropy"
                return group in self.groups
            return self.learner_metrics or key in self._progress
        return {key: value for key, value in metrics.items()
                if include(key) and (value is None or isinstance(value, (str, int, float, bool)))}


AXES = {
    "episode": "episode/environment_steps",
    "train": "train/environment_steps",
    "perf": "train/environment_steps",
    "eval": "eval/environment_steps",
    "cl": "cl/global_steps",
    "adaptation": "eval/environment_steps",
    "transfer": "eval/environment_steps",
}

CORE = (
    "episode/number", "episode/completion_index", "episode/episode_id",
    "episode/environment_id", "episode/environment_episode", "episode/environment_steps",
    "episode/reward", "episode/steps", "episode/lap_count", "episode/lap_time_s",
    "episode/completed", "episode/failed", "episode/timeout", "episode/net_progress_laps",
    "episode/reward/*", "episode/individual_reward/*", "episode/hierarchical/*",
    "episode/team/completion_rate", "episode/team/all_finished",
    "episode/team/failure_rate", "episode/team/timeout_rate",
    "episode/team/first_place", "episode/team/sweep", "episode/team/rank_score",
    "train/policy_loss", "train/value_loss", "train/entropy", "train/approx_kl",
    "train/optimizer_entropy/*", "train/routing/*",
    "train/distribution_entropy", "train/clip_fraction", "train/composition/*", "episode/composition/*",
    "episode/duration/*", "train/duration/*",
    "episode/regularization/*", "eval/regularization/*",
    "train/*/policy_loss", "train/*/value_loss", "train/*/entropy", "train/*/approx_kl",
    "train/learning_rate", "train/*/learning_rate", "train/kl_early_stop",
    "train/agent_steps", "train/physics_steps", "train/update_agent_samples", "train/rollout_agent_samples",
    "train/episodes/*", "train/agents/*", "train/team/*", "train/completed_episodes", "perf/elapsed_seconds",
    "train/updates", "train/optimizer_steps", "train/optimizer_steps_total",
    "train/action_std", "train/action_saturation", "train/last_checked_kl",
    "perf/end_to_end_env_steps_per_second", "perf/update_seconds",
    "perf/logging_seconds", "perf/evaluation_seconds", "perf/checkpoint_seconds",
    "perf/*_per_second", "perf/stages/*", "perf/initialization_seconds", "perf/warmup_seconds",
    "eval/completion_rate", "eval/learner_failure_rate", "eval/timeout_rate",
    "eval/collision_rate", "eval/team_collision_rate",
    "eval/mean_net_progress", "eval/mean_clean_finish_time_s", "eval/clean_finish_count",
    "eval/mean_return_ll_undiscounted", "eval/mean_return_macro_discounted_sum",
    "eval/mean_return_ll_globally_discounted", "eval/mean_return_macro_unregularized_sum",
    "eval/mean_return_macro_regularized_sum", "eval/mean_return_regularized_globally_discounted",
    "eval/mean_decision_cost_*", "eval/decision_cost_per_ll_decision",
    "eval/mean_hl_decisions", "eval/mean_ll_decisions", "eval/hl_decisions_per_*",
    "eval/mean_actual_macro_duration", "eval/mean_hl_inference_seconds_episode",
    "eval/mean_ll_inference_seconds_episode",
    "eval/race_count", "eval/evaluation_seconds", "eval/map/*/clean_completion_rate",
)
RACING = (
    "eval/win_rate", "eval/team_both_finished_rate", "eval/team_first_place",
    "eval/team_sweep", "eval/team_rank_score", "eval/team_rank_penalty_score",
    "eval/mean_valid_lap_time_s", "eval/valid_laps", "eval/fastest_valid_lap_s",
)
LAP_COMPLETION = (
    "eval/mean_valid_lap_time_s", "eval/valid_laps", "eval/fastest_valid_lap_s",
    "eval/team_both_finished_rate",
)
class MetricPolicy:
    def __init__(self, config=None, scenario=None):
        self.config = config or {}
        scenario = scenario or {}
        profile = self.config.get("profile", "auto")
        if profile not in {"auto", "lap_completion", "racing", "debug"}:
            raise ValueError("wandb.logging.profile must be auto, lap_completion, racing, or debug")
        self.debug = profile == "debug" or scenario.get("logging", {}).get("profile") == "debug"
        self.shared_reward = scenario.get("mappo", {}).get("reward_mode") == "team_shared"
        self.finite_training = scenario.get("environment", {}).get("episode_termination", {}).get("lap_completion", True)
        self.selection_strategy = scenario.get("evaluation", {}).get("selection_strategy")
        self.lap_completion = profile == "lap_completion" or (
            profile == "auto" and
            self.selection_strategy in EVALUATION_STRATEGIES)
        # Attribution is scalar-only and opt-in; disabled runs keep their usual
        # dashboard selection. Explicit user allowlists still take precedence.
        profiling = (("perf/boundaries/*", "perf/workload/*", "perf/profiling/*")
                     if scenario.get("experiment", {}).get("measure_stages", False) else ())
        continual = ("cl/*", "eval/cl/*", "perf/cl_*") if scenario.get("continual") else ()
        async_eval = (("eval/evaluation_*",)
                      if scenario.get("experiment", {}).get("async_evaluation") else ())
        patterns = (*CORE, *profiling, *continual, *async_eval, *(LAP_COMPLETION if self.lap_completion else RACING))
        if scenario.get("experiment", {}).get("restore_workers", False):
            patterns += ("train/physics_steps", "train/explained_variance",
                         "train/map/*", "eval/map/*", "eval/best_*",
                         "eval/policy_version", "eval/clean_completion_rate", "eval/earned_normalized_progress",
                         "eval/successful_lap_time_s")
        if scenario.get("experiment", {}).get("group_map_metrics"):
            patterns = tuple(p for p in patterns if not p.startswith("eval/map/"))
        if self.selection_strategy == "handoff":
            patterns += ("eval/handoff_*", "eval/section_completion_rate", "eval/normalized_progress",
                         "eval/successful_traversal_time_s", "eval/terminal_reason_counts/*", "eval/invalid_spawn_count")
        if scenario.get("adaptation", {}).get("mode") in ("lora", "full_finetune"):
            patterns += ("adaptation/*", "transfer/*")
        self._names = set(patterns)
        self._patterns = tuple(pattern for pattern in patterns if "*" in pattern)

    def group_enabled(self, group):
        groups = self.config.get("groups", {})
        default = self.debug or group != "reward_components"
        return bool(groups.get(group, default))

    def accepts(self, key):
        namespace = key.split("/", 1)[0]
        group = {"episode": "train", "perf": "performance"}.get(namespace, namespace)
        if not self.group_enabled(group):
            return False
        components = "reward_component" in key
        if components and not self.group_enabled("reward_components"):
            return False
        allowlist = self.config.get("metrics")
        if allowlist is not None:
            rules = allowlist if isinstance(allowlist, dict) else dict.fromkeys(allowlist, True)
            matches = [bool(value) for pattern, value in rules.items() if fnmatchcase(key, pattern)]
            return bool(matches) and all(matches)
        if self.debug or components:
            return True
        if self.lap_completion and (key.startswith(("episode/reward/", "episode/individual_reward/"))
                or key in {"episode/team/first_place", "episode/team/sweep", "episode/team/rank_score"}):
            return False
        if self.shared_reward and key.startswith("episode/reward/"):
            return False
        if not self.finite_training and key in {
                "episode/completed", "episode/team/completion_rate", "episode/team/all_finished",
                "episode/team/first_place", "episode/team/sweep", "episode/team/rank_score"}:
            return False
        if self.selection_strategy == "lap_time" and key in {
                "eval/offtrack_error_m_s_per_lap", "eval/boundary_violation_lap_rate"}:
            return True
        return key in self._names or any(fnmatchcase(key, pattern) for pattern in self._patterns)

    def filter(self, metrics):
        axes = set(AXES.values())
        selected = {key: value for key, value in metrics.items()
                    if key not in axes and self.accepts(key)}
        # Keep the x-axis with an allowed measurement, even under an allowlist.
        # Disabled groups never generate axis-only W&B events.
        for key in tuple(selected):
            axis = AXES.get(key.split("/", 1)[0])
            if axis in metrics:
                selected[axis] = metrics[axis]
        return selected
