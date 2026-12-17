"""Algorithm configuration and supported training experiment validation."""
from dataclasses import dataclass
from typing import Any, Dict

from core.scenario import ScenarioError
from core.agent_builder import fixed_controller_names
from core.agent_roles import is_policy_agent
from loggers.metric_policy import TrainingLogPolicy
from training.evaluation_config import resolve_evaluation_protocol


POLICY_ALGORITHMS = frozenset({"ppo", "mappo"})

# Supported optional profiling inputs, including older/frozen configurations
# that predate their Hydra defaults. Keep validation and sweep preflight aligned.
PROFILING_DEFAULTS = dict(
    measure_services=False, measure_stages=False, measure_collector_startup=False,
    measure_cuda_sync=False, measure_mpc=False, measure_hybrid=False,
    profiling_detail_samples=0, profiling_warmup_updates=1,
)


def profiling_options(experiment, **overrides):
    if unknown := overrides.keys() - PROFILING_DEFAULTS.keys():
        raise TypeError(f"Unknown profiling options: {sorted(unknown)}")
    options = {key: overrides.get(key, experiment.get(key, default))
               for key, default in PROFILING_DEFAULTS.items()}
    for name, default in PROFILING_DEFAULTS.items():
        if type(default) is bool and type(options[name]) is not bool:
            raise ValueError(f"experiment.{name} must be boolean")
    samples = options["profiling_detail_samples"]
    if type(samples) is not int or not 0 <= samples <= 32:
        raise ValueError("experiment.profiling_detail_samples must be an integer in [0, 32]")
    warmup = options["profiling_warmup_updates"]
    if type(warmup) is not int or warmup < 0:
        raise ValueError("experiment.profiling_warmup_updates must be a nonnegative integer")
    return options


@dataclass(frozen=True)
class CollectionConfig:
    """Local worker layout. Frame targets and configured worker counts are global."""
    workers: int
    envs_per_worker: int = 1
    backend: str = "process"
    world_size: int | None = None

    def __post_init__(self):
        for name, value in (("parallel_envs", self.workers), ("envs_per_worker", self.envs_per_worker)):
            if type(value) is not int or value < 1:
                raise ValueError(f"experiment.{name} must be a positive integer")
        if self.backend not in ("process", "centralized"):
            raise ValueError("experiment.collection_backend must be process or centralized")

    @classmethod
    def resolve(cls, experiment, distributed=None):
        workers = experiment.get("parallel_envs", 1)
        envs = experiment.get("envs_per_worker", 1)
        backend = experiment.get("collection_backend", "process")
        if distributed:
            workers = distributed.layout(workers, envs, experiment.get("torch_threads", 1))
        return cls(workers, envs, backend, distributed.world_size if distributed else None)

    def inference_device(self, learner, requested):
        from utils.torch_io import resolve_collection_device
        return resolve_collection_device(requested, learner.device, self.workers, self.envs_per_worker,
                                         self.backend, distributed=self.world_size is not None)

    @property
    def slots(self):
        return self.workers * self.envs_per_worker

    @property
    def centralized(self):
        return self.backend == "centralized"

    @property
    def process(self):
        return self.slots > 1 or self.centralized or self.world_size is not None

    def rank_frames(self, frames):
        ranks = self.world_size or 1
        return (frames + ranks - 1) // ranks

    def effective_frames(self, frames):
        return (self.rank_frames(frames) + self.slots - 1) // self.slots * self.slots


MAPPO_DEFAULTS: Dict[str, str] = {
    "actor_mode": "shared",
    "reward_mode": "team_shared",
    "critic_mode": "shared_team",
    "team_reward_reduction": "mean",
}


def resolve_mappo_config(scenario: Dict[str, Any]) -> Dict[str, str]:
    """Return the normalized MAPPO reward/critic experiment contract."""
    raw = scenario.get("mappo", {}) or {}
    if not isinstance(raw, dict):
        raise ScenarioError("'mappo' must be a dictionary when provided.")
    unknown = sorted(set(raw) - set(MAPPO_DEFAULTS))
    if unknown:
        raise ScenarioError(f"Unknown MAPPO config field(s): {unknown}.")
    config = dict(MAPPO_DEFAULTS)
    config.update({key: str(value).strip().lower() for key, value in raw.items()})
    return config


def validate_training_scenario(scenario):
    """Validate learner eligibility after the task configuration is validated."""
    fixed_algos = set(fixed_controller_names())
    known_algos = POLICY_ALGORITHMS | fixed_algos
    experiment = scenario["experiment"]
    environment = scenario["environment"]
    agents = scenario["agents"]
    if type(experiment.get("distributed", False)) is not bool:
        raise ScenarioError("experiment.distributed must be boolean")
    try:
        CollectionConfig.resolve(experiment)
        profiling_options(experiment)
        TrainingLogPolicy(scenario)
    except ValueError as error:
        raise ScenarioError(str(error)) from error
    from agents.common.compilation import resolve_compile_config
    from agents.common.optimization import OnPolicyOptimizationSettings
    from training.algorithms import resolve_training_params
    for agent_cfg in agents.values():
        algorithm = agent_cfg.get("algorithm")
        if algorithm in POLICY_ALGORITHMS:
            settings = OnPolicyOptimizationSettings()
            settings.algorithm = algorithm
            try:
                settings.configure_optimization(resolve_training_params(agent_cfg, scenario))
            except (ValueError, TypeError) as exc:
                raise ScenarioError(str(exc)) from exc
    for params in [scenario.get("training_defaults", {}),
                   *(cfg.get("params", {}) for cfg in agents.values())]:
        try:
            resolve_compile_config(params.get("compile_networks", False))
        except ValueError as exc:
            raise ScenarioError(str(exc)) from exc
        value = params.get("collection_device")
        if value is not None and (not isinstance(value, str) or (
                value not in {"cpu", "cuda"} and not (
                    value.startswith("cuda:") and value[5:].isdigit()))):
            raise ScenarioError("collection_device must be cpu, cuda, cuda:<index>, or null")
    # Reject old execution options even when their value requested one worker.
    removed = {"num_envs", "num_workers", "rollout_steps_per_env", "collector",
               "terminal_recent_episodes", "terminal_every_updates",
               "terminal_diagnostic_every_updates", "terminal_episode_detail"}
    wandb_logging = (scenario.get("wandb", {}).get("logging") or {})
    blocks = [("experiment", experiment),
              ("evaluation", scenario.get("evaluation", {})),
              ("training_defaults", scenario.get("training_defaults", {})),
              ("logging", scenario.get("logging", {})),
              ("wandb.logging", wandb_logging),
              ("wandb.logging.groups", wandb_logging.get("groups", {}))]
    blocks.extend((f"agents.{aid}.params", cfg.get("params", {}))
                  for aid, cfg in agents.items() if isinstance(cfg, dict))
    unsupported = [f"{path}.{key}" for path, block in blocks for key in (block or {})
                   if key in removed or key.startswith(("worker_", "collector_"))]
    if unsupported:
        raise ScenarioError("Unsupported parallel setting(s): " + ", ".join(sorted(unsupported))
                            + ". Use experiment.parallel_envs for synchronous training "
                              "and n_steps for the global learner sample target.")
    if "evaluation_only" in experiment and not isinstance(experiment["evaluation_only"], bool):
        raise ScenarioError("experiment.evaluation_only must be boolean.")
    checkpoint = experiment.get("checkpoint")
    if checkpoint is not None and (not isinstance(checkpoint, str) or not checkpoint.strip()):
        raise ScenarioError("'experiment.checkpoint' must be a nonempty path string or null.")
    total_steps = experiment.get("total_steps")
    if total_steps is not None and (isinstance(total_steps, bool)
            or not isinstance(total_steps, int) or total_steps <= 0):
        raise ScenarioError("'experiment.total_steps' must be a positive integer or null.")
    stop_after_steps = experiment.get("stop_after_steps")
    if stop_after_steps is not None:
        if type(stop_after_steps) is not int or stop_after_steps <= 0:
            raise ScenarioError("'experiment.stop_after_steps' must be a positive integer or null.")
        if total_steps is None:
            raise ScenarioError("'experiment.stop_after_steps' requires experiment.total_steps.")
    if experiment.get("ppo_backend", "torchrl") != "torchrl":
        raise ScenarioError("Legacy PPO backends have been removed; experiment.ppo_backend must be torchrl")
    if experiment.get("mappo_backend", "torchrl") != "torchrl":
        raise ScenarioError("Legacy MAPPO backends have been removed; experiment.mappo_backend must be torchrl")

    if scenario.get("evaluation"):
        selection = resolve_evaluation_protocol(scenario, "selection")
        relative = (environment.get("lap_counting") or {}).get("relative")
        if relative and environment.get("epoch_shuffle"):
            maps = scenario["maps"]
            train, validation, test = (maps[k] for k in ("train", "selection", "final_test"))
            if (len(set(train + validation + test)) != len(train + validation + test)
                    or environment["map_bundles_train"] != train
                    or not set(selection["map_bundles"]) <= set(validation)):
                raise ScenarioError("Overlapping or inconsistent randomized training and evaluation splits")
        if experiment.get("require_p0_pin") and (
                scenario["adaptation"]["mode"] != "lora" or selection["episodes"] > 100):
            raise ScenarioError("Behavioral specialists require LoRA and at most 100 selection cases")
        if relative or experiment.get("require_p0_pin"):
            rollout = scenario["training_defaults"]["n_steps"]
            if not total_steps or total_steps % rollout or scenario["evaluation"]["every_steps"] % rollout or any(
                    step % rollout for step in scenario["checkpoint"]["milestones"]):
                raise ScenarioError("Behavioral budgets, evaluations and milestones must align with PPO updates")

    for agent_id, agent_cfg in agents.items():
        algo = str(agent_cfg["algorithm"]).strip().lower()
        if algo not in known_algos:
            raise ScenarioError(
                f"Agent '{agent_id}' has unknown algorithm '{algo}'. "
                f"Known RL algorithms: {sorted(POLICY_ALGORITHMS)}. "
                f"Known fixed controllers: {sorted(fixed_algos)}."
            )

        if agent_cfg.get("role") in {"attacker", "defender"}:
            raise ScenarioError("Attacker/defender roles are unsupported for completion experiments")

        explicit = agent_cfg.get("trainable")
        if not isinstance(explicit, bool):
            raise ScenarioError(f"Agent '{agent_id}' trainable must be a boolean.")
        if explicit != (algo in POLICY_ALGORITHMS):
            raise ScenarioError(
                f"Agent '{agent_id}': algorithm '{algo}' does not support trainable={explicit}. "
                "PPO/MAPPO are trainable; fixed opponents use a fixed controller."
            )

    trainable_ids = [aid for aid, cfg in agents.items() if is_policy_agent(cfg)]
    trainable_algos = {
        str(agents[aid]["algorithm"]).strip().lower() for aid in trainable_ids
    }
    if len(trainable_algos) > 1:
        raise ScenarioError("Mixed trainable algorithms are unsupported; use one PPO agent or a MAPPO team.")
    if trainable_algos == {"ppo"} and len(agents) != 1:
        raise ScenarioError("PPO completion experiments require one vehicle")
    if experiment.get("ppo_backend") == "torchrl":
        if trainable_algos != {"ppo"}:
            raise ScenarioError("The TorchRL PPO backend requires one PPO learner")
    if experiment.get("mappo_backend") == "torchrl":
        if trainable_algos != {"mappo"}:
            raise ScenarioError("The TorchRL MAPPO backend requires MAPPO learners")
    evaluation = scenario.get("evaluation", {})
    async_evaluation = experiment.get("async_evaluation", False)
    if type(async_evaluation) is not bool:
        raise ScenarioError("experiment.async_evaluation must be boolean")
    eval_device = experiment.get("async_evaluation_device", "cpu")
    if not isinstance(eval_device, str) or (eval_device not in {"cpu", "cuda"} and not (
            eval_device.startswith("cuda:") and eval_device[5:].isascii() and eval_device[5:].isdigit())):
        raise ScenarioError("experiment.async_evaluation_device must be cpu, cuda or cuda:<index>")
    if async_evaluation and (trainable_algos != {"ppo"} or not evaluation.get("enabled")
                             or evaluation.get("every_steps") is None):
        raise ScenarioError("Asynchronous evaluation requires PPO and enabled step-based checkpoint evaluation")
    evaluation_strategy = evaluation.get("selection_strategy")
    if environment.get("section"):
        if trainable_algos != {"ppo"} or evaluation_strategy != "handoff":
            raise ScenarioError("Section training requires solo PPO with handoff selection")
    elif evaluation_strategy is not None:
        supported = {"team_completion"} if trainable_algos == {"mappo"} else {"completion_progress", "lap_time", "clean_progress", "clean_progress_time"}
        if evaluation_strategy not in supported:
            raise ScenarioError(f"Unsupported evaluation selection strategy for {sorted(trainable_algos)}: {evaluation_strategy}")
    if total_steps is not None and trainable_algos not in ({"ppo"}, {"mappo"}):
        raise ScenarioError("A total_steps budget requires PPO or MAPPO.")
    torch_threads = experiment.get("torch_threads", 1)
    if isinstance(torch_threads, bool) or not isinstance(torch_threads, int) or torch_threads < 1:
        raise ScenarioError("'experiment.torch_threads' must be a positive integer.")
    if trainable_algos == {"mappo"}:
        if len(trainable_ids) != 2 or len(agents) != 4:
            raise ScenarioError("MAPPO completion experiments require two learners and two fixed opponents")
        mappo = resolve_mappo_config(scenario)
        if mappo["actor_mode"] not in {"shared", "independent"}:
            raise ScenarioError("mappo.actor_mode must be shared or independent")
        if (mappo["reward_mode"] != "team_shared" or mappo["critic_mode"] != "shared_team"
                or mappo["team_reward_reduction"] != "mean"):
            raise ScenarioError("MAPPO completion requires team_shared rewards, shared_team critic and mean reduction")
        reference_id = trainable_ids[0]
        params = {**scenario.get("training_defaults", {}), **agents[reference_id].get("params", {})}
        if "adapter_transfer" in params:
            raise ScenarioError("adapter_transfer is unsupported; use pretrained_actor_checkpoint for PPO actor transfer")
        if not isinstance(params.get("require_pretrained_actor", False), bool):
            raise ScenarioError("require_pretrained_actor must be boolean")
        lora = params.get("lora")
        if lora is not None and (not isinstance(lora, dict)
                or mappo["actor_mode"] != "shared" or lora.get("mode") != "per_agent"):
            raise ScenarioError("LoRA completion experiments require a shared actor with per_agent adapters")
        if (params.get("team_return_mode") != "joint"
                or int(environment.get("action_repeat", 1)) != 1
                or environment.get("episode_termination", {}).get("mode") not in {"all_agents", "all_trainable"}):
            raise ScenarioError("MAPPO completion requires joint team returns, action_repeat=1 and all_agents/all_trainable termination")
        reference = agents[reference_id]
        for agent_id in trainable_ids[1:]:
            for field in ("observation", "reward", "params", "action_constraints"):
                if agents[agent_id].get(field, {}) != reference.get(field, {}):
                    raise ScenarioError(f"MAPPO completion learners require identical {field} config; {reference_id} and {agent_id} differ")


