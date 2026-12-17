"""Optional training and selection output to local logs and W&B."""
from __future__ import annotations

from collections import Counter, deque
from pathlib import Path
from typing import TYPE_CHECKING, Deque, Dict

import numpy as np

from loggers.console import ConsoleLogger
from loggers.lap_completion import episode_lap_summary
from loggers.wandb_logger import WandbLogger
from metrics.racing_eval import training_episode_means
from training.contracts import TrainingHook

if TYPE_CHECKING:
    from loggers.csv_logger import CSVLogger


class ConsoleHook(TrainingHook):
    """Logs per-episode stats to the console."""
    service_name = "logging"

    def __init__(
        self,
        logger: ConsoleLogger,
        summary_every: int = 25,
        lap_completion: bool = False,
    ) -> None:
        self._log = logger
        self._summary_every = max(1, summary_every)
        self._rewards: Deque[float] = deque(maxlen=summary_every)
        self._outcomes: Deque[str] = deque(maxlen=self._summary_every)
        self._agent_outcomes: Dict[str, Deque[str]] = {}
        self._lap_completion = lap_completion

    def on_episode_end(self, episode: int, reward: float, info: Dict, metrics: Dict) -> None:
        self._rewards.append(reward)
        outcome = info.get("outcome", "?") if isinstance(info, dict) else "?"
        self._outcomes.append(str(outcome))

        agent_outcomes = metrics.get("agent_outcomes") if isinstance(metrics, dict) else None
        if isinstance(agent_outcomes, dict):
            for aid, agent_outcome in agent_outcomes.items():
                self._agent_outcomes.setdefault(aid, deque(maxlen=self._summary_every)).append(
                    str(agent_outcome)
                )
        agent_terminal_reasons = (
            metrics.get("agent_terminal_reasons") if isinstance(metrics, dict) else None
        )

        mean_r = np.mean(self._rewards) if self._rewards else 0.0
        laps, lap_time, outcomes = episode_lap_summary(info, metrics)
        laps_text = "n/a" if laps is None else f"{laps:g}"
        time_text = "n/a" if lap_time is None else f"{lap_time:.2f}s"
        completion_index = metrics.get("episode/completion_index", episode)
        environment_id = metrics.get("environment_id", metrics.get("race_record", {}).get("environment_id"))
        environment_text = f"env={environment_id}  " if environment_id is not None else ""
        self._log.print_info(
            f"ep {completion_index:>6}  {environment_text}reward={reward:+.2f}  mean={mean_r:+.2f}  "
            f"laps={laps_text}  lap_time={time_text}  outcome={outcomes}")

        agent_rewards = metrics.get("agent_rewards") if isinstance(metrics, dict) else None
        if not self._lap_completion and isinstance(agent_rewards, dict) and len(agent_rewards) > 1:
            rewards_str = "  ".join(f"{aid}={r:+.2f}" for aid, r in agent_rewards.items())
            self._log.print_info(f"  agent rewards: {rewards_str}")
            if isinstance(agent_terminal_reasons, dict):
                terminal_str = "  ".join(
                    f"{aid}={reason or 'active'}"
                    for aid, reason in agent_terminal_reasons.items()
                )
                self._log.print_info(f"  terminal reasons: {terminal_str}")
            individual_rewards = metrics.get("agent_individual_rewards")
            if metrics.get("reward_mode") == "team_shared" and isinstance(individual_rewards, dict):
                individual_str = "  ".join(
                    f"{aid}={r:+.2f}" for aid, r in individual_rewards.items()
                )
                self._log.print_info(f"  individual reward signals: {individual_str}")

        if (completion_index + 1) % self._summary_every == 0 and self._outcomes:
            if self._lap_completion and len(self._agent_outcomes) > 1:
                counts = Counter(value for outcomes in self._agent_outcomes.values() for value in outcomes)
                self._log.print_info(f"  learner outcomes (last {len(self._rewards)} episodes): {dict(counts)}")
                return
            counts = Counter(self._outcomes)
            self._log.print_info(f"  outcomes (last {self._summary_every}): {dict(counts)}")
            for aid, outcomes in self._agent_outcomes.items():
                if len(self._agent_outcomes) == 1:
                    break
                agent_counts = Counter(outcomes)
                self._log.print_info(f"    {aid} outcomes: {dict(agent_counts)}")

    def on_update(self, metrics: Dict[str, float]) -> None:
        if not getattr(self._log, "verbose", True):
            return
        summary = "".join(f"  {key.removeprefix('train/episodes/')}={value:.4g}"
                          for key, value in metrics.items()
                          if key.startswith("train/episodes/") and isinstance(value, (int, float)))
        self._log.print_info(
            f"update {metrics['train/updates']}  "
            f"environment_steps={metrics['train/environment_steps']}  "
            f"physics_steps={metrics['train/physics_steps']}  "
            f"learner_samples={metrics['train/agent_steps']}  "
            f"episodes={metrics['train/completed_episodes']}  "
            f"optimizer_steps={metrics['train/optimizer_steps_total']}{summary}")

    def on_training_end(self) -> None:
        trainer = getattr(self, "_trainer", None)
        if trainer is not None:
            progress = trainer.checkpoint_progress()
            self._log.print_info("Training stopped: " + "  ".join(
                f"{key}={value}" for key, value in progress.items() if key != "next_episode"))


class WandbHook(TrainingHook):
    """Log completed episode facts without requesting per-step transitions."""

    requires_transition_record = False
    service_name = "logging"

    def __init__(self, wandb_logger: WandbLogger) -> None:
        self._wandb = wandb_logger
        self._update = 0

    def on_episode_end(self, episode: int, reward: float, info: Dict, metrics: Dict) -> None:
        should_log = getattr(self._wandb, "should_log", lambda group: True)
        if not should_log("train"):
            return
        race = metrics.get("race_record", {})
        learners = {aid: facts for aid, facts in race.get("agents", {}).items()
                    if facts["team"] == "trainable"}
        log = {"episode/reward": reward, "episode/number": episode}
        log.update({f"episode/{key}": value for key, value in metrics.items()
                    if key.startswith(("hierarchical/", "composition/", "duration/", "regularization/"))
                    and isinstance(value, (int, float))})
        if "episode/completion_index" in metrics:
            log["episode/completion_index"] = metrics["episode/completion_index"]
        for key in ("episode_id", "environment_id", "environment_episode"):
            value = metrics.get(key, race.get(key))
            if value is not None:
                log[f"episode/{key}"] = value
        log.update({key.replace("train/", "episode/"): value for key, value in metrics.items() if key in {
            "train/environment_steps", "train/physics_steps", "train/agent_steps",
            "train/completed_episodes", "train/updates", "train/optimizer_steps_total"}})
        for key in ("outcome", "map_bundle"):
            value = info.get(key)
            if value is not None:
                log[f"episode/{key}"] = value
        if race.get("map_id") is not None:
            log["episode/map_bundle"] = race["map_id"]
        laps, lap_time, _ = episode_lap_summary(info, metrics)
        for name, value in (
            ("steps", metrics.get("episode_steps")), ("lap_count", laps),
            ("lap_time_s", lap_time),
            ("net_progress_laps", race.get("mean_net_progress_laps")),
        ):
            if value is not None:
                log[f"episode/{name}"] = value

        agent_rewards = metrics.get("agent_rewards", {})
        agent_outcomes = metrics.get("agent_outcomes", {})
        terminal_reasons = metrics.get("agent_terminal_reasons", {})
        multi = len(learners or agent_rewards or agent_outcomes) > 1
        if multi:
            for aid, value in agent_rewards.items():
                log[f"episode/reward/{aid}"] = value
            if metrics.get("reward_mode") == "team_shared":
                for aid, value in metrics.get("agent_individual_rewards", {}).items():
                    log[f"episode/individual_reward/{aid}"] = value
            for name in ("agent_outcomes", "agent_terminal_reasons", "agent_finish_positions", "agent_lap_counts"):
                for aid, value in metrics.get(name, {}).items():
                    if value is not None:
                        log[f"episode/{name.removeprefix('agent_')}/{aid}"] = value
        outcomes = list(agent_outcomes.values()) or [info.get("outcome")]
        reasons = list(terminal_reasons.values()) or [info.get("terminal_reason")]
        if multi:
            log["episode/team/completion_rate"] = sum(v == "finished" for v in outcomes) / len(outcomes)
            log["episode/team/all_finished"] = float(all(v == "finished" for v in outcomes))
            log["episode/team/failure_rate"] = sum(v in {"collision", "track_boundary"} for v in reasons) / len(reasons)
            log["episode/team/timeout_rate"] = sum(v == "time_limit" for v in reasons) / len(reasons)
            for key in ("first_place", "sweep", "rank_score"):
                if race.get(key) is not None:
                    log[f"episode/team/{key}"] = race[key]
        else:
            log["episode/completed"] = float(outcomes[0] == "finished")
            log["episode/failed"] = float(reasons[0] in {"collision", "track_boundary"}
                                           or outcomes[0] in {"self_crash", "collision", "track_boundary"})
            log["episode/timeout"] = float(reasons[0] == "time_limit" or outcomes[0] == "timeout")
            if getattr(self._wandb, "logging_config", {}).get("episode_details"):
                facts = next(iter(learners.values()), {})
                log["episode/no_progress"] = float(reasons[0] == "no_progress")
                log["episode/collision"] = float(facts.get("collision_dnf", reasons[0] == "collision"))
                log["episode/track_limit"] = float(facts.get("boundary_dnf", reasons[0] == "track_boundary"))
                if facts.get("mean_speed_m_s") is not None:
                    log["episode/mean_speed_m_s"] = facts["mean_speed_m_s"]
        if should_log("reward_components"):
            totals: Dict[str, float] = {}
            for aid, facts in learners.items():
                for component, value in facts.get("reward_components", {}).items():
                    log[f"episode/reward_component/{component}/{aid}"] = value
                    totals[component] = totals.get(component, 0.) + value
            if multi:
                for component, total in totals.items():
                    log[f"episode/reward_component_mean/{component}"] = total / len(learners)
            for component, value in race.get("team_reward_components", {}).items():
                log[f"episode/team_reward_component/{component}"] = value
        self._wandb.log_metrics(log)

    def on_update(self, metrics: Dict[str, float]) -> None:
        self._update += 1
        self._wandb.log_metrics({"train/updates": self._update, **metrics})

    def on_training_end(self) -> None:
        trainer = getattr(self, "_trainer", None)
        if trainer is not None:
            self._wandb.log_metrics(trainer.counter_metrics())


class CSVHook(TrainingHook):
    """Persist normal training metrics locally, independent of W&B."""
    service_name = "logging"

    def __init__(self, csv_logger: "CSVLogger") -> None:
        self._csv = csv_logger

    def on_episode_end(self, episode: int, reward: float, info: Dict, metrics: Dict) -> None:
        self._csv.log_training_episode(episode, reward, info, metrics)

    def on_update(self, metrics: Dict[str, float]) -> None:
        self._csv.log_update(metrics)

    def on_training_end(self) -> None:
        trainer = getattr(self, "_trainer", None)
        if trainer is not None:
            self._csv.save_summary({**trainer.checkpoint_progress(), **trainer.performance_metrics(),
                                   **({"mpc_profile": trainer.mpc_summary()} if trainer.measure_mpc else {}),
                                   **({"hybrid_profile": trainer.hybrid_summary()} if trainer.measure_hybrid else {})})
        self._csv.close()


class TrainingLogHook(TrainingHook):
    """Publish one update after the parent has dispatched all completed races."""

    service_name = "logging"

    def __init__(self, policy, csv_logger, console_hook, wandb_logger=None):
        self.policy = policy
        self.csv = csv_logger
        self.console = console_hook
        self.wandb = wandb_logger
        self.dashboard = WandbHook(wandb_logger) if wandb_logger and policy.wandb_episodes else None
        self.totals = Counter()
        self.routing_counts = Counter()
        self.pending = None

    def bind_trainer(self, trainer):
        self._trainer = trainer
        self.console.bind_trainer(trainer)

    def on_routing_counts(self, counts):
        self.routing_counts.update(counts)

    def on_episode_end(self, episode, reward, info, metrics):
        if self.policy.aggregate or self.policy.agent_metrics:
            self.totals.update(metrics["_episode_totals"])
        if self.policy.episodes:
            self.csv.log_training_episode(episode, reward, info, metrics)
            self.console.on_episode_end(episode, reward, info, metrics)
        if self.dashboard:
            self.dashboard.on_episode_end(episode, reward, info, metrics)

    def on_update(self, metrics):
        self.pending = metrics

    def on_checkpoint_boundary(self):
        if self.pending is not None and self.pending["train/updates"] % self.policy.every_updates == 0:
            self._publish()

    def _publish(self):
        record = self.policy.update_metrics(self.pending)
        record.update(training_episode_means(self.totals, aggregate=self.policy.aggregate))
        self.totals.clear()
        if self.routing_counts:
            from metrics.routing import summarize
            task = self._trainer.task
            hierarchy = getattr(task, "hierarchical", False)
            stats = summarize(self.routing_counts, task.bank.manifest if hierarchy else (),
                              task.action_contract.layers if hierarchy else (), groups=self.policy.routing,
                              dominant=hierarchy and not task.categorical)
            record.update({"train/routing/" + key: value for key, value in stats.items()})
            self.routing_counts.clear()
        self.pending = None
        self.csv.log_update(record)
        self.console.on_update(record)
        if self.wandb:
            self.wandb.log_metrics(record)

    def on_training_end(self):
        if self.pending is not None:
            self._publish()
        self.console.on_training_end()


class PhysicsEpisodeHook(TrainingHook):
    """Write sampled episode physics through the shared provenance logger."""
    requires_transition_record = True
    service_name = "logging"

    def __init__(self, output_dir, *, transition_records=False) -> None:
        from core.provenance import PhysicsEpisodeLog
        self.requires_transition_record = transition_records
        self._log = PhysicsEpisodeLog(output_dir)
        self.path = self._log.path

    def on_episode_start(self, metadata) -> None:
        self._log.write(metadata['episode_id'], metadata['map_id'], metadata.get('physics'))

    def on_step(self, record) -> None:
        self._log.write(record.episode_id, record.map_id, record.info.get('physics'))


def log_selection(record, summary, best, console, wandb, policy):
    """Report a completed selection after the journal and winning model are durable."""
    strategy = record["selection_strategy"]
    completed_episodes = record["training_episode"]
    environment_steps = record["environment_steps"]
    policy_version = record["policy_version"]
    is_best = record["is_best"]
    if wandb is not None:
        scalar_metrics = {
            f"eval/{key}": value
            for key, value in summary.items()
            if isinstance(value, (int, float)) and value is not None
        }
        for field in ("handoff_failure_counts", "terminal_reason_counts"):
            scalar_metrics.update({f"eval/{field}/{k}": v for k, v in summary.get(field, {}).items()})
        if completed_episodes is not None:
            scalar_metrics["eval/training_episode"] = completed_episodes
        scalar_metrics["eval/environment_steps"] = environment_steps
        if policy is None or "adaptation" in policy.groups:
            for group in ("transfer", "adaptation"):
                scalar_metrics.update({f"{group}/{k}": v for k, v in record.get(group, {}).items()})
        if strategy in ("clean_progress", "clean_progress_time"):
            scalar_metrics.update({"eval/policy_version": policy_version,
                "eval/best_clean_completion_rate": best[0], "eval/best_earned_normalized_progress": best[1]})
            for bundle, row in summary["per_map"].items():
                name = Path(bundle).parent.name or bundle
                for key in ("clean_completion_rate", "earned_normalized_progress", "successful_lap_time_s"):
                    if row[key] is not None:
                        scalar_metrics[f"eval/map/{name}/{key}"] = row[key]
        wandb.log_metrics(scalar_metrics)

    if console is not None and strategy == "handoff":
        console.print_info(f"checkpoint eval steps={environment_steps} "
                           f"handoff={summary['handoff_success_rate']:.1%} "
                           f"progress={summary['normalized_progress']:.1%} best={is_best}")
    elif console is not None and strategy in {"team_completion", "lap_time"}:
        finish = summary.get("mean_clean_finish_time_s")
        finish_text = "n/a" if finish is None else f"{finish:.2f}s"
        completion_key = "team_both_finished_rate" if strategy == "team_completion" else "completion_rate"
        lap_time = summary.get("mean_valid_lap_time_s")
        lap_text = "n/a" if lap_time is None else f"{lap_time:.2f}s"
        console.print_info(
            f"checkpoint eval races={summary.get('episodes', 0)} steps={environment_steps} "
            f"{'both_finished' if strategy == 'team_completion' else 'completion'}={summary.get(completion_key, 0):.1%} "
            f"failed={summary.get('learner_failure_rate', 0):.1%} "
            f"timeout={summary.get('timeout_rate', 0):.1%} "
            f"lap_time={lap_text} clean_finish={finish_text} "
            f"checkpoint={'saved best' if is_best else 'kept previous'}")
    elif console is not None:
        finish = summary.get("mean_clean_finish_time_s")
        finish_text = "n/a" if finish is None else f"{float(finish):.1f}"
        progress_key = {"clean_progress_time": "earned_normalized_progress", "clean_progress": "earned_normalized_progress",
                        "completion_progress": "mean_net_progress"}.get(strategy, "mean_progress")
        completion_key = "clean_completion_rate" if strategy in ("clean_progress", "clean_progress_time") else "completion_rate"
        console.print_info(
            "checkpoint eval  "
            f"episode={completed_episodes}  steps={environment_steps}  "
            f"completion={float(summary.get(completion_key, 0.0)):.1%}  "
            f"collision={float(summary.get('collision_rate', 0.0)):.1%}  "
            f"timeout={float(summary.get('timeout_rate', 0.0)):.1%}  "
            f"{progress_key}={float(summary.get(progress_key, 0.0)):.3f}  "
            f"clean_finish_s={finish_text}  best={is_best}"
        )
