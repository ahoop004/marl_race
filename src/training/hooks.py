"""Recovery and selection hooks, with the original hook imports kept public."""
from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter, deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np

from loggers.training import CSVHook, ConsoleHook, PhysicsEpisodeHook, TrainingLogHook, WandbHook, log_selection
from training.contracts import TrainingHook, transition_record_hooks
from training.evaluation_config import EVALUATION_STRATEGIES, selection_coverage

if TYPE_CHECKING:
    from loggers.console import ConsoleLogger
    from loggers.wandb_logger import WandbLogger
    from training.selection import BackgroundSelectionEvaluator

__all__ = ["TrainingHook", "transition_record_hooks", "CheckpointHook", "EvaluationCheckpointHook",
           "CSVHook", "ConsoleHook", "PhysicsEpisodeHook", "TrainingLogHook", "WandbHook"]


class _CheckpointWriter(TrainingHook):
    def __init__(self, agent, output_dir, *, provenance=None, configuration=None):
        self._agent = agent
        self._dir = Path(output_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._provenance = dict(provenance or {})
        self._configuration = dict(configuration or {})
        self._environment_steps = self._policy_version = 0
        self._trainer = None

    def _save(self, path, *, selection=None, resumable=False):
        training = self._trainer.checkpoint_state() if resumable else None
        progress = self._trainer.checkpoint_progress() if self._trainer else {
            "environment_steps": self._environment_steps, "updates": self._policy_version}
        save = self._agent.save_checkpoint
        if self._trainer is not None:
            self._trainer.measure_service("checkpoint", save, path, provenance=self._provenance,
                configuration=self._configuration, progress=progress, selection=selection, training_state=training)
        else:
            save(path, provenance=self._provenance, configuration=self._configuration,
                 progress=progress, selection=selection, training_state=training)


class CheckpointHook(_CheckpointWriter):
    """Save restart state at safe boundaries and the final policy at the budget."""
    service_name = "checkpoint"

    def __init__(self, agent, output_dir, *, provenance=None, configuration=None,
                 save_every_steps=None, save_every_updates=None):
        super().__init__(agent, output_dir, provenance=provenance, configuration=configuration)
        for name, value in (("save_every_steps", save_every_steps), ("save_every_updates", save_every_updates)):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        self._save_every_steps, self._save_every_updates = save_every_steps, save_every_updates
        self._milestones = self._configuration.get("checkpoint", {}).get("milestones", [])
        self._latest_update = 0
        self._due = False
        self._crossed = []

    def state_dict(self):
        return {"latest_update": self._latest_update}

    def load_state_dict(self, state):
        self._latest_update = state["latest_update"]

    def on_update(self, metrics):
        previous_steps, previous_updates = self._environment_steps, self._policy_version
        self._environment_steps = int(metrics["train/environment_steps"])
        self._policy_version = int(metrics["train/updates"])
        self._crossed = [step for step in self._milestones if previous_steps < step <= self._environment_steps]
        self._due |= bool(self._crossed) or any(
            cadence and current // cadence > previous // cadence
            for cadence, current, previous in (
                (self._save_every_steps, self._environment_steps, previous_steps),
                (self._save_every_updates, self._policy_version, previous_updates),
            )
        )

    def request_recovery_checkpoint(self):
        self._due = True

    def on_checkpoint_boundary(self):
        if self._due:
            self.save_recovery()

    def save_recovery(self):
        """Commit current hook state, including changes within the same update."""
        self._latest_update = self._policy_version
        self._save(self._dir / "latest.pt", resumable=True)
        for milestone in self._crossed:
            self._save(self._dir / f"step_{milestone}.pt", resumable=True)
        self._crossed.clear()
        self._due = False

    def on_training_end(self):
        if self._trainer is None:
            return
        if self._trainer.checkpoint_ready and (self._due or self._policy_version > self._latest_update):
            self.save_recovery()
        if self._trainer.budget_reached():
            self._save(self._dir / "final.pt")


class EvaluationCheckpointHook(_CheckpointWriter):
    """Select ``best.pt`` using deterministic racing outcomes.

    Completion selection uses earned progress, clean finishes and lap times.
    Outcomes come from simulator facts rather than reward values.
    """

    service_name = "logging"  # Evaluation history/reporting excludes nested evaluation and saving.

    def __init__(
        self,
        agent: Any,
        output_dir: str,
        evaluator: Any,
        evaluate_every: int,
        provenance: Optional[Dict[str, Any]] = None,
        console: Optional[ConsoleLogger] = None,
        wandb_logger: Optional[WandbLogger] = None,
        selection_strategy: str = "completion_progress",
        evaluate_every_steps: Optional[int] = None,
        configuration: Optional[Dict[str, Any]] = None,
        background: Optional[BackgroundSelectionEvaluator] = None,
        recovery_checkpoint: Optional[CheckpointHook] = None,
        backbone=None,
    ) -> None:
        if selection_strategy not in EVALUATION_STRATEGIES:
            raise ValueError(f"Unknown checkpoint selection strategy: {selection_strategy!r}")
        self._selection_strategy = selection_strategy
        super().__init__(agent, output_dir, provenance=provenance, configuration=configuration)
        self._evaluator = evaluator
        self._evaluate_every = max(1, int(evaluate_every))
        if evaluate_every_steps is not None and (isinstance(evaluate_every_steps, bool)
                or not isinstance(evaluate_every_steps, int) or evaluate_every_steps <= 0):
            raise ValueError("evaluate_every_steps must be a positive integer")
        self._evaluate_every_steps = evaluate_every_steps
        self._next_evaluation_step = evaluate_every_steps
        self._console = console
        self._wandb = wandb_logger
        self._best_score: Optional[tuple[float, ...]] = None
        self._history_path = self._dir / "evaluation_history.jsonl"
        self._evaluation_csv = self._dir / "evaluation_metrics.csv"
        self._evaluation_count = 0
        self._blocked = 0.0
        self.evaluation_seconds = 0.0
        self._background = background
        self._recovery_checkpoint = recovery_checkpoint
        self._backbone = backbone
        self._transfer = {}
        self._started = time.perf_counter()
        self._pending = deque()
        self._active = False
        if console is not None and selection_strategy == "team_completion":
            console.print_info("Checkpoint priority: " + self.selection_priority(selection_strategy))

    def on_checkpoint_boundary(self):
        self._start_evaluation()

    def on_training_end(self):
        draining = bool(self._pending)
        self._start_evaluation()
        while self._pending:
            self._collect_evaluation(wait=True)
        # Worker recovery carries the completed queue to the next attempt.
        if (draining and self._configuration.get("experiment", {}).get("restore_workers", False)
                and self._recovery_checkpoint is not None and self._trainer is not None and self._trainer.checkpoint_ready):
            self._recovery_checkpoint.save_recovery()
        if self._background is not None and self._trainer is not None and self._trainer.budget_reached():
            if self._best_score is None or not (self._dir / "best.pt").is_file():
                raise RuntimeError("Training reached its budget without a validation-selected best.pt")

    def state_dict(self):
        return {"best_score": self._best_score, "evaluation_count": self._evaluation_count,
                "evaluation_seconds": self.evaluation_seconds,
                **({"transfer": self._transfer, "training_seconds": time.perf_counter() - self._started}
                   if self._backbone is not None else {}),
                **({"pending_evaluations": list(self._pending)} if self._background is not None else {})}

    def load_state_dict(self, state):
        self._best_score = state["best_score"]
        self._evaluation_count = state["evaluation_count"]
        self.evaluation_seconds = state["evaluation_seconds"]
        self._transfer = state.get("transfer", {})
        self._started = time.perf_counter() - state.get("training_seconds", 0.)
        if self._background is not None:
            self._pending = deque(state.get("pending_evaluations", ()))
            self._restore_evaluation_outputs()
            self._start_evaluation()
        elif state.get("pending_evaluations"):
            raise ValueError("Resume with asynchronous evaluation enabled to finish pending checkpoints")
        if self._evaluate_every_steps is not None:
            self._next_evaluation_step = (self._environment_steps // self._evaluate_every_steps + 1) * self._evaluate_every_steps

    def _restore_evaluation_outputs(self):
        # The journal commits results before best.pt or CSV can be published.
        records = []
        if self._history_path.is_file():
            with self._history_path.open("r+b") as stream:
                offset = 0
                for line in stream:
                    if not line.endswith(b"\n"):
                        stream.truncate(offset)
                        break
                    offset += len(line)
                    records.append(json.loads(line))
        if records:
            self._blocked = records[-1].get("evaluation_blocked_total", 0.)
            if self._backbone is None:
                self._started -= records[-1].get("evaluation_training_seconds", 0.)
            self._transfer = records[-1].get("transfer", {})
            self._evaluation_count = max(self._evaluation_count, records[-1].get("evaluation_index", len(records)))
            self.evaluation_seconds = max(self.evaluation_seconds, records[-1]["evaluation_seconds_total"])
        best = self._dir / "best.pt"
        from agents.common.checkpoints import read_checkpoint

        saved = read_checkpoint(best)["metadata"]["selection"] if best.is_file() else None
        winner = next((row for row in reversed(records) if row["is_best"]), None)
        if winner and winner.get("snapshot_sha256") and (saved is None or
                saved.get("evaluation_index", 0) < winner["evaluation_index"]):
            self._publish_best(winner)
            saved = winner
        if saved:
            self._best_score = self.selection_score(saved, self._selection_strategy)
            self._evaluation_count = max(self._evaluation_count, saved.get("evaluation_index", 0))
            self.evaluation_seconds = max(self.evaluation_seconds, saved["evaluation_seconds_total"])
        finished = {row["policy_version"]: row["snapshot_sha256"] for row in records if row.get("snapshot_sha256")}
        for job in self._pending:
            version = job["policy_version"]
            if version in finished and job["snapshot_sha256"] != finished[version]:
                raise ValueError(f"Evaluation journal disagrees with recovery snapshot for PPO update {version}")
            if version not in finished and not self._background.snapshot(version).is_file():
                raise ValueError(f"Missing recovery snapshot for PPO update {version}")
        self._pending = deque(job for job in self._pending if job["policy_version"] not in finished)
        self._background.prune(job["policy_version"] for job in self._pending)
        if records:
            self._write_evaluation_csv(records, rebuild=True)

    @staticmethod
    def selection_priority(strategy):
        return ("both-finished rate > at-least-one-finished rate > fewer learner collision DNFs > "
                "clean finish time if both-finished=100%, otherwise earned net progress")

    @staticmethod
    def selection_score(summary: Dict[str, Any], strategy: str = "completion_progress") -> tuple[float, ...]:
        if strategy not in EVALUATION_STRATEGIES:
            raise ValueError(f"Unknown checkpoint selection strategy: {strategy!r}")
        if strategy == "handoff":
            duration = summary["successful_traversal_time_s"]
            return (summary["handoff_success_rate"], summary["normalized_progress"],
                    -duration if duration is not None else -float("inf"))
        if strategy == "clean_progress_time":
            values = (summary["clean_completion_rate"], summary["earned_normalized_progress"])
            if (any(v is None or not np.isfinite(v) or v > 1 for v in values)
                    or values[0] < 0 or (values[1] < 0 and not summary.get("relative_lap"))):
                raise ValueError("Invalid completion or earned progress")
            lap = summary.get("successful_lap_time_s")
            valid = lap is not None and np.isfinite(lap) and lap > 0
            return (*[round(float(v), 9) for v in values], -round(float(lap), 6) if valid else -float("inf"))
        if strategy == "clean_progress":
            return (summary["clean_completion_rate"], summary["earned_normalized_progress"])
        if strategy == "team_completion":
            complete = float(summary["team_both_finished_rate"])
            finish = summary.get("mean_clean_finish_time_s")
            if complete == 1.0:
                tie_break = -float(finish) if finish is not None else float("-inf")
            else:
                tie_break = round(float(summary.get("mean_net_progress") or 0.0), 6)
            return (complete,
                    float(summary["team_completion_rate"]),
                    -float(summary["team_collision_rate"]),
                    tie_break)
        if strategy == "lap_time":
            fastest = summary.get("fastest_valid_lap_s")
            error = summary.get("offtrack_error_m_s_per_lap")
            return (float(summary.get("completion_rate", 0.0)),
                    float(summary.get("valid_laps", 0)),
                    -float(fastest) if fastest is not None else float("-inf"),
                    -float(error) if error is not None else float("-inf"))
        completion = float(summary.get("completion_rate", 0.0))
        collision = float(summary.get("collision_rate", 1.0))
        finish_steps = summary.get("mean_finish_steps")
        finish_speed_score = (
            -float(finish_steps) if finish_steps is not None else float("-inf")
        )
        if strategy == "completion_progress":
            net_progress = summary.get("mean_net_progress")
            if net_progress is None or not np.isfinite(net_progress):
                raise ValueError("completion_progress selection requires finite centerline progress deltas in every evaluation episode.")
            if completion == 1.0:
                # Successful episodes end just past the line. Their numerical
                # overshoot must not outrank safety or a faster race time.
                return (completion, 0.0, -collision, finish_speed_score)
            # Ignore sub-millionth-lap numerical jitter when selecting a model.
            return (completion, round(float(net_progress), 6), -collision, finish_speed_score)

    def on_episode_end(self, episode: int, reward: float, info: Dict, metrics: Dict) -> None:
        if self._evaluate_every_steps is not None:
            return
        if (episode + 1) % self._evaluate_every != 0:
            return
        self._evaluate_checkpoint(episode + 1)

    def on_update(self, metrics: Dict[str, float]) -> None:
        self._environment_steps = int(metrics.get("train/environment_steps", self._environment_steps))
        self._policy_version = int(metrics.get("train/updates", self._policy_version + 1))
        if self._evaluate_every_steps is None:
            return
        self._collect_evaluation()
        due = self._environment_steps >= self._next_evaluation_step
        final_fallback = (self._background is not None and not self._evaluation_count and not self._pending
                          and self._trainer is not None and self._trainer.budget_reached())
        if due or final_fallback or (self._selection_strategy in ("clean_progress", "clean_progress_time") and
                (self._environment_steps == 0 or self._trainer.budget_reached()
                 or getattr(self._trainer.continual, "last_transition", False))):
            if self._background is None:
                self._evaluate_checkpoint(None)
            else:
                if len(self._pending) >= 2:
                    if self._console is not None:
                        self._console.print_info("Evaluation queue full. Waiting for the oldest checkpoint result.")
                    self._collect_evaluation(wait=True)
                path = self._background.snapshot(self._policy_version)
                self._save(path)
                from agents.common.checkpoints import checkpoint_sha256

                self._pending.append(dict(environment_steps=self._environment_steps,
                                          policy_version=self._policy_version, snapshot_sha256=checkpoint_sha256(path),
                                          evaluation_queued_unix=time.time(), evaluation_queue_depth=len(self._pending) + 1))
                if self._backbone is not None:
                    self._pending[-1]["adaptation"] = dict(self._diagnostics(), checkpoint_bytes=path.stat().st_size)
                if self._recovery_checkpoint is not None:
                    self._recovery_checkpoint.request_recovery_checkpoint()
            self._next_evaluation_step = (self._environment_steps // self._evaluate_every_steps + 1) * self._evaluate_every_steps

    def _diagnostics(self):
        from training.transfer import adaptation_metrics
        return adaptation_metrics(self._agent, self._backbone, self._trainer.checkpoint_progress(),
                                  max(1e-9, time.perf_counter() - self._started))

    def _start_evaluation(self):
        if self._pending and not self._active:
            job = self._pending[0]
            if getattr(self._background, "workers", 1) > 1:
                self._background.start(job["policy_version"], expected_sha256=job["snapshot_sha256"])
            else:
                self._background.start(job["policy_version"])
            self._active = True

    def _collect_evaluation(self, *, wait=False):
        if not self._active:
            return
        job = self._pending[0]
        version = job["policy_version"]
        before = time.perf_counter()
        result = (self._trainer.measure_service("evaluation", self._background.result, version, wait=True)
                  if wait and self._trainer is not None else self._background.result(version, wait=wait))
        if result is None:
            return
        summary, seconds = result
        blocked = time.perf_counter() - before if wait else 0.
        self._blocked += blocked
        summary.update(evaluation_training_seconds=time.perf_counter()-self._started,
                       evaluation_blocked_seconds=blocked,
                       evaluation_blocked_total=self._blocked,
                       evaluation_blocked_fraction=self._blocked / max(1e-9, time.perf_counter()-self._started))
        if summary["snapshot_sha256"] != job["snapshot_sha256"]:
            raise ValueError(f"Evaluation result for PPO update {version} does not match its frozen snapshot")
        summary.update(evaluation_queue_depth=job["evaluation_queue_depth"],
                       evaluation_queue_wait_seconds=max(0., summary["evaluation_started_unix"] - job["evaluation_queued_unix"]),
                       evaluation_lag_steps=self._environment_steps - job["environment_steps"])
        self._record_evaluation(summary, seconds, None, job["environment_steps"], version)
        self._pending.popleft()
        self._active = False
        self._background.prune(item["policy_version"] for item in self._pending)
        self._start_evaluation()

    def _publish_best(self, record):
        from agents.common.checkpoints import read_checkpoint
        from utils.torch_io import atomic_save

        checkpoint = read_checkpoint(self._background.snapshot(record["policy_version"]))
        if (checkpoint.pop("_identity")["sha256"] != record["snapshot_sha256"]
                or checkpoint["metadata"]["progress"]["environment_steps"] != record["environment_steps"]
                or checkpoint["metadata"]["progress"]["updates"] != record["policy_version"]):
            raise ValueError("Best evaluation does not match its policy snapshot")
        checkpoint["metadata"]["selection"] = record
        if self._trainer is not None:
            self._trainer.measure_service("checkpoint", atomic_save, checkpoint, self._dir / "best.pt")
        else:
            atomic_save(checkpoint, self._dir / "best.pt")

    def _write_evaluation_csv(self, records, *, rebuild=False):
        fields = ("run_id", "environment_steps", "policy_version", "snapshot_sha256", "evaluation_index", "is_best",
                  "completion_rate", "timeout_rate", "valid_laps", "fastest_valid_lap_s", "evaluation_seconds",
                  "evaluation_queue_depth", "evaluation_queue_wait_seconds", "evaluation_lag_steps",
                  "evaluation_workers", "evaluation_startup_seconds", "evaluation_load_seconds",
                  "evaluation_wall_seconds", "evaluation_steps", "evaluation_steps_per_second",
                  "evaluation_episodes_per_second", "evaluation_imbalance", "evaluation_cpu_seconds",
                  "evaluation_peak_rss_kib", "evaluation_blocked_seconds", "evaluation_blocked_total",
                  "evaluation_blocked_fraction")
        if self._selection_strategy in ("clean_progress", "clean_progress_time"):
            fields += ("clean_completion_rate", "earned_normalized_progress", "successful_lap_time_s")
        if self._selection_strategy == "handoff":
            fields += ("section_completion_rate", "handoff_success_rate", "normalized_progress",
                       "successful_traversal_time_s", "terminal_reason_counts", "invalid_spawn_count",
                       "handoff_evaluated", "handoff_failure_counts")
        path = self._evaluation_csv.with_suffix(".tmp") if rebuild else self._evaluation_csv
        header = rebuild or not path.exists()
        with path.open("w" if rebuild else "a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            if header:
                writer.writeheader()
            writer.writerows(records)
        if rebuild:
            path.replace(self._evaluation_csv)

    def _evaluate_checkpoint(self, completed_episodes: Optional[int]) -> None:
        started = time.perf_counter()
        if getattr(self._evaluator, "trace_context", None):
            self._evaluator.trace_context.update(output=self._dir, checkpoint=f"policy_{self._policy_version}",
                                                 run_id=self._provenance.get("run_id", self._dir.name))
        summary = (self._trainer.measure_service("evaluation", self._evaluator.evaluate)
                   if self._trainer is not None else self._evaluator.evaluate())
        self._record_evaluation(summary, time.perf_counter() - started, completed_episodes,
                                self._environment_steps, self._policy_version)

    def _record_evaluation(self, summary, seconds, completed_episodes, environment_steps, policy_version):
        summary = dict(summary, evaluation_seconds=seconds)
        self.evaluation_seconds += seconds
        summary["evaluation_seconds_total"] = self.evaluation_seconds
        self._evaluation_count += 1
        run_id = self._provenance.get("run_id", self._dir.name)
        if "episode_results" in summary:
            seeds, maps, reasons = selection_coverage(summary)
            protocol = dict(summary.get("evaluation_protocol", {}))
            if seeds != protocol.get("seeds", seeds) or len(maps) != summary.get("episodes", len(maps)):
                raise ValueError("Evaluation results differ from the scheduled seeds or trial count")
            protocol.update(seeds=seeds, map_ids=maps)
            summary.update(evaluation_protocol=protocol, terminal_reasons=reasons)
            del summary["episode_results"]
            counts = Counter(name or "unknown" for name in maps)
            if "per_map" in summary and counts != {k: v["episodes"] for k, v in summary["per_map"].items()}:
                raise ValueError("Evaluation map counts disagree with the episode schedule")
        evaluation = self._configuration.get("evaluation") or {}
        balanced = self._selection_strategy in ("clean_progress", "clean_progress_time")
        if balanced or evaluation.get("require_map_coverage", "map_bundles" in evaluation):
            required = evaluation.get("map_bundles") or self._configuration.get("maps", {}).get("selection")
            required = required or self._configuration["environment"]["map_bundles_eval"]
            coverage = {name: row["episodes"] for name, row in summary["per_map"].items()}
            if (set(coverage) != set(required) or sum(coverage.values()) != summary["episodes"]
                    or (balanced and len(set(coverage.values())) != 1)):
                raise ValueError("Validation must cover every required map")
        score = self.selection_score(summary, self._selection_strategy)
        is_best = self._best_score is None or score > self._best_score
        record = {
            "training_episode": completed_episodes,
            "reported_at_environment_steps": self._environment_steps,
            "snapshot_id": summary.get("snapshot_sha256") or f"{run_id}:{policy_version}:{environment_steps}",
            "run_id": run_id,
            "policy_version": policy_version,
            "environment_steps": environment_steps,
            "selection_strategy": self._selection_strategy,
            "selection_priority": (self.selection_priority(self._selection_strategy)
                                   if self._selection_strategy == "team_completion" else None),
            "selection_score": [
                value if np.isfinite(value) else None for value in score
            ],
            "is_best": is_best,
            **summary,
        }
        if self._backbone is not None:
            from training.transfer import transfer_metrics
            diagnostics = self._pending[0]["adaptation"] if self._background else self._diagnostics()
            self._transfer = transfer_metrics(self._transfer, score, score if is_best else self._best_score,
                                               environment_steps, self._evaluate_every_steps)
            record.update(transfer=self._transfer, adaptation=dict(diagnostics, evaluation_seconds=self.evaluation_seconds))
        if self._trainer is not None:
            record["recorded_unix"] = time.time()
            record["training_attempt"] = os.environ.get("RAY_TUNE_ATTEMPT_PATH")
        if self._background is not None:
            record["evaluation_index"] = self._evaluation_count
        with self._history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            if self._background is not None:
                stream.flush()
                os.fsync(stream.fileno())
        if self._background is not None:
            if is_best:
                self._publish_best(record)
            self._write_evaluation_csv([record])

        if is_best:
            self._best_score = score
            if self._background is None:
                self._save(self._dir / "best.pt", selection=record)

        if self._console is not None or self._wandb is not None:
            policy = getattr(getattr(self._trainer, "reports", None), "logging", None)
            log_selection(record, summary, self._best_score, self._console, self._wandb, policy)
